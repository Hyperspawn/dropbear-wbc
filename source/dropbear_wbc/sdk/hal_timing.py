"""Phase-locked 200 Hz HAL timing, immediate LowCmd TX, and SampleTimes helpers (item 144).

Stdlib + numpy only (zero simulator / pyzmq dependencies).

Implements the timing improvements from notes/39 (F5, F6, Config G) and notes/46:
  1. Phase-locking the 200 Hz HAL CAN round grid to the 50 Hz policy tick with bounded
     per-round slew so fresh LowState lands immediately before policy read without
     violating CAN bus load or L2/L3 watchdog budgets.
  2. Immediate LowCmd CAN TX upon arrival (respecting a minimum inter-round guard
     interval ``min_tx_gap_us``), cutting action delay p99 by ~50% (8.4 -> ~4.1 ms).
  3. Consistent population of ``LowState.sample_times`` alongside ``imu.age_us`` and
     ``motor.age_us`` so consumers measure true end-to-end sensor age rather than only
     ``LowState.stamp_ns`` publish-to-read lag.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal, Mapping, Sequence

import numpy as np

from .motors import NUM_MOTORS
from .slow_status import (
    BusMap,
    DEFAULT_BUS_MAP,
    DEFAULT_CAN_LOAD_CEILING_PCT,
    DEFAULT_L2_BUSES,
    SPLIT_ARM_BUS_MAP,
    compute_bus_load,
)
from .types import LowState, SAMPLE_TIME_UNKNOWN, SampleTimes

CAN_NOMINAL_BITS_PER_FRAME = 111  # 11-bit std ID, DLC 8, 108-bit frame + 3-bit intermission
CAN_WORST_BITS_PER_FRAME = 135  # 11-bit std ID, DLC 8, worst-case bit stuffing + 3-bit intermission
CAN_BITRATE_BPS = 1_000_000


def can_round_duration_us(
    motors: int,
    *,
    slow_status: bool = True,
    l2_hb: bool = False,
    worst_case: bool = True,
    bitrate_bps: int = CAN_BITRATE_BPS,
) -> int:
    """Wire duration [us, rounded up] of one CAN round on a classical CAN 2.0A DLC-8 bus.

    Counts ``2 * motors`` MIT frames (0x400 cmd + 0x500 reply), plus 2 frames if a slow-status
    0x9A/0x9C query+reply rides the tick, plus 1 frame if an L2 safety heartbeat (0x7E0) shares the bus.
    """
    if motors < 0 or bitrate_bps <= 0:
        raise ValueError("motors must be >= 0 and bitrate_bps > 0")
    frames = 2 * int(motors) + (2 if slow_status else 0) + (1 if l2_hb else 0)
    bits = CAN_WORST_BITS_PER_FRAME if worst_case else CAN_NOMINAL_BITS_PER_FRAME
    return int(math.ceil(frames * bits * 1_000_000 / bitrate_bps))


@dataclass(frozen=True)
class HalTimingConfig:
    """Configuration for :class:`HalPhaseLockScheduler`."""

    hal_hz: float = 200.0
    policy_hz: float = 50.0
    phase_lead_us: int = 1500
    pll_kp: float = 0.25
    max_slew_us: int = 400
    min_tx_gap_us: int = 1500
    lock_tol_us: int = 250
    lock_streak_required: int = 3
    immediate_lowcmd_tx: bool = True
    publish_on_imu: bool = True
    subsume_next_periodic: bool = False

    def __post_init__(self) -> None:
        if self.hal_hz <= 0 or self.policy_hz <= 0:
            raise ValueError("hal_hz and policy_hz must be positive")
        if self.hal_hz < self.policy_hz:
            raise ValueError("hal_hz must be >= policy_hz")
        if not (0.0 < self.pll_kp <= 1.0):
            raise ValueError("pll_kp must be in (0, 1]")
        if self.max_slew_us <= 0:
            raise ValueError("max_slew_us must be positive")
        if self.min_tx_gap_us < 0:
            raise ValueError("min_tx_gap_us must be non-negative")
        if self.phase_lead_us < 0:
            raise ValueError("phase_lead_us must be non-negative")
        if self.lock_tol_us <= 0 or self.lock_streak_required <= 0:
            raise ValueError("lock_tol_us and lock_streak_required must be positive")

    @property
    def hal_period_ns(self) -> int:
        return int(round(1e9 / self.hal_hz))

    @property
    def policy_period_ns(self) -> int:
        return int(round(1e9 / self.policy_hz))


@dataclass(frozen=True)
class ImmediateTxPlan:
    """Dispatch plan returned by :meth:`HalPhaseLockScheduler.plan_lowcmd_tx`."""

    dispatch_ns: int
    waited_ns: int
    immediate: bool
    deferred_by_guard: bool


class HalPhaseLockScheduler:
    """Phase-locked 200 Hz CAN round scheduler with immediate LowCmd dispatch."""

    def __init__(self, config: HalTimingConfig | None = None, start_ns: int = 0) -> None:
        self.config = config or HalTimingConfig()
        self.next_round_ns: int = int(start_ns)
        self.last_can_tx_ns: int = 0
        self.last_phase_error_ns: int = 0
        self.last_slew_ns: int = 0
        self.lock_streak: int = 0
        self.locked: bool = False
        self.policy_updates: int = 0
        self.immediate_tx_count: int = 0
        self.deferred_tx_count: int = 0
        self.periodic_tx_count: int = 0
        self.subsumed_periodic_count: int = 0

    def reset(self, start_ns: int) -> None:
        self.next_round_ns = int(start_ns)
        self.last_can_tx_ns = 0
        self.last_phase_error_ns = 0
        self.last_slew_ns = 0
        self.lock_streak = 0
        self.locked = False
        self.policy_updates = 0
        self.immediate_tx_count = 0
        self.deferred_tx_count = 0
        self.periodic_tx_count = 0
        self.subsumed_periodic_count = 0

    def update_policy_phase(self, policy_ref_ns: int) -> int:
        """Update PLL from a policy reference timestamp [ns]; returns applied slew [ns].

        ``policy_ref_ns`` is the policy tick (or LowState read) timestamp in host monotonic ns.
        The scheduler aligns the periodic 200 Hz grid so a round starts ``phase_lead_us``
        before ``policy_ref_ns``, slewing by at most ``+-max_slew_us`` per update.
        """
        period = self.config.hal_period_ns
        lead_ns = self.config.phase_lead_us * 1000
        desired_mod = (int(policy_ref_ns) - lead_ns) % period
        current_mod = self.next_round_ns % period
        err = (desired_mod - current_mod + period // 2) % period - period // 2

        max_slew_ns = self.config.max_slew_us * 1000
        raw_slew = int(round(self.config.pll_kp * err))
        slew = max(-max_slew_ns, min(max_slew_ns, raw_slew))

        self.next_round_ns += slew
        self.last_phase_error_ns = int(err)
        self.last_slew_ns = int(slew)
        self.policy_updates += 1

        if abs(err) <= self.config.lock_tol_us * 1000:
            self.lock_streak += 1
            if self.lock_streak >= self.config.lock_streak_required:
                self.locked = True
        else:
            self.lock_streak = 0
            self.locked = False
        return slew

    def plan_lowcmd_tx(self, lowcmd_rx_ns: int) -> ImmediateTxPlan:
        """Decide when to transmit CAN 0x400 frames for an incoming LowCmd."""
        rx = int(lowcmd_rx_ns)
        if not self.config.immediate_lowcmd_tx:
            period = self.config.hal_period_ns
            dispatch = self.next_round_ns
            if dispatch < rx:
                steps = (rx - dispatch + period - 1) // period
                dispatch += steps * period
            return ImmediateTxPlan(
                dispatch_ns=dispatch,
                waited_ns=dispatch - rx,
                immediate=False,
                deferred_by_guard=False,
            )
        guard_ns = self.config.min_tx_gap_us * 1000
        earliest = self.last_can_tx_ns + guard_ns if self.last_can_tx_ns > 0 else rx
        dispatch = max(rx, earliest)
        waited = dispatch - rx
        deferred = waited > 0
        if deferred:
            self.deferred_tx_count += 1
        else:
            self.immediate_tx_count += 1
        return ImmediateTxPlan(
            dispatch_ns=dispatch,
            waited_ns=waited,
            immediate=True,
            deferred_by_guard=deferred,
        )

    def record_can_tx(self, tx_ns: int, is_periodic: bool = False) -> int:
        """Record a completed CAN 0x400 round TX and return the next periodic deadline [ns]."""
        tx = int(tx_ns)
        period = self.config.hal_period_ns
        guard_ns = self.config.min_tx_gap_us * 1000
        self.last_can_tx_ns = tx
        if is_periodic:
            self.periodic_tx_count += 1
            self.next_round_ns = max(self.next_round_ns + period, tx + guard_ns)
        else:
            # Skip periodic ticks inside the guard window (or inside one full period when subsuming
            # so immediate LowCmd TX replaces the next periodic slot and caps total rate at hal_hz).
            skip_until = tx + max(guard_ns, period) if self.config.subsume_next_periodic else tx + guard_ns
            while self.next_round_ns < skip_until:
                self.next_round_ns += period
                self.subsumed_periodic_count += 1
        return self.next_round_ns

    def can_load_fraction(self, motors_per_bus: int = 6, extra_frames_per_s: float = 0.0) -> float:
        """Worst-case stuffed CAN bus load fraction at 1 Mbit/s."""
        # Each motor round sends 1x 0x400 cmd + receives 1x 0x500 reply
        adds_extra = self.config.immediate_lowcmd_tx and not self.config.subsume_next_periodic
        rounds_per_s = self.config.hal_hz + (self.config.policy_hz if adds_extra else 0.0)
        # When immediate LowCmd TX subsumes the nearby periodic round, effective rate stays near hal_hz;
        # compute the conservative upper bound assuming no subsumption:
        frames_per_s = rounds_per_s * (2 * motors_per_bus) + extra_frames_per_s
        return (frames_per_s * CAN_WORST_BITS_PER_FRAME) / CAN_BITRATE_BPS


def build_lowstate_sample_times(
    state: LowState,
    publish_ns: int,
    imu_sample_ns: int = SAMPLE_TIME_UNKNOWN,
    motor_rx_ns: Any = None,
    lowcmd_rx_ns: int = SAMPLE_TIME_UNKNOWN,
    can_tx_ns: int = SAMPLE_TIME_UNKNOWN,
) -> SampleTimes:
    """Populate ``state.stamp_ns``, ``state.sample_times``, ``imu.age_us``, and ``motor.age_us`` consistently."""
    pub = int(publish_ns)
    if motor_rx_ns is None:
        m_rx = np.full(NUM_MOTORS, SAMPLE_TIME_UNKNOWN, dtype=np.dtype('<i8'))
    else:
        m_rx = np.asarray(motor_rx_ns, dtype=np.dtype('<i8')).reshape(NUM_MOTORS).copy()
    st = SampleTimes(
        imu_sample_ns=int(imu_sample_ns),
        motor_rx_ns=m_rx,
        lowcmd_rx_ns=int(lowcmd_rx_ns),
        can_tx_ns=int(can_tx_ns),
    )
    st.validate(NUM_MOTORS)
    state.stamp_ns = pub
    state.sample_times = st
    state.imu.age_us = st.imu_age_us(pub)
    state.motor.age_us = st.motor_ages_us(pub)
    return st


def _quantiles_ms(values_ms: np.ndarray) -> dict[str, float]:
    arr = np.asarray(values_ms, dtype=np.float64)
    return {
        "min": float(np.min(arr)),
        "p50": float(np.percentile(arr, 50)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(np.max(arr)),
    }


def simulate_timing_comparison(
    n_sessions: int = 60,
    duration_s: float = 4.0,
    seed: int = 42,
    config_g: HalTimingConfig | None = None,
) -> dict[str, Any]:
    """Discrete-event chain simulation comparing Free-Running (Config A) vs Phase-Locked+Immediate (Config G).

    Parameters mirror notes/39 chain_sim.py (6 motors/bus @ 1 Mbps, 50 Hz policy, 200 Hz HAL,
    MPU-6050 DLPF 3 group delay + UART + USB bridge, random boot phases, +-30 ppm crystal drift).
    """
    rng = np.random.default_rng(seed)
    cfg_g = config_g or HalTimingConfig()
    cfg_a = HalTimingConfig(immediate_lowcmd_tx=False, publish_on_imu=False)

    def _run_mode(phase_lock: bool, immediate_tx: bool, imu_uart_ms: float, publish_on_imu: bool) -> dict[str, Any]:
        action_delays: list[float] = []
        joint_ages: list[float] = []
        imu_ages: list[float] = []
        stamp_only_ages: list[float] = []
        lock_ticks_list: list[int] = []
        total_can_rounds = 0

        pol_period_ns = cfg_g.policy_period_ns  # 20 ms
        hal_period_ns = cfg_g.hal_period_ns     # 5 ms
        n_steps = int(duration_s * cfg_g.policy_hz)

        for _ in range(n_sessions):
            hal_phase_ns = int(rng.uniform(0, hal_period_ns))
            imu_phase_ns = int(rng.uniform(0, 10_000_000))  # 100 Hz IMU sweep
            imu_drift = 1.0 + rng.uniform(-30e-6, 30e-6)
            sched = HalPhaseLockScheduler(cfg_g if immediate_tx else cfg_a, start_ns=hal_phase_ns)

            # Generate periodic CAN rounds & IMU arrivals across the session
            locked_at: int | None = None
            last_round_rx_ns = hal_phase_ns
            last_publish_ns = hal_phase_ns
            # Advance HAL grid up to policy step 0
            t_pol0 = 40_000_000  # 40 ms warm-up offset
            while sched.next_round_ns < t_pol0:
                r_start = sched.next_round_ns
                can_dur_ns = int(rng.uniform(950_000, 1_350_000))  # 6-motor MIT round + turnaround
                last_round_rx_ns = r_start + can_dur_ns
                last_publish_ns = last_round_rx_ns + int(rng.uniform(80_000, 220_000))
                sched.record_can_tx(r_start, is_periodic=True)
                total_can_rounds += 1

            for k in range(n_steps):
                t_pol = t_pol0 + k * pol_period_ns

                # Advance periodic HAL rounds that finish before t_pol
                while sched.next_round_ns <= t_pol:
                    r_start = sched.next_round_ns
                    can_dur_ns = int(rng.uniform(950_000, 1_350_000))
                    if r_start + can_dur_ns <= t_pol:
                        last_round_rx_ns = r_start + can_dur_ns
                        last_publish_ns = last_round_rx_ns + int(rng.uniform(80_000, 220_000))
                    sched.record_can_tx(r_start, is_periodic=True)
                    total_can_rounds += 1

                # Latest IMU sample available at t_pol
                imu_period_ns = int(round(10_000_000 * imu_drift))
                imu_pipeline_ns = int((5.0 + rng.uniform(0.0, 1.0) + imu_uart_ms + rng.uniform(0.2, 1.2)) * 1e6)
                # Most recent IMU arrival <= (t_pol if publish_on_imu else last_publish_ns)
                obs_cutoff = t_pol if publish_on_imu else last_publish_ns
                idx_imu = max(0, (obs_cutoff - imu_phase_ns - imu_pipeline_ns) // imu_period_ns)
                imu_sample_ns = imu_phase_ns + idx_imu * imu_period_ns
                imu_arrival_ns = imu_sample_ns + imu_pipeline_ns
                pub_ns = max(last_publish_ns, imu_arrival_ns) if publish_on_imu else last_publish_ns

                # Record ages after initial 0.5 s lock-in window
                if k >= 25:
                    joint_ages.append((t_pol - last_round_rx_ns) * 1e-6)
                    imu_ages.append((t_pol - imu_sample_ns) * 1e-6)
                    stamp_only_ages.append(max(0.0, (t_pol - pub_ns) * 1e-6))

                # Policy inference + ZMQ IPC -> LowCmd arrival at HAL
                pol_compute_ns = int(rng.uniform(600_000, 1_400_000))
                lowcmd_rx_ns = t_pol + pol_compute_ns

                if phase_lock:
                    sched.update_policy_phase(t_pol)
                    if locked_at is None and sched.locked:
                        locked_at = k + 1

                plan = sched.plan_lowcmd_tx(lowcmd_rx_ns)
                tx_ns = plan.dispatch_ns
                # Time from CAN TX to motor torque onset (wire + turnaround + current loop)
                motor_apply_ns = int(rng.uniform(600_000, 1_300_000))
                torque_ns = tx_ns + motor_apply_ns

                if immediate_tx:
                    can_dur_ns = int(rng.uniform(950_000, 1_350_000))
                    last_round_rx_ns = tx_ns + can_dur_ns
                    last_publish_ns = last_round_rx_ns + int(rng.uniform(80_000, 220_000))
                    sched.record_can_tx(tx_ns, is_periodic=False)
                    total_can_rounds += 1

                if k >= 25:
                    action_delays.append((torque_ns - t_pol) * 1e-6)

            if locked_at is not None:
                lock_ticks_list.append(locked_at)

        avg_rounds_per_s = total_can_rounds / (n_sessions * (duration_s + 0.04))
        bus_load_pct = 100.0 * (avg_rounds_per_s * 12 * CAN_WORST_BITS_PER_FRAME) / CAN_BITRATE_BPS
        imu_arr = np.asarray(imu_ages)
        stamp_arr = np.asarray(stamp_only_ages)
        return {
            "action_delay_ms": _quantiles_ms(np.asarray(action_delays)),
            "joint_age_ms": _quantiles_ms(np.asarray(joint_ages)),
            "imu_age_ms": _quantiles_ms(imu_arr),
            "stamp_only_age_ms": _quantiles_ms(stamp_arr),
            "imu_blind_spot_ms": _quantiles_ms(imu_arr - stamp_arr),
            "avg_rounds_per_s": float(avg_rounds_per_s),
            "bus_load_pct": float(bus_load_pct),
            "pll_lock_ticks_p50": float(np.median(lock_ticks_list)) if lock_ticks_list else None,
            "pll_lock_ticks_max": int(np.max(lock_ticks_list)) if lock_ticks_list else None,
            "raw_action_delays_ms": action_delays,
            "raw_joint_ages_ms": joint_ages,
            "raw_imu_ages_ms": imu_ages,
            "raw_stamp_only_ms": stamp_only_ages,
        }

    return {
        "config_a_free_running": _run_mode(phase_lock=False, immediate_tx=False, imu_uart_ms=7.38, publish_on_imu=False),
        "config_g_phase_locked": _run_mode(phase_lock=True, immediate_tx=True, imu_uart_ms=2.50, publish_on_imu=True),
    }


ImmediateTxPolicy = Literal["auto", "all", "none"]


@dataclass(frozen=True)
class BusTimingSpec:
    """Per-bus HAL timing configuration and CAN load budget."""

    bus: str
    motors: int
    l2_safety: bool
    config: HalTimingConfig
    round_duration_us: int
    mit_round_duration_us: int
    worst_load_pct: float
    nominal_load_pct: float
    within_ceiling: bool
    wire_safe: bool


def build_bus_timing_specs(
    bus_map: BusMap = DEFAULT_BUS_MAP,
    l2_buses: Sequence[str] = DEFAULT_L2_BUSES,
    *,
    hal_hz: float = 200.0,
    policy_hz: float = 50.0,
    slow_status: bool = True,
    slow_poll_every_n_ticks: int = 1,
    load_ceiling_pct: float = DEFAULT_CAN_LOAD_CEILING_PCT,
    immediate_tx_policy: ImmediateTxPolicy = "auto",
    subsume_next_periodic: bool = False,
    guard_margin_us: int = 100,
    lead_margin_us: int = 150,
    bitrate_bps: int = CAN_BITRATE_BPS,
) -> dict[str, BusTimingSpec]:
    """Build wire-safe, bus-load-aware per-bus HAL timing specs.

    Under ``immediate_tx_policy="auto"`` (default), each bus enables ``immediate_lowcmd_tx`` only if its
    worst-case stuffed load stays at or below ``load_ceiling_pct`` (70.0 %). On the default 3-bus layout
    (``DEFAULT_BUS_MAP``), ``can0``/``can1`` (6 leg motors each, 48.74 % worst) use immediate LowCmd TX while
    ``can2`` (10 arm motors, 59.40 % grid-aligned vs 72.90 % with unsubsumed immediate TX) stays on the
    phase-locked 200 Hz grid. On the 4-bus layout (``SPLIT_ARM_BUS_MAP``), all four buses run immediate TX
    safely (48.74 % legs, 39.15 % arms).
    """
    if immediate_tx_policy not in ("auto", "all", "none"):
        raise ValueError(f"invalid immediate_tx_policy: {immediate_tx_policy!r}")
    if load_ceiling_pct <= 0.0 or load_ceiling_pct > 100.0:
        raise ValueError("load_ceiling_pct must be in (0, 100]")
    if guard_margin_us < 0 or lead_margin_us < 0:
        raise ValueError("guard_margin_us and lead_margin_us must be non-negative")

    l2_set = set(l2_buses)
    specs: dict[str, BusTimingSpec] = {}
    for bus, entries in bus_map.items():
        motors = len(entries)
        l2 = bus in l2_set
        round_dur = can_round_duration_us(
            motors, slow_status=slow_status, l2_hb=l2, worst_case=True, bitrate_bps=bitrate_bps
        )
        mit_dur = can_round_duration_us(
            motors, slow_status=False, l2_hb=False, worst_case=True, bitrate_bps=bitrate_bps
        )
        min_gap = round_dur + int(guard_margin_us)
        phase_lead = max(1500, mit_dur + int(lead_margin_us))

        l2_hb = hal_hz if l2 else 0.0
        l2_st = 10.0 if l2 else 0.0
        extra_if_imm = 0.0 if subsume_next_periodic else policy_hz
        load_if_imm = compute_bus_load(
            motors,
            bus=bus,
            hal_hz=hal_hz,
            extra_mit_rounds_hz=extra_if_imm,
            l2_hb_hz=l2_hb,
            l2_status_hz=l2_st,
            slow_status=slow_status,
            slow_poll_every_n_ticks=slow_poll_every_n_ticks,
            bitrate_bps=bitrate_bps,
        )
        imm_worst_pct = 100.0 * load_if_imm.load("total", worst_case=True)

        if immediate_tx_policy == "all":
            use_imm = True
        elif immediate_tx_policy == "none":
            use_imm = False
        else:
            use_imm = imm_worst_pct <= load_ceiling_pct + 1e-9

        final_load = (
            load_if_imm
            if use_imm
            else compute_bus_load(
                motors,
                bus=bus,
                hal_hz=hal_hz,
                extra_mit_rounds_hz=0.0,
                l2_hb_hz=l2_hb,
                l2_status_hz=l2_st,
                slow_status=slow_status,
                slow_poll_every_n_ticks=slow_poll_every_n_ticks,
                bitrate_bps=bitrate_bps,
            )
        )
        worst_pct = 100.0 * final_load.load("total", worst_case=True)
        nom_pct = 100.0 * final_load.load("total", worst_case=False)
        cfg = HalTimingConfig(
            hal_hz=hal_hz,
            policy_hz=policy_hz,
            phase_lead_us=phase_lead,
            min_tx_gap_us=min_gap,
            immediate_lowcmd_tx=use_imm,
            subsume_next_periodic=subsume_next_periodic and use_imm,
        )
        specs[bus] = BusTimingSpec(
            bus=bus,
            motors=motors,
            l2_safety=l2,
            config=cfg,
            round_duration_us=round_dur,
            mit_round_duration_us=mit_dur,
            worst_load_pct=worst_pct,
            nominal_load_pct=nom_pct,
            within_ceiling=worst_pct <= load_ceiling_pct + 1e-9,
            wire_safe=cfg.min_tx_gap_us >= round_dur,
        )
    return specs


class MultiBusHalScheduler:
    """Coordinates per-bus :class:`HalPhaseLockScheduler` instances across CAN buses."""

    def __init__(
        self,
        specs: Mapping[str, BusTimingSpec] | None = None,
        start_ns: int = 0,
    ) -> None:
        self.specs: dict[str, BusTimingSpec] = dict(specs) if specs is not None else build_bus_timing_specs()
        self.schedulers: dict[str, HalPhaseLockScheduler] = {
            bus: HalPhaseLockScheduler(spec.config, start_ns=start_ns) for bus, spec in self.specs.items()
        }

    def update_policy_phase(self, policy_ref_ns: int) -> dict[str, int]:
        return {bus: sched.update_policy_phase(policy_ref_ns) for bus, sched in self.schedulers.items()}

    def plan_lowcmd_tx(self, lowcmd_rx_ns: int) -> dict[str, ImmediateTxPlan]:
        return {bus: sched.plan_lowcmd_tx(lowcmd_rx_ns) for bus, sched in self.schedulers.items()}

    def record_can_tx(self, bus: str, tx_ns: int, is_periodic: bool = False) -> int:
        return self.schedulers[bus].record_can_tx(tx_ns, is_periodic=is_periodic)

    def all_locked(self) -> bool:
        return bool(self.schedulers) and all(s.locked for s in self.schedulers.values())

    def validate_bus_loads(self, ceiling_pct: float = DEFAULT_CAN_LOAD_CEILING_PCT) -> None:
        """Raise ValueError if any bus exceeds ``ceiling_pct`` or allows in-flight round overlap."""
        bad: list[str] = []
        for bus, spec in self.specs.items():
            if spec.worst_load_pct > ceiling_pct + 1e-9:
                bad.append(f"{bus}: worst load {spec.worst_load_pct:.2f}% > {ceiling_pct:.1f}% ceiling")
            if spec.config.min_tx_gap_us < spec.round_duration_us:
                bad.append(
                    f"{bus}: min_tx_gap_us={spec.config.min_tx_gap_us} < round_duration_us={spec.round_duration_us}"
                )
        if bad:
            raise ValueError("CAN bus timing budget violated: " + "; ".join(bad))


def simulate_can2_budget_options(
    n_sessions: int = 60,
    duration_s: float = 4.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Discrete-event comparison of the four ``can2`` arm-bus scheduling / topology options.

    Options:
      1. ``baseline_3bus_imm``: 3-bus (can2 = 10 motors), legacy uniform immediate TX with min_tx_gap_us=1500.
      2. ``grid_3bus_no_arm_imm``: 3-bus, wire-safe ``auto`` policy (legs immediate, can2 phase-locked 200 Hz).
      3. ``subsume_3bus_arm_imm``: 3-bus, wire-safe immediate TX + ``subsume_next_periodic=True`` on can2.
      4. ``split_4bus_all_imm``: 4-bus (``SPLIT_ARM_BUS_MAP``, 5 motors/arm bus), wire-safe immediate TX on all.
    """
    rng = np.random.default_rng(seed)

    def _sim_bus(
        motors: int,
        cfg: HalTimingConfig,
        *,
        l2_safety: bool,
        slow_status: bool = True,
    ) -> dict[str, Any]:
        pol_period_ns = cfg.policy_period_ns
        hal_period_ns = cfg.hal_period_ns
        n_steps = int(duration_s * cfg.policy_hz)

        mit_nom_ns = can_round_duration_us(motors, slow_status=False, l2_hb=False, worst_case=False) * 1000
        mit_wc_ns = can_round_duration_us(motors, slow_status=False, l2_hb=False, worst_case=True) * 1000
        round_wc_ns = can_round_duration_us(motors, slow_status=slow_status, l2_hb=l2_safety, worst_case=True) * 1000

        action_delays_ms: list[float] = []
        joint_ages_ms: list[float] = []
        inter_round_gaps_ms: list[float] = []
        overlap_count = 0
        total_rounds = 0
        total_subsumed = 0

        for _ in range(n_sessions):
            phase_ns = int(rng.uniform(0, hal_period_ns))
            sched = HalPhaseLockScheduler(cfg, start_ns=phase_ns)
            last_tx_ns: int | None = None
            last_round_busy_end_ns = 0
            last_round_rx_ns = phase_ns
            t_pol0 = 40_000_000

            def _emit_round(tx_ns: int, is_periodic: bool) -> int:
                nonlocal last_tx_ns, last_round_busy_end_ns, last_round_rx_ns, overlap_count, total_rounds
                if tx_ns < last_round_busy_end_ns:
                    overlap_count += 1
                if last_tx_ns is not None:
                    inter_round_gaps_ms.append((tx_ns - last_tx_ns) * 1e-6)
                last_tx_ns = tx_ns
                mit_dur = int(rng.uniform(mit_nom_ns, mit_wc_ns))
                slow_dur = int(rng.uniform(222_000, 270_000)) if slow_status else 0
                l2_dur = int(rng.uniform(111_000, 135_000)) if l2_safety else 0
                last_round_rx_ns = tx_ns + mit_dur
                last_round_busy_end_ns = tx_ns + mit_dur + slow_dur + l2_dur
                sched.record_can_tx(tx_ns, is_periodic=is_periodic)
                total_rounds += 1
                return mit_dur

            while sched.next_round_ns < t_pol0:
                _emit_round(sched.next_round_ns, is_periodic=True)

            for k in range(n_steps):
                t_pol = t_pol0 + k * pol_period_ns
                while sched.next_round_ns <= t_pol:
                    _emit_round(sched.next_round_ns, is_periodic=True)

                if k >= 25:
                    joint_ages_ms.append(max(0.0, (t_pol - last_round_rx_ns) * 1e-6))

                pol_compute_ns = int(rng.uniform(600_000, 1_400_000))
                lowcmd_rx_ns = t_pol + pol_compute_ns
                sched.update_policy_phase(t_pol)

                plan = sched.plan_lowcmd_tx(lowcmd_rx_ns)
                tx_ns = plan.dispatch_ns
                cmd_wire_ns = int(rng.uniform(mit_nom_ns // 2, mit_wc_ns // 2))
                apply_ns = int(rng.uniform(200_000, 450_000))
                torque_ns = tx_ns + cmd_wire_ns + apply_ns

                if cfg.immediate_lowcmd_tx:
                    _emit_round(tx_ns, is_periodic=False)

                if k >= 25:
                    action_delays_ms.append((torque_ns - t_pol) * 1e-6)

            total_subsumed += sched.subsumed_periodic_count

        avg_rounds_s = total_rounds / (n_sessions * (duration_s + 0.04))
        extra_rounds_s = max(0.0, avg_rounds_s - cfg.hal_hz)
        sim_load = compute_bus_load(
            motors,
            bus="sim",
            hal_hz=cfg.hal_hz,
            extra_mit_rounds_hz=extra_rounds_s,
            l2_hb_hz=cfg.hal_hz if l2_safety else 0.0,
            l2_status_hz=10.0 if l2_safety else 0.0,
            slow_status=slow_status,
        )
        bound_extra = cfg.policy_hz if (cfg.immediate_lowcmd_tx and not cfg.subsume_next_periodic) else 0.0
        bound_load = compute_bus_load(
            motors,
            bus="bound",
            hal_hz=cfg.hal_hz,
            extra_mit_rounds_hz=bound_extra,
            l2_hb_hz=cfg.hal_hz if l2_safety else 0.0,
            l2_status_hz=10.0 if l2_safety else 0.0,
            slow_status=slow_status,
        )
        return {
            "motors": motors,
            "round_duration_wc_us": int(round_wc_ns // 1000),
            "min_tx_gap_us": cfg.min_tx_gap_us,
            "phase_lead_us": cfg.phase_lead_us,
            "immediate_lowcmd_tx": cfg.immediate_lowcmd_tx,
            "subsume_next_periodic": cfg.subsume_next_periodic,
            "avg_rounds_per_s": float(avg_rounds_s),
            "sim_worst_load_pct": float(100.0 * sim_load.load("total", worst_case=True)),
            "bound_worst_load_pct": float(100.0 * bound_load.load("total", worst_case=True)),
            "bound_nominal_load_pct": float(100.0 * bound_load.load("total", worst_case=False)),
            "wire_overlaps": int(overlap_count),
            "total_rounds": int(total_rounds),
            "subsumed_periodic": int(total_subsumed),
            "action_delay_ms": _quantiles_ms(np.asarray(action_delays_ms)),
            "joint_age_ms": _quantiles_ms(np.asarray(joint_ages_ms)),
            "inter_round_gap_ms": _quantiles_ms(np.asarray(inter_round_gaps_ms)),
        }

    opt1_arm = _sim_bus(10, HalTimingConfig(), l2_safety=False)
    opt1_leg = _sim_bus(6, HalTimingConfig(), l2_safety=True)

    specs_grid = build_bus_timing_specs(DEFAULT_BUS_MAP, immediate_tx_policy="auto")
    opt2_arm = _sim_bus(10, specs_grid["can2"].config, l2_safety=False)
    opt2_leg = _sim_bus(6, specs_grid["can0"].config, l2_safety=True)

    specs_sub = build_bus_timing_specs(
        DEFAULT_BUS_MAP, immediate_tx_policy="all", subsume_next_periodic=True
    )
    opt3_arm = _sim_bus(10, specs_sub["can2"].config, l2_safety=False)
    opt3_leg = _sim_bus(6, specs_sub["can0"].config, l2_safety=True)

    specs_split = build_bus_timing_specs(SPLIT_ARM_BUS_MAP, immediate_tx_policy="auto")
    opt4_arm = _sim_bus(5, specs_split["can2"].config, l2_safety=False)
    opt4_leg = _sim_bus(6, specs_split["can0"].config, l2_safety=True)

    return {
        "baseline_3bus_imm": {"arm": opt1_arm, "leg": opt1_leg},
        "grid_3bus_no_arm_imm": {"arm": opt2_arm, "leg": opt2_leg},
        "subsume_3bus_arm_imm": {"arm": opt3_arm, "leg": opt3_leg},
        "split_4bus_all_imm": {"arm": opt4_arm, "leg": opt4_leg},
    }
