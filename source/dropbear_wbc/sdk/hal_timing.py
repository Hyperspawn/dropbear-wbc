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

from dataclasses import dataclass
from typing import Any

import numpy as np

from .motors import NUM_MOTORS
from .types import LowState, SAMPLE_TIME_UNKNOWN, SampleTimes

CAN_WORST_BITS_PER_FRAME = 135  # 11-bit std ID, DLC 8, worst-case bit stuffing
CAN_BITRATE_BPS = 1_000_000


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
            # Avoid firing a periodic round inside the guard window after an immediate LowCmd TX
            while self.next_round_ns < tx + guard_ns:
                self.next_round_ns += period
        return self.next_round_ns

    def can_load_fraction(self, motors_per_bus: int = 6, extra_frames_per_s: float = 0.0) -> float:
        """Worst-case stuffed CAN bus load fraction at 1 Mbit/s."""
        # Each motor round sends 1x 0x400 cmd + receives 1x 0x500 reply
        rounds_per_s = self.config.hal_hz + (self.config.policy_hz if self.config.immediate_lowcmd_tx else 0.0)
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
