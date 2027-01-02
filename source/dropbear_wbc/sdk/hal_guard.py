"""HAL runtime liveness guards, LowCmd persistence watchdog, and cross-host tick freshness.

Stdlib + numpy only (zero sim/pyzmq dependencies), covering CONTRACTS section 6.8:

  1. Request-anchored motor reply aging (:class:`MotorReplyAgeTracker`) and separate
     HAL loop-overrun monitor (:class:`HalLoopMonitor`) (item 200): an 18.9 ms host
     scheduler stall is reported as ``HAL_LOOP_OVERRUN`` instead of falsely faulting
     every motor group under wall-clock ``now - last_reply``.
  2. HAL-side ``LowCmd`` persistence watchdog (:class:`HalLowCmdWatchdog`, item 264)
     and repeatable runner damping flush (:class:`RunnerDampingFlush`, item 278):
     active gains never persist after a runner crash, and abort/exit never relies on
     a single unconfirmed damping frame (holds ``kp = 0`` damping for >= 50 ms or
     until ``LowState`` confirms ``mode == 0``).
  3. Cross-host tick-based freshness & ``uint32`` wrap / boot-reset detector
     (:class:`CrossHostTickFreshness`, items 237 & 262): estimates state age purely
     from ``LowState.tick`` and the consumer local monotonic clock (never comparing
     ``LowState.stamp_ns`` across hosts), crosses the ``2**32`` wrap cleanly, and
     flags HAL boot resets even when uptime exceeded ``2**31`` ticks.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Sequence

import numpy as np

from .cmd_rejects import CmdRejectTracker
from .motors import NUM_MOTORS
from .types import (
    CmdRejectReason,
    CmdRejects,
    LowCmd,
    LowState,
    MOTOR_AGE_UNKNOWN,
    MotorCmdBlock,
    MotorMode,
    TICK_MOD,
    TickUnwrapper,
    tick_diff,
)

MIT_MAX_FIELD_KD = 5.0
"""Upper bound on MyActuator MIT motion-mode ``kd`` field (CONTRACTS sec 6)."""


def _validate_kd_array(kd: float | Sequence[float] | np.ndarray, n: int = NUM_MOTORS) -> np.ndarray:
    arr = np.broadcast_to(np.asarray(kd, dtype=np.float32), (n,)).copy()
    if not np.all(np.isfinite(arr)):
        raise ValueError("damping_kd must be finite")
    if np.any(arr < 0.0) or np.any(arr > MIT_MAX_FIELD_KD):
        raise ValueError(f"damping_kd must be in [0, {MIT_MAX_FIELD_KD}], got min={arr.min()}, max={arr.max()}")
    return arr


def make_damping_lowcmd(
    kd: float | Sequence[float] | np.ndarray = 2.0,
    *,
    q_meas: Sequence[float] | np.ndarray | None = None,
    tick: int = 0,
    stamp_ns: int = 0,
) -> LowCmd:
    """Build a safe MIT damping ``LowCmd`` (``kp = 0``, ``dq = 0``, ``tau = 0``, ``kd <= 5``)."""
    kd_arr = _validate_kd_array(kd, NUM_MOTORS)
    if q_meas is None:
        q_arr = np.zeros(NUM_MOTORS, dtype=np.float32)
    else:
        q_arr = np.asarray(q_meas, dtype=np.float32).reshape(-1)
        if q_arr.shape != (NUM_MOTORS,):
            raise ValueError(f"q_meas: expected ({NUM_MOTORS},), got {q_arr.shape}")
        q_arr = np.where(np.isfinite(q_arr), q_arr, np.float32(0.0)).astype(np.float32, copy=False)
    return LowCmd(
        tick=int(tick) & 0xFFFFFFFF,
        stamp_ns=int(stamp_ns),
        motor=MotorCmdBlock.from_arrays(
            NUM_MOTORS,
            mode=MotorMode.ENABLE,
            q=q_arr,
            dq=0.0,
            tau=0.0,
            kp=0.0,
            kd=kd_arr,
        ),
    )


# --------------------------------------------------------------------------------------
# 1. Request-anchored motor reply aging & separate HAL loop-overrun monitor (item 200)
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class MotorReplyAgeConfig:
    """Parameters for :class:`MotorReplyAgeTracker` (item 200)."""

    num_motors: int = NUM_MOTORS
    miss_trip_count: int = 3
    """Consecutive unanswered requests before faulting a motor slot."""
    stale_request_age_us: int = 15_000
    """Maximum request-anchored gap ``last_req_tx_ns - last_reply_rx_ns`` [us] before fault."""
    max_rtt_us: int = 3_000
    """Advisory RTT ceiling [us] for diagnostics (counts ``rtt_warn_count``, does not trip)."""

    def __post_init__(self) -> None:
        if self.num_motors <= 0:
            raise ValueError("num_motors must be > 0")
        if self.miss_trip_count <= 0:
            raise ValueError("miss_trip_count must be > 0")
        if self.stale_request_age_us <= 0:
            raise ValueError("stale_request_age_us must be > 0")
        if self.max_rtt_us <= 0:
            raise ValueError("max_rtt_us must be > 0")


class MotorReplyAgeTracker:
    """Ages motor replies against the latest CAN request, never host wall-clock jitter.

    If the host HAL thread stalls for 18.9 ms between ticks, every motor that answered the
    previous request still has ``last_reply_rx_ns >= last_req_tx_ns`` and reports
    request-anchored age ``0 us`` (no false motor fault). Separate loop latency is tracked
    by :class:`HalLoopMonitor`.
    """

    def __init__(self, cfg: MotorReplyAgeConfig | None = None) -> None:
        self.cfg = cfg or MotorReplyAgeConfig()
        n = self.cfg.num_motors
        self.last_req_tx_ns = np.zeros(n, dtype=np.int64)
        self.last_reply_rx_ns = np.zeros(n, dtype=np.int64)
        self.ever_requested = np.zeros(n, dtype=bool)
        self.ever_replied = np.zeros(n, dtype=bool)
        self.awaiting_reply = np.zeros(n, dtype=bool)
        self.consecutive_misses = np.zeros(n, dtype=np.int32)
        self.last_rtt_us = np.zeros(n, dtype=np.uint32)
        self.max_rtt_us_seen = np.zeros(n, dtype=np.uint32)
        self.rtt_warn_count = np.zeros(n, dtype=np.int64)
        self.faulted = np.zeros(n, dtype=bool)

    def record_request(self, tx_ns: int, motor_indices: Sequence[int] | None = None) -> np.ndarray:
        """Record a CAN request round sent at ``tx_ns``.

        Any requested motor that still had an unanswered prior request increments
        ``consecutive_misses`` and faults if it reaches ``miss_trip_count`` or exceeds
        ``stale_request_age_us`` relative to the new request timestamp.
        Returns a copy of the ``faulted`` boolean mask.
        """
        tx = int(tx_ns)
        idxs = range(self.cfg.num_motors) if motor_indices is None else motor_indices
        stale_ns = self.cfg.stale_request_age_us * 1_000
        for raw_i in idxs:
            i = int(raw_i)
            if not 0 <= i < self.cfg.num_motors:
                raise IndexError(f"motor index {i} out of range [0, {self.cfg.num_motors})")
            if self.awaiting_reply[i]:
                self.consecutive_misses[i] += 1
                if self.consecutive_misses[i] >= self.cfg.miss_trip_count:
                    self.faulted[i] = True
                elif self.ever_replied[i] and (tx - int(self.last_reply_rx_ns[i])) > stale_ns:
                    self.faulted[i] = True
            self.last_req_tx_ns[i] = tx
            self.ever_requested[i] = True
            self.awaiting_reply[i] = True
        return self.faulted.copy()

    def record_reply(self, motor_index: int, rx_ns: int) -> int:
        """Record a motor reply received at ``rx_ns``; returns measured RTT [us]."""
        i = int(motor_index)
        if not 0 <= i < self.cfg.num_motors:
            raise IndexError(f"motor index {i} out of range [0, {self.cfg.num_motors})")
        rx = int(rx_ns)
        self.last_reply_rx_ns[i] = rx
        self.ever_replied[i] = True
        self.awaiting_reply[i] = False
        self.consecutive_misses[i] = 0
        if self.ever_requested[i] and rx >= int(self.last_req_tx_ns[i]):
            rtt_us = int((rx - int(self.last_req_tx_ns[i])) // 1_000)
        else:
            rtt_us = 0
        self.last_rtt_us[i] = np.uint32(min(rtt_us, 0xFFFFFFFE))
        if rtt_us > int(self.max_rtt_us_seen[i]):
            self.max_rtt_us_seen[i] = np.uint32(min(rtt_us, 0xFFFFFFFE))
        if rtt_us > self.cfg.max_rtt_us:
            self.rtt_warn_count[i] += 1
        return rtt_us

    def request_anchored_age_us(self) -> np.ndarray:
        """Per-motor reply age [us] anchored to the latest request (uint32[n]).

        - Never requested or never replied -> :data:`MOTOR_AGE_UNKNOWN`.
        - Answered latest request (``last_reply_rx_ns >= last_req_tx_ns``) -> ``0``.
        - Unanswered latest request -> ``(last_req_tx_ns - last_reply_rx_ns) // 1000``.
        """
        out = np.full(self.cfg.num_motors, MOTOR_AGE_UNKNOWN, dtype=np.dtype("<u4"))
        for i in range(self.cfg.num_motors):
            if not self.ever_requested[i] or not self.ever_replied[i]:
                continue
            if int(self.last_reply_rx_ns[i]) >= int(self.last_req_tx_ns[i]):
                out[i] = 0
            else:
                age = max(0, int((int(self.last_req_tx_ns[i]) - int(self.last_reply_rx_ns[i])) // 1_000))
                out[i] = np.uint32(min(age, MOTOR_AGE_UNKNOWN - 1))
        return out

    def clear_faults(self) -> np.ndarray:
        """Clear latched faults on slots that are no longer at/above ``miss_trip_count``."""
        still_bad = self.consecutive_misses >= self.cfg.miss_trip_count
        self.faulted &= still_bad
        return self.faulted.copy()


@dataclass(frozen=True)
class HalLoopMonitorConfig:
    """Parameters for :class:`HalLoopMonitor` (item 200)."""

    period_us: int = 5_000
    """Nominal HAL control tick period [us] (200 Hz -> 5000 us)."""
    warn_overrun_factor: float = 1.5
    """Single tick ``dt > warn_overrun_factor * period`` increments ``overrun_count``."""
    trip_overrun_factor: float = 3.0
    """Single tick ``dt > trip_overrun_factor * period`` latches ``HAL_LOOP_OVERRUN`` immediately."""
    consecutive_warn_trip: int = 3
    """Consecutive warn-level ticks that latch ``HAL_LOOP_OVERRUN``."""

    def __post_init__(self) -> None:
        if self.period_us <= 0:
            raise ValueError("period_us must be > 0")
        if self.warn_overrun_factor <= 1.0:
            raise ValueError("warn_overrun_factor must be > 1.0")
        if self.trip_overrun_factor < self.warn_overrun_factor:
            raise ValueError("trip_overrun_factor must be >= warn_overrun_factor")
        if self.consecutive_warn_trip <= 0:
            raise ValueError("consecutive_warn_trip must be > 0")


@dataclass(frozen=True)
class LoopTickStatus:
    """Per-tick result returned by :meth:`HalLoopMonitor.record_tick`."""

    dt_us: float
    is_warn: bool
    is_trip: bool
    overrun_count: int
    consecutive_warns: int
    max_dt_us: float
    latched_fault: bool
    reason: str | None


class HalLoopMonitor:
    """Tracks HAL scheduler overruns separately from motor faults (item 200)."""

    def __init__(self, cfg: HalLoopMonitorConfig | None = None) -> None:
        self.cfg = cfg or HalLoopMonitorConfig()
        self._last_tick_ns: int | None = None
        self.tick_count: int = 0
        self.overrun_count: int = 0
        self.consecutive_warns: int = 0
        self.max_dt_us: float = 0.0
        self.latched_fault: bool = False
        self.fault_reason: str | None = None

    def record_tick(self, now_ns: int) -> LoopTickStatus:
        """Record the start of one HAL tick at monotonic ``now_ns``."""
        now = int(now_ns)
        self.tick_count += 1
        if self._last_tick_ns is None:
            self._last_tick_ns = now
            return LoopTickStatus(0.0, False, False, 0, 0, 0.0, self.latched_fault, self.fault_reason)

        dt_us = max(0.0, (now - self._last_tick_ns) / 1_000.0)
        self._last_tick_ns = now
        if dt_us > self.max_dt_us:
            self.max_dt_us = dt_us

        warn_us = self.cfg.warn_overrun_factor * self.cfg.period_us
        trip_us = self.cfg.trip_overrun_factor * self.cfg.period_us
        is_warn = dt_us > warn_us
        is_trip = False

        if is_warn:
            self.overrun_count += 1
            self.consecutive_warns += 1
        else:
            self.consecutive_warns = 0

        if dt_us > trip_us:
            is_trip = True
            if not self.latched_fault:
                self.latched_fault = True
                self.fault_reason = f"HAL_LOOP_OVERRUN: single tick {dt_us:.1f} us > {trip_us:.1f} us"
        elif self.consecutive_warns >= self.cfg.consecutive_warn_trip:
            is_trip = True
            if not self.latched_fault:
                self.latched_fault = True
                self.fault_reason = (
                    f"HAL_LOOP_OVERRUN: {self.consecutive_warns} consecutive ticks > {warn_us:.1f} us"
                )

        return LoopTickStatus(
            dt_us=dt_us,
            is_warn=is_warn,
            is_trip=is_trip,
            overrun_count=self.overrun_count,
            consecutive_warns=self.consecutive_warns,
            max_dt_us=self.max_dt_us,
            latched_fault=self.latched_fault,
            reason=self.fault_reason,
        )

    def reset(self) -> None:
        """Clear latched overrun fault and baseline (call on operator re-arm)."""
        self._last_tick_ns = None
        self.consecutive_warns = 0
        self.latched_fault = False
        self.fault_reason = None


# --------------------------------------------------------------------------------------
# 2. HAL-side LowCmd watchdog & runner repeatable damping flush (items 264, 278)
# --------------------------------------------------------------------------------------


class LowCmdWatchdogState(IntEnum):
    """State of :class:`HalLowCmdWatchdog`."""

    WAITING_FIRST_CMD = 0
    ACTIVE = 1
    TIMED_OUT = 2
    ABORTED = 3


@dataclass(frozen=True)
class LowCmdWatchdogConfig:
    """Parameters for :class:`HalLowCmdWatchdog` (items 264, 278)."""

    timeout_ms: float = 60.0
    """Max silence [ms] after last valid ``LowCmd`` before overriding to passive damping."""
    min_damping_hold_ms: float = 50.0
    """Minimum duration [ms] to repeat ``kp = 0`` damping frames after timeout/abort (item 278)."""
    damping_kd: float | tuple[float, ...] = 2.0
    """Passive damping gain [N*m*s/rad], scalar or 22-tuple, clamped to ``[0, 5.0]``."""
    require_tick_advance: bool = False
    """If True, a duplicate ``LowCmd.tick`` does not refresh the watchdog deadline."""

    def __post_init__(self) -> None:
        if self.timeout_ms <= 0.0 or not np.isfinite(self.timeout_ms):
            raise ValueError("timeout_ms must be finite and > 0")
        if self.min_damping_hold_ms < 0.0 or not np.isfinite(self.min_damping_hold_ms):
            raise ValueError("min_damping_hold_ms must be finite and >= 0")
        _validate_kd_array(self.damping_kd, NUM_MOTORS)


@dataclass(frozen=True)
class WatchdogDecision:
    """Outcome of :meth:`HalLowCmdWatchdog.resolve_tx_command` on one HAL tick."""

    state: LowCmdWatchdogState
    using_damping: bool
    cmd_age_ms: float | None
    damping_frames_emitted: int
    damping_hold_complete: bool
    reason: str | None


class HalLowCmdWatchdog:
    """HAL-side ``LowCmd`` persistence guard: last active command never persists if runner dies.

    - Starts in ``WAITING_FIRST_CMD`` and outputs safe ``kp = 0`` damping until a valid
      ``LowCmd`` arrives.
    - Rejects any non-finite command fields in the motor or neck block, and damping frames marked
      ``LowCmd.nonfinite_abort`` by the client publisher (immediately latches ``ABORTED`` with ``non_finite_lowcmd``).
      Rejected abort frames do not feed the watchdog; only :meth:`clear_latch` clears the abort.
      Normal finite damping commands are accepted as before.
    - If ``now_ns - last_cmd_rx_ns > timeout_ms``, latches ``TIMED_OUT``, overrides every
      outgoing TX frame with safe damping (``kp = 0, kd = damping_kd, tau = 0``), and
      enforces a minimum ``min_damping_hold_ms`` (default 50 ms) damping hold before
      :meth:`clear_latch` is allowed to return to ``WAITING_FIRST_CMD``.
    """

    def __init__(self, cfg: LowCmdWatchdogConfig | None = None) -> None:
        self.cfg = cfg or LowCmdWatchdogConfig()
        self._kd = _validate_kd_array(self.cfg.damping_kd, NUM_MOTORS)
        self.state: LowCmdWatchdogState = LowCmdWatchdogState.WAITING_FIRST_CMD
        self._last_cmd: LowCmd | None = None
        self._last_cmd_rx_ns: int | None = None
        self._last_cmd_tick: int | None = None
        self._trip_ns: int | None = None
        self.trip_reason: str | None = None
        self.damping_frames_emitted: int = 0
        self.duplicate_tick_count: int = 0
        self.invalid_cmd_count: int = 0
        self._cmd_rejects = CmdRejectTracker()  # item 519: publish self.cmd_rejects in LowState.cmd_rejects

    @property
    def cmd_rejects(self) -> CmdRejects:
        """Cumulative rejected-command telemetry for LowState.cmd_rejects (item 519). Not cleared by clear_latch."""
        return self._cmd_rejects.state()

    @staticmethod
    def _is_cmd_finite(cmd: LowCmd) -> bool:
        blocks = (cmd.motor,) if cmd.neck is None else (cmd.motor, cmd.neck)
        return all(
            bool(np.all(np.isfinite(m.q)) and np.all(np.isfinite(m.dq)) and np.all(np.isfinite(m.tau))
                 and np.all(np.isfinite(m.kp)) and np.all(np.isfinite(m.kd)))
            for m in blocks
        )

    def on_lowcmd(self, cmd: LowCmd, rx_ns: int) -> bool:
        """Ingest an incoming ``LowCmd`` at monotonic ``rx_ns``.

        Returns True if the command was accepted as the live active command, False if
        rejected (latched in timeout/abort, non-finite fields, or duplicate tick).
        """
        rx = int(rx_ns)
        # A damping frame marked by ChannelPublisher still means the original command was non-finite (item 543).
        if cmd.nonfinite_abort or not self._is_cmd_finite(cmd):
            self.invalid_cmd_count += 1
            self._cmd_rejects.record(CmdRejectReason.NON_FINITE, cmd.tick)
            self.trigger_abort("non_finite_lowcmd", rx)
            return False

        if self.state in (LowCmdWatchdogState.TIMED_OUT, LowCmdWatchdogState.ABORTED):
            self._cmd_rejects.record(CmdRejectReason.HAL_INACTIVE, cmd.tick)
            return False

        cmd_tick = int(cmd.tick) & 0xFFFFFFFF
        if (
            self.cfg.require_tick_advance
            and self._last_cmd_tick is not None
            and cmd_tick == self._last_cmd_tick
        ):
            self.duplicate_tick_count += 1
            self._cmd_rejects.record(CmdRejectReason.DUPLICATE_TICK, cmd.tick)
            return False

        self._last_cmd = LowCmd(
            tick=cmd_tick,
            stamp_ns=int(cmd.stamp_ns),
            motor=cmd.motor.copy(),
            neck=None if cmd.neck is None else cmd.neck.copy(),
            crc=int(cmd.crc),
        )
        self._last_cmd_rx_ns = rx
        self._last_cmd_tick = cmd_tick
        self.state = LowCmdWatchdogState.ACTIVE
        return True

    def trigger_abort(self, reason: str, now_ns: int) -> None:
        """Immediately latch ``ABORTED`` and start the ``min_damping_hold_ms`` damping window."""
        if self.state != LowCmdWatchdogState.ABORTED:
            self.state = LowCmdWatchdogState.ABORTED
            self._trip_ns = int(now_ns)
            self.trip_reason = str(reason)
            self.damping_frames_emitted = 0

    def damping_hold_complete(self, now_ns: int) -> bool:
        """True once the post-trip damping hold duration has elapsed."""
        if self._trip_ns is None:
            return True
        elapsed_ms = (int(now_ns) - self._trip_ns) / 1_000_000.0
        return elapsed_ms >= self.cfg.min_damping_hold_ms and self.damping_frames_emitted >= 1

    def clear_latch(self, now_ns: int) -> bool:
        """Attempt to clear a ``TIMED_OUT`` / ``ABORTED`` latch after ``min_damping_hold_ms``.

        Returns True if cleared (transitions to ``WAITING_FIRST_CMD``), False if the
        minimum damping hold has not yet elapsed.
        """
        if self.state not in (LowCmdWatchdogState.TIMED_OUT, LowCmdWatchdogState.ABORTED):
            return True
        if not self.damping_hold_complete(now_ns):
            return False
        self.state = LowCmdWatchdogState.WAITING_FIRST_CMD
        self._last_cmd = None
        self._last_cmd_rx_ns = None
        self._last_cmd_tick = None
        self._trip_ns = None
        self.trip_reason = None
        self.damping_frames_emitted = 0
        return True

    def resolve_tx_command(
        self,
        now_ns: int,
        *,
        q_meas: Sequence[float] | np.ndarray | None = None,
    ) -> tuple[LowCmd, WatchdogDecision]:
        """Select the command to transmit on CAN for the HAL tick at ``now_ns``."""
        now = int(now_ns)
        age_ms: float | None = None
        if self._last_cmd_rx_ns is not None:
            age_ms = max(0.0, (now - self._last_cmd_rx_ns) / 1_000_000.0)

        if self.state == LowCmdWatchdogState.ACTIVE:
            assert self._last_cmd is not None and age_ms is not None
            if age_ms <= self.cfg.timeout_ms:
                return (
                    self._last_cmd,
                    WatchdogDecision(
                        state=self.state,
                        using_damping=False,
                        cmd_age_ms=age_ms,
                        damping_frames_emitted=self.damping_frames_emitted,
                        damping_hold_complete=True,
                        reason=None,
                    ),
                )
            self.state = LowCmdWatchdogState.TIMED_OUT
            self._trip_ns = now
            self.trip_reason = f"lowcmd_timeout ({age_ms:.1f} ms > {self.cfg.timeout_ms:.1f} ms)"
            self.damping_frames_emitted = 0

        self.damping_frames_emitted += 1
        damp_cmd = make_damping_lowcmd(
            self._kd,
            q_meas=q_meas,
            tick=0 if self._last_cmd_tick is None else self._last_cmd_tick,
            stamp_ns=now,
        )
        return (
            damp_cmd,
            WatchdogDecision(
                state=self.state,
                using_damping=True,
                cmd_age_ms=age_ms,
                damping_frames_emitted=self.damping_frames_emitted,
                damping_hold_complete=self.damping_hold_complete(now),
                reason=self.trip_reason,
            ),
        )


@dataclass(frozen=True)
class RunnerDampingFlushConfig:
    """Parameters for :class:`RunnerDampingFlush` (item 278)."""

    min_hold_ms: float = 50.0
    """Minimum wall duration [ms] to repeat ``kp = 0`` damping frames when unconfirmed."""
    max_wait_ms: float = 250.0
    """Hard upper bound [ms] on exit flush even if ``LowState`` never confirms."""
    damping_kd: float | tuple[float, ...] = 2.0
    """Passive damping gain [N*m*s/rad] in ``[0, 5.0]``."""

    def __post_init__(self) -> None:
        if self.min_hold_ms <= 0.0 or not np.isfinite(self.min_hold_ms):
            raise ValueError("min_hold_ms must be finite and > 0")
        if self.max_wait_ms < self.min_hold_ms or not np.isfinite(self.max_wait_ms):
            raise ValueError("max_wait_ms must be finite and >= min_hold_ms")
        _validate_kd_array(self.damping_kd, NUM_MOTORS)


@dataclass(frozen=True)
class DampingFlushStep:
    """One iteration of :meth:`RunnerDampingFlush.step`."""

    cmd: LowCmd
    done: bool
    confirmed_by_state: bool
    frames_sent: int
    elapsed_ms: float


class RunnerDampingFlush:
    """Repeats ``kp = 0`` damping frames on runner abort/exit (item 278).

    Never relies on a single unconfirmed frame: keeps emitting damping commands until
    either ``LowState`` echoes ``mode == MotorMode.DISABLE`` across all gated motors
    (after at least one frame was sent) or ``min_hold_ms`` (default 50 ms) has elapsed.
    """

    def __init__(
        self,
        cfg: RunnerDampingFlushConfig | None = None,
        *,
        motor_mask: Sequence[bool] | np.ndarray | None = None,
    ) -> None:
        self.cfg = cfg or RunnerDampingFlushConfig()
        self._kd = _validate_kd_array(self.cfg.damping_kd, NUM_MOTORS)
        if motor_mask is None:
            self._mask = np.ones(NUM_MOTORS, dtype=bool)
        else:
            m = np.asarray(motor_mask, dtype=bool).reshape(-1)
            if m.shape != (NUM_MOTORS,):
                raise ValueError(f"motor_mask: expected ({NUM_MOTORS},), got {m.shape}")
            self._mask = m.copy()
        self._start_ns: int | None = None
        self.frames_sent: int = 0
        self.confirmed: bool = False

    def step(
        self,
        now_ns: int,
        *,
        lowstate: LowState | None = None,
        q_meas: Sequence[float] | np.ndarray | None = None,
    ) -> DampingFlushStep:
        """Produce the next damping ``LowCmd`` and report whether the flush is complete."""
        now = int(now_ns)
        if self._start_ns is None:
            self._start_ns = now
        elapsed_ms = max(0.0, (now - self._start_ns) / 1_000_000.0)

        if lowstate is not None and self.frames_sent >= 1:
            modes = lowstate.motor.mode[self._mask]
            if modes.size > 0 and bool(np.all(modes == MotorMode.DISABLE)):
                self.confirmed = True

        self.frames_sent += 1
        tick = 0 if lowstate is None else int(lowstate.tick)
        q_use = q_meas if q_meas is not None else (None if lowstate is None else lowstate.motor.q)
        cmd = make_damping_lowcmd(self._kd, q_meas=q_use, tick=tick, stamp_ns=now)

        done = bool(
            self.confirmed
            or (self.frames_sent >= 2 and elapsed_ms >= self.cfg.min_hold_ms)
            or elapsed_ms >= self.cfg.max_wait_ms
        )
        return DampingFlushStep(
            cmd=cmd,
            done=done,
            confirmed_by_state=self.confirmed,
            frames_sent=self.frames_sent,
            elapsed_ms=elapsed_ms,
        )


# --------------------------------------------------------------------------------------
# 3. Cross-host tick-based freshness & uint32 wrap / boot-reset contract (items 237, 262)
# --------------------------------------------------------------------------------------


class CrossHostFreshnessState(IntEnum):
    """Classification returned by :class:`CrossHostTickFreshness`."""

    FRESH = 0
    TICK_REUSE = 1
    TICK_STALE = 2
    HAL_REBOOT_DETECTED = 3


@dataclass(frozen=True)
class CrossHostFreshnessConfig:
    """Parameters for :class:`CrossHostTickFreshness` (items 237, 262)."""

    tick_rate_hz: float = 200.0
    """Producer sample tick rate [Hz] (200 Hz HAL -> 5 ms/tick; 500 Hz bridge -> 2 ms/tick)."""
    max_age_s: float = 0.060
    """Maximum estimated state age [s] before classifying ``TICK_STALE``."""
    max_tick_reuse_steps: int = 1
    """Maximum consecutive duplicate ticks allowed before ``TICK_STALE``."""
    lag_relax_s_per_step: float = 0.002
    """Slow baseline drift relaxation [s] per fresh frame to track crystal PPM offset."""
    boot_reset_tick_max: int = 1_000
    """Wire tick below this threshold after a high prior tick signals a HAL boot reset."""
    boot_reset_prior_min: int = 10_000
    """Prior wire tick above which a drop into ``[0, boot_reset_tick_max)`` is flagged as reboot
    unless it is a genuine ``uint32`` wrap (``prev > TICK_MOD - 10_000``)."""

    def __post_init__(self) -> None:
        if self.tick_rate_hz <= 0.0 or not np.isfinite(self.tick_rate_hz):
            raise ValueError("tick_rate_hz must be finite and > 0")
        if self.max_age_s <= 0.0 or not np.isfinite(self.max_age_s):
            raise ValueError("max_age_s must be finite and > 0")
        if self.max_tick_reuse_steps < 0:
            raise ValueError("max_tick_reuse_steps must be >= 0")


@dataclass(frozen=True)
class CrossHostFreshnessResult:
    """Per-frame evaluation from :meth:`CrossHostTickFreshness.observe`."""

    state: CrossHostFreshnessState
    is_fresh: bool
    unwrapped_tick: int
    delta_ticks: int
    reuse_streak: int
    estimated_age_s: float
    reason: str | None


class CrossHostTickFreshness:
    """Cross-host ``LowState`` freshness gate using only ``tick`` and consumer ``rx_ns``.

    Never compares ``LowState.stamp_ns`` against the consumer local clock (which is
    invalid across hosts, item 237). Handles ``uint32`` wrap cleanly via :func:`tick_diff`
    and detects HAL boot resets even past ``2**31`` ticks (item 262) via the boot-reset
    band ``[0, boot_reset_tick_max)`` outside the wrap boundary.
    """

    def __init__(self, cfg: CrossHostFreshnessConfig | None = None) -> None:
        self.cfg = cfg or CrossHostFreshnessConfig()
        self._tick_dt_s = 1.0 / self.cfg.tick_rate_hz
        self._unwrapper = TickUnwrapper()
        self._last_wire_tick: int | None = None
        self._last_rx_ns: int | None = None
        self._base_offset_s: float | None = None
        self.reuse_streak: int = 0
        self.wrap_count: int = 0

    def reset(self) -> None:
        """Reset tracking baseline (e.g., after deliberate HAL restart)."""
        self._unwrapper = TickUnwrapper()
        self._last_wire_tick = None
        self._last_rx_ns = None
        self._base_offset_s = None
        self.reuse_streak = 0

    def observe(self, wire_tick: int, rx_ns: int) -> CrossHostFreshnessResult:
        """Evaluate an arriving ``LowState.tick`` at consumer local monotonic ``rx_ns``."""
        wt = int(wire_tick) & 0xFFFFFFFF
        rx = int(rx_ns)
        rx_s = rx * 1e-9

        if self._last_wire_tick is None:
            ut = self._unwrapper(wt)
            self._last_wire_tick = wt
            self._last_rx_ns = rx
            self._base_offset_s = rx_s - ut * self._tick_dt_s
            return CrossHostFreshnessResult(
                state=CrossHostFreshnessState.FRESH,
                is_fresh=True,
                unwrapped_tick=ut,
                delta_ticks=0,
                reuse_streak=0,
                estimated_age_s=0.0,
                reason=None,
            )

        prev_wt = self._last_wire_tick
        dticks = tick_diff(wt, prev_wt)

        near_wrap_top = prev_wt >= (TICK_MOD - 10_000)
        dropped_to_boot_band = (
            prev_wt >= self.cfg.boot_reset_prior_min
            and wt < self.cfg.boot_reset_tick_max
            and not near_wrap_top
        )
        if dticks < 0 or dropped_to_boot_band:
            ut = self._unwrapper(wt)
            self._last_wire_tick = wt
            self._last_rx_ns = rx
            return CrossHostFreshnessResult(
                state=CrossHostFreshnessState.HAL_REBOOT_DETECTED,
                is_fresh=False,
                unwrapped_tick=ut,
                delta_ticks=dticks,
                reuse_streak=0,
                estimated_age_s=float("inf"),
                reason=f"hal_reboot_detected (prev_tick={prev_wt}, new_tick={wt}, dticks={dticks})",
            )

        if near_wrap_top and wt < 10_000 and dticks > 0:
            self.wrap_count += 1

        ut = self._unwrapper(wt)
        self._last_wire_tick = wt
        self._last_rx_ns = rx

        assert self._base_offset_s is not None
        tick_time_s = ut * self._tick_dt_s
        raw_offset_s = rx_s - tick_time_s
        if raw_offset_s < self._base_offset_s:
            self._base_offset_s = raw_offset_s
        else:
            self._base_offset_s = min(raw_offset_s, self._base_offset_s + self.cfg.lag_relax_s_per_step)
        est_age_s = max(0.0, raw_offset_s - self._base_offset_s)

        if dticks == 0:
            self.reuse_streak += 1
            if self.reuse_streak > self.cfg.max_tick_reuse_steps or est_age_s > self.cfg.max_age_s:
                return CrossHostFreshnessResult(
                    state=CrossHostFreshnessState.TICK_STALE,
                    is_fresh=False,
                    unwrapped_tick=ut,
                    delta_ticks=0,
                    reuse_streak=self.reuse_streak,
                    estimated_age_s=est_age_s,
                    reason=(
                        f"tick_reuse_exceeded (streak={self.reuse_streak} > "
                        f"{self.cfg.max_tick_reuse_steps}, age={est_age_s * 1e3:.1f} ms)"
                    ),
                )
            return CrossHostFreshnessResult(
                state=CrossHostFreshnessState.TICK_REUSE,
                is_fresh=True,
                unwrapped_tick=ut,
                delta_ticks=0,
                reuse_streak=self.reuse_streak,
                estimated_age_s=est_age_s,
                reason=f"tick_reuse (streak={self.reuse_streak})",
            )

        self.reuse_streak = 0
        if est_age_s > self.cfg.max_age_s:
            return CrossHostFreshnessResult(
                state=CrossHostFreshnessState.TICK_STALE,
                is_fresh=False,
                unwrapped_tick=ut,
                delta_ticks=dticks,
                reuse_streak=0,
                estimated_age_s=est_age_s,
                reason=f"tick_lag_stale ({est_age_s * 1e3:.1f} ms > {self.cfg.max_age_s * 1e3:.1f} ms)",
            )

        return CrossHostFreshnessResult(
            state=CrossHostFreshnessState.FRESH,
            is_fresh=True,
            unwrapped_tick=ut,
            delta_ticks=dticks,
            reuse_streak=0,
            estimated_age_s=est_age_s,
            reason=None,
        )
