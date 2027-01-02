"""Last-line finite check for published LowCmd and diagnostics for received LowState (item 541).

Serialization stays permissive so recordings and robot-side rejection tests can still represent non-finite values.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .motors import DEFAULT_KD_MOTION_MODE, NUM_MOTORS, NUM_NECK
from .types import IMUState, LowCmd, LowState, MotorCmdBlock, MotorMode

CMD_FIELDS = ("q", "dq", "tau", "kp", "kd")
MOTOR_STATE_FIELDS = ("q", "dq", "ddq", "tau_est", "temperature")

_DAMPING_KD = np.asarray(DEFAULT_KD_MOTION_MODE, dtype="<f4")
_DAMPING_KD.setflags(write=False)


def nonfinite_command_fields(cmd: LowCmd) -> list[str]:
    """Names of non-finite fields in a structurally validated command."""
    blocks = (("motor", cmd.motor),) if cmd.neck is None else (("motor", cmd.motor), ("neck", cmd.neck))
    bad: list[str] = []
    for name, b in blocks:
        if (np.isfinite(b.q).all() and np.isfinite(b.dq).all() and np.isfinite(b.tau).all()
                and np.isfinite(b.kp).all() and np.isfinite(b.kd).all()):
            continue
        bad.extend(f"{name}.{f}" for f in CMD_FIELDS if not np.isfinite(getattr(b, f)).all())
    return bad


def damping_for_nonfinite(cmd: LowCmd) -> LowCmd:
    """Whole-frame damping command with the same tick and stamp. Does not modify the caller's command.

    Body: kp = dq = tau = 0, kd = motors.DEFAULT_KD_MOTION_MODE (the HAL / bridge damping value, CONTRACTS 6.9).
    Finite positions are kept and non-finite ones become 0. A motor the caller disabled stays disabled.
    The neck block is omitted, which keeps the robot side's current neck targets (CONTRACTS 6.1).
    """
    q = cmd.motor.q
    mode = np.where(cmd.motor.mode == MotorMode.DISABLE, MotorMode.DISABLE, MotorMode.ENABLE).astype(np.uint8)
    motor = MotorCmdBlock.from_arrays(
        NUM_MOTORS,
        mode=mode,
        q=np.where(np.isfinite(q), q, np.float32(0.0)),
        dq=0.0,
        tau=0.0,
        kp=0.0,
        kd=_DAMPING_KD,
    )
    return LowCmd(tick=cmd.tick, stamp_ns=cmd.stamp_ns, motor=motor, neck=None, nonfinite_abort=True)


def nonfinite_state_counts(state: LowState) -> dict[str, int]:
    """Number of non-finite values per field; empty when the state is finite."""
    arrays: list[tuple[str, np.ndarray]] = []
    for name, block in (("motor", state.motor), ("neck", state.neck)):
        if block is not None:
            arrays.extend((f"{name}.{f}", getattr(block, f)) for f in MOTOR_STATE_FIELDS)
    arrays.extend((f"imu.{f}", getattr(state.imu, f)) for f in IMUState.FIELDS)
    sim = state.sim
    if sim is not None:
        arrays.extend((f"sim.{f}", getattr(sim, f)) for f in (*sim._VEC, "body_pos_w", "body_quat_w"))
    # Fast path: one vectorized check for the common, finite case.
    values = np.concatenate([np.asarray(a, dtype=np.float32).ravel() for _, a in arrays])
    sim_time_bad = sim is not None and not math.isfinite(float(sim.time_s))
    if not sim_time_bad and np.isfinite(values).all():
        return {}
    counts: dict[str, int] = {}
    for name, a in arrays:
        n = int(np.count_nonzero(~np.isfinite(a)))
        if n:
            counts[name] = n
    if sim_time_bad:
        counts["sim.time_s"] = 1
    return counts


DEFAULT_REARM_RAMP_S = 2.0  # same as DeployConfig.fsm.move_to_default_s and teleop --move-in-s


class RearmRamp:
    """Linear ramp from the measured pose, starting with the first active command after an explicit re-arm."""

    def __init__(self, state: Any, ramp_s: float):
        self.ramp_s = float(ramp_s)
        if not math.isfinite(self.ramp_s) or self.ramp_s <= 0.0:
            raise ValueError(f"ramp_s must be finite and > 0, got {ramp_s}")
        self.neck_start = None
        if isinstance(state, LowState):
            q = state.motor.q
            if state.neck is not None:
                self.neck_start = self._vector(state.neck.q, NUM_NECK, "neck")
        else:
            q = state
        self.q_start = self._vector(q, NUM_MOTORS, "motor")
        self.t0: float | None = None

    @staticmethod
    def _vector(q: Any, n: int, name: str) -> np.ndarray:
        a = np.asarray(q, dtype=np.float64)
        if a.shape != (n,) or not np.isfinite(a).all():
            raise ValueError(f"re-arm needs {n} finite {name} positions")
        return a.copy()

    def apply(self, cmd: LowCmd, now: float) -> tuple[LowCmd, bool]:
        """Return (command to send, ramp finished). Leading passive damping does not start the ramp."""
        m, neck = cmd.motor, cmd.neck
        if self.t0 is None:
            passive = (np.all(m.kp == 0.0) and np.all(m.tau == 0.0)
                       and (neck is None or (np.all(neck.kp == 0.0) and np.all(neck.tau == 0.0))))
            if passive:
                return cmd, False
            self.t0 = now
        ratio = min(1.0, max(0.0, (now - self.t0) / self.ramp_s))
        if ratio >= 1.0:
            return cmd, True

        def blend(b: MotorCmdBlock, start: np.ndarray) -> MotorCmdBlock:
            return MotorCmdBlock.from_arrays(
                len(b), mode=b.mode,
                q=start + ratio * (b.q.astype(np.float64) - start),
                dq=ratio * b.dq.astype(np.float64),
                tau=ratio * b.tau.astype(np.float64),
                kp=b.kp, kd=b.kd,
            )

        # Without a measured neck position, keep the robot side's current neck targets until the ramp is done.
        out_neck = blend(neck, self.neck_start) if neck is not None and self.neck_start is not None else None
        return LowCmd(tick=cmd.tick, stamp_ns=cmd.stamp_ns, motor=blend(m, self.q_start), neck=out_neck), False


def command_abort_count(pub: Any) -> int:
    """Cumulative abort frames of a publisher; 0 for test doubles that do not expose the counter."""
    v = getattr(pub, "command_aborts", 0) if pub is not None else 0
    return v if type(v) is int else 0


def transport_finite_summary(pub: Any, sub: Any) -> dict[str, Any] | None:
    """Detailed finite-check diagnostics for a run summary, including aborted runs."""
    out: dict[str, Any] = {}
    for name, ch, key in (("publisher", pub, "nonfinite_commands"), ("subscriber", sub, "nonfinite_states")):
        if ch is not None and key in getattr(ch, "__dict__", {}):
            out[key] = int(getattr(ch, key))
            out[name] = ch.nonfinite_diagnostics()
            if name == "publisher" and hasattr(ch, "abort_diagnostics"):
                out["publisher_abort"] = ch.abort_diagnostics()
    return out or None
