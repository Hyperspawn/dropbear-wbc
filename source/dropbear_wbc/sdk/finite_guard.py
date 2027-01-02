"""Last-line finite check for published LowCmd and diagnostics for received LowState (item 541).

Serialization stays permissive so recordings and robot-side rejection tests can still represent non-finite values.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .motors import DEFAULT_KD_MOTION_MODE, NUM_MOTORS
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
    return LowCmd(tick=cmd.tick, stamp_ns=cmd.stamp_ns, motor=motor, neck=None)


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


def transport_finite_summary(pub: Any, sub: Any) -> dict[str, Any] | None:
    """Detailed finite-check diagnostics for a run summary, including aborted runs."""
    out: dict[str, Any] = {}
    for name, ch, key in (("publisher", pub, "nonfinite_commands"), ("subscriber", sub, "nonfinite_states")):
        if ch is not None and key in getattr(ch, "__dict__", {}):
            out[key] = int(getattr(ch, key))
            out[name] = ch.nonfinite_diagnostics()
    return out or None
