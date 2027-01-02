"""Dropbear port of unitree_sdk2_python ``example/g1/low_level/g1_low_level_example.py``.

Only the imports, motor count/indices and gains change; the control structure
(ChannelFactoryInitialize, ChannelPublisher("rt/lowcmd"), ChannelSubscriber
("rt/lowstate", handler), a 2 ms write loop, CRC filled on write) is Unitree's.

Stage 1 (3 s): interpolate every motor from its measured position to the default pose (``--default-pose``).
Stage 2: sine on the calf motors A/B (parallel ankle) and wrist rolls around the default pose.

Dropbear safety deltas vs Unitree (item 266): no command is written until a LowState arrives within
``--connect-timeout-s`` (Unitree's 600 s wait fell through with q0 = 0); gains are clipped to the
motion-mode field (knee kd 12 -> 5, else the HAL rejects every LowCmd); LowState older than
``--state-timeout-s`` aborts; every exit path (end, abort, Ctrl-C, SIGTERM, SIGHUP) sends damping (kp 0).

Timing (item 534): the 2 ms loop uses ``WallSchedule``. A write that is one or more whole periods late skips the
missed slots and stays on the original grid instead of sending catch-up commands back-to-back; the trajectory time
follows the grid, so a stall does not change the duration of the move-in.
Trajectory time and the end of the run are computed from the integer grid slot index (item 537), so a duration of
N whole periods writes N commands when no slots are skipped.

Default pose (item 377): ``--default-pose legacy`` (default, unchanged: sdk ``motors.DEFAULT_POS``, both hip rolls
-0.1 rad = semantic L -5.9 / R -5.6 deg, mirror error 11.5 deg, item 370), ``calibration`` (repo calibration
``standing_motor_pos``) or a semantic calibration JSON path. The pose is mirror-checked before anything is
sent (same report as tools/policy_runner.py, warn only) and recorded in the summary as ``default_pose``.

Run against the bridge (hang the robot)::

    .venv-newton/Scripts/python.exe tools/newton_bridge.py --fixed-base
    .venv-newton/Scripts/python.exe scripts/examples/dropbear_low_level_example.py --duration 8
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "source")]

import numpy as np  # noqa: E402

from dropbear_wbc.deploy.config import DEFAULT_POSE_CHOICES_HELP  # noqa: E402
from dropbear_wbc.deploy.config import default_pose_record as _default_pose_record  # noqa: E402
from dropbear_wbc.deploy.config import default_pose_symmetry as _default_pose_symmetry  # noqa: E402
from dropbear_wbc.deploy.config import motion_mode_field_kd, motion_mode_field_kp  # noqa: E402
from dropbear_wbc.deploy.config import resolve_default_pose as _resolve_default_pose  # noqa: E402
from dropbear_wbc.deploy.rt import WallSchedule  # noqa: E402
from dropbear_wbc.sdk import motors  # noqa: E402
from dropbear_wbc.sdk.cli_args import finite_float, require_finite  # noqa: E402
from dropbear_wbc.sdk.cmd_rejects import CmdRejectDisplay  # noqa: E402
from dropbear_wbc.sdk.finite_guard import command_abort_count, nonfinite_command_fields  # noqa: E402
from dropbear_wbc.sdk.signals import install_stop_handler, write_damping_burst  # noqa: E402
from dropbear_wbc.sdk.transport import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber  # noqa: E402
from dropbear_wbc.sdk.types import LowCmd, LowState  # noqa: E402

NUM_MOTOR = motors.NUM_MOTORS
Kp = list(motion_mode_field_kp())  # DEFAULT_KP clipped to the motion-mode field (0..500)
Kd = list(motion_mode_field_kd())  # DEFAULT_KD clipped to 0..5 (knees 12 -> 5)
PASSIVE_KD = motion_mode_field_kd()  # damping on exit, same as DeployConfig.fsm.passive_kd default
CALIBRATION_JSON = ROOT / "data/calibration/dropbear_semantic_calibration.json"


def resolve_default_pose(choice: str | None = "legacy") -> tuple[np.ndarray, Path, str]:
    """``--default-pose`` -> (Stage-1 target, SDK order; calibration it is mirror-checked against; source label).
    Shared helper :func:`dropbear_wbc.deploy.config.resolve_default_pose` (missing/invalid file raises before any
    command is written)."""
    return _resolve_default_pose(choice, CALIBRATION_JSON)


def default_pose_symmetry(pose, calibration: Path, source: str) -> dict | None:
    """Left/right mirror report of the Stage-1 target (warn only; shared helper, item 376/393)."""
    return _default_pose_symmetry(pose, calibration, source, "[example]")


class StateLost(RuntimeError):
    """No LowState at start, or LowState went stale mid-run."""


class NonfiniteCommandAborted(RuntimeError):
    """A non-finite LowCmd latched the example in PASSIVE until an explicit re-arm (item 543)."""


class DropbearJointIndex:
    LeftCalfMotorA = motors.motor_index("LL_Revolute67")
    LeftCalfMotorB = motors.motor_index("LL_Revolute81")
    RightCalfMotorA = motors.motor_index("RL_Revolute67")
    RightCalfMotorB = motors.motor_index("RL_Revolute81")
    LeftWristRoll = motors.motor_index("LH_wrist_roll")
    RightWristRoll = motors.motor_index("RH_wrist_roll")


class Custom:
    def __init__(self, duration: float, connect_timeout_s: float = 20.0, state_timeout_s: float = 0.5,
                 default_pose=None):
        for name, value in (("duration", duration), ("connect_timeout_s", connect_timeout_s),
                            ("state_timeout_s", state_timeout_s)):
            require_finite(name, value)  # item 538
        self.connect_timeout_s = connect_timeout_s
        self.state_timeout_s = state_timeout_s  # <= 0 disables
        self.last_rx = 0.0
        self.time_ = 0.0
        self.skipped_slots = 0
        self.control_dt_ = 0.002  # [2 ms]
        self.duration_ = 3.0  # [3 s]
        self.total_ = duration
        self.low_cmd = LowCmd()
        self.low_state: LowState | None = None
        self.first_state = threading.Event()
        self.reject_display = CmdRejectDisplay("example", stderr=True)  # item 522
        self.errors: list[float] = []
        self.state = "passive"  # passive | active
        self.command_fault = False
        self._aborts_seen = 0
        self.q0 = np.zeros(NUM_MOTOR)
        self.default = np.asarray(motors.DEFAULT_POS if default_pose is None else default_pose, dtype=float).copy()
        if self.default.shape != (NUM_MOTOR,) or not np.all(np.isfinite(self.default)):
            raise ValueError(f"default pose must be {NUM_MOTOR} finite motor angles, got shape {self.default.shape}")

    def Init(self):
        self.lowcmd_publisher_ = ChannelPublisher("rt/lowcmd", LowCmd)
        self.lowcmd_publisher_.Init()
        self.lowstate_subscriber = ChannelSubscriber("rt/lowstate", LowState)
        self.lowstate_subscriber.Init(self.LowStateHandler, 10)

    def LowStateHandler(self, msg: LowState):
        self.low_state = msg
        self.last_rx = time.perf_counter()
        self.reject_display.update(msg)
        if not self.first_state.is_set():
            self.q0 = msg.motor.q.astype(float).copy()
            self.first_state.set()

    def Start(self):
        if self.command_fault:
            raise NonfiniteCommandAborted("non-finite LowCmd latched; call Custom.rearm() with a fresh LowState")
        if not self.first_state.wait(timeout=self.connect_timeout_s):
            raise StateLost(f"no LowState within {self.connect_timeout_s} s; no command was written")
        sched = WallSchedule(self.control_dt_, clock=time.perf_counter, sleep=time.sleep)
        slot = 0
        self.skipped_slots = 0
        active = self.time_ < self.total_
        if active:
            sched.wait()  # grid slot 0: the first command is written immediately
        while active:
            age = time.perf_counter() - self.last_rx
            if self.state_timeout_s > 0 and age > self.state_timeout_s:
                raise StateLost(f"LowState {age:.3f} s old (> {self.state_timeout_s} s) at t={self.time_:.3f} s")
            self.LowCmdWrite(slot=slot)  # time_ of this command: (slot + 1) * control_dt_
            sched.wait(record=False)
            slot += 1 + sched.last_skip
            if sched.last_skip:
                # The next command is written in a later grid slot: advance the trajectory to that slot.
                self.time_ = slot * self.control_dt_
                self.skipped_slots += sched.last_skip
            # End from the integer grid index, without accumulating floating-point error (item 537).
            active = (slot * self.control_dt_) < self.total_

    def rearm(self) -> None:
        '''Explicit re-arm: restart the normal 3 s Stage-1 ramp from the current measured position (item 543).'''
        if not self.command_fault:
            raise RuntimeError("example is not latched")
        st = self.low_state
        if st is None:
            raise StateLost("no LowState for re-arm")
        age = time.perf_counter() - self.last_rx
        if self.state_timeout_s > 0 and age > self.state_timeout_s:
            raise StateLost(f"LowState {age:.3f} s old (> {self.state_timeout_s} s); re-arm refused")
        q = st.motor.q.astype(float).copy()
        if not np.all(np.isfinite(q)):
            raise ValueError("re-arm needs finite measured motor positions")
        pub = self.lowcmd_publisher_
        if getattr(pub, "nonfinite_latched", False) is True:
            pub._rearm(st, ramp_s=self.duration_, controller_ramp=True)  # Stage 1 below performs the normal ramp
        self.q0 = q
        self.time_ = 0.0
        self.low_cmd = LowCmd()
        self._aborts_seen = command_abort_count(pub)
        self.command_fault = False
        self.state = "passive"

    def LowCmdWrite(self, slot: int | None = None):
        pub = self.lowcmd_publisher_
        if self.command_fault or command_abort_count(pub) > self._aborts_seen:
            self.command_fault = True
            self.state = "passive"
            raise NonfiniteCommandAborted("non-finite LowCmd latched; call Custom.rearm() with a fresh LowState")
        if slot is None:
            self.time_ += self.control_dt_  # direct call: advance one period
        else:
            self.time_ = (slot + 1) * self.control_dt_
        if self.time_ < self.duration_:
            # [Stage 1]: move to the default posture
            ratio = np.clip(self.time_ / self.duration_, 0.0, 1.0)
            for i in range(NUM_MOTOR):
                self.low_cmd.motor_cmd[i].mode = 1  # 1: Enable, 0: Disable
                self.low_cmd.motor_cmd[i].tau = 0.0
                self.low_cmd.motor_cmd[i].q = (1.0 - ratio) * self.q0[i] + ratio * self.default[i]
                self.low_cmd.motor_cmd[i].dq = 0.0
                self.low_cmd.motor_cmd[i].kp = Kp[i]
                self.low_cmd.motor_cmd[i].kd = Kd[i]
        else:
            # [Stage 2]: swing the parallel-ankle calf motors and wrists
            t = self.time_ - self.duration_
            amp_a, amp_b, amp_w = np.deg2rad(15.0), np.deg2rad(10.0), np.deg2rad(30.0)
            J = DropbearJointIndex
            for idx, amp, phase in ((J.LeftCalfMotorA, amp_a, 0.0), (J.LeftCalfMotorB, amp_b, np.pi),
                                    (J.RightCalfMotorA, amp_a, 0.0), (J.RightCalfMotorB, amp_b, np.pi),
                                    (J.LeftWristRoll, amp_w, 0.0), (J.RightWristRoll, amp_w, 0.0)):
                self.low_cmd.motor_cmd[idx].q = self.default[idx] + amp * np.sin(2.0 * np.pi * 0.5 * t + phase)
            if self.low_state is not None:
                self.errors.append(float(np.abs(self.low_state.motor.q - self.low_cmd.motor.q).max()))
        self.low_cmd.tick = self.low_state.tick if self.low_state is not None else 0
        self.low_cmd.stamp_ns = 0  # let Write() stamp it
        self.lowcmd_publisher_.Write(self.low_cmd)  # CRC is filled by Write()
        fault = command_abort_count(pub) > self._aborts_seen or bool(nonfinite_command_fields(self.low_cmd))
        if fault:
            self.command_fault = True
            self.state = "passive"
            raise NonfiniteCommandAborted(
                f"non-finite LowCmd at t={self.time_:.3f} s -> passive; explicit re-arm required")
        self.state = "active"

    def Damp(self) -> bool:
        """Leave the robot in damping (kp 0, passive kd) at the last measured position. Best effort."""
        if self.low_state is None:
            return False  # nothing was ever commanded (Start refuses to write before the first state)
        cmd = LowCmd(tick=self.low_state.tick)
        for i in range(NUM_MOTOR):
            cmd.motor_cmd[i].mode = 1
            cmd.motor_cmd[i].q = float(self.low_state.motor.q[i])
            cmd.motor_cmd[i].dq = 0.0
            cmd.motor_cmd[i].tau = 0.0
            cmd.motor_cmd[i].kp = 0.0
            cmd.motor_cmd[i].kd = float(PASSIVE_KD[i])
        cmd.stamp_ns = 0
        write_damping_burst(self.lowcmd_publisher_, cmd)  # item 478: ~100 ms of damping frames, not one
        return True


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=finite_float, default=8.0, help="wall seconds")
    ap.add_argument("--summary", type=Path)
    ap.add_argument("--cmd-port", type=int, default=5555)
    ap.add_argument("--state-port", type=int, default=5556)
    ap.add_argument("--connect-timeout-s", type=finite_float, default=20.0, help="wait for the first LowState")
    ap.add_argument("--state-timeout-s", type=finite_float, default=0.5, help="abort on older LowState (<=0 off)")
    ap.add_argument("--default-pose", default="legacy",
                    help="Stage-1 target: " + DEFAULT_POSE_CHOICES_HELP)
    return ap.parse_args(argv)


def default_pose_record(choice) -> tuple[np.ndarray, dict]:
    """Resolve ``--default-pose`` and mirror-check it -> (pose, summary ``default_pose`` block). Runs before any
    transport is opened."""
    return _default_pose_record(choice, "[example]", CALIBRATION_JSON)

if __name__ == "__main__":
    args = parse_args()
    default_pose, default_pose_info = default_pose_record(args.default_pose)
    ChannelFactoryInitialize(0, cmd_port=args.cmd_port, state_port=args.state_port)
    custom = Custom(args.duration, args.connect_timeout_s, args.state_timeout_s, default_pose)
    custom.Init()
    error, rc = None, 0
    install_stop_handler()  # item 268: SIGTERM/SIGHUP raise KeyboardInterrupt too, so the damping finally runs
    try:
        custom.Start()
    except (StateLost, NonfiniteCommandAborted, KeyboardInterrupt) as exc:
        error, rc = f"{type(exc).__name__}: {exc}", 1
    finally:
        damped = custom.Damp()
        if command_abort_count(custom.lowcmd_publisher_) > custom._aborts_seen or custom.command_fault:
            custom.command_fault = True
            custom.state = "passive"
            error = error or "NonfiniteCommandAborted: non-finite LowCmd -> passive; explicit re-arm required"
            rc = 1
    e = np.asarray(custom.errors)
    summary = {"rc": rc, "error": error,
               "status": "tripped" if custom.command_fault else ("aborted" if rc else "executed"),
               "final_state": "passive", "damping_sent": damped,"stage2_samples": len(e), "stage2_max_abs_err_rad_p50": float(np.median(e)) if len(e) else None,
               "stage2_max_abs_err_rad_max": float(e.max()) if len(e) else None,
               "published": custom.lowcmd_publisher_.stats, "received": custom.lowstate_subscriber.stats,
               "default_pose": dict(default_pose_info, commanded_sdk=custom.default.tolist()),
               "skipped_slots": custom.skipped_slots,
               "cmd_rejects": custom.reject_display.summary(),
               "cmd_decode_drops": custom.reject_display.decode_drops.summary()}
    print(json.dumps(summary))
    if args.summary:
        args.summary.write_text(json.dumps(summary, indent=2) + "\n")
    custom.lowstate_subscriber.Close()
    custom.lowcmd_publisher_.Close()
    if error:
        print(error, file=sys.stderr)
    sys.exit(rc)
