"""CPU-only end-to-end test of tools/policy_runner.py over ZMQ against a fake robot (no simulator).

The fake robot binds rt/lowstate + rt/lowcmd on OS-assigned ports (tests/loopback_ports.py), advances a tick
counter as fast as it can and moves each motor toward the commanded position
(first-order lag), publishing a privileged sim block. The real runner ``main()``
runs Passive -> MoveToDefault -> Hold -> Policy with the synthetic BeyondMimic
ONNX (full 125-dim layout with sim-only terms) from ``deploy_fixtures``.
"""
from __future__ import annotations

import importlib.util
import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest

import deploy_fixtures as fx
import sdk_test_paths  # noqa: F401
from dropbear_wbc.sdk.transport import Endpoints
from dropbear_wbc.sdk.types import MotorMode
from loopback_ports import BindFirstRobot

ROOT = Path(__file__).resolve().parents[1]


class FakeRobot(BindFirstRobot):
    def __init__(self, endpoints: Endpoints | None = None, *, echo_mode: bool = True, tick_offset: int = 0,
                 freeze_after: int | None = None, restart_after: int | None = None,
                 tau_valid: np.ndarray | None = None, age_us: np.ndarray | None = None,
                 lockstep: bool = False, script=None):
        super().__init__(endpoints)
        self.q = np.zeros(22)
        self.q_des = None
        self.ticks = 0
        self.cmds = 0
        self.echo_mode = echo_mode
        self.tick_offset = tick_offset
        self.freeze_after = freeze_after    # item 263: keep publishing, stop advancing the tick
        self.restart_after = restart_after  # item 263: tick jumps back to 0 once (producer restart)
        self.mode = np.zeros(22, dtype=np.uint8)
        self.last_kp = None
        self.tau_valid = tau_valid  # item 322: per-slot motor health to publish (None = fixture default)
        self.age_us = age_us
        self.arm = None     # item 413: LowState.arm (sdk ArmState) to publish; None = no arm block
        # Item 449 (0137 pattern from item 448): opt-in lockstep, gated ticks. The free-running loop ticks as fast as
        # it can (~3.4x real time on the box, more on a fast host), so a script thread keyed on fake ticks raced the
        # runner, whose --duration and FSM phases are counted in those same ticks: a script thread woken ~70 ms late
        # acted after the runner had passed the phase or finished. lockstep=True: every runner command buys one runner
        # step of ticks (credit capped at one step, so keepalives do not accumulate) and the tick never passes
        # ``gate``; ``script(robot)`` runs in its own thread from run(), starts with the gate shut at tick 0 and moves
        # it with ``at(tick)``. Each scripted change is then seen by the runner at the same sim tick on any host.
        # freeze_after/restart_after are free-running only.
        self.lockstep = lockstep
        self.script = script
        self.gate = 0 if script is not None else None  # lockstep: ticks stop here until at() moves it (None: free)
        self.credit = 0
        self.stages = []    # gates the script reached, for failure messages
        self.error = None   # script exception (repr), checked by the test

    STEP = 10  # lockstep ticks per runner step: 0.02 s policy step / 2 ms fixture tick

    def at(self, tick: int, stall_s: float = 60.0) -> None:
        """Script side (lockstep): open the gate up to ``tick`` and block until the robot stands there.

        Item 479: no wall-clock budget for reaching ``tick``. The wait was 20 s from the robot thread's start, so it
        also paid for the runner's start-up and every runner step before ``tick`` (60 steps for tick 600); a loaded
        host could spend that before the runner even connected, and the script error then masked the runner's own
        result. It now gives up only after ``stall_s`` without tick progress (the runner's --tick-stall-s in these
        tests); a runner that exits or fails first ends the wait through ``running`` and reports its own error."""
        self.gate = tick
        last, since = self.ticks, time.monotonic()
        while self.running and self.ticks < tick:
            now = time.monotonic()
            if self.ticks != last:
                last, since = self.ticks, now
            elif now - since > stall_s:
                raise TimeoutError(f"fake robot stuck at tick {self.ticks} < {tick} for {stall_s:.0f} s "
                                   f"({self.cmds} runner commands received)")
            time.sleep(0.001)
        self.stages.append(tick)

    def _run_script(self):
        try:
            self.script(self)
        except BaseException as e:  # noqa: BLE001 - reported by the test thread through robot.error
            self.error = repr(e)
        finally:
            self.gate = None

    def _advance(self):
        if self.lockstep:
            gate = self.gate
            n = self.credit if gate is None else min(self.credit, max(0, gate - self.ticks))
            for _ in range(n):
                self.q += 0.05 * (self.q_des - self.q)
            self.ticks += n
            self.credit -= n
            return
        self.q += 0.05 * (self.q_des - self.q)
        if self.freeze_after is None or self.ticks < self.freeze_after:
            self.ticks += 1
        if self.restart_after is not None and self.ticks >= self.restart_after:
            self.ticks, self.restart_after = 0, None

    def run(self):
        if self.script is not None:
            threading.Thread(target=self._run_script, daemon=True).start()
        channels = self.bind()
        if channels is None:
            return
        pub, sub = channels
        try:
            while self.running:
                cmd = sub.Read(timeout=0.0)
                if cmd is not None:
                    self.q_des = cmd.motor.q.astype(float)
                    self.last_kp = np.asarray(cmd.motor.kp, dtype=float).copy()
                    self.cmds += 1
                    self.credit = self.STEP
                    if self.echo_mode:
                        self.mode = np.asarray(cmd.motor.mode, dtype=np.uint8).copy()
                if self.q_des is not None:  # paused until the first command, like the bridge
                    self._advance()
                st = fx.low_state((self.ticks + self.tick_offset) & 0xFFFFFFFF, self.q)
                st.motor.mode[:] = self.mode
                if self.tau_valid is not None:
                    st.motor.tau_valid[:] = self.tau_valid
                if self.age_us is not None:
                    st.motor.age_us[:] = self.age_us
                st.arm = self.arm
                pub.Write(st)
                time.sleep(0.0002)
        finally:
            pub.Close()
            sub.Close()


def _load_runner():
    spec = importlib.util.spec_from_file_location("policy_runner", ROOT / "tools" / "policy_runner.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_runner_policy_mode_over_zmq(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    fx.write_beyondmimic_onnx(tmp_path / "policy.onnx", obs_dim=sum(t["dim"] for t in fx.OBS_TERMS_FULL))
    fx.write_sidecar(tmp_path / "policy.json", "policy.onnx", terms=fx.OBS_TERMS_FULL)
    robot = FakeRobot(lockstep=True)  # item 450: 10 ticks/step, so the step-count bounds below hold on any host
    ep = robot.start_bound()
    try:
        runner = _load_runner()
        summary_path = tmp_path / "summary.json"
        rc = runner.main(["--mode", "policy", "--sidecar", str(tmp_path / "policy.json"), "--allow-privileged",
                          "--duration", "1.6", "--passive-s", "0.1", "--move-s", "0.5", "--hold-s", "0.3",
                          "--cmd-port", str(ep.cmd_port), "--state-port", str(ep.state_port),
                          "--connect-timeout-s", "20", "--summary", str(summary_path),
                          "--log", str(tmp_path / "steps.jsonl")])
    finally:
        robot.running = False
        robot.join(timeout=5)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert rc == 0, summary.get("error")
    names = [t["transition"] for t in summary["transitions"]]
    assert names[:3] == ["passive->move_to_default", "move_to_default->hold", "hold->policy"], names
    assert summary["privileged_terms"] == ["motion_anchor_pos_b", "base_lin_vel"]
    steps = [json.loads(line) for line in (tmp_path / "steps.jsonl").read_text().splitlines()]
    policy_steps = [s for s in steps if s["fsm"] == "policy"]
    assert len(policy_steps) >= 20 and all(len(s["action"]) == 22 for s in policy_steps)
    # Sim clock: one step per 10 ticks (0.02 s / 0.002 s), never fewer.
    assert summary["ticks_per_step"]["expected"] == 10 and summary["ticks_per_step"]["mean"] >= 10
    assert robot.cmds >= len(steps) - 1  # the last command can still be in flight when the robot is stopped (item 449)


def test_runner_fails_when_motor_mode_never_enable(tmp_path):
    """Item 156: summary must not report executed when LowState.mode stays 0 (HAL refuse / never armed)."""
    robot = FakeRobot(echo_mode=False)  # mode stays 0
    ep = robot.start_bound()
    try:
        runner = _load_runner()
        summary_path = tmp_path / "summary.json"
        rc = runner.main(["--mode", "hold", "--duration", "0.4", "--passive-s", "0.05", "--move-s", "0.15",
                          "--cmd-port", str(ep.cmd_port), "--state-port", str(ep.state_port),
                          "--connect-timeout-s", "20", "--summary", str(summary_path)])
    finally:
        robot.running = False
        robot.join(timeout=5)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert rc == 1
    assert summary["status"] == "failed"
    assert summary["motor_mode_max"] == 0
    assert summary["motor_mode_enable_steps"] == 0
    assert "mode never reached" in (summary.get("error") or "")


def test_runner_hold_mode_passes_with_enable_echo(tmp_path):
    robot = FakeRobot(echo_mode=True)
    ep = robot.start_bound()
    try:
        runner = _load_runner()
        summary_path = tmp_path / "summary.json"
        rc = runner.main(["--mode", "hold", "--duration", "0.5", "--passive-s", "0.05", "--move-s", "0.2",
                          "--cmd-port", str(ep.cmd_port), "--state-port", str(ep.state_port),
                          "--connect-timeout-s", "20", "--summary", str(summary_path)])
    finally:
        robot.running = False
        robot.join(timeout=5)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert rc == 0, summary.get("error")
    assert summary["status"] == "executed"
    assert summary["motor_mode_max"] == int(MotorMode.ENABLE)
    assert summary["motor_mode_enable_steps"] >= 1
    # knees clamped to motion-mode field (DEFAULT_KD was 12)
    assert max(summary["config"]["hold_kd"]) <= 5.0 + 1e-9
    assert summary["config"]["hold_kd"][3] == 5.0
    assert summary["config"]["hold_kd"][9] == 5.0


def test_runner_sim_clock_survives_the_uint32_tick_wrap(tmp_path):
    """Item 258: started 150 ticks before the uint32 wrap, the sim-clock scheduler compared raw ticks
    (``st.tick >= last_tick + decim``) and spun in its keepalive loop forever after the wrap."""
    # Item 450: lockstep. Free-running, the fake robot outran the runner under load (12.6-13.5 ticks/step at 16 busy
    # procs), so the 0.6 s (300-tick) run ended after 22-24 steps and failed steps >= 25 (7/60 on the box).
    robot = FakeRobot(echo_mode=True, tick_offset=(1 << 32) - 150, lockstep=True)
    ep = robot.start_bound()
    try:
        runner = _load_runner()
        summary_path = tmp_path / "summary.json"
        rc = runner.main(["--mode", "hold", "--duration", "0.6", "--passive-s", "0.05", "--move-s", "0.2",
                          "--cmd-port", str(ep.cmd_port), "--state-port", str(ep.state_port),
                          "--connect-timeout-s", "20", "--summary", str(summary_path)])
    finally:
        robot.running = False
        robot.join(timeout=5)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert rc == 0, summary.get("error")
    assert robot.ticks > 150  # the run crossed the wrap
    assert summary["ticks_per_step"]["mean"] >= 10 and summary["steps"] >= 25


# Hang guard for the stall tests, not a latency spec (item 449): wall includes runner start-up and teardown, which
# took 13 s under 64 busy procs on the 8-core box (the abort itself fires 0.5 s after the restart). A hung keepalive
# loop would run to --duration (8 s sim) only if the tick advanced, otherwise forever, so any finite bound catches it.
HANG_GUARD_S = 60


def _run_stalled(tmp_path, robot, stall_s, duration=2.0):
    t0 = time.perf_counter()
    ep = robot.start_bound()
    try:
        runner = _load_runner()
        summary_path = tmp_path / "summary.json"
        rc = runner.main(["--mode", "hold", "--duration", str(duration), "--passive-s", "0.05", "--move-s", "0.2",
                          "--cmd-port", str(ep.cmd_port), "--state-port", str(ep.state_port),
                          "--connect-timeout-s", "20", "--tick-stall-s", str(stall_s),
                          "--summary", str(summary_path)])
    finally:
        robot.running = False
        robot.join(timeout=5)
    return rc, json.loads(summary_path.read_text(encoding="utf-8")), time.perf_counter() - t0


def test_runner_sim_clock_aborts_on_frozen_tick(tmp_path):
    """Item 263: a producer that keeps publishing one tick used to spin the keepalive loop forever
    (frames keep last_rx fresh, so --state-timeout-s never fires)."""
    robot = FakeRobot(freeze_after=100)
    rc, summary, wall = _run_stalled(tmp_path, robot, 0.5)
    assert rc != 0
    assert "TickStallError" in summary["error"] and "frozen at tick" in summary["error"]
    assert wall < HANG_GUARD_S
    assert summary["abort_damping_sent"] is True
    assert robot.last_kp is not None and float(np.abs(robot.last_kp).max()) == 0.0  # damping was the last command


def test_runner_sim_clock_aborts_on_producer_restart(tmp_path):
    """Item 263: a restart (tick back to 0) stalls the scheduler until the tick passes the old value
    (3000 ticks here, about 1.5 s of catch-up at the fake robot rate; 0.5 s stall limit)."""
    rc, summary, wall = _run_stalled(tmp_path, FakeRobot(restart_after=3000), 0.5, duration=8.0)
    assert rc != 0
    assert "TickStallError" in summary["error"] and "producer restart" in summary["error"]
    assert wall < HANG_GUARD_S
