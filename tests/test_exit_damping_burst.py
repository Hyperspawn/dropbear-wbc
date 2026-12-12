"""Item 478: every rt/lowcmd writer ends with a ~100 ms burst of damping frames, not one frame.

ChannelPublisher is a non-blocking, conflating ZMQ PUB with linger 0. Before 0155 the exit (and abort) damping was a
single LowCmd; if that one frame was lost (not flushed by the I/O thread before close + exit on a loaded host), the
robot kept the previous hold/policy gains. CI run 48954991748 (2026-12-12): the last LowCmd seen after SIGTERM to
policy_runner still had kp 200. A lossy fake robot here drops the first damping frames it receives; the burst must
still leave kp 0 as the last command, and a single frame must not.
"""
from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

import sdk_test_paths  # noqa: F401
from dropbear_wbc.sdk.signals import EXIT_DAMPING_FRAMES, EXIT_DAMPING_PERIOD_S, write_damping_burst
from test_runner_loopback import FakeRobot

ROOT = Path(__file__).resolve().parents[1]
WRITERS = ("tools/policy_runner.py", "tools/teleop_arm.py", "scripts/examples/dropbear_low_level_example.py")
DROP = 3  # damping frames the lossy robot loses before it accepts one


class _Cmd:
    def __init__(self, kp: float):
        self.kp = kp


class _LossyLink:
    """Publisher stand-in: the 'robot' keeps the last delivered kp; the first ``drop`` damping writes are lost."""

    def __init__(self, drop: int):
        self.drop, self.writes, self.robot_kp = drop, 0, 200.0  # hold gains live before the exit

    def Write(self, cmd) -> bool:
        self.writes += 1
        if cmd.kp == 0.0 and self.drop > 0:
            self.drop -= 1
            return True  # accepted by the socket, never reaches the robot (what a lost frame looks like)
        self.robot_kp = cmd.kp
        return True


def test_burst_defaults_cover_about_100_ms():
    assert EXIT_DAMPING_FRAMES >= 10
    assert 0.08 <= (EXIT_DAMPING_FRAMES - 1) * EXIT_DAMPING_PERIOD_S <= 0.15


def test_burst_writes_every_frame_with_spacing():
    sleeps: list[float] = []
    link = _LossyLink(drop=0)
    n = write_damping_burst(link, _Cmd(0.0), sleep=sleeps.append)
    assert n == link.writes == EXIT_DAMPING_FRAMES
    assert sleeps == [EXIT_DAMPING_PERIOD_S] * (EXIT_DAMPING_FRAMES - 1)  # first frame goes out at once


@pytest.mark.parametrize("drop", [1, 3, EXIT_DAMPING_FRAMES - 1])
def test_burst_survives_lost_first_frames(drop):
    link = _LossyLink(drop=drop)
    write_damping_burst(link, _Cmd(0.0), sleep=lambda s: None)
    assert link.robot_kp == 0.0


def test_single_frame_exit_is_what_failed():
    """The pre-0155 exit (one write) leaves the hold gains when that frame is lost."""
    link = _LossyLink(drop=1)
    link.Write(_Cmd(0.0))
    assert link.robot_kp == 200.0


def test_second_stop_signal_ends_the_burst_but_not_before_the_first_frame():
    link = _LossyLink(drop=0)

    def sleep(_s):
        raise KeyboardInterrupt

    assert write_damping_burst(link, _Cmd(0.0), sleep=sleep) == 1
    assert link.robot_kp == 0.0

    class _Raises:
        def Write(self, cmd):
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        write_damping_burst(_Raises(), _Cmd(0.0), sleep=lambda s: None)


class _LossySub:
    """Wraps the robot's LowCmd subscriber and loses the first ``drop`` damping (all kp 0) frames that follow live
    gains (Passive at start-up is kp 0 too; those frames pass)."""

    def __init__(self, sub, drop: int):
        self.sub, self.drop, self.lost, self.live = sub, drop, 0, False

    def Read(self, timeout=0.0):
        cmd = self.sub.Read(timeout=timeout)
        if cmd is None:
            return None
        kp_max = float(np.abs(cmd.motor.kp).max())
        self.live |= kp_max > 0
        if self.live and self.drop > 0 and kp_max == 0.0:
            self.drop -= 1
            self.lost += 1
            return None
        return cmd

    def Close(self):
        self.sub.Close()


class LossyFakeRobot(FakeRobot):
    def __init__(self, drop: int = DROP, **kw):
        super().__init__(**kw)
        self.drop = drop
        self.lossy = None

    def bind(self):
        channels = super().bind()
        if channels is None:
            return None
        pub, sub = channels
        self.lossy = _LossySub(sub, self.drop)
        return pub, self.lossy


def _load_runner():
    spec = importlib.util.spec_from_file_location("policy_runner_478", ROOT / "tools" / "policy_runner.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run(tmp_path, robot, extra):
    ep = robot.start_bound()
    try:
        summary_path = tmp_path / "summary.json"
        rc = _load_runner().main(["--mode", "hold", "--passive-s", "0.05", "--move-s", "0.2",
                                  "--cmd-port", str(ep.cmd_port), "--state-port", str(ep.state_port),
                                  "--connect-timeout-s", "20", "--summary", str(summary_path), *extra])
    finally:
        robot.running = False
        robot.join(timeout=5)
    return rc, json.loads(summary_path.read_text(encoding="utf-8"))


def test_runner_exit_damping_survives_lost_frames(tmp_path):
    robot = LossyFakeRobot()
    rc, summary = _run(tmp_path, robot, ["--duration", "0.6"])
    assert rc == 0, summary.get("error")
    assert summary["exit_damping_frames"] == EXIT_DAMPING_FRAMES
    assert robot.lossy.live and robot.lossy.lost == DROP  # gains were live, then the first exit frames were lost
    assert float(np.abs(robot.last_kp).max()) == 0.0, "lost exit damping frames left hold gains on the robot"


def test_runner_abort_damping_survives_lost_frames(tmp_path):
    robot = LossyFakeRobot(freeze_after=100)  # tick stall -> abort path (item 263)
    rc, summary = _run(tmp_path, robot, ["--duration", "2.0", "--tick-stall-s", "0.5"])
    assert rc != 0 and "TickStallError" in summary["error"]
    assert summary["abort_damping_sent"] is True
    assert summary["abort_damping_frames"] == EXIT_DAMPING_FRAMES
    assert robot.lossy.live and robot.lossy.lost == DROP
    assert float(np.abs(robot.last_kp).max()) == 0.0, "lost abort damping frames left hold gains on the robot"


def _damping_writes(tree: ast.Module) -> tuple[int, int]:
    """(write_damping_burst calls, bare .Write(x) calls whose x was built with kp=0.0 in the same function)."""
    bursts = sum(isinstance(n, ast.Call) and getattr(n.func, "id", getattr(n.func, "attr", "")) ==
                 "write_damping_burst" for n in ast.walk(tree))
    bare = 0
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        damp_names = set()
        for n in ast.walk(fn):
            if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call) and any(
                    k.arg == "kp" and isinstance(k.value, ast.Constant) and k.value.value == 0 for k in n.value.keywords):
                for t in n.targets:
                    base = t.value if isinstance(t, ast.Attribute) else t
                    if isinstance(base, ast.Name):
                        damp_names.add(base.id)
            if (isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant) and n.value.value == 0
                    and any(isinstance(t, ast.Attribute) and t.attr == "kp" for t in n.targets)):
                for t in n.targets:  # cmd.motor_cmd[i].kp = 0.0
                    base = t
                    while isinstance(base, (ast.Attribute, ast.Subscript)):
                        base = base.value
                    if isinstance(base, ast.Name):
                        damp_names.add(base.id)
        for n in ast.walk(fn):
            if (isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "Write" and n.args
                    and isinstance(n.args[0], ast.Name) and n.args[0].id in damp_names):
                bare += 1
    return bursts, bare


@pytest.mark.parametrize("rel", WRITERS)
def test_writers_send_damping_as_a_burst(rel):
    bursts, bare = _damping_writes(ast.parse((ROOT / rel).read_text(encoding="utf-8")))
    assert bursts >= 1, f"{rel}: damping exit must use dropbear_wbc.sdk.signals.write_damping_burst (item 478)"
    assert bare == 0, f"{rel}: {bare} single-frame damping Write() left (item 478: one lost frame keeps gains live)"
