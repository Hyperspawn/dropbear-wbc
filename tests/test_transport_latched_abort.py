"""Item 543: the first non-finite LowCmd latches damping until an explicit re-arm with a ramp."""
from __future__ import annotations

import dataclasses
import importlib.util
import json
import runpy
import sys
import time
from pathlib import Path

import msgpack
import numpy as np
import pytest

import deploy_fixtures as fx
import sdk_test_paths  # noqa: F401
from dropbear_wbc.deploy.fsm import FsmState
from dropbear_wbc.sdk import motors, transport
from dropbear_wbc.sdk.hal_guard import HalLowCmdWatchdog, LowCmdWatchdogState
from dropbear_wbc.sdk.signals import write_damping_burst
from dropbear_wbc.sdk.transport import LOWCMD, LOWSTATE, ChannelPublisher
from dropbear_wbc.sdk.types import CrcError, LowCmd, MotorCmdBlock, MotorStateBlock
from test_fsm_rearm import ONES, ZEROS, Rig
from test_transport_finite_guard import Wire, active, assert_damping

ROOT = Path(__file__).resolve().parents[1]
N = motors.NUM_MOTORS


@pytest.fixture
def pub():
    p = ChannelPublisher(LOWCMD, LowCmd)
    p._pub = Wire()
    yield p
    p.Close()


def last(pub):
    return LowCmd.from_bytes(pub._pub.frames[-1])


def trip(pub):
    cmd = active(tick=5, neck=True)
    cmd.motor.tau[0] = np.nan
    assert pub.Write(cmd)
    return cmd


class Clock:
    def __init__(self):
        self.t = 100.0

    def perf_counter(self):
        return self.t

    def monotonic(self):
        return self.t

    def perf_counter_ns(self):
        return int(round(self.t * 1e9))

    def sleep(self, s):
        self.t += max(0.0, float(s))

    def __getattr__(self, name):
        return getattr(time, name)


@pytest.mark.parametrize("block", ["motor", "neck"])
@pytest.mark.parametrize("field", ["q", "dq", "tau", "kp", "kd"])
def test_first_fault_latches_every_later_frame(pub, block, field):
    good = active(tick=4)
    pub.Write(good)
    bad = active(tick=5, neck=True)
    getattr(getattr(bad, block), field)[0] = np.inf
    pub.Write(bad)
    assert pub.nonfinite_latched
    for i in range(6, 12):
        cmd = active(tick=i, neck=True)
        before = cmd.to_bytes()
        assert pub.Write(cmd)
        assert cmd.to_bytes() == before
        got = last(pub)
        assert_damping(got, cmd)
        assert got.nonfinite_abort
    assert pub.abort_diagnostics() == {"latched": True, "command_aborts": 1, "latched_commands": 6, "rearms": 0}
    assert pub.nonfinite_commands == 1
    assert not LowCmd.from_bytes(pub._pub.frames[0]).nonfinite_abort


def test_latch_survives_close_and_dropped_frame(pub, monkeypatch):
    pub._pub.accept = False
    cmd = active()
    cmd.motor.q[0] = np.nan
    assert pub.Write(cmd) is False
    assert pub.nonfinite_latched
    pub.Close()
    assert pub.abort_diagnostics()["latched"]
    with pytest.raises(RuntimeError, match="Init"):
        pub.Rearm(fx.low_state(1))
    monkeypatch.setattr(transport, "ZmqPublisher", lambda *a, **k: Wire())
    pub.Init()
    pub.Write(active(tick=8))
    assert np.all(last(pub).motor.kp == 0)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_invalid_rearm_keeps_latch(pub, bad):
    with pytest.raises(RuntimeError, match="not latched"):
        pub.Rearm(fx.low_state(1))
    trip(pub)
    st = fx.low_state(1)
    st.motor.q[2] = bad
    with pytest.raises(ValueError):
        pub.Rearm(st)
    with pytest.raises(ValueError):
        pub.Rearm(np.zeros(N - 1))
    for ramp in (bad, 0.0, -1.0):
        with pytest.raises(ValueError):
            pub.Rearm(fx.low_state(1), ramp_s=ramp)
    assert pub.nonfinite_latched and pub.nonfinite_rearms == 0
    pub.Write(active())
    assert np.all(last(pub).motor.kp == 0)


def test_rearm_ramps_from_measured_state_and_new_fault_relatches(pub, monkeypatch):
    clock = Clock()
    monkeypatch.setattr(transport, "time", clock)
    trip(pub)
    st = fx.low_state(10, q=np.linspace(-0.2, 0.2, N))
    st.neck = MotorStateBlock.zeros(motors.NUM_NECK)
    n = len(pub._pub.frames)
    pub.Rearm(st)  # default 2 s
    assert len(pub._pub.frames) == n  # re-arm itself sends nothing
    passive = LowCmd(tick=10, motor=MotorCmdBlock.from_arrays(N, q=0.0, kp=0.0, kd=2.0))
    pub.Write(passive)
    assert np.all(last(pub).motor.kp == 0)
    clock.t += 10.0  # waiting in passive does not consume the ramp
    target = active(tick=11, neck=True)
    before = target.to_bytes()
    for ratio in (0.0, 0.25, 0.5, 0.75, 1.0):
        clock.t = 110.0 + 2.0 * ratio
        pub.Write(target)
        got = last(pub)
        assert not got.nonfinite_abort
        np.testing.assert_allclose(got.motor.q, st.motor.q + ratio * (target.motor.q - st.motor.q), atol=1e-6)
        np.testing.assert_allclose(got.motor.tau, ratio * target.motor.tau, atol=1e-6)
        np.testing.assert_allclose(got.neck.q, ratio * target.neck.q, atol=1e-6)
    assert target.to_bytes() == before
    clock.t += 0.5
    target.tick = 12
    pub.Write(target)
    mid = active(tick=13)
    mid.motor.kp[0] = -np.inf
    pub.Write(mid)
    pub.Write(active(tick=14))
    assert pub.nonfinite_latched and last(pub).nonfinite_abort
    assert pub.abort_diagnostics()["rearms"] == 1

    pub.Rearm(np.zeros(N), ramp_s=2.0)
    pub.Write(active(tick=15))
    pub.Write(mid)  # fault during the ramp
    assert pub.nonfinite_latched
    clock.t += 5.0
    pub.Write(active(tick=16))
    assert np.all(last(pub).motor.kp == 0)


def test_normal_wire_format_unchanged_and_abort_marker_is_crc_covered(pub):
    good = active()
    assert "nonfinite_abort" not in msgpack.unpackb(good.to_bytes(), raw=False)
    trip(pub)
    frame = pub._pub.frames[-1]
    d = msgpack.unpackb(frame, raw=False)
    assert d["nonfinite_abort"] is True
    assert LowCmd.from_bytes(frame).nonfinite_abort
    for changed in (False, None):
        e = dict(d)
        if changed is None:
            del e["nonfinite_abort"]
        else:
            e["nonfinite_abort"] = changed
        with pytest.raises(CrcError):
            LowCmd.from_bytes(msgpack.packb(e, use_bin_type=True))
    d["nonfinite_abort"] = "yes"
    with pytest.raises(ValueError, match="nonfinite_abort"):
        LowCmd.from_bytes(msgpack.packb(d, use_bin_type=True))

    other = ChannelPublisher(LOWCMD, LowCmd)
    other._pub = Wire()
    other.Write(LowCmd.from_bytes(frame))
    assert other.nonfinite_latched and other.command_aborts == 1
    other.Write(active())
    assert np.all(last(other).motor.kp == 0)


@pytest.mark.parametrize("kind", ["marked", "motor", "neck"])
def test_hal_aborts_and_requires_its_own_clear(pub, kind):
    wd = HalLowCmdWatchdog()
    assert wd.on_lowcmd(active(tick=1), 0)
    if kind == "marked":
        trip(pub)
        pub.Write(active(tick=1))  # same tick: a fault must still abort
        cmd = last(pub)
    else:
        cmd = active(tick=2, neck=True)
        getattr(cmd, kind).kd[0] = np.nan
    assert not wd.on_lowcmd(cmd, 1_000_000)
    assert wd.state == LowCmdWatchdogState.ABORTED and wd.trip_reason == "non_finite_lowcmd"
    assert wd.invalid_cmd_count == 1
    assert wd._last_cmd_rx_ns == 0  # abort does not feed the watchdog
    assert not wd.on_lowcmd(active(tick=3), 2_000_000)
    out, decision = wd.resolve_tx_command(3_000_000)
    assert decision.using_damping and np.all(out.motor.kp == 0)
    assert not wd.clear_latch(4_000_000)  # minimum hold
    assert wd.clear_latch(100_000_000)
    assert wd.state == LowCmdWatchdogState.WAITING_FIRST_CMD
    assert wd.on_lowcmd(active(tick=4), 101_000_000)


def test_hal_normal_damping_is_still_accepted(pub):
    wd = HalLowCmdWatchdog()
    cmd = LowCmd(tick=1, motor=MotorCmdBlock.from_arrays(N, kp=0.0, kd=motors.DEFAULT_KD_MOTION_MODE))
    pub.Write(cmd)
    assert wd.on_lowcmd(last(pub), 0)
    assert wd.state == LowCmdWatchdogState.ACTIVE


def load(rel, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class World:
    """In-memory robot: commands go through the real ChannelPublisher; one frame can be made non-finite."""

    def __init__(self, tool, fault_at=None, where="control"):
        self.tool = tool
        self.clock = Clock()
        self.fault_at = fault_at
        self.where = where
        self.tick = 0
        self.reads = 0
        self.calls = 0
        self.exit_calls = 0
        self.home = False
        self.exiting = False
        self.frozen = False
        self.injected = None
        self.pub = ChannelPublisher(LOWCMD, LowCmd)
        self.wire = Wire()
        self.pub._pub = self.wire

    @property
    def command_aborts(self):
        return self.pub.command_aborts

    def __call__(self, *a, **k):
        return self

    def Init(self, *a, **k):
        pass

    def Close(self):
        pass

    @property
    def stats(self):
        return self.pub.stats

    def nonfinite_diagnostics(self):
        return self.pub.nonfinite_diagnostics()

    def frames(self):
        return [LowCmd.from_bytes(f) for f in self.wire.frames]

    def Write(self, cmd):
        hit = False
        if self.exiting:
            hit = self.where == "exit" and self.exit_calls == 0
            self.exit_calls += 1
        else:
            hit = self.calls == self.fault_at and self.where == "control"
            if self.where in ("home", "keepalive") and self.injected is None:
                hit = (self.where == "home" and self.home) or (self.where == "keepalive" and self.frozen)
            self.calls += 1
        if hit:
            cmd = dataclasses.replace(cmd, motor=cmd.motor.copy())
            cmd.motor.tau[0] = np.nan
            self.injected = len(self.wire.frames)
        return self.pub.Write(cmd)

    def Read(self, timeout=0.0):
        self.reads += 1
        if self.where == "keepalive" and self.calls >= 15 and self.injected is None:
            self.frozen = True
            self.clock.t += 0.06
            return fx.low_state(self.tick, q=np.asarray(motors.DEFAULT_POS, float))
        if self.reads > 1000:
            raise TimeoutError("test read limit")
        if self.reads > 1:
            self.tick += 10
            self.clock.t += 0.02
        q = np.asarray(motors.DEFAULT_POS, float)
        st = fx.low_state(self.tick, q=q)
        st.imu.gyro[0] = 0.001 * (self.tick % 7)
        return st


def run_tool(name, tmp_path, monkeypatch, fault_at=None, where="control"):
    tool = load(f"tools/{name}.py", f"{name}_543")
    w = World(tool, fault_at, where)
    if name == "teleop_arm":
        from dropbear_wbc.kinematics.semantic import DEFAULT_CALIBRATION
        if not DEFAULT_CALIBRATION.exists():
            pytest.skip("no semantic calibration JSON")
    monkeypatch.setattr(tool, "time", w.clock)
    monkeypatch.setattr(tool, "ChannelPublisher", w)

    class Sub:
        def __init__(self, *a, **k):
            pass

        def Init(self, *a, **k):
            pass

        def Close(self):
            pass

        def Read(self, timeout=0.0):
            return w.Read(timeout)

        stats = {}

    # Use a separate subscriber object so summary counters distinguish the channels.
    monkeypatch.setattr(tool, "ChannelSubscriber", Sub)
    monkeypatch.setattr(tool, "install_stop_handler", lambda *a, **k: None)

    def damp(pub, cmd):
        w.exiting = True
        return write_damping_burst(pub, cmd, frames=3, sleep=lambda _: None)

    monkeypatch.setattr(tool, "write_damping_burst", damp)

    def track_print(*a, **k):
        if a and isinstance(a[0], str) and a[0].startswith("[teleop] HOME:"):
            w.home = True
        print(*a, **k)

    monkeypatch.setattr(tool, "print", track_print, raising=False)
    from dropbear_wbc.teleop import reload

    class NoReload:
        def __init__(self, *a, **k):
            pass

        def start(self):
            return self

        def take(self):
            return None

        def close(self):
            pass

    monkeypatch.setattr(reload, "BackgroundReloader", NoReload)
    sp = tmp_path / f"{name}-{where}-{fault_at}.json"
    if name == "policy_runner":
        argv = ["--duration", "1.0", "--passive-s", "0.1", "--move-s", "0.2"]
    else:
        argv = ["--device", "scripted", "--scripted-kind", "hold", "--duration", "0.6", "--ramp-s", "0.1",
                "--move-in-s", "0.1", "--settle-s", "0.04", "--home-s", "0.1", "--gravity-ff", "off"]
    if where == "keepalive":
        argv += ["--tick-stall-s", "0", "--state-timeout-s", "2"]
    rc = tool.main(argv + ["--summary", str(sp)])
    return w, rc, json.loads(sp.read_text())


def check_stopped(name, w, rc, s):
    assert w.injected is not None, s
    assert rc == 1, s.get("error")
    assert s["status"] == "tripped"
    if name == "policy_runner":
        assert s["final_fsm"] == "passive"
        trs = [x["transition"] for x in s["transitions"]]
        assert trs[-1].endswith("->passive(non_finite_lowcmd)")
    else:
        assert s["final_phase"] == "passive"
        assert s["transitions"][-1]["to"] == "passive"
    frames = w.frames()
    assert w.exit_calls == 3  # the normal exit damping burst still runs
    for f in frames[w.injected:]:
        assert f.nonfinite_abort
        assert np.all(f.motor.kp == 0) and np.all(f.motor.tau == 0) and np.all(f.motor.dq == 0)
    if w.where != "exit":
        assert len(frames) == w.injected + 1 + 3  # no further control commands after the fault
    wd = HalLowCmdWatchdog()
    assert not wd.on_lowcmd(frames[w.injected], 0)
    assert wd.state == LowCmdWatchdogState.ABORTED


@pytest.mark.parametrize("name", ["policy_runner", "teleop_arm"])
@pytest.mark.parametrize("fault_at", [0, 15])
def test_runners_trip_to_passive_and_fail(name, fault_at, tmp_path, monkeypatch):
    w, rc, s = run_tool(name, tmp_path, monkeypatch, fault_at=fault_at)
    check_stopped(name, w, rc, s)
    if name == "teleop_arm":
        assert not w.home


@pytest.mark.parametrize("name", ["policy_runner", "teleop_arm"])
def test_runners_detect_keepalive_and_exit_faults(name, tmp_path, monkeypatch):
    for where in ("keepalive", "exit"):
        w, rc, s = run_tool(name, tmp_path, monkeypatch, where=where)
        check_stopped(name, w, rc, s)


def test_teleop_home_fault_trips(tmp_path, monkeypatch):
    w, rc, s = run_tool("teleop_arm", tmp_path, monkeypatch, where="home")
    check_stopped("teleop_arm", w, rc, s)
    assert w.home


@pytest.mark.parametrize("name", ["policy_runner", "teleop_arm"])
def test_new_run_after_fault_starts_with_normal_ramp(name, tmp_path, monkeypatch):
    w, rc, s = run_tool(name, tmp_path, monkeypatch)
    assert rc == 0, s.get("error")
    assert s["status"] == ("executed" if name == "policy_runner" else "ok")
    assert not any(f.nonfinite_abort for f in w.frames())
    active_frames = [f for f in w.frames() if np.any(f.motor.kp > 0)]
    assert active_frames
    if name == "policy_runner":
        trs = [x["transition"] for x in s["transitions"]]
        assert "passive->move_to_default" in trs
    else:
        assert "settle" in [x["to"] for x in s["transitions"]]
        st = fx.low_state(3, q=np.full(N, 0.1))
        p = ChannelPublisher(LOWCMD, LowCmd)
        p._pub = Wire()
        trip(p)
        load("tools/teleop_arm.py", "teleop_rearm_543").rearm_nonfinite_command(p, st)
        p.Write(active())
        np.testing.assert_allclose(last(p).motor.q, 0.1, atol=1e-6)


def test_controller_rearm_uses_normal_move_to_default(pub):
    r = Rig()
    st = r.st(ONES)
    assert r.c.request(FsmState.MOVE_TO_DEFAULT, st, 0.0)
    r.step(ONES, 20)
    assert r.c.state == FsmState.HOLD
    st = r.st(ONES)
    trip(pub)
    tr = r.c.trip_nonfinite_command(st, r.k * 0.02)
    assert tr == "hold->passive(non_finite_lowcmd)"
    assert not r.c.request(FsmState.MOVE_TO_DEFAULT, st, r.k * 0.02)
    off = r.st(ZEROS)
    assert not r.c.rearm_nonfinite_command(pub, off, r.k * 0.02)
    assert pub.nonfinite_latched and r.c.latched is not None and r.c.state == FsmState.PASSIVE
    q = np.linspace(-0.3, 0.3, N)
    st = fx.low_state(r.k, q=q)
    st.motor.mode[:] = 1
    assert r.c.rearm_nonfinite_command(pub, st, r.k * 0.02)
    assert not pub.nonfinite_latched and r.c.latched is None
    cmd, info = r.c.step(st, r.k * 0.02)
    pub.Write(cmd)
    np.testing.assert_allclose(last(pub).motor.q, q, atol=1e-6)
    cmd, info = r.c.step(st, r.k * 0.02 + 0.05)
    pub.Write(cmd)
    np.testing.assert_allclose(last(pub).motor.q, q + 0.5 * (r.c.cfg.hold_target_sdk - q), atol=1e-6)
    assert len(r.c.trips) == 1  # history remains, so the original run still fails


def test_controller_does_not_override_other_latch(pub):
    r = Rig()
    r.trip()
    trip(pub)
    st = r.st(ONES)
    r.c.trip_nonfinite_command(st, r.k * 0.02)
    assert r.c.latched["reason"] != "non_finite_lowcmd"
    assert not r.c.rearm_nonfinite_command(pub, st, r.k * 0.02)
    assert pub.nonfinite_latched


def example(pub, clock):
    ex = load("scripts/examples/dropbear_low_level_example.py", "example_543")
    ex.time = clock
    c = ex.Custom(4.0)
    c.lowcmd_publisher_ = pub
    c.LowStateHandler(fx.low_state(1, q=np.zeros(N)))
    return ex, c


def test_example_trips_and_explicit_rearm_restarts_stage_one(pub):
    clock = Clock()
    ex, c = example(pub, clock)
    c.LowCmdWrite()
    assert c.state == "active"
    c.default[2] = np.nan
    with pytest.raises(ex.NonfiniteCommandAborted):
        c.Start()
    assert c.state == "passive" and c.command_fault and last(pub).nonfinite_abort
    n = len(pub._pub.frames)
    c.default[2] = 0.3
    with pytest.raises(ex.NonfiniteCommandAborted):
        c.LowCmdWrite()
    with pytest.raises(ex.NonfiniteCommandAborted):
        c.Start()
    assert len(pub._pub.frames) == n

    stale = clock.t - 1.0
    c.last_rx = stale
    with pytest.raises(ex.StateLost):
        c.rearm()
    assert pub.nonfinite_latched
    c.LowStateHandler(fx.low_state(2, q=np.full(N, 0.2)))
    c.rearm()
    assert not pub.nonfinite_latched and c.time_ == 0.0
    c.LowCmdWrite(slot=0)
    first = last(pub)
    np.testing.assert_allclose(first.motor.q, 0.2 + (c.default - 0.2) * (0.002 / 3.0), atol=1e-6)
    c.LowCmdWrite(slot=749)
    np.testing.assert_allclose(last(pub).motor.q, 0.2 + (c.default - 0.2) * 0.5, atol=1e-6)
    with pytest.raises(RuntimeError, match="not latched"):
        c.rearm()


@pytest.mark.parametrize("fault", ["control", "exit", "none"])
def test_example_cli_exit_code(tmp_path, monkeypatch, capsys, fault):
    clock = Clock()
    monkeypatch.setattr(time, "perf_counter", clock.perf_counter)
    monkeypatch.setattr(time, "sleep", clock.sleep)
    p = ChannelPublisher(LOWCMD, LowCmd)
    p._pub = Wire()
    wire = p._pub
    count = {"n": 0}

    # Inject through the real ChannelPublisher by altering the incoming command.
    original = ChannelPublisher.Write

    def injected(self, msg, timeout=None):
        count["n"] += 1
        if (fault == "control" and count["n"] == 5) or (fault == "exit" and count["n"] == 11):
            msg = dataclasses.replace(msg, motor=msg.motor.copy())
            msg.motor.kp[0] = np.nan
        return original(self, msg, timeout)

    class Sub:
        def __init__(self, *a, **k):
            self.stats = {}

        def Init(self, handler, *a, **k):
            handler(fx.low_state(1, q=np.zeros(N)))

        def Close(self):
            pass

    monkeypatch.setattr(p, "Init", lambda: None)
    monkeypatch.setattr(transport, "ChannelPublisher", lambda *a, **k: p)
    monkeypatch.setattr(transport, "ChannelSubscriber", Sub)
    monkeypatch.setattr(ChannelPublisher, "Write", injected)
    from dropbear_wbc.sdk import signals
    monkeypatch.setattr(signals, "install_stop_handler", lambda *a, **k: None)
    sp = tmp_path / "example.json"
    monkeypatch.setattr(sys, "argv", ["example", "--duration", "0.02", "--summary", str(sp)])
    with pytest.raises(SystemExit) as e:
        runpy.run_path(str(ROOT / "scripts/examples/dropbear_low_level_example.py"), run_name="__main__")
    s = json.loads(sp.read_text())
    if fault == "none":
        assert e.value.code == 0 and s["status"] == "executed"
    else:
        assert e.value.code == 1
        assert s["rc"] == 1 and s["status"] == "tripped" and s["final_state"] == "passive"
        frames = [LowCmd.from_bytes(f) for f in wire.frames]
        i = next(i for i, f in enumerate(frames) if f.nonfinite_abort)
        assert i == (4 if fault == "control" else 10)
        assert all(np.all(f.motor.kp == 0) for f in frames[i:])
    assert s["damping_sent"]
