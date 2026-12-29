"""Item 519: LowState.cmd_rejects lets a client see rejected LowCmds before the comm watchdog damps."""
from __future__ import annotations

import dataclasses
import struct

import msgpack
import numpy as np
import pytest

import sdk_test_paths  # noqa: F401
import test_bridge_arm_nonce as tb
import test_newton_bridge_kd_defaults as kdt
from dropbear_wbc.sdk import ArmState, CmdRejectReason as R, CmdRejects, CrcError, LowState, SampleTimes, motors
from dropbear_wbc.sdk.cmd_rejects import CmdRejectMonitor, CmdRejectTracker, reason_code, reason_name
from dropbear_wbc.sdk.crc import crc32_bytes
from dropbear_wbc.sdk.hal_guard import HalLowCmdWatchdog, LowCmdWatchdogConfig
from dropbear_wbc.sdk.types import LowCmd, MotorCmdBlock
import dropbear_wbc.sdk.transport as T

N = motors.NUM_MOTORS


def pack(d):
    return msgpack.packb(d, use_bin_type=True)


@pytest.mark.parametrize("with_others", [False, True])
def test_roundtrip_and_crc_order(with_others):
    st = LowState(tick=7, stamp_ns=123)
    if with_others:
        st.arm = ArmState(nonce=9, armed=1)
        st.sample_times = SampleTimes.zeros()
    legacy = st.to_bytes()
    base = st._canonical()
    assert "cmd_rejects" not in msgpack.unpackb(legacy, raw=False)
    assert LowState.from_bytes(legacy).cmd_rejects is None

    info = CmdRejects(count=300, last_reason=int(R.KD_OVER_FIELD), last_cmd_tick=0xFFFFFFFF)
    st.cmd_rejects = info
    raw = st.to_bytes()
    assert LowState.from_bytes(raw).cmd_rejects == info
    assert st._canonical() == base + struct.pack("<IBI", 300, 6, 0xFFFFFFFF)
    assert st.crc == crc32_bytes(st._canonical())

    for key, value in (("count", 301), ("last_reason", 2), ("last_cmd_tick", 4)):
        d = msgpack.unpackb(raw, raw=False)
        d["cmd_rejects"][key] = value
        with pytest.raises(CrcError):
            LowState.from_bytes(pack(d))
    d = msgpack.unpackb(raw, raw=False)
    del d["cmd_rejects"]
    with pytest.raises(CrcError):
        LowState.from_bytes(pack(d))

    st.cmd_rejects = None
    assert st.to_bytes() == legacy


@pytest.mark.parametrize("block", [
    [],
    {"count": 1, "last_reason": 2},
    {"count": -1, "last_reason": 2, "last_cmd_tick": 0},
    {"count": 2**32, "last_reason": 2, "last_cmd_tick": 0},
    {"count": 1, "last_reason": 256, "last_cmd_tick": 0},
    {"count": 1, "last_reason": 2, "last_cmd_tick": 2**32},
    {"count": True, "last_reason": 2, "last_cmd_tick": 0},
    {"count": 1.5, "last_reason": 2, "last_cmd_tick": 0},
    {"count": "1", "last_reason": 2, "last_cmd_tick": 0},
    {"count": 0, "last_reason": 2, "last_cmd_tick": 0},
    {"count": 1, "last_reason": 0, "last_cmd_tick": 0},
    {"count": 0, "last_reason": 0, "last_cmd_tick": 3},
])
def test_malformed_blocks_rejected(block):
    d = msgpack.unpackb(LowState().to_bytes(), raw=False)
    d["cmd_rejects"] = block
    with pytest.raises(ValueError):
        LowState.from_bytes(pack(d))


def test_tracker_saturation_snapshots_and_future_reason():
    tr = CmdRejectTracker()
    zero = tr.state()
    first = tr.record(R.SHAPE, -1)
    assert zero == CmdRejects()
    assert first == CmdRejects(1, int(R.SHAPE), 0xFFFFFFFF)
    with pytest.raises(dataclasses.FrozenInstanceError):
        first.count = 5
    with pytest.raises(ValueError):
        tr.record(R.NONE, 1)
    assert tr.state() == first
    tr._state = CmdRejects(0xFFFFFFFF, int(R.SHAPE), 1)
    assert tr.record(R.NON_FINITE, 8) == CmdRejects(0xFFFFFFFF, int(R.NON_FINITE), 8)
    future = LowState(cmd_rejects=CmdRejects(2, 200, 3))
    assert LowState.from_bytes(future.to_bytes()).cmd_rejects.last_reason == 200
    assert reason_name(200) == "unknown_200"
    assert reason_code(None) == R.NONE


def test_monitor_baseline_duplicates_missing_and_restart():
    mon = CmdRejectMonitor()
    assert mon.update(LowState()) == 0
    assert mon.summary()["supported"] is False and mon.summary()["count"] is None

    def see(n):
        return mon.update(LowState(cmd_rejects=CmdRejects(n, int(R.KP_OVER_FIELD) if n else 0, 1 if n else 0)))

    assert see(4) == 0          # earlier client's rejections are a baseline
    assert see(4) == 0          # duplicate state
    assert see(7) == 3          # conflated transport skipped a frame
    assert mon.update(LowState()) == 0
    assert mon.summary()["present"] is False
    assert see(7) == 0
    assert see(1) == 1          # producer restarted
    assert see(0) == 0
    s = mon.summary()
    assert (s["initial"], s["observed"], s["resets"], s["count"]) == (4, 4, 2, 0)


def capture(monkeypatch):
    seen = []
    orig = T.ChannelPublisher.Write

    def spy(self, msg, *a, **k):
        if isinstance(msg, LowState):
            seen.append(LowState.from_bytes(msg.to_bytes()))
        return orig(self, msg, *a, **k)

    monkeypatch.setattr(T.ChannelPublisher, "Write", spy)
    return seen


@pytest.mark.parametrize("kp,kd,reason", [
    (float("nan"), kdt.GOOD, R.NON_FINITE),
    (-1.0, kdt.GOOD, R.KP_NEGATIVE),
    (600.0, kdt.GOOD, R.KP_OVER_FIELD),
    (45.0, np.full(N, -0.1), R.KD_NEGATIVE),
    (60.0, kdt.OVER, R.KD_OVER_FIELD),
])
def test_bridge_publishes_each_rejection_reason(tmp_path, monkeypatch, kp, kd, reason):
    seen = capture(monkeypatch)
    b, applied = kdt.run_bridge(tmp_path, monkeypatch, [], [(40.0, kdt.GOOD), (kp, kd), (50.0, kdt.GOOD)],
                                duration=0.9)
    assert b["status"] == "executed", b.get("error")
    assert seen and all(s.cmd_rejects is not None for s in seen)
    assert seen[0].cmd_rejects == CmdRejects()
    counts = [s.cmd_rejects.count for s in seen]
    assert counts == sorted(counts)
    last = seen[-1].cmd_rejects
    assert last.count >= 1 and last.count == b["lowcmd_kd"]["rejected_cmds"]
    assert last.last_reason == int(reason)
    assert last.last_cmd_tick == 2
    assert kdt.applied_for(applied, 50.0)   # recovery does not clear the cumulative count


@pytest.mark.parametrize("args", [
    ["--kd-over-field", "clamp"],
    ["--kd-over-field", "pass"],
    ["--arm-file", "ARM"],
])
def test_accepted_clamped_and_disarmed_commands_are_not_rejections(tmp_path, monkeypatch, args):
    seen = capture(monkeypatch)
    args = [str(tmp_path / "arm") if a == "ARM" else a for a in args]
    kd = kdt.GOOD if "--arm-file" in args else kdt.OVER
    b, _ = kdt.run_bridge(tmp_path, monkeypatch, args, [(40.0, kd)], duration=0.4)
    assert b["status"] == "executed", b.get("error")
    assert seen and all(s.cmd_rejects == CmdRejects() for s in seen)
    assert b["lowcmd_kd"]["rejected_cmds"] == 0
    if "--arm-file" in args:
        assert b["arm"]["cmds_ignored_disarmed"] >= 1


def test_rejection_while_disarmed_is_published(tmp_path, monkeypatch):
    seen = capture(monkeypatch)
    b, _ = kdt.run_bridge(tmp_path, monkeypatch, ["--arm-file", str(tmp_path / "arm")],
                          [(40.0, kdt.GOOD), (600.0, kdt.GOOD)], duration=0.5)
    assert b["status"] == "executed", b.get("error")
    assert seen[-1].arm is not None and seen[-1].arm.armed == 0
    assert seen[-1].cmd_rejects.count == b["lowcmd_kd"]["rejected_cmds"] >= 1
    assert seen[-1].cmd_rejects.last_reason == int(R.KP_OVER_FIELD)


def test_opt_out_publishes_legacy_state(tmp_path, monkeypatch):
    seen = capture(monkeypatch)
    b, _ = kdt.run_bridge(tmp_path, monkeypatch, ["--no-cmd-rejects"],
                          [(40.0, kdt.GOOD), (600.0, kdt.GOOD)], duration=0.5)
    assert b["status"] == "executed", b.get("error")
    assert b["lowcmd_kd"]["rejected_cmds"] >= 1     # bridge report still counts them
    assert seen and all(s.cmd_rejects is None for s in seen)
    assert all("cmd_rejects" not in msgpack.unpackb(s.to_bytes(), raw=False) for s in seen[-1:])


def test_rejection_is_visible_before_watchdog(tmp_path, monkeypatch):
    seen = capture(monkeypatch)
    b, _ = kdt.run_bridge(tmp_path, monkeypatch, ["--watchdog-ms", "150"],
                          [(40.0, kdt.GOOD)] + [(600.0, kdt.GOOD)] * 10, duration=1.0)
    assert b["status"] == "executed", b.get("error")
    assert b["watchdog_events"]
    first = next(s for s in seen if s.cmd_rejects.count > 0)
    wd = b["watchdog_events"][0]["tick"]
    assert first.tick < wd
    assert first.motor.mode.any()


def test_hal_guard_tracks_every_rejection_without_changing_latches():
    g = HalLowCmdWatchdog(LowCmdWatchdogConfig(require_tick_advance=True))

    def cmd(tick, kp=40.0):
        return LowCmd(tick=tick, motor=MotorCmdBlock.from_arrays(N, q=0.0, kp=kp, kd=1.0))

    assert g.on_lowcmd(cmd(1), 1_000_000)
    assert g.cmd_rejects == CmdRejects()
    assert not g.on_lowcmd(cmd(1), 2_000_000)
    assert g.cmd_rejects == CmdRejects(1, int(R.DUPLICATE_TICK), 1)
    bad = cmd(2)
    bad.motor.kp[0] = np.nan
    assert not g.on_lowcmd(bad, 3_000_000)
    assert g.cmd_rejects == CmdRejects(2, int(R.NON_FINITE), 2)
    assert not g.on_lowcmd(cmd(3), 4_000_000)
    assert g.cmd_rejects == CmdRejects(3, int(R.HAL_INACTIVE), 3)
    assert g.invalid_cmd_count == 1 and g.duplicate_tick_count == 1
    g.clear_latch(5_000_000)
    assert g.cmd_rejects.count == 3
    assert LowState.from_bytes(LowState(cmd_rejects=g.cmd_rejects).to_bytes()).cmd_rejects == g.cmd_rejects


@pytest.mark.parametrize("clock,legacy", [("sim", False), ("sim", True)])
def test_policy_runner_reports_rejections(tmp_path, monkeypatch, capsys, clock, legacy):
    orig = T.ChannelPublisher.Write
    sent = {"n": 0, "bad": 0}

    def spy(self, msg, *a, **k):
        if isinstance(msg, LowCmd):
            sent["n"] += 1
            if 8 <= sent["n"] <= 10:
                msg = dataclasses.replace(msg, motor=msg.motor.copy())
                msg.motor.kp[:] = 600.0
                sent["bad"] += 1
        return orig(self, msg, *a, **k)

    monkeypatch.setattr(T.ChannelPublisher, "Write", spy)
    bridge_args = ["--no-cmd-rejects"] if legacy else []
    runner_args = ["--clock", clock]
    rc, s, b, _ = tb.run_sim2sim(tmp_path, monkeypatch, bridge_args, runner_args, runner_duration=1.2)
    assert b["status"] == "executed", b.get("error")
    assert sent["bad"] >= 1
    assert b["lowcmd_kd"]["rejected_cmds"] >= 1
    out = capsys.readouterr().out
    info = s["cmd_rejects"]
    if legacy:
        assert info["supported"] is False and info["count"] is None
        assert "robot side rejected" not in out
    else:
        assert rc == 0, s.get("error")
        assert info["supported"] is True
        assert info["observed"] >= 1
        assert info["count"] <= b["lowcmd_kd"]["rejected_cmds"]
        assert info["last_reason_name"] == "kp_over_field"
        assert "[runner] WARNING: robot side rejected" in out


def test_policy_runner_wall_clock_reports_rejections(tmp_path, monkeypatch, capsys):
    import json
    from test_state_freshness_gate import _wall_robot

    robot = _wall_robot()
    orig = T.ChannelPublisher.Write

    def spy(self, msg, *a, **k):
        if isinstance(msg, LowState):
            msg.cmd_rejects = CmdRejects(2, int(R.KD_OVER_FIELD), 5) if msg.tick >= 100 else CmdRejects()
        return orig(self, msg, *a, **k)

    monkeypatch.setattr(T.ChannelPublisher, "Write", spy)
    runner = tb._load("policy_runner_519", tb.ROOT / "tools" / "policy_runner.py")
    ep = robot.start_bound()
    try:
        runner.main(["--mode", "hold", "--clock", "wall", "--duration", "0.5", "--passive-s", "0.1",
                     "--move-s", "0.2", "--cmd-port", str(ep.cmd_port), "--state-port", str(ep.state_port),
                     "--connect-timeout-s", "20", "--summary", str(tmp_path / "s.json")])
    finally:
        robot.running = False
        robot.join(timeout=5)
    info = json.loads((tmp_path / "s.json").read_text(encoding="utf-8"))["cmd_rejects"]
    assert info["supported"] and info["count"] == 2 and info["observed"] == 2
    assert info["last_reason_name"] == "kd_over_field"
    assert capsys.readouterr().out.count("[runner] WARNING: robot side rejected") == 1
