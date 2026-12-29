"""Item 520: the robot side reports LowCmd CRC and decode drops separately from rejected decoded commands."""
from __future__ import annotations

import json
import struct
import time

import msgpack
import pytest

import sdk_test_paths  # noqa: F401
import test_bridge_arm_nonce as tb
import test_client_cmd_rejects as cl
import test_lowstate_cmd_rejects as prev
import test_newton_bridge_kd_defaults as kdt
import dropbear_wbc.sdk.transport as T
from dropbear_wbc.sdk import CmdDecodeDrops, CmdRejectReason as R, CmdRejects, CrcError, LowCmd, LowState
from dropbear_wbc.sdk.cmd_rejects import CmdDecodeDropsDisplay


def pack(d):
    return msgpack.packb(d, use_bin_type=True)


def bad_crc():
    d = msgpack.unpackb(LowCmd(tick=1, stamp_ns=1).to_bytes(), raw=False)
    d["crc"] ^= 1
    return pack(d)


@pytest.mark.parametrize("rejects", [None, CmdRejects(), CmdRejects(2, int(R.KP_OVER_FIELD), 4)])
@pytest.mark.parametrize("drops", [CmdDecodeDrops(), CmdDecodeDrops(3, 5), CmdDecodeDrops(0xFFFFFFFF, 0xFFFFFFFF)])
def test_roundtrip_and_crc_order(rejects, drops):
    base = LowState(tick=9, stamp_ns=1, cmd_rejects=rejects)
    new = LowState(tick=9, stamp_ns=1, cmd_rejects=rejects, cmd_decode_drops=drops)
    assert new._canonical() == base._canonical() + struct.pack("<II", drops.crc_errors, drops.decode_errors)
    back = LowState.from_bytes(new.to_bytes())
    assert back.cmd_decode_drops == drops and back.cmd_rejects == rejects
    old = LowState.from_bytes(base.to_bytes())
    assert old.cmd_decode_drops is None
    assert "cmd_decode_drops" not in msgpack.unpackb(base.to_bytes(), raw=False)


@pytest.mark.parametrize("change", ["crc_errors", "decode_errors", "remove"])
def test_crc_covers_decode_drops(change):
    d = msgpack.unpackb(LowState(cmd_decode_drops=CmdDecodeDrops(1, 2)).to_bytes(), raw=False)
    if change == "remove":
        d.pop("cmd_decode_drops")
    else:
        d["cmd_decode_drops"][change] += 1
    with pytest.raises(CrcError):
        LowState.from_bytes(pack(d))


@pytest.mark.parametrize("block", [
    [], {}, {"crc_errors": 1}, {"crc_errors": 0, "decode_errors": 0, "extra": 1},
    {"crc_errors": -1, "decode_errors": 0}, {"crc_errors": 0, "decode_errors": 0x100000000},
    {"crc_errors": True, "decode_errors": 0}, {"crc_errors": 0, "decode_errors": 1.5},
    {"crc_errors": "1", "decode_errors": 0},
])
def test_malformed_decode_drops_rejected(block):
    d = msgpack.unpackb(LowState().to_bytes(), raw=False)
    d["cmd_decode_drops"] = block
    with pytest.raises(ValueError):
        LowState.from_bytes(pack(d))


def test_subscriber_separates_crc_and_decode_errors_and_saturates():
    sub = T.ChannelSubscriber(T.LOWCMD, LowCmd)
    assert sub.decode_drops() == CmdDecodeDrops()
    zero = sub.decode_drops()
    assert sub._decode(bad_crc()) is None
    assert sub._decode(b"\xc1") is None
    assert sub._decode(pack([1, 2, 3])) is None
    assert sub._decode(LowCmd(tick=2, stamp_ns=1).to_bytes()) is not None
    assert sub.decode_drops() == CmdDecodeDrops(1, 2)
    assert zero == CmdDecodeDrops()
    sub.crc_errors = 0x100000000
    sub.decode_errors = 0x100000005
    assert sub.decode_drops() == CmdDecodeDrops(0xFFFFFFFF, 0xFFFFFFFF)
    with pytest.raises(ValueError):
        LowState(cmd_decode_drops=CmdDecodeDrops(-1, 0)).to_bytes()


def test_real_zmq_threaded_subscriber_counts():
    from loopback_ports import bound_port
    robot = T.ChannelSubscriber(T.LOWCMD, LowCmd, T.Endpoints("127.0.0.1", 0, 1), role="robot")
    got = []
    robot.Init(got.append)
    pub = T.ChannelPublisher(T.LOWCMD, LowCmd, T.Endpoints("127.0.0.1", bound_port(robot), 1), role="client")
    pub.Init()
    try:
        plan = [bad_crc(), b"\xc1", LowCmd(tick=3, stamp_ns=1).to_bytes()]
        for i, payload in enumerate(plan):
            deadline = time.monotonic() + 5
            while True:
                c = robot.decode_drops()
                if (c.crc_errors, c.decode_errors, len(got)) == (1, int(i >= 1), int(i >= 2)):
                    break
                assert time.monotonic() < deadline, (i, c)
                pub._pub.publish(payload)
                time.sleep(0.02)
        assert robot.decode_drops() == CmdDecodeDrops(1, 1)
        assert got[0].tick == 3
    finally:
        pub.Close()
        robot.Close()


def test_display_duplicates_missing_mixed_and_restart(capsys):
    d = CmdDecodeDropsDisplay("test")
    for c in [CmdDecodeDrops(2, 1), CmdDecodeDrops(2, 1), None, CmdDecodeDrops(4, 1),
              CmdDecodeDrops(4, 4), CmdDecodeDrops(0, 4), CmdDecodeDrops(1, 5)]:
        d.update(LowState(cmd_decode_drops=c))
    assert d.summary() == {
        "supported": True, "present": True,
        "initial_crc_errors": 2, "initial_decode_errors": 1,
        "crc_errors": 1, "decode_errors": 5,
        "observed_crc_errors": 3, "observed_decode_errors": 8,
        "resets": 1,
    }
    assert capsys.readouterr().out.count("WARNING: robot side dropped") == 4
    assert CmdDecodeDropsDisplay("legacy").summary()["crc_errors"] is None


def inject(monkeypatch):
    """After the first decoded command, replace the next five bridge reads with undecodable raw frames."""
    orig = T.ChannelSubscriber.Read
    h = {"done": False, "reads_after": 0}

    def read(self, *a, **k):
        if self.name == T.LOWCMD and h["done"] and h["reads_after"] < 5:
            i = h["reads_after"]
            h["reads_after"] += 1
            return self._decode(bad_crc() if i < 2 else bytes([0xC1]))
        msg = orig(self, *a, **k)
        if self.name == T.LOWCMD and msg is not None:
            h["done"] = True
        return msg

    monkeypatch.setattr(T.ChannelSubscriber, "Read", read)
    return h


@pytest.mark.parametrize("args,has_rejects,has_drops", [
    ([], True, True),
    (["--no-cmd-decode-drops"], True, False),
    (["--no-cmd-rejects"], False, False),
])
def test_bridge_publishes_separate_counts(tmp_path, monkeypatch, args, has_rejects, has_drops):
    seen = prev.capture(monkeypatch)
    h = inject(monkeypatch)
    b, _ = kdt.run_bridge(tmp_path, monkeypatch, args,
                          [(40.0, kdt.GOOD), (600.0, kdt.GOOD), (50.0, kdt.GOOD)], duration=0.9)
    assert b["status"] == "executed", b.get("error")
    assert h["reads_after"] == 5
    assert (b["commands"]["subscriber"]["crc_errors"], b["commands"]["subscriber"]["decode_errors"]) == (2, 3)
    assert seen
    last = seen[-1]
    assert (last.cmd_rejects is not None) == has_rejects
    assert (last.cmd_decode_drops is not None) == has_drops
    if has_drops:
        assert last.cmd_decode_drops == CmdDecodeDrops(2, 3)
    else:
        assert all(s.cmd_decode_drops is None for s in seen)
    if has_rejects:
        assert last.cmd_rejects.count == b["lowcmd_kd"]["rejected_cmds"] >= 1
        assert last.cmd_rejects.last_reason == int(R.KP_OVER_FIELD)


def test_decode_drops_do_not_feed_watchdog(tmp_path, monkeypatch):
    seen = prev.capture(monkeypatch)
    orig = T.ChannelSubscriber.Read
    h = {"started": False}

    def read(self, *a, **k):
        msg = orig(self, *a, **k)
        if self.name == T.LOWCMD:
            if h["started"]:
                if self.decode_errors <= self.crc_errors:
                    return self._decode(bytes([0xC1]))
                return self._decode(bad_crc())
            if msg is not None:
                h["started"] = True
        return msg

    monkeypatch.setattr(T.ChannelSubscriber, "Read", read)
    b, _ = kdt.run_bridge(tmp_path, monkeypatch, ["--watchdog-ms", "150"],
                          [(40.0, kdt.GOOD)] * 4, duration=0.6, allow_decode_drops=True)
    assert b["status"] == "executed", b.get("error")
    assert b["commands"]["applied"] == 1
    assert b["watchdog_events"]
    last = seen[-1]
    assert last.cmd_rejects == CmdRejects()
    assert last.cmd_decode_drops.crc_errors >= 1 and last.cmd_decode_drops.decode_errors >= 1


def test_policy_runner_receives_decode_drops(tmp_path, monkeypatch, capsys):
    orig = T.ChannelSubscriber.Read
    h = {"done": False}

    def read(self, *a, **k):
        msg = orig(self, *a, **k)
        if self.name == T.LOWCMD and msg is not None and not h["done"]:
            h["done"] = True
            self._decode(bad_crc())
            self._decode(b"\xc1")
            self._decode(b"\xc1")
        return msg

    monkeypatch.setattr(T.ChannelSubscriber, "Read", read)
    rc, s, b, _ = tb.run_sim2sim(tmp_path, monkeypatch, [], [], runner_duration=1.0)
    assert rc == 0, s.get("error")
    d = s["cmd_decode_drops"]
    assert d["supported"] and (d["crc_errors"], d["decode_errors"]) == (1, 2)
    assert s["cmd_rejects"]["count"] == 0
    assert "[runner] WARNING: robot side dropped" in capsys.readouterr().out


@pytest.mark.parametrize("supported", [True, False])
def test_teleop_and_example_receive_decode_drops(tmp_path, monkeypatch, capsys, supported):
    if not cl.DEFAULT_CALIBRATION.exists():
        pytest.skip("no semantic calibration JSON")
    orig = cl.World.Read

    def read(self, timeout=0.0):
        st = orig(self, timeout)
        if st is not None and supported:
            st.cmd_decode_drops = CmdDecodeDrops(int(self.tick >= 60) * 2, int(self.home))
        return st

    monkeypatch.setattr(cl.World, "Read", read)
    _, _, rc, s, rec = cl.run_teleop(tmp_path, monkeypatch)
    assert rc == 0, s.get("traceback")
    meta = json.loads((rec / "meta/teleop_session.json").read_text())
    assert meta["cmd_decode_drops"] == s["cmd_decode_drops"]
    d = s["cmd_decode_drops"]
    assert d["supported"] == supported
    if supported:
        assert (d["crc_errors"], d["decode_errors"]) == (2, 1)
        assert "[teleop] WARNING: robot side dropped" in capsys.readouterr().out

    ex = cl.load_example()
    c = ex.Custom(1.0)
    a, b = cl.state(0, 1), cl.state(0, 2)
    if supported:
        a.cmd_decode_drops = CmdDecodeDrops(0, 0)
        b.cmd_decode_drops = CmdDecodeDrops(1, 3)
    c.LowStateHandler(a)
    c.LowStateHandler(b)
    e = c.reject_display.decode_drops.summary()
    assert e["supported"] == supported
    if supported:
        assert (e["crc_errors"], e["decode_errors"]) == (1, 3)
        assert "[example] WARNING: robot side dropped" in capsys.readouterr().err
