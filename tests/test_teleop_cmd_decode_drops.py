"""Item 523: teleop records LowState.cmd_decode_drops per frame."""
from __future__ import annotations

import json

import msgpack
import numpy as np
import pytest

import sdk_test_paths  # noqa: F401
import test_client_cmd_rejects as cl
from dropbear_wbc.sdk import transport as T
from dropbear_wbc.sdk.types import CmdDecodeDrops, LowCmd, LowState
from dropbear_wbc.teleop.recorder import OPTIONAL_COLUMNS, SessionRecorder

COL = "observation.cmd_decode_drops"


def bad_crc():
    d = msgpack.unpackb(LowCmd(tick=1, stamp_ns=1).to_bytes(), raw=False)
    d["crc"] ^= 1
    return msgpack.packb(d, use_bin_type=True)


def run(tmp_path, monkeypatch, mode="drops", clock="sim"):
    """In-memory robot; counts come from the real subscriber decoder and are sent as encoded LowStates."""
    robot_sub = T.ChannelSubscriber(T.LOWCMD, LowCmd)
    robot_sub.crc_errors = 1                  # baseline from before this client connected
    events = {
        15: [bad_crc()],                      # before recording
        75: [bad_crc(), bad_crc()],           # between sim control steps
        105: [b"\xc1", b"\xc1", b"\xc1"],
        125: [bad_crc()],
    }
    seen = {}
    orig = cl.World.Read

    def read(self, timeout=0.0):
        st = orig(self, timeout)
        if st is None:
            return None
        for payload in events.get(int(self.tick), []):
            assert robot_sub._decode(payload) is None
        d = robot_sub.decode_drops()
        if mode == "zero":
            d = CmdDecodeDrops()
        elif mode == "restart" and self.tick >= 140:
            d = CmdDecodeDrops(0, 1)
        if self.home:
            d = CmdDecodeDrops(d.crc_errors + 4, d.decode_errors)
        if mode == "legacy" or (mode == "mixed" and 90 <= self.tick < 110):
            d = None
        st.cmd_decode_drops = d
        st = LowState.from_bytes(st.to_bytes())
        seen[int(self.tick)] = d
        return st

    with monkeypatch.context() as m:
        m.setattr(cl.World, "Read", read)
        _, w, rc, s, rec = cl.run_teleop(tmp_path, m, clock=clock)
    return w, rc, s, rec, seen


def columns(rec):
    with np.load(rec / "extras/episode_000000.npz", allow_pickle=False) as z:
        assert "observation__cmd_decode_drops" in z.files
        return {k.replace("__", "."): z[k].copy() for k in z.files if k not in ("state_names", "arm_motor_names")}


def expected(seen, ticks):
    out = []
    for t in ticks:
        d = seen[int(t)]
        out.append(np.nan if d is None else float(d.crc_errors + d.decode_errors))
    return np.array(out)


@cl.needs_cal
@pytest.mark.parametrize("clock", ["sim", "wall"])
def test_teleop_records_each_frames_decode_drops(tmp_path, monkeypatch, clock):
    _, rc, s, rec, seen = run(tmp_path, monkeypatch, clock=clock)
    assert rc == 0, s.get("traceback")
    a = columns(rec)
    ticks = a["time.tick"].reshape(-1).astype(int)
    v = a[COL].reshape(-1)
    assert a[COL].shape == (len(ticks), 1) and len(ticks) > 4
    np.testing.assert_array_equal(v, expected(seen, ticks))
    assert {2.0, 4.0, 7.0} <= set(v.tolist())
    np.testing.assert_array_equal(a["observation.cmd_rejects"].reshape(-1),
                                  [4.0 if t < 85 else 6.0 for t in ticks])
    features = json.loads((rec / "meta/info.json").read_text())["features"]
    assert features[COL]["shape"] == [1]
    assert features[COL]["dtype"] == "float64"
    meta = json.loads((rec / "meta/teleop_session.json").read_text())
    assert meta["cmd_decode_drops"] == s["cmd_decode_drops"]
    assert (s["cmd_decode_drops"]["crc_errors"], s["cmd_decode_drops"]["decode_errors"]) == (9, 3)
    assert 12.0 not in v.tolist()             # HOME drops are only in the final metadata
    pq_path = rec / "data/chunk-000/episode_000000.parquet"
    if pq_path.exists():
        import pyarrow.parquet as pq

        np.testing.assert_array_equal(np.array(pq.read_table(pq_path).column(COL).to_pylist(), dtype=float), v)


@cl.needs_cal
@pytest.mark.parametrize("mode", ["legacy", "mixed", "zero", "restart"])
def test_teleop_missing_zero_and_restarted_decode_drops(tmp_path, monkeypatch, mode):
    _, rc, s, rec, seen = run(tmp_path, monkeypatch, mode=mode)
    assert rc == 0, s.get("traceback")
    a = columns(rec)
    ticks = a["time.tick"].reshape(-1).astype(int)
    v = a[COL].reshape(-1)
    np.testing.assert_array_equal(v, expected(seen, ticks))
    assert np.isfinite(a["observation.cmd_rejects"]).all()   # the two blocks are independent
    if mode == "legacy":
        assert np.isnan(v).all() and not s["cmd_decode_drops"]["supported"]
    elif mode == "mixed":
        assert np.isnan(v).any() and np.isfinite(v).any()
        # A drop that happened during the gap is still visible when the counter is reported again.
        gap = int(np.flatnonzero(np.isnan(v))[0])
        assert gap > 0
        after = int(np.flatnonzero(np.isfinite(v[gap:]))[0]) + gap
        assert v[gap - 1] == 4.0 and v[after] == 7.0
    elif mode == "zero":
        assert np.all(v == 0.0)
    else:
        assert v[0] == 2.0 and v[-1] == 1.0
        assert 8.0 in v.tolist()
        assert s["cmd_decode_drops"]["resets"] == 1


@cl.needs_cal
def test_decode_drop_telemetry_does_not_change_commands(tmp_path, monkeypatch):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    wa, rca, _, ra, _ = run(a, monkeypatch, mode="drops")
    wb, rcb, _, rb, _ = run(b, monkeypatch, mode="legacy")
    assert rca == rcb == 0
    assert np.isfinite(columns(ra)[COL]).all()
    assert np.isnan(columns(rb)[COL]).all()
    assert len(wa.sent) == len(wb.sent) > 0
    for x, y in zip(wa.sent, wb.sent):
        assert x.tick == y.tick
        for f in ("q", "dq", "tau", "kp", "kd"):
            np.testing.assert_array_equal(getattr(x.motor, f), getattr(y.motor, f))


def make_recorder(root):
    rec = SessionRecorder(root, fps=50.0, task="t")
    values = [0.0, float(2 * 0xFFFFFFFF), None]
    for i, v in enumerate(values):
        row = cl._row(i)
        for name in ("observation.cmd_rejects", COL):
            row.pop(name, None)
        row["observation.cmd_rejects"] = 5
        if v is not None:
            row[COL] = v
        rec.add(**row)
    return rec, np.array([0.0, float(2 * 0xFFFFFFFF), np.nan])


def test_recorder_decode_drops_preserve_zero_large_and_unknown(tmp_path):
    rec, want = make_recorder(tmp_path / "s")
    rec.close({})
    a = columns(tmp_path / "s")
    assert a[COL].dtype == np.float64
    np.testing.assert_array_equal(a[COL].reshape(-1), want)
    np.testing.assert_array_equal(a["observation.cmd_rejects"].reshape(-1), [5.0, 5.0, 5.0])
    assert COL in OPTIONAL_COLUMNS
