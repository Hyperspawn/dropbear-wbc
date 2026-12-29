"""Item 522: teleop and the low-level example display LowState.cmd_rejects; teleop records the count."""
from __future__ import annotations

import importlib.util
import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest

import sdk_test_paths  # noqa: F401
import test_teleop_loopback as loop
from dropbear_wbc.kinematics.semantic import DEFAULT_CALIBRATION
from dropbear_wbc.sdk import cmd_rejects as cr
from dropbear_wbc.sdk import motors
from dropbear_wbc.sdk import signals
from dropbear_wbc.sdk import transport as T
from dropbear_wbc.sdk.types import CmdRejectReason as R, CmdRejects, LowState, MotorStateBlock
from dropbear_wbc.teleop.recorder import EXTRA_COLUMNS, SessionRecorder

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "scripts/examples/dropbear_low_level_example.py"
needs_cal = pytest.mark.skipif(not DEFAULT_CALIBRATION.exists(), reason="no semantic calibration JSON")


def state(count=None, tick=0, reason=R.KP_OVER_FIELD):
    st = LowState(tick=tick, stamp_ns=0)
    st.motor = MotorStateBlock.zeros(motors.NUM_MOTORS)
    st.motor.q[:] = np.asarray(motors.DEFAULT_POS, np.float32)
    if count is not None:
        st.cmd_rejects = CmdRejects(count, int(reason), tick) if count else CmdRejects()
    return st


def load_example():
    spec = importlib.util.spec_from_file_location("ll_example_522", EXAMPLE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class World:
    """Deterministic in-memory robot for tools/teleop_arm.py. Each read advances 5 ticks (one 20 ms control period
    is 10 ticks), so some states arrive between control steps. Uses the real LowState wire encoding."""

    def __init__(self, mode="rejects"):
        self.mode = mode
        self.tick = 0
        self.reads = 0
        self.sent = []
        self.seen = {}
        self.home = False
        self.home_reads = 0
        self.count = 3
        self.reason = R.KP_OVER_FIELD
        self.stats = {}

    # subscriber + publisher share this object
    def __call__(self, *a, **k):
        return self

    def Init(self, *a, **k):
        pass

    def Close(self):
        pass

    def Write(self, cmd):
        self.sent.append(cmd)
        return True

    def Read(self, timeout=0.0):
        self.reads += 1
        if self.reads == 1:
            if self.mode == "none":
                return None
        else:
            self.tick += 5
        if self.mode == "lose" and self.tick >= 150:
            raise TimeoutError("test state loss")
        # starting count is a baseline from an earlier client
        if self.tick == 15:                 # move-in, between control steps
            self.count += 1
        if self.tick == 85:                 # teleop
            self.count += 2
            self.reason = R.KD_OVER_FIELD
        if self.home:
            self.home_reads += 1
            if self.home_reads == 1:        # first HOME frame is below last_tick + decim
                self.count += 4
                self.reason = R.NON_FINITE
        if self.mode == "restart" and self.tick >= 100 and not getattr(self, "restarted", False):
            self.restarted = True
            self.count = 1
            self.reason = R.SHAPE
        count = None if self.mode == "legacy" else self.count
        if self.mode == "mixed" and 100 <= self.tick < 110:
            count = None
        st = state(count, self.tick, self.reason)
        data = st.to_bytes()
        st = LowState.from_bytes(data)
        self.seen[self.tick] = count
        return st


class Clock:
    def __init__(self):
        self.t = 100.0

    def perf_counter(self):
        return self.t

    def perf_counter_ns(self):
        return int(self.t * 1e9)

    def sleep(self, s):
        self.t += max(0.0, s)

    def __getattr__(self, name):
        import time
        return getattr(time, name)


def run_teleop(tmp_path, monkeypatch, mode="rejects", clock="sim"):
    tool = loop._load_tool()
    w = World(mode)
    c = Clock()
    monkeypatch.setattr(tool, "time", c)
    monkeypatch.setattr(tool, "ChannelSubscriber", w)
    monkeypatch.setattr(tool, "ChannelPublisher", w)
    monkeypatch.setattr(tool, "install_stop_handler", lambda *a, **k: None)

    def damp(pub, cmd):
        pub.Write(cmd)
        return 1

    monkeypatch.setattr(tool, "write_damping_burst", damp)
    orig_print = print

    def track_print(*a, **k):
        if a and isinstance(a[0], str) and a[0].startswith("[teleop] HOME:"):
            w.home = True
        orig_print(*a, **k)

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
    rec, sp = tmp_path / "session", tmp_path / "summary.json"
    rc = tool.main(["--device", "scripted", "--scripted-kind", "hold", "--clock", clock, "--duration", "0.3",
                    "--ramp-s", "0.1", "--move-in-s", "0.08", "--settle-s", "0.04", "--home-s", "0.1",
                    "--gravity-ff", "off", "--state-timeout-s", "0.2", "--record", str(rec),
                    "--summary", str(sp)])
    return tool, w, rc, json.loads(sp.read_text()), rec


@needs_cal
@pytest.mark.parametrize("clock", ["sim", "wall"])
def test_teleop_warns_and_records_counts(tmp_path, monkeypatch, capsys, clock):
    _, w, rc, s, rec = run_teleop(tmp_path, monkeypatch, clock=clock)
    assert rc == 0, s.get("traceback")
    out = capsys.readouterr().out
    info = s["cmd_rejects"]
    assert info["supported"] and info["present"]
    assert (info["initial"], info["observed"], info["count"], info["resets"]) == (3, 7, 10, 0)
    assert info["last_reason_name"] == "non_finite"
    warnings = [line for line in out.splitlines() if "[teleop] WARNING: robot side rejected" in line]
    assert len(warnings) == 3
    assert "kp_over_field" in warnings[0] and "kd_over_field" in warnings[1] and "non_finite" in warnings[2]
    assert "[teleop] cmd_rejects: total 10, 7 new since connection" in out
    with np.load(rec / "extras/episode_000000.npz", allow_pickle=False) as z:
        ticks = z["time__tick"].reshape(-1).astype(int)
        counts = z["observation__cmd_rejects"].reshape(-1)
    assert len(ticks) > 0
    assert counts.tolist() == [float(w.seen[int(t)]) for t in ticks]
    assert set(counts.tolist()) >= {4.0, 6.0}
    assert 10.0 not in counts.tolist()       # HOME is not recorded frame by frame
    meta = json.loads((rec / "meta/teleop_session.json").read_text())
    assert meta["cmd_rejects"] == info
    features = json.loads((rec / "meta/info.json").read_text())["features"]
    assert features["observation.cmd_rejects"]["shape"] == [1]
    pq_path = rec / "data/chunk-000/episode_000000.parquet"
    if pq_path.exists():
        import pyarrow.parquet as pq
        assert pq.read_table(pq_path).column("observation.cmd_rejects").to_pylist() == counts.tolist()
    assert np.all(w.sent[-1].motor.kp == 0.0)  # normal damping exit


@needs_cal
@pytest.mark.parametrize("mode", ["legacy", "mixed", "restart"])
def test_teleop_legacy_missing_and_restarted_counts(tmp_path, monkeypatch, capsys, mode):
    _, w, rc, s, rec = run_teleop(tmp_path, monkeypatch, mode=mode)
    assert rc == 0, s.get("traceback")
    info = s["cmd_rejects"]
    with np.load(rec / "extras/episode_000000.npz", allow_pickle=False) as z:
        ticks = z["time__tick"].reshape(-1).astype(int)
        counts = z["observation__cmd_rejects"].reshape(-1)
    expected = np.array([np.nan if w.seen[int(t)] is None else float(w.seen[int(t)]) for t in ticks])
    np.testing.assert_array_equal(counts, expected)
    if mode == "legacy":
        assert info["supported"] is False and info["count"] is None
        assert np.isnan(counts).all()
        out = capsys.readouterr().out
        assert "robot side rejected" not in out and "not reported by the robot side" in out
    elif mode == "mixed":
        assert np.isnan(counts).any() and np.isfinite(counts).any()
        assert info["observed"] == 7 and info["present"]
    else:
        assert info["resets"] == 1
        assert (info["initial"], info["observed"], info["count"]) == (3, 8, 5)


@needs_cal
def test_teleop_summary_keeps_counts_after_failure(tmp_path, monkeypatch, capsys):
    _, w, rc, s, _ = run_teleop(tmp_path, monkeypatch, mode="lose")
    assert rc == 1 and s["status"] == "failed"
    assert s["cmd_rejects"]["count"] == 6 and s["cmd_rejects"]["observed"] == 3
    assert s["abort_damping_sent"] is True
    assert "cmd_rejects: total 6" in capsys.readouterr().out


@needs_cal
def test_teleop_no_initial_state(tmp_path, monkeypatch):
    _, w, rc, s, _ = run_teleop(tmp_path, monkeypatch, mode="none")
    assert rc == 1 and not w.sent
    assert s["cmd_rejects"]["supported"] is False


@needs_cal
def test_teleop_commands_do_not_depend_on_rejection_telemetry(tmp_path, monkeypatch):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    _, wa, rca, _, _ = run_teleop(a, monkeypatch, mode="rejects")
    _, wb, rcb, _, _ = run_teleop(b, monkeypatch, mode="legacy")
    assert rca == rcb == 0
    assert len(wa.sent) == len(wb.sent)
    for x, y in zip(wa.sent, wb.sent):
        assert x.tick == y.tick
        for f in ("q", "dq", "tau", "kp", "kd"):
            np.testing.assert_array_equal(getattr(x.motor, f), getattr(y.motor, f))


def _row(i, **extra):
    row = {"observation.state": np.zeros(10), "action": np.zeros(10), "timestamp": i / 50.0}
    for name, (width, _) in EXTRA_COLUMNS.items():
        if name != "observation.cmd_rejects":
            row[name] = np.zeros(width)
    row.update(extra)
    return row


def test_recorder_optional_column_preserves_zero_and_unknown(tmp_path):
    rec = SessionRecorder(tmp_path / "s", fps=50.0, task="t")
    rec.add(**_row(0, **{"observation.cmd_rejects": 0}))
    rec.add(**_row(1, **{"observation.cmd_rejects": 0xFFFFFFFF}))
    rec.add(**_row(2))
    rec.close({})
    with np.load(tmp_path / "s/extras/episode_000000.npz", allow_pickle=False) as z:
        v = z["observation__cmd_rejects"].reshape(-1)
    assert v[:2].tolist() == [0.0, float(0xFFFFFFFF)] and np.isnan(v[2])


def test_example_handler_deduplicates_and_tracks_restart(capsys):
    ex = load_example()
    c = ex.Custom(1.0)
    seq = [state(2, 1), state(2, 2), state(5, 3, R.KD_OVER_FIELD), state(None, 4),
           state(5, 5, R.KD_OVER_FIELD), state(0, 6), state(1, 7, R.NON_FINITE)]
    for st in seq:
        c.LowStateHandler(LowState.from_bytes(st.to_bytes()))
        assert c.low_state.tick == st.tick
    info = c.reject_display.summary()
    assert (info["initial"], info["observed"], info["count"], info["resets"]) == (2, 4, 1, 1)
    assert info["last_reason_name"] == "non_finite" and info["last_cmd_tick"] == 7
    out = capsys.readouterr()
    assert out.out == ""
    assert out.err.count("[example] WARNING: robot side rejected") == 2


def test_display_rate_limit_keeps_every_count(monkeypatch, capsys):
    c = Clock()
    monkeypatch.setattr(cr, "time", c)
    d = cr.CmdRejectDisplay("test")
    d.update(state(0))
    for t in range(1, 21):
        c.sleep(0.01)
        d.update(state(t, t))
    assert capsys.readouterr().out.count("WARNING") == 5
    c.sleep(1.0)
    d.update(state(21, 21))
    assert capsys.readouterr().out.count("WARNING") == 1
    assert d.summary()["observed"] == 21


@pytest.mark.parametrize("mode", ["rejects", "legacy", "timeout"])
def test_example_main_reports_counts_in_summary(tmp_path, monkeypatch, capsys, mode):
    holder = {}

    class Sub:
        stats = {}

        def __init__(self, *a, **k):
            pass

        def Init(self, handler, *a, **k):
            holder["handler"] = handler
            if mode == "legacy":
                handler(state(None, 1))
            elif mode == "rejects":
                handler(state(1, 1))

        def Close(self):
            pass

    class Pub:
        stats = {}

        def __init__(self, *a, **k):
            self.n = 0

        def Write(self, cmd):
            self.n += 1
            if mode == "rejects" and self.n <= 2:
                holder["handler"](state(4, 2, R.KD_OVER_FIELD))
            return True

        def Init(self):
            pass

        def Close(self):
            pass

    monkeypatch.setattr(T, "ChannelFactoryInitialize", lambda *a, **k: None)
    monkeypatch.setattr(T, "ChannelSubscriber", Sub)
    monkeypatch.setattr(T, "ChannelPublisher", Pub)
    monkeypatch.setattr(signals, "install_stop_handler", lambda *a, **k: None)
    monkeypatch.setattr(signals, "write_damping_burst", lambda pub, cmd: (pub.Write(cmd), 1)[1])
    sp = tmp_path / "example.json"
    monkeypatch.setattr(sys, "argv", [str(EXAMPLE), "--duration", "0.004", "--connect-timeout-s", "0.01",
                                      "--summary", str(sp)])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(EXAMPLE), run_name="__main__")
    s = json.loads(sp.read_text())
    out = capsys.readouterr()
    printed = [json.loads(line) for line in out.out.splitlines() if line.startswith("{")]
    assert printed[-1] == s
    if mode == "rejects":
        assert exc.value.code == 0
        assert s["cmd_rejects"]["initial"] == 1 and s["cmd_rejects"]["count"] == 4
        assert s["cmd_rejects"]["observed"] == 3 and s["cmd_rejects"]["last_reason_name"] == "kd_over_field"
        assert out.err.count("[example] WARNING: robot side rejected") == 1
    else:
        assert s["cmd_rejects"]["supported"] is False and s["cmd_rejects"]["count"] is None
        assert exc.value.code == (1 if mode == "timeout" else 0)
