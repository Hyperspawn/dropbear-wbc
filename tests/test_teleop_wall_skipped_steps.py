"""Item 530: wall-clock teleop counts missed control periods in time.skipped_steps and stays on the period grid
(no catch-up burst), so --split-on-skipped-steps also works on --clock wall recordings."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import sdk_test_paths  # noqa: F401
import test_client_cmd_rejects as cl
from dropbear_wbc.deploy.rt import WallSchedule
from dropbear_wbc.teleop import dataset as ds

P = 0.02
ROOT = Path(__file__).resolve().parents[1]


def sched():
    now = [0.0]
    s = WallSchedule(P, t0=0.0, clock=lambda: now[0], sleep=lambda dt: now.__setitem__(0, now[0] + dt))
    return s, now


def test_on_time_steps_skip_nothing():
    s, now = sched()
    for k in range(5):
        s.wait()
        assert s.last_skip == 0 and now[0] == pytest.approx(k * P)
    assert s.skipped_slots == 0


@pytest.mark.parametrize("late_periods, skips", [(1.0, 1), (1.2, 1), (3.0, 3), (3.7, 3), (10.5, 10)])
def test_late_wake_counts_whole_missed_periods_and_regrids(late_periods, skips):
    s, now = sched()
    s.wait()                                  # slot 0
    now[0] = P + late_periods * P + 1e-9      # slot 1 is due at P; wake late_periods later
    s.wait()
    assert s.last_skip == skips and s.skipped_slots == skips
    assert s.next == pytest.approx((skips + 2) * P)   # still on the grid, the next slot is in the future
    s.wait()                                  # sleeps to that slot: one command, no back-to-back catch-up
    assert s.last_skip == 0 and now[0] == pytest.approx((skips + 2) * P)


@pytest.mark.parametrize("jitter", [0.0, 0.1, 0.5, 0.99])
def test_jitter_under_one_period_skips_nothing(jitter):
    s, now = sched()
    s.wait()
    now[0] = P + jitter * P
    s.wait()
    assert s.last_skip == 0 and s.skipped_slots == 0
    assert s.next == pytest.approx(2 * P)


def test_last_skip_resets_after_a_late_step():
    s, now = sched()
    s.wait()
    now[0] = P + 2.5 * P
    s.wait()
    assert s.last_skip == 2
    s.wait()
    assert s.last_skip == 0 and s.skipped_slots == 2


class StallWorld(cl.World):
    """cl.World whose clock jumps while the stall_at-th LowCmd is written (the loop stalls inside a step)."""

    def __init__(self, clock, stall_at, stall_s):
        super().__init__("rejects")
        self.clock, self.stall_at, self.stall_s, self.t_send = clock, stall_at, stall_s, []

    def Write(self, cmd):
        self.t_send.append(self.clock.t)
        if len(self.t_send) == self.stall_at:
            self.clock.t += self.stall_s
        return super().Write(cmd)


def run_wall(tmp_path, monkeypatch, stall_periods, clock="wall", stall_at=12):
    tool = cl.loop._load_tool()
    c = cl.Clock()
    w = StallWorld(c, stall_at, stall_periods * P)
    monkeypatch.setattr(tool, "time", c)
    monkeypatch.setattr(tool, "ChannelSubscriber", w)
    monkeypatch.setattr(tool, "ChannelPublisher", w)
    monkeypatch.setattr(tool, "install_stop_handler", lambda *a, **k: None)
    monkeypatch.setattr(tool, "write_damping_burst", lambda pub, cmd: (pub.Write(cmd), 1)[1])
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
    rc = tool.main(["--device", "scripted", "--scripted-kind", "hold", "--clock", clock, "--duration", "0.5",
                    "--ramp-s", "0.1", "--move-in-s", "0.08", "--settle-s", "0.04", "--home-s", "0.1",
                    "--gravity-ff", "off", "--state-timeout-s", "0.5", "--record", str(rec), "--summary", str(sp)])
    s = json.loads(sp.read_text())
    assert rc == 0, s.get("traceback")
    with np.load(rec / "extras/episode_000000.npz", allow_pickle=False) as z:
        skipped = z["time__skipped_steps"].reshape(-1)
    return w, s, rec, skipped


@cl.needs_cal
def test_wall_clock_without_stall_records_no_skips(tmp_path, monkeypatch):
    w, s, rec, skipped = run_wall(tmp_path, monkeypatch, 0.0)
    assert len(skipped) > 10 and not skipped.any() and s["overrun_steps"] == 0
    assert ds.load_teleop_segments(rec, split_on_skipped_steps=True).segments == [(0, len(skipped))]


@cl.needs_cal
@pytest.mark.parametrize("stall_periods, skips", [(0.9, 0), (1.5, 0), (2.5, 1), (3.5, 2), (10.5, 9)])
def test_wall_clock_stall_is_counted_not_burst(tmp_path, monkeypatch, stall_periods, skips):
    w, s, rec, skipped = run_wall(tmp_path, monkeypatch, stall_periods)
    assert int(skipped.sum()) == skips and int((skipped > 0).sum()) == int(skips > 0)
    assert s["overrun_steps"] == int(skips > 0)
    t = np.asarray(w.t_send)
    after = t[12:] - t[12]
    # one command at the end of the stall (the old loop sent skips + 1 there back-to-back), then the period grid
    assert np.all(np.diff(t[12:20]) > 1e-9)
    grid = t[13:20] - t[0]
    np.testing.assert_allclose(grid / P, np.round(grid / P), atol=1e-6)


@cl.needs_cal
def test_wall_clock_stall_splits_training_segments(tmp_path, monkeypatch):
    w, s, rec, skipped = run_wall(tmp_path, monkeypatch, 3.5)
    n = len(skipped)
    k = int(np.flatnonzero(skipped)[0])
    assert skipped[k] == 2 and 0 < k < n
    assert ds.load_teleop_segments(rec).segments == [(0, n)]
    r = ds.load_teleop_segments(rec, split_on_skipped_steps=True)
    assert r.segments == [(0, k), (k, n)]
    assert r.summary()["timing_splits"]["skipped_steps_total"] == 2
    out = subprocess.run([sys.executable, str(ROOT / "tools/filter_teleop_dataset.py"), str(rec),
                          "--split-on-skipped-steps"], capture_output=True, text=True, timeout=60, cwd=tmp_path)
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout)["sessions"][0]["segments"] == [[0, k], [k, n]]


@cl.needs_cal
def test_sim_clock_ignores_wall_stalls(tmp_path, monkeypatch):
    """--clock sim counts missed ticks, not wall time: the same wall stall records no skipped steps."""
    w, s, rec, skipped = run_wall(tmp_path, monkeypatch, 3.5, clock="sim")
    assert not skipped.any() and s["overrun_steps"] == 0
