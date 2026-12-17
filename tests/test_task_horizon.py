import json
import math

import numpy as np
import pytest

from tools import task_horizon as th


def _summary(clips, budget_ms=20.0):
    return {"timing": {"ms_per_policy_step": {"budget": budget_ms}}, "per_clip": clips,
            "checkpoint": "x/model_1.pt", "actuator_profile": "hw_final", "library": {"name": "lib"}}


def _synthetic(h=8.0, slope=-2.0, n=200, seed=1):
    """Clips whose fall point follows a logistic in log2(length) with a known 50 % crossing h."""
    rng = np.random.default_rng(seed)
    clips = {}
    for k in range(n):
        sec = float(2 ** rng.uniform(0.0, 5.0))  # 1-32 s
        frames = int(round(sec / 0.02))
        p = 1.0 / (1.0 + math.exp(-slope * (math.log2(frames * 0.02) - math.log2(h))))
        ok = rng.random() < p
        clips[f"c{k:03d}"] = {"frames": frames, "falls": 0 if ok else 1,
                              "first_fall_episode_step": None if ok else int(frames * p)}
    return clips


def test_rows_progress_and_success():
    rows, dt, _ = th.clip_rows(_summary({
        "a": {"frames": 500, "falls": 0, "first_fall_episode_step": None},
        "b": {"frames": 500, "falls": 3, "first_fall_episode_step": 125},
        "c": {"frames": 0, "falls": 0},
    }))
    assert dt == pytest.approx(0.02)
    assert [r["clip"] for r in rows] == ["a", "b"]
    assert rows[0]["progress"] == 1.0 and rows[0]["success"] == 1.0
    assert rows[1]["progress"] == pytest.approx(0.25) and rows[1]["success"] == 0.0
    assert rows[1]["seconds"] == pytest.approx(10.0)


def test_dt_default_and_override():
    s = {"per_clip": {"a": {"frames": 100, "falls": 0}}}
    assert th.clip_rows(s)[1] == th.DEFAULT_DT
    assert th.clip_rows(s, dt=0.01)[0][0]["seconds"] == pytest.approx(1.0)


def test_no_per_clip_raises():
    with pytest.raises(ValueError):
        th.clip_rows({"falls_total": 0})


def test_fit_recovers_known_horizon():
    rep = th.report(_summary(_synthetic(h=8.0)), n_boot=200)
    e = rep["success"]
    assert e["horizon_s"] == pytest.approx(8.0, rel=0.35)
    assert e["b_per_doubling"] < 0
    lo, hi = e["ci90_s"]
    assert lo < e["horizon_s"] < hi
    # partial progress on failed clips counts, so the progress horizon is never shorter than the success one
    assert rep["progress"]["horizon_s"] >= e["horizon_s"]


def test_fall_in_a_later_loop_still_counts_as_through():
    s = {"per_clip": {"short": {"frames": 100, "falls": 2, "first_fall_episode_step": 250},
                      "edge": {"frames": 100, "falls": 1, "first_fall_episode_step": 100}}}
    rows, _, _ = th.clip_rows(s)
    by = {r["clip"]: r for r in rows}
    assert by["short"]["success"] == 1.0 and by["short"]["progress"] == 1.0
    assert by["edge"]["success"] == 0.0  # last frame of the first pass is still the first pass


def test_all_success_has_no_horizon():
    clips = {f"c{i}": {"frames": 100 * (i + 1), "falls": 0} for i in range(5)}
    e = th.report(_summary(clips), n_boot=10)["success"]
    assert e["horizon_s"] is None and "above the longest clip" in e["reason"]


def test_easier_when_longer_is_refused():
    # long clips succeed, short ones fall: positive slope, no horizon is claimed
    clips = {}
    for i in range(20):
        frames = 100 * (i + 1)
        long = i >= 10
        clips[f"c{i}"] = {"frames": frames, "falls": 0 if long else 1,
                          "first_fall_episode_step": None if long else 10}
    e = th.report(_summary(clips), n_boot=10)["success"]
    assert e["horizon_s"] is None and "not harder" in e["reason"]


def test_cli_writes_json(tmp_path, capsys):
    p = tmp_path / "play.json"
    p.write_text(json.dumps(_summary(_synthetic(n=60))), encoding="utf-8")
    out = tmp_path / "h.json"
    assert th.main([str(p), "--boot", "50", "--json", str(out)]) == 0
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert len(rep["clips"]) == 60 and "progress" in rep
    assert "progress horizon" in capsys.readouterr().out


def test_clips_longer_than_the_run_are_skipped_unless_they_fell():
    s = _summary({
        "short": {"frames": 200, "falls": 0},
        "long_ok": {"frames": 900, "falls": 0},  # never reached its end in a 500-step run: no outcome
        "long_fell": {"frames": 900, "falls": 1, "first_fall_episode_step": 300},  # a fall inside the run counts
    })
    s["timing"]["sim_s"] = 10.0  # 500 policy steps at 20 ms
    rows, _, skipped = th.clip_rows(s)
    assert [r["clip"] for r in rows] == ["long_fell", "short"] and skipped == ["long_ok"]
    assert th.report(s, n_boot=10)["skipped"] == ["long_ok"]


def test_run_too_short_for_every_clip_raises():
    s = _summary({"a": {"frames": 900, "falls": 0}})
    s["timing"]["sim_s"] = 2.0
    with pytest.raises(ValueError, match="raise --steps"):
        th.clip_rows(s)
