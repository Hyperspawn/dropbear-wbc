"""Item 526: optional splitting of teleop training segments at missed control periods."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import sdk_test_paths  # noqa: F401
from dropbear_wbc.teleop import dataset as ds
from dropbear_wbc.teleop.recorder import EXTRA_COLUMNS, SessionRecorder

SKIP = "time.skipped_steps"
DROPS = "observation.cmd_decode_drops"
ROOT = Path(__file__).resolve().parents[1]


def frames(n=40, skips=None):
    skips = {10: 2, 11: 1, 25: 3} if skips is None else skips
    skipped = np.zeros(n)
    for i, v in skips.items():
        skipped[i] = v
    ticks = np.arange(n) + np.cumsum(skipped)
    return {
        "timestamp": (ticks / 50.0)[:, None],
        "observation.state": np.arange(n * 10, dtype=np.float64).reshape(n, 10),
        "action": -np.arange(n * 10, dtype=np.float64).reshape(n, 10),
        "time.sim_s": (ticks / 50.0)[:, None],
        SKIP: skipped[:, None],
        DROPS: np.zeros((n, 1)),
        "observation.cmd_rejects": np.zeros((n, 1)),
    }


def record(root, a):
    rec = SessionRecorder(root, fps=50.0, task="t")
    for k in range(len(a["timestamp"])):
        row = {name: np.zeros(w) for name, (w, _) in EXTRA_COLUMNS.items()}
        row.update({name: v[k] for name, v in a.items()})
        rec.add(**row)
    rec.close({})
    return root


def test_split_keeps_every_frame_and_separates_each_missed_period():
    a = frames()
    original = {k: v.copy() for k, v in a.items()}
    r = ds.filter_teleop_frames(a, split_on_skipped_steps=True)
    assert r.segments == [(0, 10), (10, 11), (11, 25), (25, 40)]
    assert r.keep.all() and not r.enabled
    assert r.counts["kept_frames"] == 40 and r.counts["kept_segments"] == 4
    timing = r.summary()["timing_splits"]
    assert timing["boundaries"] == [10, 11, 25] and timing["splits"] == [10, 11, 25]
    assert timing["skipped_steps_total"] == 6
    for seg, (s, e) in zip(r.segment_arrays(), r.segments):
        np.testing.assert_allclose(np.diff(seg["time.sim_s"].reshape(-1)), 0.02, atol=1e-12)
        np.testing.assert_array_equal(seg["action"], a["action"][s:e])
    for k in a:
        np.testing.assert_array_equal(a[k], original[k])


def test_default_and_explicit_false_do_not_split():
    a = frames()
    for options in ({}, {"split_on_skipped_steps": False}):
        r = ds.filter_teleop_frames(a, **options)
        assert r.segments == [(0, 40)] and r.keep.all()
        assert "timing_splits" not in r.summary()
        f = ds.filter_teleop_frames(a, enabled=True, **options)
        assert f.segments == [(0, 40)] and "timing_splits" not in f.summary()
    a[SKIP][3] = np.nan
    assert ds.filter_teleop_frames(a).segments == [(0, 40)]
    del a[SKIP]
    assert ds.filter_teleop_frames(a).segments == [(0, 40)]


def test_first_frame_repeated_counts_and_last_frame():
    a = frames(n=12, skips={0: 4, 3: 2, 6: 2, 11: 1})
    raw = {k.replace(".", "__"): v.reshape(-1) if k == SKIP else v for k, v in a.items()}
    r = ds.filter_teleop_frames(raw, split_on_skipped_steps=True)
    assert r.segments == [(0, 3), (3, 6), (6, 11), (11, 12)]
    assert r.summary()["timing_splits"]["skipped_steps_total"] == 9


@pytest.mark.parametrize("change, skips, expected", [
    (10, {10: 2, 25: 1}, [(0, 9), (14, 25), (25, 40)]),       # window excludes the discontinuity
    (14, {14: 1, 18: 2, 30: 1}, [(0, 13), (18, 30), (30, 40)]),  # boundary at the end of the window
    (5, {11: 1, 20: 1}, [(0, 4), (9, 11), (11, 20), (20, 40)]),
])
def test_combines_with_command_error_filter(change, skips, expected):
    a = frames(skips=skips)
    a[DROPS][change:] = 1
    r = ds.filter_teleop_frames(a, enabled=True, split_on_skipped_steps=True)
    base = ds.filter_teleop_frames(a, enabled=True)
    assert r.segments == expected
    assert r.enabled and r.changes[DROPS] == [change]
    np.testing.assert_array_equal(r.keep, base.keep)


def test_minimum_length_applies_after_splitting():
    a = frames()                              # [0, 10), [10, 11), [11, 25), [25, 40)
    r = ds.filter_teleop_frames(a, split_on_skipped_steps=True, min_length=12)
    assert r.segments == [(11, 25), (25, 40)]
    assert np.flatnonzero(~r.keep).tolist() == list(range(11))
    assert r.counts["short_segment_frames"] == 11 and r.counts["excluded_frames"] == 11
    assert r.counts["kept_frames"] == 29 and r.counts["kept_fraction"] == pytest.approx(29 / 40)

    a[DROPS][32:] = 1                         # excludes 31..35
    f = ds.filter_teleop_frames(a, enabled=True, split_on_skipped_steps=True, min_length=10)
    assert f.segments == [(0, 10), (11, 25)]
    assert f.counts["short_segment_frames"] == 1 + 6 + 4
    assert f.counts["settings"]["min_length"] == 10

    none = ds.filter_teleop_frames(a, split_on_skipped_steps=True, min_length=41)
    assert none.segments == [] and not none.keep.any()


@pytest.mark.parametrize("bad", [np.nan, np.inf, -1.0, 0.5, [0.0, 0.0]])
def test_unknown_or_invalid_timing_is_rejected_when_splitting(bad):
    a = frames()
    if isinstance(bad, list):
        a[SKIP] = np.zeros((40, 2))
    else:
        a[SKIP][5] = bad
    with pytest.raises(ValueError, match="time.skipped_steps"):
        ds.filter_teleop_frames(a, split_on_skipped_steps=True)


def test_missing_timing_and_empty_or_continuous_recordings():
    a = frames(skips={})
    assert ds.filter_teleop_frames(a, split_on_skipped_steps=True).segments == [(0, 40)]
    del a[SKIP]
    with pytest.raises(ValueError, match="time.skipped_steps"):
        ds.filter_teleop_frames(a, split_on_skipped_steps=True)
    for empty in ({}, frames(n=0, skips={})):
        r = ds.filter_teleop_frames(empty, split_on_skipped_steps=True)
        assert r.segments == [] and r.counts["frames"] == 0
    with pytest.raises(ValueError, match="min_length"):
        ds.filter_teleop_frames(frames(), split_on_skipped_steps=True, min_length=0)
    a = frames()
    a["action"] = a["action"][:-1]
    with pytest.raises(ValueError, match="action"):
        ds.filter_teleop_frames(a, split_on_skipped_steps=True)


def test_recorded_npz_and_parquet_split_the_same_way(tmp_path):
    root = record(tmp_path / "s", frames())
    r = ds.load_teleop_segments(root, split_on_skipped_steps=True)
    assert r.segments == [(0, 10), (10, 11), (11, 25), (25, 40)]
    assert ds.load_teleop_segments(root).segments == [(0, 40)]
    parquet = root / "data/chunk-000/episode_000000.parquet"
    if parquet.exists():
        (root / "extras/episode_000000.npz").unlink()
        p = ds.load_teleop_segments(root, split_on_skipped_steps=True)
        assert p.segments == r.segments
    empty = record(tmp_path / "empty", frames(n=0, skips={}))
    assert ds.load_teleop_segments(empty, split_on_skipped_steps=True).segments == []


def test_cli_exports_split_segments(tmp_path):
    a = frames()
    a[DROPS][32:] = 1
    root = record(tmp_path / "s", a)
    npz = root / "extras/episode_000000.npz"
    before = npz.read_bytes()

    def cli(*args):
        return subprocess.run([sys.executable, str(ROOT / "tools/filter_teleop_dataset.py"), str(root),
                               *map(str, args)], capture_output=True, text=True, timeout=60, cwd=tmp_path)

    default = cli()
    assert default.returncode == 0, default.stderr
    assert json.loads(default.stdout)["sessions"][0]["segments"] == [[0, 40]]

    out = tmp_path / "split"
    p = cli("--split-on-skipped-steps", "--out", out)
    assert p.returncode == 0, p.stderr
    m = json.loads((out / "manifest.json").read_text())["sessions"][0]
    assert m == json.loads(p.stdout)["sessions"][0]
    assert m["segments"] == [[0, 10], [10, 11], [11, 25], [25, 40]]
    assert m["timing_splits"]["splits"] == [10, 11, 25]
    assert len(m["files"]) == 4
    for f, (s, e) in zip(m["files"], m["segments"]):
        with np.load(out / f, allow_pickle=False) as z:
            np.testing.assert_array_equal(z["source_frame_index"], np.arange(s, e))
            np.testing.assert_array_equal(z["time__sim_s"], a["time.sim_s"][s:e])
            np.testing.assert_array_equal(z["time__skipped_steps"][1:], np.zeros((e - s - 1, 1)))

    both = cli("--split-on-skipped-steps", "--filter-command-errors", "--min-length", "8")
    assert both.returncode == 0, both.stderr
    assert json.loads(both.stdout)["sessions"][0]["segments"] == [[0, 10], [11, 25]]
    short = cli("--split-on-skipped-steps", "--min-length", "12")
    assert short.returncode == 0, short.stderr
    assert json.loads(short.stdout)["sessions"][0]["segments"] == [[11, 25], [25, 40]]
    assert cli("--split-on-skipped-steps", "--unknown", "drop").returncode == 2
    assert cli("--min-length", "12").returncode == 2
    assert npz.read_bytes() == before

    legacy = tmp_path / "legacy.npz"
    np.savez(legacy, timestamp=np.arange(5, dtype=np.float64))
    bad_out = tmp_path / "legacy-out"
    bad = subprocess.run([sys.executable, str(ROOT / "tools/filter_teleop_dataset.py"), str(legacy),
                          "--split-on-skipped-steps", "--out", str(bad_out)],
                         capture_output=True, text=True, timeout=60, cwd=tmp_path)
    assert bad.returncode == 2 and "time.skipped_steps" in bad.stderr
    assert not bad_out.exists()
