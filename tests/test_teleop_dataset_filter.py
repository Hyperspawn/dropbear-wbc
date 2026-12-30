"""Item 525: optional filtering of teleop training segments with command errors."""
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

DROPS = "observation.cmd_decode_drops"
REJECTS = "observation.cmd_rejects"
ROOT = Path(__file__).resolve().parents[1]


def frames(n=30, drops=None, rejects=None):
    a = {
        "timestamp": np.arange(n, dtype=np.float64)[:, None] / 50.0,
        "observation.state": np.arange(n * 10, dtype=np.float64).reshape(n, 10),
        "action": -np.arange(n * 10, dtype=np.float64).reshape(n, 10),
        DROPS: np.zeros((n, 1)),
        REJECTS: np.zeros((n, 1)),
    }
    if drops is not None:
        a[DROPS][:, 0] = drops
    if rejects is not None:
        a[REJECTS][:, 0] = rejects
    return a


def excluded(r):
    return np.flatnonzero(~r.keep).tolist()


def record(root, a, columns=None):
    rec = SessionRecorder(root, fps=50.0, task="t")
    for k in range(len(a["timestamp"])):
        row = {"observation.state": a["observation.state"][k], "action": a["action"][k],
               "timestamp": a["timestamp"][k]}
        for name, (w, _) in EXTRA_COLUMNS.items():
            if name in (DROPS, REJECTS):
                if columns is None or name in columns:
                    row[name] = a[name][k]
            else:
                row[name] = np.zeros(w)
        rec.add(**row)
    rec.close({})
    return root


@pytest.mark.parametrize("counter", [DROPS, REJECTS])
def test_each_counter_change_excludes_guard_window(counter):
    a = frames()
    a[counter][:10] = 7                     # nonzero first value is only the baseline
    a[counter][10:] = 9
    original = {k: v.copy() for k, v in a.items()}
    r = ds.filter_teleop_frames(a, enabled=True)
    assert r.changes[counter] == [10]
    assert excluded(r) == [9, 10, 11, 12, 13]
    assert r.segments == [(0, 9), (14, 30)]
    assert r.counts["frames"] == 30 and r.counts["kept_frames"] == 25
    assert r.counts["excluded_frames"] == 5 and r.counts["kept_segments"] == 2
    assert r.counts["kept_fraction"] == pytest.approx(25 / 30)
    for seg, (s, e) in zip(r.segment_arrays(), r.segments):
        for k in a:
            np.testing.assert_array_equal(seg[k], a[k][s:e])
    for k in a:
        np.testing.assert_array_equal(a[k], original[k])


def test_filtering_is_disabled_by_default():
    a = frames()
    a[DROPS][10:] = 3
    a[REJECTS][4] = np.nan
    r = ds.filter_teleop_frames(a)
    assert not r.enabled and r.keep.all() and r.segments == [(0, 30)]
    assert r.counts["kept_frames"] == 30 and r.counts["excluded_frames"] == 0


@pytest.mark.parametrize("counter", [DROPS, REJECTS])
def test_nan_gap_compares_with_last_reported_value(counter):
    a = frames()
    a[counter][:2] = np.nan                 # the first reported value, at frame 2, is the baseline
    a[counter][2:12] = 5
    a[counter][5:8] = np.nan                # gap without a change
    a[counter][12:] = 8
    a[counter][10:12] = np.nan              # gap hiding a change
    a[counter][28:] = np.nan
    keep = ds.filter_teleop_frames(a, enabled=True, unknown="keep")
    drop = ds.filter_teleop_frames(a, enabled=True, unknown="drop")
    assert keep.changes[counter] == [12]
    assert excluded(keep) == list(range(9, 16))
    unknown = [0, 1, 5, 6, 7, 10, 11, 28, 29]
    assert np.flatnonzero(keep.unknown).tolist() == unknown
    assert excluded(drop) == sorted(set(range(9, 16)) | set(unknown))
    assert keep.counts["unknown_frames"] == drop.counts["unknown_frames"] == len(unknown)
    assert drop.counts["unknown_by_column"][counter] == len(unknown)


def test_counter_restart_and_zero_are_reported_values():
    a = frames()
    a[DROPS][:10] = 4
    a[DROPS][10:] = 0                       # reset to a reported zero
    a[REJECTS][3:6] = np.inf
    r = ds.filter_teleop_frames(a, enabled=True)
    assert r.changes == {DROPS: [10], REJECTS: []}
    assert excluded(r) == [9, 10, 11, 12, 13]
    assert np.flatnonzero(r.unknown).tolist() == [3, 4, 5]


def test_overlapping_windows_boundaries_and_custom_settings():
    a = frames(n=20)
    a[DROPS][1:] = 1
    a[REJECTS][3:] = 1
    a[DROPS][19:] = 2
    r = ds.filter_teleop_frames(a, enabled=True)
    assert excluded(r) == [0, 1, 2, 3, 4, 5, 6, 18, 19]
    assert r.segments == [(7, 18)]
    assert r.counts["changes"] == {DROPS: 2, REJECTS: 1}
    exact = ds.filter_teleop_frames(a, enabled=True, pre_frames=0, post_frames=0)
    assert excluded(exact) == [1, 3, 19]
    short = ds.filter_teleop_frames(a, enabled=True, min_length=12)
    assert short.segments == [] and not short.keep.any()
    assert short.counts["short_segment_frames"] == 11
    assert short.counts["kept_frames"] == 0


def test_legacy_recording_without_counters():
    a = frames(n=8)
    del a[DROPS]
    del a[REJECTS]
    keep = ds.filter_teleop_frames(a, enabled=True)
    drop = ds.filter_teleop_frames(a, enabled=True, unknown="drop")
    assert keep.segments == [(0, 8)] and keep.unknown.all()
    assert keep.counts["missing_columns"] == [DROPS, REJECTS]
    assert drop.segments == [] and drop.counts["excluded_frames"] == 8


@pytest.mark.parametrize("options", [
    {"pre_frames": -1}, {"post_frames": 1.5}, {"min_length": 0}, {"unknown": "zero"}, {"pre_frames": True},
])
def test_invalid_settings_are_rejected(options):
    with pytest.raises(ValueError):
        ds.filter_teleop_frames(frames(), enabled=True, **options)


@pytest.mark.parametrize("bad", ["counter", "length"])
def test_malformed_columns_are_rejected(bad):
    a = frames()
    if bad == "counter":
        a[DROPS] = np.zeros((30, 2))
    else:
        a["action"] = a["action"][:-1]
    with pytest.raises(ValueError):
        ds.filter_teleop_frames(a, enabled=True)
    assert ds.filter_teleop_frames(a).keep.all()


def test_recorded_session_parquet_fallback_and_empty(tmp_path):
    a = frames()
    a[REJECTS][15:] = 2
    root = record(tmp_path / "s", a)
    assert ds.load_teleop_segments(root).keep.all()
    r = ds.load_teleop_segments(root, filter_command_errors=True)
    assert r.segments == [(0, 14), (19, 30)] and r.fps == 50.0
    assert "state_names" in r.labels
    pq_path = root / "data/chunk-000/episode_000000.parquet"
    if pq_path.exists():
        (root / "extras/episode_000000.npz").rename(tmp_path / "saved.npz")
        p = ds.load_teleop_segments(root, filter_command_errors=True)
        assert p.segments == r.segments
        np.testing.assert_array_equal(p.columns[REJECTS].reshape(-1), a[REJECTS].reshape(-1))
    empty = record(tmp_path / "empty", frames(n=0))
    e = ds.load_teleop_segments(empty, filter_command_errors=True)
    assert e.segments == [] and e.counts["frames"] == 0 and e.segment_arrays() == []


def test_parquet_loader_handles_null_counters(tmp_path, monkeypatch):
    import types

    class Column:
        def __init__(self, values):
            self.values = values

        def to_pylist(self):
            return self.values

    data = {"timestamp": [0.0, 0.02, 0.04, 0.06], DROPS: [1.0, None, 2.0, 2.0], REJECTS: [0.0] * 4}

    class Table:
        column_names = list(data)

        def column(self, name):
            return Column(data[name])

    parquet = types.ModuleType("pyarrow.parquet")
    parquet.read_table = lambda path: Table()
    pa = types.ModuleType("pyarrow")
    pa.parquet = parquet
    monkeypatch.setitem(sys.modules, "pyarrow", pa)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", parquet)
    p = tmp_path / "episode.parquet"
    r = ds.load_teleop_segments(p, filter_command_errors=True, pre_frames=0, post_frames=0)
    assert excluded(r) == [1, 2] and r.segments == [(0, 1), (3, 4)]


def test_cli_exports_separate_segments_without_changing_source(tmp_path):
    a = frames()
    a[DROPS][10:] = 1
    a[REJECTS][22] = np.nan
    root = record(tmp_path / "s", a)
    npz = root / "extras/episode_000000.npz"
    before = npz.read_bytes()

    def cli(*args):
        return subprocess.run([sys.executable, str(ROOT / "tools/filter_teleop_dataset.py"), str(root),
                               *map(str, args)],
                              capture_output=True, text=True, timeout=60, cwd=tmp_path)

    default = cli()
    assert default.returncode == 0, default.stderr
    assert json.loads(default.stdout)["sessions"][0]["segments"] == [[0, 30]]
    out = tmp_path / "filtered"
    p = cli("--filter-command-errors", "--unknown", "drop", "--out", out)
    assert p.returncode == 0, p.stderr
    m = json.loads((out / "manifest.json").read_text())["sessions"][0]
    assert m["segments"] == [[0, 9], [14, 22], [23, 30]]
    assert m["counts"]["kept_frames"] == 24
    for f, (s, e) in zip(m["files"], m["segments"]):
        with np.load(out / f, allow_pickle=False) as z:
            np.testing.assert_array_equal(z["source_frame_index"], np.arange(s, e))
            np.testing.assert_array_equal(z["action"], a["action"][s:e])
    assert cli("--out", out).returncode == 2
    assert cli("--out", root / "inside").returncode == 2
    assert cli("--unknown", "drop").returncode == 2
    assert npz.read_bytes() == before


def test_recorded_teleop_session_filters_decode_drops(tmp_path, monkeypatch):
    import test_client_cmd_rejects as cl
    import test_teleop_cmd_decode_drops as previous
    from dropbear_wbc.kinematics.semantic import DEFAULT_CALIBRATION

    if not DEFAULT_CALIBRATION.exists():
        pytest.skip("no semantic calibration JSON")
    _, rc, s, rec, _ = previous.run(tmp_path, monkeypatch, mode="mixed")
    assert rc == 0, s.get("traceback")
    a = previous.columns(rec)
    ticks = a["time.tick"].reshape(-1).astype(int)
    r = ds.load_teleop_segments(rec, filter_command_errors=True)
    gap = [i for i, t in enumerate(ticks) if 90 <= t < 110]
    assert gap
    after = gap[-1] + 1
    assert after in r.changes[DROPS]
    assert not r.keep[gap[0]:after + 1].any()
    assert r.changes[REJECTS]
    assert ds.load_teleop_segments(rec).keep.all()
def test_recorder_closes_empty_session_with_parquet(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    root = record(tmp_path / "empty", frames(n=0))
    path = root / "data/chunk-000/episode_000000.parquet"
    table = pq.read_table(path)
    info = json.loads((root / "meta/info.json").read_text())
    assert table.num_rows == 0 and info["total_frames"] == 0
    for name, (w, _) in EXTRA_COLUMNS.items():
        expected = pa.list_(pa.float32()) if w > 1 else pa.float64()
        assert table.schema.field(name).type == expected
    assert ds.load_teleop_segments(root).segments == []
    (root / "extras/episode_000000.npz").unlink()
    assert ds.load_teleop_segments(root).segments == []
    assert ds.load_teleop_segments(root, filter_command_errors=True).segments == []


@pytest.mark.parametrize("n", [0, 3])
def test_recorder_parquet_scalar_columns_without_pyarrow(tmp_path, monkeypatch, n):
    import types

    written = {}
    pa = types.ModuleType("pyarrow")
    pa.array = lambda values, type=None: list(values)
    pa.list_ = lambda type: ("list", type)
    pa.float32 = lambda: "float32"
    pa.table = lambda cols: cols
    parquet = types.ModuleType("pyarrow.parquet")

    def write_table(table, path):
        written.update(table)
        Path(path).write_bytes(b"")

    parquet.write_table = write_table
    pa.parquet = parquet
    monkeypatch.setitem(sys.modules, "pyarrow", pa)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", parquet)
    root = record(tmp_path / "s", frames(n=n))
    assert (root / "data/chunk-000/episode_000000.parquet").is_file()
    for name, (w, _) in EXTRA_COLUMNS.items():
        assert written[name] == ([0.0] * n if w == 1 else [[0.0] * w] * n)
