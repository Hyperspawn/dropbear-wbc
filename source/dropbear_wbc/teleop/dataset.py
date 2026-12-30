"""Load teleop recordings as separate contiguous segments for training (item 525).

Filtering is opt-in. The cumulative command-error counters are diagnostics, never training inputs. Each returned
segment is contiguous in recorded frame indices, so action chunks should be sampled within one segment only.
"""
from __future__ import annotations

import argparse
import bisect
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SKIPPED_STEPS = "time.skipped_steps"
COUNTERS = ("observation.cmd_decode_drops", "observation.cmd_rejects")
DEFAULT_PRE_FRAMES = 1
DEFAULT_POST_FRAMES = 3
_LABELS = ("state_names", "arm_motor_names")


@dataclass
class TeleopSegments:
    columns: dict[str, np.ndarray]
    labels: dict[str, np.ndarray]
    keep: np.ndarray
    affected: np.ndarray
    unknown: np.ndarray
    segments: list[tuple[int, int]]          # half-open original frame indices [start, stop)
    changes: dict[str, list[int]]
    counts: dict
    enabled: bool
    fps: float | None = None
    timing_splits: dict | None = None

    def segment_arrays(self) -> list[dict[str, np.ndarray]]:
        """Copy each kept segment separately; train on one segment at a time."""
        return [{k: v[s:e].copy() for k, v in self.columns.items()} for s, e in self.segments]

    def summary(self) -> dict:
        out = {
            "enabled": self.enabled,
            "fps": self.fps,
            "segments": [list(s) for s in self.segments],
            "changes": {k: list(v) for k, v in self.changes.items()},
            "counts": self.counts,
        }
        if self.timing_splits is not None:
            out["timing_splits"] = self.timing_splits
        return out


def load_teleop_recording(path: str | Path) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], float | None]:
    """Read a session directory or an NPZ/Parquet file.

    A session's NPZ copy is preferred: it holds every column as float64 and needs no pyarrow. Parquet is used when
    the NPZ is absent.
    """
    path = Path(path)
    fps = None
    if path.is_dir():
        root = path
        npz = root / "extras" / "episode_000000.npz"
        parquet = root / "data" / "chunk-000" / "episode_000000.parquet"
        info = root / "meta" / "info.json"
        if info.is_file():
            fps = float(json.loads(info.read_text(encoding="utf-8"))["fps"])
        if npz.is_file():
            path = npz
        elif parquet.is_file():
            path = parquet
        else:
            raise FileNotFoundError(f"no teleop recording found in {root}")
    if path.suffix == ".npz":
        columns: dict[str, np.ndarray] = {}
        labels: dict[str, np.ndarray] = {}
        with np.load(path, allow_pickle=False) as z:
            for k in z.files:
                if k in _LABELS:
                    labels[k] = z[k].copy()
                else:
                    name = k.replace("__", ".")
                    if name in columns:
                        raise ValueError(f"duplicate teleop column {name!r}")
                    columns[name] = z[k].copy()
        return columns, labels, fps
    if path.suffix == ".parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise ImportError("reading teleop Parquet needs pyarrow; the session NPZ needs only numpy") from exc
        table = pq.read_table(path)
        columns = {}
        for name in table.column_names:
            values = table.column(name).to_pylist()
            if not values:
                columns[name] = np.zeros((0,), dtype=np.float64)
            else:
                columns[name] = np.asarray(values, dtype=np.float64)
        return columns, {}, fps
    raise FileNotFoundError(f"no teleop recording found at {path}")


def _nonnegative_int(name: str, value: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return int(value)


def _counter(columns: dict[str, np.ndarray], name: str, n: int) -> np.ndarray:
    if name not in columns:
        return np.full(n, np.nan, dtype=np.float64)
    v = np.asarray(columns[name], dtype=np.float64)
    if n == 0 and v.size == 0:
        return np.zeros((0,), dtype=np.float64)
    if v.shape not in ((n,), (n, 1)):
        raise ValueError(f"{name} must be a scalar column with {n} frames, got shape {v.shape}")
    v = v.reshape(n)
    # NaN (and any non-finite value) means unknown, not zero.
    return np.where(np.isfinite(v), v, np.nan)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.diff(np.concatenate(([False], mask, [False])).astype(np.int8))
    return [(int(s), int(e)) for s, e in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))]


def filter_teleop_frames(
    arrays: dict[str, np.ndarray],
    *,
    enabled: bool = False,
    pre_frames: int = DEFAULT_PRE_FRAMES,
    post_frames: int = DEFAULT_POST_FRAMES,
    unknown: str = "keep",
    min_length: int = 1,
    fps: float | None = None,
    labels: dict[str, np.ndarray] | None = None,
    split_on_skipped_steps: bool = False,
) -> TeleopSegments:
    """Return contiguous training segments and a keep mask.

    Disabled (default): the whole recording is one segment. Enabled: compare each reported counter with its last
    reported value, across any unknown frames. The first reported value is the baseline. Increases and decreases
    (counter restarts) both count as changes.

    For a change observed at frame i after the previous report at frame p, exclude frames p + 1 .. i
    (the unknown interval and the frame reporting the change), the pre_frames frames ending at p, and the
    post_frames frames after i. unknown="keep" retains other unknown frames; unknown="drop" removes
    every frame where either counter is missing or unknown.

    split_on_skipped_steps=True independently starts a new segment before each frame whose
    time.skipped_steps is positive. The minimum length applies to the resulting segments.
    """
    if split_on_skipped_steps:
        minimum = _nonnegative_int("min_length", min_length)
        if minimum < 1:
            raise ValueError("min_length must be at least 1")
        result = filter_teleop_frames(arrays, enabled=enabled, pre_frames=pre_frames, post_frames=post_frames,
                                      unknown=unknown, min_length=1, fps=fps, labels=labels)
        return _split_skipped_steps(result, minimum)

    columns: dict[str, np.ndarray] = {}
    for k, v in arrays.items():
        if k in _LABELS:
            continue
        name = k.replace("__", ".")
        if name in columns:
            raise ValueError(f"duplicate teleop column {name!r}")
        columns[name] = np.asarray(v)

    if "timestamp" in columns:
        n = len(columns["timestamp"])
    elif columns:
        n = len(next(iter(columns.values())))
    else:
        n = 0

    if not enabled:
        keep = np.ones(n, dtype=bool)
        segments = [(0, n)] if n else []
        empty = np.zeros(n, dtype=bool)
        counts = _counts(n, keep, segments, empty, empty, 0, {k: 0 for k in COUNTERS}, {})
        return TeleopSegments(columns, dict(labels or {}), keep, empty.copy(), empty.copy(),
                              segments, {k: [] for k in COUNTERS}, counts, False, fps)

    pre_frames = _nonnegative_int("pre_frames", pre_frames)
    post_frames = _nonnegative_int("post_frames", post_frames)
    min_length = _nonnegative_int("min_length", min_length)
    if min_length < 1:
        raise ValueError("min_length must be at least 1")
    if unknown not in ("keep", "drop"):
        raise ValueError(f"unknown must be 'keep' or 'drop', got {unknown!r}")
    for k, v in columns.items():
        if v.ndim == 0 or len(v) != n:
            raise ValueError(f"{k} has shape {v.shape}, expected {n} frames")


    affected = np.zeros(n, dtype=bool)
    missing = np.zeros(n, dtype=bool)
    changes: dict[str, list[int]] = {}
    unknown_by_column: dict[str, int] = {}
    for name in COUNTERS:
        v = _counter(columns, name, n)
        is_unknown = np.isnan(v)
        missing |= is_unknown
        unknown_by_column[name] = int(is_unknown.sum())
        changes[name] = []
        previous = None
        for i in np.flatnonzero(~is_unknown).tolist():
            if previous is not None and v[i] != v[previous]:
                changes[name].append(int(i))
                lo = max(0, previous + 1 - pre_frames)
                hi = min(n, i + 1 + post_frames)
                affected[lo:hi] = True
            previous = i

    keep = ~affected
    if unknown == "drop":
        keep &= ~missing
    segments = []
    short = 0
    for s, e in _runs(keep):
        if e - s < min_length:
            keep[s:e] = False
            short += e - s
        else:
            segments.append((s, e))
    counts = _counts(n, keep, segments, affected, missing, short,
                     {k: len(v) for k, v in changes.items()}, unknown_by_column)
    counts["missing_columns"] = [k for k in COUNTERS if k not in columns]
    counts["settings"] = {"pre_frames": pre_frames, "post_frames": post_frames, "unknown": unknown,
                          "min_length": min_length}
    return TeleopSegments(columns, dict(labels or {}), keep, affected, missing, segments, changes, counts,
                          True, fps)


def _split_skipped_steps(result: TeleopSegments, min_length: int) -> TeleopSegments:
    """Start new segments where the recorder reports missed control periods (item 526)."""
    columns = result.columns
    n = len(result.keep)
    for k, v in columns.items():
        if v.ndim == 0 or len(v) != n:
            raise ValueError(f"{k} has shape {v.shape}, expected {n} frames")
    if SKIPPED_STEPS not in columns:
        if n:
            raise ValueError(f"split_on_skipped_steps requires the {SKIPPED_STEPS} column")
        skipped = np.zeros((0,), dtype=np.float64)
    else:
        skipped = _counter(columns, SKIPPED_STEPS, n)
    invalid = ~np.isfinite(skipped) | (skipped < 0) | (skipped != np.floor(skipped))
    if invalid.any():
        i = int(np.flatnonzero(invalid)[0])
        raise ValueError(f"{SKIPPED_STEPS} must contain non-negative integers; invalid value at frame {i}")

    # The recorded value belongs to the transition into this frame; it is not a cumulative counter.
    # Frame 0 has no preceding recorded frame.
    boundaries = [int(i) for i in np.flatnonzero(skipped > 0) if i > 0]
    keep = result.keep.copy()
    segments: list[tuple[int, int]] = []
    splits: list[int] = []
    short = 0
    for s, e in result.segments:
        cuts = boundaries[bisect.bisect_right(boundaries, s):bisect.bisect_left(boundaries, e)]
        splits.extend(cuts)
        points = [s, *cuts, e]
        for a, b in zip(points[:-1], points[1:]):
            if b - a < min_length:
                keep[a:b] = False
                short += b - a
            else:
                segments.append((a, b))

    counts = dict(result.counts)
    kept = int(keep.sum())
    counts.update(kept_frames=kept, excluded_frames=int(n - kept),
                  kept_fraction=float(kept / n) if n else 0.0, kept_segments=len(segments),
                  short_segment_frames=short)
    if "settings" in counts:
        counts["settings"] = {**counts["settings"], "min_length": min_length}
    result.keep = keep
    result.segments = segments
    result.counts = counts
    result.timing_splits = {
        "boundaries": boundaries,              # every recorded frame after missed control periods
        "splits": splits,                       # boundaries inside segments kept by the command-error filter
        "skipped_steps_total": int(skipped.sum()),
        "min_length": min_length,
    }
    return result


def _counts(n, keep, segments, affected, missing, short, changes, unknown_by_column) -> dict:
    kept = int(keep.sum())
    return {
        "frames": int(n),
        "kept_frames": kept,
        "excluded_frames": int(n - kept),
        "kept_fraction": float(kept / n) if n else 0.0,
        "kept_segments": len(segments),
        "changes": changes,
        "affected_frames": int(affected.sum()),
        "unknown_frames": int(missing.sum()),
        "unknown_by_column": unknown_by_column,
        "short_segment_frames": int(short),
    }


def load_teleop_segments(path: str | Path, *, filter_command_errors: bool = False, **options) -> TeleopSegments:
    """Load a teleop session; pass filter_command_errors=True to exclude segments with command errors."""
    columns, labels, fps = load_teleop_recording(path)
    return filter_teleop_frames(columns, enabled=filter_command_errors, fps=fps, labels=labels, **options)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Load teleop recordings as training segments. Without "
                                             "--filter-command-errors every frame is kept.")
    ap.add_argument("sessions", nargs="+", type=Path, help="session directories, or .npz / .parquet recordings")
    ap.add_argument("--filter-command-errors", action="store_true",
                    help="exclude windows where observation.cmd_decode_drops or observation.cmd_rejects changes")
    ap.add_argument("--split-on-skipped-steps", action="store_true",
                    help="start a new segment before each frame with time.skipped_steps > 0; "
                         "can be combined with --filter-command-errors")
    ap.add_argument("--unknown", choices=("keep", "drop"), default=None,
                    help="frames without counter telemetry: keep them (default) or drop them")
    ap.add_argument("--pre-frames", type=int, default=None, help="frames before the change interval (default 1)")
    ap.add_argument("--post-frames", type=int, default=None, help="frames after the detected change (default 3)")
    ap.add_argument("--min-length", type=int, default=None, help="discard kept segments shorter than this")
    ap.add_argument("--out", type=Path, default=None,
                    help="new directory for one NPZ per segment and manifest.json; must not exist")
    a = ap.parse_args(argv)
    options = {}
    for key in ("unknown", "pre_frames", "post_frames", "min_length"):
        if getattr(a, key) is not None:
            options[key] = getattr(a, key)
    filter_settings = set(options)
    if a.split_on_skipped_steps:
        filter_settings.discard("min_length")
        options["split_on_skipped_steps"] = True
    if filter_settings and not a.filter_command_errors:
        ap.error("filter settings require --filter-command-errors")
    try:
        results = [load_teleop_segments(p, filter_command_errors=a.filter_command_errors, **options)
                   for p in a.sessions]
        manifest = {"sessions": []}
        if a.out is not None:
            out = a.out.resolve()
            if out.exists():
                raise FileExistsError(f"output already exists: {a.out}")
            for p in a.sessions:
                if p.is_dir() and (out == p.resolve() or p.resolve() in out.parents):
                    raise ValueError(f"output must be outside the source session: {a.out}")
            a.out.mkdir(parents=True)
        for j, (p, r) in enumerate(zip(a.sessions, results)):
            entry = {"source": str(p), **r.summary()}
            if a.out is not None:
                files = []
                for k, ((s, e), seg) in enumerate(zip(r.segments, r.segment_arrays())):
                    rel = Path(f"session_{j:06d}") / f"segment_{k:06d}.npz"
                    (a.out / rel).parent.mkdir(parents=True, exist_ok=True)
                    data = {name.replace(".", "__"): v for name, v in seg.items()}
                    data.update(r.labels)
                    data["source_frame_index"] = np.arange(s, e, dtype=np.int64)
                    with (a.out / rel).open("xb") as f:
                        np.savez_compressed(f, **data)
                    files.append(rel.as_posix())
                entry["files"] = files
            manifest["sessions"].append(entry)
        text = json.dumps(manifest, indent=2) + "\n"
        if a.out is not None:
            (a.out / "manifest.json").write_text(text, encoding="utf-8")
        print(text, end="")
    except (OSError, ValueError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
