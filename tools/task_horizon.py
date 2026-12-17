"""Physical task horizon of a library tracker: the clip length at which it gets through half of a clip.

Physical Intelligence scored pi1 (Dec 2026) by "physical task horizon": time each task, measure how far the model
gets, fit progress against log task length and read off the length where the fit crosses 50 %. METR does the same
for software agents with success/fail. This applies both to one library play summary, so a tracker gets a single
number that can be compared run to run and does not depend on which clips happen to be in the library.

Input is the ``per_clip`` block that ``scripts/play.py`` writes for library tasks (one env per clip, start at frame 0):

* task length  = ``frames`` x policy step (the reference is sampled at the policy rate, 50 Hz)
* progress     = ``first_fall_episode_step`` / ``frames`` (1.0 when the clip has no fall), capped at 1
* success      = the clip got through once: no fall, or the first fall after ``frames`` (a later loop)

``play.py`` keeps counting ``episode_step`` across reference loops (a fall's loop is ``(episode_step - 1) // frames``),
so a run long enough to loop short clips several times does not count those later loops against them. Run the
library play in the default reset-at-wrap mode (no ``--continuous_loop``) with ``--steps`` at least the longest clip.
A clip longer than the run (``timing.sim_s`` / policy step) that did not fall was never played to the end, so it is
left out and listed under ``skipped`` instead of counted as a success. A clip that fell inside the run still counts.

Two fits, both logistic in log2(length), solved by IRLS with numpy only:

* ``progress``: fractional logistic (quasi-binomial) on progress, the pi1 reading
* ``success``:  binary logistic on success, the METR reading

The 50 % horizon is 2 ** (-a / b). A fit whose slope is not negative (longer clips are not harder) has no horizon;
that is reported as ``null`` with the reason, never extrapolated. Bootstrap over clips gives a 90 % interval.

    python tools/task_horizon.py logs/rsl_rl/dropbear_tracking_library/<run>/play_<stamp>.json [--json out.json]

Simulation only, like every summary it reads. A horizon set by clip length says nothing about tasks on hardware.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

DEFAULT_DT = 0.02  # s, 50 Hz policy step


def clip_rows(summary: dict, dt: float | None = None) -> tuple[list[dict], float, list[str]]:
    """(per-clip rows, policy step, clips skipped as never played to the end) from a play summary's ``per_clip``."""
    per = summary.get("per_clip")
    if not per:
        raise ValueError("summary has no per_clip block (library play only)")
    if dt is None:
        budget = (summary.get("timing") or {}).get("ms_per_policy_step", {}).get("budget")
        dt = float(budget) / 1e3 if budget else DEFAULT_DT
    sim_s = (summary.get("timing") or {}).get("sim_s")
    run_steps = int(round(float(sim_s) / dt)) if sim_s else None
    rows, skipped = [], []
    for name, c in sorted(per.items()):
        frames = int(c.get("frames") or 0)
        if frames <= 0:
            continue
        falls = int(c.get("falls") or 0)
        if not falls and run_steps is not None and run_steps < frames:
            skipped.append(name)  # the run stopped before this clip's end: no outcome either way
            continue
        first = c.get("first_fall_episode_step")
        if falls and first is not None:
            progress = min(1.0, max(0.0, float(first) / frames))
        else:
            progress = 1.0 if not falls else 0.0
        rows.append({"clip": name, "seconds": frames * dt, "progress": progress, "success": float(not falls or first is None or int(first) > frames),
                     "falls": falls})
    if not rows:
        raise ValueError("no clip with frames > 0 that the run played to the end"
                         + (f" ({len(skipped)} longer than the run's {run_steps} steps; raise --steps)" if skipped else ""))
    return rows, dt, skipped


def fit_logistic(x: np.ndarray, y: np.ndarray, iters: int = 100, ridge: float = 1e-6) -> tuple[float, float]:
    """IRLS for P(y) = sigmoid(a + b x); y may be fractional (quasi-binomial). Returns (a, b)."""
    X = np.column_stack([np.ones_like(x), x])
    w = np.zeros(2)
    for _ in range(iters):
        eta = np.clip(X @ w, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        W = np.maximum(p * (1.0 - p), 1e-9)
        H = X.T @ (X * W[:, None]) + ridge * np.eye(2)
        step = np.linalg.solve(H, X.T @ (y - p))
        w = w + step
        if np.max(np.abs(step)) < 1e-10:
            break
    return float(w[0]), float(w[1])


def horizon_s(a: float, b: float) -> float | None:
    """Length (s) where the fit crosses 0.5, or None when longer clips are not harder (b >= 0)."""
    if not (b < 0.0) or not math.isfinite(a) or not math.isfinite(b):
        return None
    return float(2.0 ** (-a / b))


def estimate(rows: list[dict], key: str, n_boot: int = 1000, seed: int = 0) -> dict:
    x = np.log2(np.array([r["seconds"] for r in rows]))
    y = np.array([r[key] for r in rows], dtype=float)
    out = {"n_clips": len(rows), "mean": float(y.mean())}
    if np.all(y >= 1.0):
        return out | {"horizon_s": None, "reason": f"every clip at 100 % {key}: horizon is above the longest clip "
                                                   f"({max(r['seconds'] for r in rows):.1f} s)"}
    if np.all(y <= 0.0):
        return out | {"horizon_s": None, "reason": f"every clip at 0 % {key}: horizon is below the shortest clip "
                                                   f"({min(r['seconds'] for r in rows):.1f} s)"}
    if np.ptp(x) == 0.0:
        return out | {"horizon_s": None, "reason": "all clips have the same length: no slope to fit"}
    a, b = fit_logistic(x, y)
    h = horizon_s(a, b)
    out |= {"a": a, "b_per_doubling": b, "horizon_s": h}
    if h is None:
        return out | {"reason": "longer clips are not harder in this run (slope >= 0): no horizon"}
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(rows), len(rows))
        if np.ptp(x[i]) == 0.0 or np.all(y[i] >= 1.0) or np.all(y[i] <= 0.0):
            continue
        hb = horizon_s(*fit_logistic(x[i], y[i]))
        if hb is not None:
            boots.append(hb)
    if len(boots) >= 0.5 * n_boot:
        lo, hi = np.percentile(boots, [5, 95])
        out["ci90_s"] = [float(lo), float(hi)]
        out["boot_valid"] = len(boots)
    else:
        out["ci90_s"] = None
        out["boot_valid"] = len(boots)
    out["extrapolated"] = not (min(r["seconds"] for r in rows) <= h <= max(r["seconds"] for r in rows))
    return out


def report(summary: dict, dt: float | None = None, n_boot: int = 1000) -> dict:
    rows, dt, skipped = clip_rows(summary, dt)
    return {"policy_step_s": dt, "skipped": skipped, "clip_seconds": [min(r["seconds"] for r in rows), max(r["seconds"] for r in rows)],
            "progress": estimate(rows, "progress", n_boot), "success": estimate(rows, "success", n_boot),
            "checkpoint": summary.get("checkpoint"), "actuator_profile": summary.get("actuator_profile"),
            "library": (summary.get("library") or {}).get("name"),
            "note": "simulation, deterministic nominal play unless eval_design.perturbed; clip length is the "
                    "reference length, not a human operator's time", "clips": rows}


def _fmt(e: dict) -> str:
    if e.get("horizon_s") is None:
        return f"none ({e.get('reason')})"
    ci = e.get("ci90_s")
    s = f"{e['horizon_s']:.1f} s"
    if ci:
        s += f" (90 % CI {ci[0]:.1f}-{ci[1]:.1f} s)"
    if e.get("extrapolated"):
        s += " [outside the clip lengths tested]"
    return s


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("summary", type=Path, help="play_*.json of a library run")
    ap.add_argument("--dt", type=float, default=None, help="policy step in s (default: from the summary, else 0.02)")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args(argv)
    rep = report(json.loads(args.summary.read_text(encoding="utf-8")), args.dt, args.boot)
    print(f"{len(rep['clips'])} clips, {rep['clip_seconds'][0]:.1f}-{rep['clip_seconds'][1]:.1f} s")
    if rep["skipped"]:
        print(f"skipped {len(rep['skipped'])} clips longer than the run with no fall (raise --steps): "
              + ", ".join(rep["skipped"][:5]) + (" ..." if len(rep["skipped"]) > 5 else ""))
    print(f"progress horizon (pi1 style): {_fmt(rep['progress'])}  mean progress {rep['progress']['mean']:.2f}")
    print(f"success horizon (METR style): {_fmt(rep['success'])}  success rate {rep['success']['mean']:.2f}")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
