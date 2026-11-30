"""Final-build report: arm hold torques (tools/arm_load_test.py) and replayed-policy motor loads (tools/eval_final_build.sh)
against each candidate motor, with the margin rules of docs/ACTUATORS.md section 2.

    python tools/final_build_report.py --arm logs/arm_load/arm_load_unlimited.json --runs logs/final_build \
        --md logs/final_build/REPORT.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "source"))

from dropbear_wbc.robots.hw_motor_specs import HW_PROFILE_MAPS, JOINT_MOTOR_MAPS, MOTOR_MODELS  # noqa: E402

ROLE = {"yaw": "shoulder pitch", "pitch": "shoulder roll", "roll": "upper-arm twist", "elbow_joint": "elbow",
        "wrist_roll": "wrist roll"}
CANDIDATES = {"X8 Pro": "RMD-X8-Pro-V2-1:9", "X10 1:7": "RMD-X10-V3-1:7", "X6-60": "RMD-X6-P20-60-V4",
              "X8-120": "RMD-X8-P20-120-V4"}
HOLD_OK, HOLD_SHORT = 0.6, 1.0
"""Static hold, torque / rated: <= 0.6 can be held indefinitely with margin; <= 1.0 only for a short time."""
RMS_TYPICAL, RMS_HARDEST, PEAK = 0.6, 0.9, 0.8
"""Moving, per motor: RMS / rated <= 0.6 on a typical clip and <= 0.9 on the hardest; p95 / peak torque <= 0.8."""


def verdict_hold(r: float) -> str:
    return "ok" if r <= HOLD_OK else ("short" if r <= HOLD_SHORT else "OVER")


def arm_report(path: Path) -> list[str]:
    d = json.loads(path.read_text(encoding="utf-8"))
    lines = [f"## Arm hold torque ({path.as_posix()}, root fixed, unlimited={d['unlimited']})", "",
             "Extra mass is on top of the CAD's 0.65 kg servo bank at each wrist. Torque = the larger of left and right.",
             ""]
    rows = d["rows"]
    loads = list(d["loads"])
    poses = list(d["poses_left_deg"])
    for a, role in ROLE.items():
        lines += [f"### {role}", "", "| pose | " + " | ".join(loads) + " |", "|---|" + "---:|" * len(loads)]
        for p in poses:
            cells = []
            for ld in loads:
                r = next(x for x in rows if x["pose"] == p and x["load"] == ld)
                cells.append(f"{max(r['torque_Nm'][f'LH_{a}'], r['torque_Nm'][f'RH_{a}']):.1f}")
            lines.append(f"| {p} | " + " | ".join(cells) + " |")
        worst = {ld: max(max(x["torque_Nm"][f"LH_{a}"], x["torque_Nm"][f"RH_{a}"]) for x in rows if x["load"] == ld)
                 for ld in loads}
        lines += ["", "Worst pose vs each motor's rating (torque / rated):", "",
                  "| motor (rated / peak N·m) | " + " | ".join(loads) + " |", "|---|" + "---:|" * len(loads)]
        for name, key in CANDIDATES.items():
            m = MOTOR_MODELS[key]
            cells = [f"{worst[ld] / m.rated_torque:.2f} {verdict_hold(worst[ld] / m.rated_torque)}" for ld in loads]
            lines.append(f"| {name} ({m.rated_torque:g} / {m.peak_torque:g}) | " + " | ".join(cells) + " |")
        lines.append("")
    geo = [f"- {x['pose']}: upper arm {x['geometry']['LH']['upper_arm_from_hanging_deg']}° from hanging, "
           f"direction {x['geometry']['LH']['upper_arm_dir']}, elbow bend {x['geometry']['LH']['elbow_bend_deg']}°"
           for x in rows if x["load"] == "hand1.0"]
    return lines + ["Reached geometry (left arm, 1 kg hand):", ""] + geo + [""]


def _motor_stats(block: dict) -> dict[str, dict]:
    return block.get("per_motor", {}) if isinstance(block, dict) else {}


def runs_report(folder: Path) -> list[str]:
    lines = ["## Replayed policies (unchanged; trained on hw_v4 / hw_v4_arms)", ""]
    for f in sorted(folder.glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        prof = d.get("actuator_profile")
        if prof not in HW_PROFILE_MAPS:
            continue
        jm = JOINT_MOTOR_MAPS[HW_PROFILE_MAPS[prof]]
        hand = d.get("hand_mass_kg") or 0.0
        if "per_clip" in d:  # library tracker: per clip, per motor, over the clips played WITHOUT a fall
            clean = {k: c for k, c in d["per_clip"].items() if c.get("falls", 0) == 0}
            worst: dict[str, tuple[float, str]] = {}
            typical: dict[str, list[float]] = {}
            p95: dict[str, tuple[float, str]] = {}
            for clip, c in clean.items():
                for mname, st in _motor_stats(c.get("motor_torque", {})).items():
                    m = MOTOR_MODELS[jm[mname]]
                    r = st["rms_Nm"] / m.rated_torque
                    typical.setdefault(mname, []).append(r)
                    if r > worst.get(mname, (0.0, ""))[0]:
                        worst[mname] = (r, clip)
                    q = st["p95_Nm"] / m.peak_torque
                    if q > p95.get(mname, (0.0, ""))[0]:
                        p95[mname] = (q, clip)
            falls = sum(c.get("falls", 0) for c in d["per_clip"].values())
            lines += [f"### {f.stem}: library tracker, {prof}, hand {hand:g} kg: {len(clean)} of {len(d['per_clip'])} "
                      f"clips without a fall ({falls} falls on the others, excluded)", "",
                      "| motor | model | median clip RMS / rated | hardest clip RMS / rated (clip) | "
                      "highest clip p95 / peak | verdict |", "|---|---|---:|---:|---:|---|"]
            for mname in typical:
                v = sorted(typical[mname])
                med = v[len(v) // 2]
                w, wc = worst[mname]
                ok = med <= RMS_TYPICAL and w <= RMS_HARDEST and p95[mname][0] <= PEAK
                lines.append(f"| {mname} | {jm[mname]} | {med:.2f} | {w:.2f} ({wc.replace('_ts1.19_v6', '')[:34]}) | "
                             f"{p95[mname][0]:.2f} | {'ok' if ok else 'CHECK'} |")
            lines.append("")
        elif "motor_torque" in d:  # walker: pooled over scenarios
            pm = _motor_stats(d["motor_torque"])
            lines += [f"### {f.stem}: walker, {prof}, hand {hand:g} kg, falls {d.get('falls_total')}", "",
                      "| motor | model | RMS / rated | p95 / peak | max / peak | clipped | verdict |",
                      "|---|---|---:|---:|---:|---:|---|"]
            for mname, s in pm.items():
                m = MOTOR_MODELS[jm[mname]]
                r, p95, mx = s["rms_Nm"] / m.rated_torque, s["p95_Nm"] / m.peak_torque, s["max_Nm"] / m.peak_torque
                ok = r <= RMS_TYPICAL and p95 <= PEAK
                lines.append(f"| {mname} | {jm[mname]} | {r:.2f} | {p95:.2f} | {mx:.2f} | {s.get('clip_frac', 0):.3f} | "
                             f"{'ok' if ok else 'CHECK'} |")
            lines.append("")
    return lines


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arm", type=Path, default=None)
    ap.add_argument("--runs", type=Path, default=None)
    ap.add_argument("--md", type=Path, default=None)
    a = ap.parse_args()
    lines = ["# Final-build motor check", ""]
    if a.arm:
        lines += arm_report(a.arm)
    if a.runs:
        lines += runs_report(a.runs)
    text = "\n".join(lines) + "\n"
    if a.md:
        a.md.parent.mkdir(parents=True, exist_ok=True)
        a.md.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
