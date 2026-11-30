"""Data for the Hyperspawn actuators page (hyperspawn-web public/actuators/final-build.json).

Everything on the page comes from here: the final motor map (robots/hw_motor_specs.py, profile hw_final), the motors'
datasheet numbers, the simulation results (logs/final_build/v3: arm holds, the library tracker and the walker replayed
on hw_final with hands; logs/final_build/lib_safe_v4.json for Build B today), the CAD fit check
(github.com/Hyperspawn/dropbear_cad: out/actuators/fit.json) and public market prices (no negotiated quotes).

    python tools/export_web_actuators.py --out <hyperspawn-web>/public/actuators/final-build.json
    (DROPBEAR_CAD=<path to a dropbear_cad checkout>; default: a sibling folder ../dropbear_cad)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "source"))

from dropbear_wbc.robots import hw_motor_specs as H  # noqa: E402
from dropbear_wbc.robots.mass_dr import predicted_mass_kg  # noqa: E402

CAD = Path(os.environ.get("DROPBEAR_CAD", REPO.parent / "dropbear_cad"))
FIT = CAD / "out/actuators/fit.json"
SHELLS = CAD / "out/actuators/shell_fit_mk13.json"
V3 = REPO / "logs/final_build/v3"
ARM = REPO / "logs/arm_load/arm_load_final_v3.json"
BEFORE = REPO / "logs/final_build/lib_safe_v4.json"
WALK_BEFORE = REPO / "logs/final_build/walk_push_v4.json"

LEGACY = re.compile(r"^(flank|calf_skin|calf_cover|handle)")  # cosmetic skins the panels replace
MOTORS = {  # catalog id -> short name, full name, size Ø x L [mm], rated rpm, public market price [USD] (2026-10)
    "RMD-X8-P20-120-V4": ("X8-120", "MyActuator RMD-X8-P20-120 (V4)", (96, 76), 127, 645),
    "RMD-X10-P20-200-V4.1": ("X10-200", "MyActuator RMD-X10-P20-200 (V4.1)", (124, 63.5), 74, 899),
    "RMD-X6-P20-60-V4": ("X6-60", "MyActuator RMD-X6-P20-60 (V4)", (80, 67.5), 153, 490),
    "RMD-X8-Pro-V2-1:9": ("X8 Pro", "MyActuator RMD-X8 Pro 1:9 (V2)", (98, 51), 110, 470),
}
SHORT = {**{k: v[0] for k, v in MOTORS.items()}, "RMD-X10-V3-1:7": "X10 1:7", "EPS-CEM-60-V2": "CEM-60"}
OWNED = {"RMD-X8-Pro-V2-1:9": 12}  # bought in 2024 and kept (the CEM-60s and X10 1:7s leave the robot)
TODAY = {  # what the robot has today per joint suffix
    "leg_pitch": "not installed", "leg_roll": "X10 1:7", "hip_joint": "CEM-60", "knee_actuator_joint": "CEM-60",
    "Revolute67": "X8 Pro", "Revolute81": "X8 Pro", "yaw": "X10 1:7", "pitch": "X8 Pro", "roll": "X8 Pro",
    "elbow_joint": "X8 Pro", "wrist_roll": "X8 Pro",
}
JOINTS = [  # id, group, name, joint ids (left, right), why
    ("hip_roll", "Legs", "Hip roll", ["PG_left_leg_pitch", "PG_right_leg_pitch"],
     "Holds the body over one leg: one-leg balance, kicks, the sideways part of every step."),
    ("hip_yaw", "Legs", "Hip yaw", ["PG_left_leg_roll", "PG_right_leg_roll"],
     "Turns the leg. The X10 1:7 there reached its torque limit marching with hands on."),
    ("hip_pitch", "Legs", "Hip pitch", ["LL_hip_joint", "RL_hip_joint"],
     "Swings the leg forward and back, and carries most of a squat."),
    ("knee", "Legs", "Knee", ["LL_knee_actuator_joint", "RL_knee_actuator_joint"],
     "Drives the knee through a four-bar. The most loaded motor in the legs."),
    ("ankle", "Legs", "Ankle", ["LL_Revolute67", "LL_Revolute81", "RL_Revolute67", "RL_Revolute81"],
     "Two motors per foot push it through tie rods: together they tip it forward and back, opposite ways side to side."),
    ("shoulder_pitch", "Arms", "Shoulder pitch", ["LH_yaw", "RH_yaw"],
     "Lifts the arm forward. Reaching out with a 1 kg hand needs 17 N·m here."),
    ("shoulder_roll", "Arms", "Shoulder roll", ["LH_pitch", "RH_pitch"],
     "Lifts the arm out to the side. With a 1 kg hand that needs 17 N·m, 1.7 times what an X8 Pro is rated for."),
    ("arm_twist", "Arms", "Upper-arm twist", ["LH_roll", "RH_roll"],
     "Turns the upper arm. Lightly loaded; the X8 Pro stays."),
    ("elbow", "Arms", "Elbow", ["LH_elbow_joint", "RH_elbow_joint"],
     "Bends the elbow through a linkage that multiplies the load on the motor 3.5 to 5 times."),
    ("wrist", "Arms", "Wrist roll", ["LH_wrist_roll", "RH_wrist_roll"],
     "Turns the hand. Needs about a tenth of an X8 Pro."),
]
ARM_POSE = {"shoulder_pitch": ("fwd90", "yaw"), "shoulder_roll": ("side90", "pitch"), "elbow": ("elbow30", "elbow_joint"),
            "arm_twist": ("side90_elbow30", "roll"), "wrist": ("side90", "wrist_roll")}
POSE_TEXT = {"fwd90": "arm straight out in front", "side90": "arm straight out to the side",
             "elbow30": "upper arm down, forearm level", "side90_elbow30": "arm to the side, elbow bent"}


def readable(part: str) -> str:
    """CAD part name -> words: 'bearing_sensor_adapter_arm_2' -> 'bearing sensor adapter arm'."""
    p = re.sub(r"(_MIR\d*)+", "", part)
    p = re.sub(r"(__\d+__)?_?\d*$", "", p)
    p = p.replace("_", " ").strip()
    return {"butt mag": "butt magnet", "rear right shoulder": "shoulder bracket", "stepper": "neck stepper",
            "base stepper mount": "neck stepper mount", "knee bend motor bracket hip": "knee motor bracket"}.get(p, p)


def lib_ratios(path: Path, jm: dict, joints: list[str]):
    d = json.loads(path.read_text(encoding="utf-8"))
    clean = [c for c in d["per_clip"].values() if c.get("falls", 0) == 0]
    typ, hard = [], 0.0
    for j in joints:
        rated = H.MOTOR_MODELS[jm[j]].rated_torque
        v = sorted(c["motor_torque"]["per_motor"][j]["rms_Nm"] / rated for c in clean if "motor_torque" in c)
        typ.append(v[len(v) // 2])
        hard = max(hard, v[-1])
    return round(max(typ), 2), round(hard, 2), len(clean), len(d["per_clip"])


def walk_ratio(path: Path, jm: dict, joints: list[str]):
    d = json.loads(path.read_text(encoding="utf-8"))
    pm = d["motor_torque"]["per_motor"]
    return round(max(pm[j]["rms_Nm"] / H.MOTOR_MODELS[jm[j]].rated_torque for j in joints), 2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    final = H.JOINT_MOTOR_MAPS[H.HW_PROFILE_MAPS["hw_final"]]
    v4 = H.JOINT_MOTOR_MAPS[H.HW_PROFILE_MAPS["hw_v4"]]
    fit = {r["joint"]: r for r in json.loads(FIT.read_text(encoding="utf-8"))}
    shells = json.loads(SHELLS.read_text(encoding="utf-8")) if SHELLS.exists() else {}
    arm = json.loads(ARM.read_text(encoding="utf-8"))
    arm_rows = {(r["pose"], r["load"]): r for r in arm["rows"]}

    joints = []
    count = {}
    for jid, group, name, ids, why in JOINTS:
        model = final[ids[0]]
        count[model] = count.get(model, 0) + len(ids)
        suffix = next(k for k in sorted(TODAY, key=len, reverse=True) if ids[0].endswith(k))
        # the right elbow's linkage binds in the plant USD (docs/ACTUATORS.md section 2.4): elbow loads use the left one
        lids = ids[:1] if jid == "elbow" else ids
        typ1, hard1, n1, N = lib_ratios(V3 / "lib_safe_final_h1.json", final, lids)
        typ2, hard2, n2, _ = lib_ratios(V3 / "lib_safe_final_h2.json", final, lids)
        typ0, hard0, n0, _ = lib_ratios(BEFORE, v4, lids)
        # parts the panels already take off the robot are not a fit problem
        real = [{**fit[i], "hits": [h for h in fit[i]["hits"] if not LEGACY.search(h["part"])]} for i in ids]
        f = max(real, key=lambda r: r["hits"][0]["depth_mm"] if r["hits"] else 0.0)
        depth = f["hits"][0]["depth_mm"] if f["hits"] else 0.0
        shell_mm = max((h[2] for i in ids for h in shells.get(i, [])), default=0.0)
        entry = {
            "id": jid, "group": group, "name": name, "count": len(ids), "motor": MOTORS[model][0], "today": TODAY[suffix],
            "why": why, "nodes": ids,
            "load": {"walk": walk_ratio(V3 / "walk_push_final_h1.json", final, lids),
                     "typical": typ1, "hardest": hard1, "typical_2kg": typ2, "hardest_2kg": hard2,
                     "before": {"motor": SHORT.get(v4[ids[0]], v4[ids[0]]), "typical": typ0, "hardest": hard0,
                                "walk": walk_ratio(WALK_BEFORE, v4, lids)}},
            "fit": {"mm": depth, "status": "fits" if depth < 1 else ("minor" if depth < 3 else "rework"),
                    "touches": sorted({readable(h["part"]) for h in f["hits"][:3]}), "panel_mm": shell_mm},
        }
        if jid in ARM_POSE:
            pose, suf = ARM_POSE[jid]
            rated = H.MOTOR_MODELS[model].rated_torque
            r1 = arm_rows[(pose, "hand1.0")]["torque_Nm"][f"LH_{suf}"]
            r3 = arm_rows[(pose, "hand1+obj2")]["torque_Nm"][f"LH_{suf}"]
            entry["hold"] = {"pose": POSE_TEXT[pose], "hand1_nm": round(r1, 1), "hand1_obj2_nm": round(r3, 1),
                             "hand1": round(r1 / rated, 2), "hand1_obj2": round(r3 / rated, 2)}
        joints.append(entry)

    motors = []
    for mid, (short, full, (dia, length), rpm, usd) in MOTORS.items():
        m = H.MOTOR_MODELS[mid]
        n = count.get(mid, 0)
        used = [j["name"].lower() for j in joints if j["motor"] == short]
        motors.append({"id": short, "name": full, "count": n, "used": used, "buy": max(0, n - OWNED.get(mid, 0)),
                       "rated_nm": m.rated_torque, "peak_nm": m.peak_torque, "rated_rpm": rpm,
                       "no_load_rpm": round(m.no_load_speed * 60 / 6.283185307179586),
                       "mass_kg": m.mass_kg, "dia_mm": dia, "len_mm": length, "ratio": m.gear_ratio,
                       "price_usd": usd})
    buy_cost = sum(mo["buy"] * mo["price_usd"] for mo in motors)
    doc = {
        "updated": dt.date.today().isoformat(),
        "status": "Chosen in simulation. Not yet run on the robot.",
        "summary": {"motors": sum(count.values()), "types": len([m for m in motors if m["count"]]),
                    "sim_mass_kg": round(predicted_mass_kg("hw_final"), 1),
                    "sim_mass_today_kg": round(predicted_mass_kg("hw_v4"), 1),
                    "buy": {m["id"]: m["buy"] for m in motors if m["buy"]}, "buy_market_usd": buy_cost,
                    "clips_done": n1, "clips_total": N},
        "margins": {"hold_ok": 0.6, "hold_short": 1.0, "typical": 0.6, "hardest": 0.9, "peak": 0.8},
        "motors": motors, "joints": joints,
        "sources": {"profile": "dropbear-wbc hw_final (source/dropbear_wbc/robots/hw_motor_specs.py)",
                    "doc": "dropbear-wbc docs/ACTUATORS.md", "fit": "dropbear_cad tools/actuator_fit.py"},
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {a.out}: {len(joints)} joint groups, {len(motors)} motor types, buy ${buy_cost}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
