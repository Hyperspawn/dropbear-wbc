"""Policy-free arm load test: what torque does each arm motor need to hold a pose with a hand and payload?

Builds ``Dropbear-Velocity-Flat-Play-v0`` with the root body FIXED (no balance needed), so every env holds one arm pose
(both arms, mirrored) with stiff PD (kp 500, kd 5 on the ten arm motors, the motion-mode maximum, so the pose is
reached within a few degrees). Each env also gets one load at each hand: extra mass on the wrist body
(``mass_dr.WRIST_BODIES``, the CAD's 0.65 kg servo bank, which stays as a buffer) placed ``dist_m`` beyond the wrist-roll
joint along the forearm, by moving that body's centre of mass. ``--unlimited`` scales every hw_* motor's peak torque and
torque-speed line by 20, so the result is the torque the pose NEEDS, not what the motor gives.

Per env it reports the hold torque (|mean signed motor torque|, with its scatter and the joint speed, so an
oscillating joint shows) of the ten arm motors over the last ``--window_s`` and the reached arm
geometry (upper arm angle from hanging, elbow bend), so the pose can be checked.

    python tools/gpu_lock_run.py --owner arm_load --log logs/arm_load/run.log -- C:/isaac-sim/python.bat -u \
        tools/arm_load_test.py --headless --unlimited --out logs/arm_load/arm_load.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import traceback
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_REPO / "third_party" / "pydeps"), str(_REPO / "source")]
from dropbear_wbc.isaac.launch import prepare_kit_python  # noqa: E402

prepare_kit_python()

from isaaclab.app import AppLauncher  # noqa: E402

ARM = ("yaw", "pitch", "roll", "elbow_joint", "wrist_roll")
"""USD arm motor suffixes: shoulder pitch, shoulder roll, upper-arm twist, elbow, wrist roll."""
POSES: dict[str, dict[str, float]] = {
    # LEFT-arm motor targets [deg]; the right arm mirrors (RH_yaw = -LH_yaw, the rest equal; see the joint axes in
    # logs/calibrate_settle/usd_joint_frames.json). USD rest (all 0) = arm hanging straight.
    "hang": {},
    "elbow15": {"elbow_joint": 15.0},
    "elbow30": {"elbow_joint": 30.0},
    "side45": {"pitch": -45.0},
    "side90": {"pitch": -90.0},
    "side90_elbow30": {"pitch": -90.0, "elbow_joint": 30.0},
    "fwd45_elbow30": {"yaw": 45.0, "elbow_joint": 30.0},
    "fwd90": {"yaw": 90.0},
    "fwd90_elbow30": {"yaw": 90.0, "elbow_joint": 30.0},
    "overhead": {"pitch": -170.0},
}
LOADS: dict[str, tuple[float, float]] = {
    # name -> (extra mass per hand [kg], distance beyond the wrist-roll joint [m])
    "none": (0.0, 0.095),
    "hand0.5": (0.5, 0.095),
    "hand1.0": (1.0, 0.095),
    "hand1+obj1": (2.0, 0.12),   # 1 kg hand at 9.5 cm + 1 kg object at 15 cm
    "hand1+obj2": (3.0, 0.13),   # 1 kg hand + 2 kg object
}

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--actuator_profile", default="hw_final")
parser.add_argument("--unlimited", action="store_true", help="x20 peak torque / torque-speed line (measure the need)")
parser.add_argument("--seconds", type=float, default=6.0)
parser.add_argument("--ramp_s", type=float, default=2.0, help="ramp the arm targets from the stand over this long")
parser.add_argument("--window_s", type=float, default=1.5)
parser.add_argument("--kp", type=float, default=500.0)
parser.add_argument("--kd", type=float, default=5.0)
parser.add_argument("--solver_iters", type=int, nargs=2, default=(32, 4))
parser.add_argument("--out", type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app


def main() -> int:  # noqa: C901
    import gymnasium as gym
    import torch

    from dropbear_wbc.robots import dropbear_names as N
    from dropbear_wbc.robots.hw_actuators import LIMIT_FIELDS
    from dropbear_wbc.robots.mass_dr import BODY_PROPERTIES_JSON, WRIST_BODIES
    from dropbear_wbc.tasks.locomotion.config.dropbear import TASK_IDS  # noqa: F401
    from dropbear_wbc.tasks.registry import load_entry_point

    arm_joints = [f"{s}_{a}" for s in ("LH", "RH") for a in ARM]
    combos = [(p, ld) for p in POSES for ld in LOADS]
    task = "Dropbear-Velocity-Flat-Play-v0"
    env_cfg = load_entry_point(task, "env_cfg_entry_point")
    env_cfg.set_actuator_profile(args.actuator_profile)
    for act in env_cfg.scene.robot.actuators.values():
        for field, value in (("stiffness", args.kp), ("damping", args.kd)):
            gains = getattr(act, field, None)
            if isinstance(gains, dict):
                setattr(act, field, {j: (value if j in arm_joints else v) for j, v in gains.items()})
        if args.unlimited and act.__class__.__name__.startswith("Datasheet"):
            f = LIMIT_FIELDS["effort"]
            setattr(act, f, {j: 20.0 * v for j, v in getattr(act, f).items()})
            act.saturation_effort = {j: 20.0 * v for j, v in act.saturation_effort.items()}
    env_cfg.scene.robot.spawn.articulation_props.fix_root_link = True
    for name in list(vars(env_cfg.terminations)):
        if name != "time_out" and not name.startswith("_"):
            setattr(env_cfg.terminations, name, None)
    env_cfg.set_num_envs(len(combos))
    env_cfg.set_solver_iterations(*args.solver_iters)
    env_cfg.episode_length_s = args.seconds + 5.0
    env_cfg.sim.device = args.device
    env = gym.make(task, cfg=env_cfg)
    uw = env.unwrapped
    robot = uw.scene["robot"]
    dev = uw.device
    n = uw.num_envs

    # hand loads: extra mass on each wrist body, centre of mass moved toward the load
    props = json.loads(Path(BODY_PROPERTIES_JSON).read_text(encoding="utf-8"))["bodies"]
    widx = [robot.body_names.index(b) for b in WRIST_BODIES]
    masses = robot.root_physx_view.get_masses().clone()
    coms = robot.root_physx_view.get_coms().clone()
    for e, (_, ld) in enumerate(combos):
        add, dist = LOADS[ld]
        if add <= 0.0:
            continue
        for b, bi in zip(WRIST_BODIES, widx):
            com_b = torch.tensor(props[b]["com_b"])          # USD body frame; origin = the wrist-roll joint
            direction = com_b / com_b.norm()                # the servo bank lies along the forearm, past the wrist
            m0 = float(masses[e, bi])
            c0 = coms[e, bi, :3].clone()                     # PhysX COM (body frame), should equal com_b
            coms[e, bi, :3] = (m0 * c0 + add * dist * direction) / (m0 + add)
            masses[e, bi] = m0 + add
    ids = torch.arange(n, device="cpu")
    robot.root_physx_view.set_masses(masses, ids)
    robot.root_physx_view.set_coms(coms, ids)

    env.reset()
    term = uw.action_manager.get_term("joint_pos")
    act_names = list(term._joint_names)  # noqa: SLF001
    scale = term._scale  # noqa: SLF001
    offset = term._offset  # noqa: SLF001
    goal = torch.zeros(n, uw.action_manager.total_action_dim, device=dev)
    for e, (pose, _) in enumerate(combos):
        for side in ("LH", "RH"):
            for a, deg in POSES[pose].items():
                j = f"{side}_{a}"
                k = act_names.index(j)
                tgt = math.radians(-deg if (side == "RH" and a == "yaw") else deg)
                s = float(scale) if isinstance(scale, (int, float)) else float(scale[e, k])
                off = float(offset) if isinstance(offset, (int, float)) else float(offset[e, k])
                goal[e, k] = (tgt - off) / s
    clip = getattr(term.cfg, "clip", None)
    print(f"[arm_load] action scale {scale if isinstance(scale, (int, float)) else 'per-joint'}, clip {clip}, "
          f"max |action| {float(goal.abs().max()):.2f}", flush=True)
    steps = int(round(args.seconds / uw.step_dt))
    ramp = max(1, int(round(args.ramp_s / uw.step_dt)))
    win = int(round(args.window_s / uw.step_dt))
    cols = [(arm_joints.index(jn), act, k) for act in robot.actuators.values()
            for k, jn in enumerate(act.joint_names) if jn in arm_joints]
    tq, qd = [], []
    jidx = robot.find_joints(arm_joints, preserve_order=True)[0]
    for s in range(steps):
        env.step(goal * min(1.0, (s + 1) / ramp))
        if s >= steps - win:
            t = torch.zeros(n, len(arm_joints), device=dev)
            for i, act, k in cols:
                t[:, i] = act.applied_effort[:, k]
            tq.append(t)
            qd.append(robot.data.joint_vel[:, jidx])
    TS = torch.stack(tq)                      # (window, env, joint), signed
    T = TS.mean(0).abs()                      # the static hold: |mean signed torque|
    T_abs, T_std = TS.abs().mean(0), TS.std(0)
    QD = torch.stack(qd).pow(2).mean(0).sqrt()
    jpos = robot.data.joint_pos
    bpos = robot.data.body_link_pos_w
    pts = {}
    for side in ("LH", "RH"):
        pts[side] = [robot.body_names.index(b) for b in (f"{side}_RMD_X8_Pro_MIR8_MIR1__1__1", f"{side}_6mm_bearing__4__1",
                                                         f"{side}_shoulder_ex_al_interface_1")]
    rows = []
    for e, (pose, ld) in enumerate(combos):
        geo = {}
        for side, (sh, el, wr) in pts.items():
            up = bpos[e, el] - bpos[e, sh]
            fo = bpos[e, wr] - bpos[e, el]
            down = torch.tensor([0.0, 0.0, -1.0], device=dev)
            geo[side] = {"upper_arm_from_hanging_deg": round(math.degrees(math.acos(float((up / up.norm()) @ down))), 1),
                         "upper_arm_dir": [round(float(x), 2) for x in up / up.norm()],
                         "elbow_bend_deg": round(math.degrees(math.acos(max(-1.0, min(1.0, float(
                             (up / up.norm()) @ (fo / fo.norm())))))), 1)}
        rows.append({"pose": pose, "load": ld, "extra_kg": LOADS[ld][0], "load_dist_m": LOADS[ld][1],
                     "torque_Nm": {j: round(float(T[e, i]), 2) for i, j in enumerate(arm_joints)},
                     "abs_torque_Nm": {j: round(float(T_abs[e, i]), 2) for i, j in enumerate(arm_joints)},
                     "torque_std_Nm": {j: round(float(T_std[e, i]), 2) for i, j in enumerate(arm_joints)},
                     "joint_vel_rms": {j: round(float(QD[e, i]), 3) for i, j in enumerate(arm_joints)},
                     "motor_pos_deg": {j: round(math.degrees(float(jpos[e, ji])), 1) for j, ji in zip(arm_joints, jidx)},
                     "geometry": geo})
    out = {"tool": "tools/arm_load_test.py", "actuator_profile": args.actuator_profile, "unlimited": args.unlimited,
           "kp": args.kp, "kd": args.kd, "seconds": args.seconds, "window_s": args.window_s, "root": "fixed",
           "poses_left_deg": POSES, "loads": {k: {"extra_kg": v[0], "dist_m": v[1]} for k, v in LOADS.items()},
           "note": "extra mass is ON TOP of the CAD's 0.65 kg servo bank at each wrist (a real hand replaces it)",
           "rows": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(args.out), "envs": n}), flush=True)
    env.close()
    return 0


if __name__ == "__main__":
    rc = 1
    try:
        rc = main()
    except Exception:  # noqa: BLE001
        traceback.print_exc()
    from dropbear_wbc.isaac.launch import close_app_and_exit

    close_app_and_exit(app, rc)
