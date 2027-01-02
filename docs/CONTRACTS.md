# dropbear-wbc interface contracts (v1)

`dropbear-wbc` brings the Unitree H1/G1 whole-body-control ecosystem to Dropbear. It covers
BeyondMimic/unitree_rl_lab motion tracking, G1 motion libraries, a Unitree-style
low-level SDK, Newton sim2sim and, later, GMR, SONIC and teleop. Every component
implements against the contracts below. When a contract needs to change, edit this
file and describe the reason. Do not diverge silently.

## 0. Ground rules

- **Plant authority.** The user's verified USD is
  `$DROPBEAR_USD`,
  SHA-256 `45586414b065cd982d487cbd868fe982108b3b8ccec64d3dfcf629652ed8db0f`.
  - It is read-only. Never modify it.
  - Code may override the path through the environment variable `DROPBEAR_USD`.
  - Its structure: 93 rigid bodies, 117 joints, 28 authored drives (22 body motors plus 6 neck lead
    screws), and 27 loop closures excluded from the articulation. PhysX solves the
    closures as maximal-coordinate joints.
  - Joint and body dump: `docs/usd_tree_45586414.json` (limits in degrees, as authored).
- **Isaac runtime.** Isaac Sim 5.0 (`C:/isaac-sim`) with Isaac Lab 2.2.0 (`the Isaac Lab 2.2.0 checkout`).
  - Launch with `C:/isaac-sim/python.bat -u <script> --headless ...`.
  - Data accessors are torch tensors, which is the Isaac Lab 2.x API.
- **RSL-RL.** Vendor rsl-rl-lib **2.3.3** into `third_party/pydeps`. Our scripts prepend it to `sys.path`.
  - Never pip-install into `C:/isaac-sim/kit/python`. It contains 5.0.1, which is API-incompatible.
- **Disk.** C: has about 11 GB free.
  - Never write datasets, logs or caches to C:.
  - Everything goes under `<repo>` (logs in `logs/`, data in `data/`).
- **Concurrency.** A separate Codex agent works in `$DROPBEAR_CONTROL_DIR` and
  `dropbear-research` (a separate, read-only research checkout).
  - Treat both as **read-only**. Import code from them by path if useful, but never edit them.
  - `$DROPBEAR_UPSTREAM/*` holds read-only reference clones of upstream projects.
- **GPU lock.** Only one Isaac Sim / Newton GPU process may run at a time.
  - Acquire the lock by creating `.locks/gpu.lock` exclusively. It holds the owner name, PID and start time.
    PowerShell: `New-Item -ItemType File .locks/gpu.lock -ErrorAction Stop`.
  - If the lock exists, poll every 30 s for up to 60 min.
  - Always delete the lock in a `finally` block.
  - For tests, use headless mode and small `num_envs` (≤ 64 unless measuring throughput).
- **Evidence.** Every claim of "works" needs a command and its output log saved under `logs/`.
  Keep rejected results. Never present finite simulation as a successful behavior.

### 0.1 Plant defects and spawn-time fixes (added by the robot/task component, 2026-09-24)

Reason: as authored, the USD cannot move the way the robot does. The left knee is locked, the hip
motors stick, and three free bodies sit inside the knees. Each simulator must apply the same
fixes **in memory, at load time**, or its results are not comparable. The USD file on P: stays
untouched. The Isaac implementation is `dropbear_wbc.robots.spawn.apply_stage_fixes`, selected
by `make_dropbear_cfg(...)`. Evidence (before and after each fix):
`logs/robot_task/inspect_articulation_v1_usdfriction_orphans.*`, `..._v2.*`, `..._v3.*`,
`usd_joint_attrs_probe.log`, `usd_inertia_probe.log`.

- **Orphan bodies.** `LL_skateboard_bearing__10__1`, `LL_skateboard_bearing__11__1` and
  `RL_skateboard_bearing__11__1` have colliders but no joints. PhysX simulates them as free
  bodies inside the knee, and self-collision filtering does not cover them. **Deactivate them.**
  - The articulation therefore has **90 links**; the other 3 of the 93 USD rigid bodies are these
    orphans. NPZ `body_names` has B = 90.
  - It has 91 DOFs: 22 motors, 6 neck screws, and 63 passive DOFs. `*_Revolute115/117` are
    spherical joints and appear as `:0`, `:1` and `:2`.
- **Joint friction.** The USD sets `physxJoint:jointFriction` to 0.5 on
  `PG_left/right_leg_pitch/roll` and to 0.1 on `LL/RL_Revolute87`. PhysX scales this by the joint
  constraint force, so the loaded hips barely move: about 2% of a 0.2 rad step in 2 s (v2).
  After the fix they reach 96–99% in 0.25 s (v3). **Set it to 0.**
  - Isaac Lab 2.2's `ImplicitActuatorCfg.friction` does nothing on Isaac Sim 5.x.
    `write_joint_friction_coefficient_to_sim` edits a copy of `get_dof_friction_properties()`
    and never calls the setter. So override the USD attribute instead.
- **Left-knee closure axis.** `LL_Revolute121` is authored with axis **X**. Its mirror
  `RL_Revolute121` and every other knee four-bar joint use **Z**, with identical local frames.
  The X axis locks the left knee: a 0.3 rad step reaches 0.3% (v1, v2). **Override it to Z.**
  The left knee then behaves like the right one (v3).
- **Zero inertia.** `LH_bicep_1` and `RH_bicep_1` have diagonal inertia (2e-6, 0, 2e-6). PhysX
  rejects zero components for articulation links. **Raise them to 2e-6 kg·m².**
- **Kept as authored.** `physxJoint:maxJointVelocity` is 572.96 deg/s (10 rad/s) on the motors.
  The disabled `debugging_joint` produces a harmless warning.
- **Legacy config note.** The legacy `DROPBEAR_CFG` sets `max_angular_velocity=50.0`, and Isaac
  Lab reads that in **deg/s**. A spun body's speed decays from 3 to 0.3–0.5 rad/s within 1 s,
  against about 3.6 rad/s with 50 rad/s ≈ 2865 deg/s (inspect v1–v3, `angular_velocity_cap`).
  Our config uses 2865 deg/s.

### 0.2 Over-constrained parallel ankle: spherical tie-rod closures, ADOPTED DEFAULT (added by the calibration/settle component; adopted by the GPU pipeline component on the lead's decision, 2026-09-24)

**Status: adopted default. 2026-10-19: the user confirmed the real tie-rod top ends are revolute (pins), as authored, so the spherical default models a proposed hardware change (rod-end ball joints at the cranks), not the current robot ([ROADMAP.md](ROADMAP.md), open hardware decisions).** Every simulator retypes `LL/RL_Revolute111` and
`LL/RL_Revolute112` to `PhysicsSphericalJoint` **in memory at load time**, in the same mechanism as the 0.1 fixes.
The USD file on P: stays untouched.

- **Reason.** As authored, the ankle has Grübler mobility 0 instead of 2 (details below): PhysX binds on any foot
  roll, which limits ankle roll to about ±8 deg and stalls a single calf motor at about 50 % of a step. The real
  hardware almost certainly has rod-end (spherical) bearings there. **The user should confirm this on the robot.**
- **Implementation.**
  - Isaac: `dropbear_wbc.robots.spawn.DropbearUsdFileCfg.spherical_joint_overrides` (`retype_closure_to_spherical`
    fails closed on anything that is not an excluded loop closure), set by `make_dropbear_cfg(authored_ankle_tierods=None)`
    and by `isaac.quasistatic.QuasiStaticCfg` (calibration and settle).
  - Newton: `newton_sim.usd_fixes.apply_contract_fixes(..., authored_ankle_tierods=None)` via `PlantConfig`. SolverMuJoCo
    then maps each of the four closures to 1 CONNECT equality instead of the revolute's 2
    (`logs/gpu_pipeline/newton_ankle_probe.json`: 47 -> 43 equality constraints).
  - The joint list is `dropbear_names.SPHERICAL_JOINT_FIXES`. The articulation is unchanged (91 DOFs, 90 bodies),
    because the four joints are excluded from it.
- **Opt-out.** `DROPBEAR_AUTHORED_ANKLE=1` in the environment, `make_dropbear_cfg(authored_ankle_tierods=True)`,
  `QuasiStaticCfg(authored_ankle_tierods=True)`, `PlantConfig(authored_ankle_tierods=True)`, or `--authored-ankle` on
  `tools/calibrate_semantics.py`, `tools/settle_motion.py` and `tools/newton_bridge.py`. The opt-out plant is
  a variant, not the contract plant.
- **Provenance and fail-closed checks.**
  - The calibration records `authored_ankle_tierods` and a `plant_variant` string.
  - Settled NPZs record `meta.authored_ankle_tierods`. NPZs without the key predate the adoption and count as
    authored (`motion_npz.npz_authored_ankle`).
  - `motion_npz.validate_provenance(expected_authored_ankle=...)` refuses an NPZ from the other variant, because its
    settled passive ankle joints violate the other plant's closures. The tracking env passes the live spawn config.
- **Evidence** (all under `logs/gpu_pipeline/`):
  - Sweep `calib_sweep_v3.log`: closure gap max 1.19 mm, 0 samples > 3 mm. On the authored plant the max was
    21.3 mm, with 2410 samples > 3 mm.
  - Verify `calib_verify_v3.log`, 82 poses: gap max 1.17 mm (authored: 2.50 mm); map vs physics max 0.40 deg.
  - Ankle grid: 100 % valid (authored: 38 % / 34 %).
  - Comparison: `calib_v3_vs_v2_report.log`.
  - The old calibration is kept as `data/calibration/snapshots/dropbear_semantic_calibration_1a7161d3.json`.
- **Side effect: idle rod spin.** With both rod ends spherical, each tie rod can spin freely about its own axis (an
  S-S link). This does not move the foot, but the rod-end joints `*_Revolute115/117` can drift to arbitrary angles
  when settled under gravity (±1.8-2.8 rad in `data/motions/smoke/dropbear_static_stand.npz`). Consumers must not
  read meaning into those passive DOF values. *Added 2026-09-24 (review fix):* the spin is **undamped**, not a slow
  drift: Isaac applies no passive-joint damping (0.3), so a rod given 3 rad/s keeps 2.84 rad/s for 1 s with any
  configured damping (`logs/review_fixes/passive_damping/passive_damping_nodrive.json`).
- **Newton note.** MuJoCo's soft equalities never bound the authored ankle the way PhysX does: a single calf-motor
  step reaches 84 % (authored) vs 83 % (spherical) in Newton, against 53 % in PhysX (`newton_ankle_probe.json`).

The original analysis (calibration/settle component), kept for reference, follows.

- **Cause.** The ankle's crank-to-tie-rod joints `LL/RL_Revolute111` and `LL/RL_Revolute112` (loop closures) are
  authored as revolute joints whose axis is parallel to the calf-motor axis. Each tie rod therefore stays in a
  plane. The rod-to-foot ends (`*_Revolute115/117`) are spherical, but the foot attachment points sit about 16 mm
  above the ankle-roll axis. Any foot roll moves them sideways, which the planar rods cannot follow. In Grübler
  terms the ankle has mobility 0 instead of 2.
- **Effect in PhysX.** The effect does not depend on solver iterations (8, 16 and 32 give the same result:
  `logs/calibrate_settle/probe/`). Pure pitch, where both calf motors move together, closes. Differential motion
  (roll) opens those two closures: by up to 8-10 mm when one calf motor moves alone, and up to 21 mm at the grid
  corners.
  - With the calibration's 3 mm validity threshold, ankle roll is limited to about ±8 deg (pitch -40..+44 deg).
    Evidence: `logs/calibrate_settle/sweep_v2.log`, `diag_spherical_tierods_ankle_ranges.log`.
  - Moving `*_Revolute81` alone binds after about 50 % of a 0.3 rad step even with gravity off. A common-mode
    `67+81` step reaches 93 % (`logs/calibrate_settle/step_response/`). This explains the `Revolute81` stall
    in `logs/robot_task/inspect_articulation_v3.log`.
- **Diagnostic.** With the four joints retyped to spherical joints in memory, the whole 41x41 calf-motor grid closes
  to < 0.01 mm. Ankle roll then reaches -33..+23 deg at neutral pitch (left; right mirrored). Evidence:
  `logs/calibrate_settle/diag_spherical_tierods_sweep.log`, `raw/diag_spherical_tierods_sweep.npz`.
  - The real hardware almost certainly uses rod-end (spherical) bearings there.
  - Proposed 0.1 fix, for the plant owner to decide: retype `*_Revolute111/112` to `PhysicsSphericalJoint` at
    spawn. Adopting it requires re-running `tools/calibrate_semantics.py` (about 3 GPU minutes) and re-settling
    the motions. *(Adopted 2026-09-24, see the status block above. The calibration was re-run as v3 and the demo
    clips were re-settled.)*

### 0.3 Passive-joint damping: Isaac applies NONE; every simulator uses 0 (MEASURED; rewritten by review_fixes, 2026-09-24)

Reason: the legacy config's passive damping (50 N·m·s/rad) never acted in Isaac, while Newton applied it. That made
Newton's knee and elbow four-bars ~10³ N·m·s/rad stiffer than the plant the policies were trained on.

- **Measurement** (`tools/probe_passive_damping.py` -> `logs/review_fixes/probe_passive_damping.log`,
  `passive_damping/passive_damping_{nodrive,driveapi}.json`; root fixed, gravity off, 32/4, damping 0/0.5/5/50 written
  per env). On the contract spawn the PhysX read-back (`get_dof_dampings`) shows the written values, but a freed elbow
  and knee four-bar and a spinning tie rod evolve **identically to 4 decimals** for all four values. Cause: Isaac Lab
  writes damping as a drive parameter, and none of the 55 movable passive tree joints has an authored
  `UsdPhysics.DriveAPI` (the 28 drives are motors and neck screws). With a DriveAPI added in memory the damping acts
  on the passive revolute joints (d=5 stops a freed elbow within 20 ms) but still not on the spherical rod-end DOFs.
- **Contract (changed).** The contract plant's passive-joint damping is **0** (armature 0.01 only).
  - Isaac: `make_dropbear_cfg(passive_damping=0)` by default (`dropbear_names.EFFECTIVE_PASSIVE_DAMPING`), physically
    identical to the legacy request. `passive_drive_api=True` is an OPT-IN variant that authors drives so a non-zero
    value acts (revolute passive joints only); it is not the contract plant. The calibration/settle `QuasiStaticCfg`
    passive damping (0.5) is equally inert.
  - Newton: `sdk.motors.PASSIVE_DAMPING = 0` (was 50; `LEGACY_PASSIVE_DAMPING = 50` keeps the old value), used by
    `newton_sim.plant.PlantConfig` and `tools/newton_bridge.py --passive-damping`. Runs before 2026-09-24 13:00 used 50.
- **Sim2sim consequence** (wave policy, CPU MuJoCo C, `logs/review_fixes/sim2sim/`, one deterministic run each): at
  the bridge's default 2 ms step, passive damping 50 falls after 1.88 s of policy, 5 after 2.42 s, 0.5 completes the
  clip (joint error 0.58 rad), 0 falls at 7.74 s; **0 with stiffer closures (`--diag-eq-solref 0.004 1`) completes the
  clip at 2 ms with joint error 0.285 rad** (Isaac 0.31). The earlier conclusion that Newton needs a 0.5 ms step was
  confounded by this mismatch (docs/SDK.md 8.6).
- **Previous teleop observation, kept.** With damping 50 the elbow motor saturated at 40 N·m and reached about half of a
  0.3 rad step in 2 s; with 0.5 it settled to 0.004 rad (`logs/teleop/probe_elbow_*_analysis.log`). Newton's forearm
  angle differs from the Isaac-calibrated elbow table by about 0.05 rad on the 0.5 plant
  (`tools/analyze_teleop_probe.py` "actual" column).

The original note (teleop component), superseded by the measurement above, follows.

- **Setting.** Every passive DOF gets the legacy `parasitic_*` damping of 50 N·m·s/rad: `robots.dropbear` actuator
  groups in Isaac, and `newton_sim.plant` / `tools/newton_bridge.py --passive-damping` (default 50) in Newton.
- **Newton.** MuJoCo applies the damping. The elbow four-bar has five passive joints (`*_Revolute32/41/42/44/123`),
  and its ~4.5:1 ratio reflects the damping to the elbow motor on the order of 10³ N·m·s/rad. Fixed base, gravity
  feed-forward, elbow motor kp 150-600:
  - the motor saturates at its 40 N·m limit;
  - it reaches only about half of a 0.3 rad step in 2 s;
  - with passive damping 0.5 it settles to 0.004 rad.

  Evidence: `logs/teleop/probe_elbow_pd50_analysis.log`, `probe_elbow_pd0.5_analysis.log`,
  `probe_elbow_contract_final_analysis.log`, `verify_gpu_fig8v3_{contract,pd0.5}_summary.json`.
- **Isaac.** The calibration's elbow step responses are identical for passive damping 50 and 0.5
  (`logs/calibrate_settle/probe_step_response.log`), so the damping apparently has no effect there. The semantic
  calibration sweep itself used 0.5.
- **Consequence.** The knee four-bars carry the same damping. A policy trained in Isaac will meet much stiffer
  (slower) four-bar knees and elbows in the Newton bridge. Measure or align before judging sim2sim.
- **Also observed** (diagnostic 0.5 plant, under gravity): Newton's forearm angle differs from the Isaac-calibrated
  elbow table by about 0.05 rad (`tools/analyze_teleop_probe.py` "actual" column).

## 1. Motor contract `dropbear-wbc-motors-v1` (22 body motors)

The order follows the G1 SDK: legs first, then arms. The index is the SDK slot.

| idx | USD joint | semantic role (to be confirmed by calibration) |
|---:|---|---|
| 0 | PG_left_leg_pitch | left hip (roll-like) |
| 1 | PG_left_leg_roll | left hip (yaw-like) |
| 2 | LL_hip_joint | left hip pitch |
| 3 | LL_knee_actuator_joint | left knee crank (four-bar input) |
| 4 | LL_Revolute67 | left calf motor A (parallel ankle) |
| 5 | LL_Revolute81 | left calf motor B (parallel ankle) |
| 6 | PG_right_leg_pitch | right hip (roll-like) |
| 7 | PG_right_leg_roll | right hip (yaw-like) |
| 8 | RL_hip_joint | right hip pitch |
| 9 | RL_knee_actuator_joint | right knee crank |
| 10 | RL_Revolute67 | right calf motor A |
| 11 | RL_Revolute81 | right calf motor B |
| 12 | LH_yaw | left shoulder (pitch-like) |
| 13 | LH_pitch | left shoulder (yaw/abduction-like) |
| 14 | LH_roll | left upper-arm roll |
| 15 | LH_elbow_joint | left elbow (four-bar input; this USD drives it) |
| 16 | LH_wrist_roll | left wrist roll |
| 17–21 | RH_yaw, RH_pitch, RH_roll, RH_elbow_joint, RH_wrist_roll | right arm |

- **Neck.** `head_LeadScrew1..6` are prismatic joints held by PD at their init value. They are
  never part of the locomotion/tracking action.
- **Passive joints.** Every other articulation joint is passive: no stiffness and **no damping** (armature 0.01).
  *Corrected 2026-09-24:* this used to say "damping as in the legacy `DROPBEAR_CFG`" (50), a value PhysX never applied
  (0.3). Never command or randomize passive joints independently. A reset writes the full, physically settled joint
  state recorded in the motion NPZ.
- **Python constant.** `dropbear_wbc.robots.dropbear.MOTOR_NAMES` (tuple of 22). Pass `preserve_order=True`
  to every `find_joints` call.

### 1.1 Foreign Dropbear contracts: dropbear_control / dropbear-research drift (item 469, 2026-12-13)

Two other Dropbear stacks describe a 22-motor robot that is **not** `dropbear-wbc-motors-v1`:

- `dropbear_control` f48c8f0 (Hyperspawn fork of robit-man/dropbear_control, no licence file):
  `integrations/gr00t_wbc/config/dropbear_embodiment.json` (schema `dropbear-sonic-embodiment-v1`) and the ROS 2 guard
  `ros2_control/.../contract.py`;
- `dropbear-research` 56e12bf (CC BY-NC-SA 4.0): `dropbear_walk/dropbear_control_contract.py:99-105` `MOTOR_JOINTS`,
  which pins robit-man/dropbear_control 3143ff2.

This repository stays canonical for the motor contract. The differences:

| Topic | dropbear_control / dropbear-research | dropbear-wbc (this contract) |
|---|---|---|
| Elbow motor | `LH/RH_Revolute41` (`dropbear_embodiment.json:225-231`, actions 15/20) | `LH/RH_elbow_joint` (slots 15/20); `*_Revolute41` is a passive four-bar pin (`sdk/motors.py` `PASSIVE_ARM_HEAD_JOINTS`) |
| Action order | calf-first: LL_Revolute81, LL_Revolute67, RL_Revolute67, RL_Revolute81, knees and hip pitch interleaved, PG hips, then arms | legs L (PG pitch, PG roll, hip, knee, Revolute67, Revolute81), legs R, arms L, arms R (table above) |
| Plant USD | `ef4434e0...` (Hyperspawn/dropbear_rl 3c37aed, 421,104,436 B; `dropbear_embodiment.json:23`), 93 bodies / 83 dynamic coords | `45586414...` (421,240,046 B), 90 bodies / 91 DOFs. dropbear_control's own web/physics manifests also pin 45586414 |
| Motor models | calves RMD-X8; knee, PG hips RMD-X10-S2; hip pitch and shoulder pitch RMD-X10; rest RMD-X8 ("unverified") | hw_final (`robots/hw_motor_specs.py` `JOINT_MOTOR_MAPS["final_2026_11_27"]`): calves X6-60; PG_*_pitch and *_hip_joint X8-120; PG_*_roll X10 1:7; knee X10-200 V4.1; LH/RH_yaw X10 1:7; *_pitch and elbow X6-60; *_roll and wrist X8-Pro 1:9. All 12 leg entries differ |
| Position limits | +-pi on 18/22 actions (knees 0..pi). Elbow [-1.047, 1.309] rad in the embodiment but [0, 2.62] rad in the ROS guard (`contract.py:86`), inconsistent inside the repo | per-joint USD limits plus the deploy `target_clip` / FSM gates |
| Policy rate | research: sim dt 1/120 s, decimation 2 -> **60 Hz** (`dropbear_walk_env_cfg.py:19,28`); dropbear_control embodiment 50 Hz | 50 Hz (step_dt 0.02) |
| Effort / gains | research `isaaclab_asset/dropbear.py:591-645`: hips 200 N*m (1.67x X8-120 peak), knee 300 N*m kd 12 (1.76x X10-200; kd > 5 is not wire-legal), ankles 80 N*m, arms 40 N*m | `LEGACY_ACTUATOR_GROUPS` in sim; hw_final peak torque and the motion-mode kd <= 5 field on the robot |
| Calf CAN IDs | 0x141 L outer (Revolute81) ... 0x144 R outer | same after item 467 (`hw_motor_specs.py`, commit 0154) |

Rules:

- Map anything from those stacks **by joint name only**, never by index: an index map scrambles all 22 slots.
- Even by name, a stream that commands `*_Revolute41` drives a joint this plant does not actuate, and a plant pinned
  at `ef4434e0` is a different robot. Policies and checkpoints from dropbear-research (60 Hz, ef4434e0, calf-first,
  Revolute41) cannot run on this deploy stack.
- **Guard.** `dropbear_wbc.sdk.embodiment_guard` (stdlib only) raises `ForeignEmbodimentError` (a `ValueError`):
  - `check_embodiment()` / `load_embodiment()` refuse an embodiment description whose actuated joint set is not the
    22 motors, whose USD pin is not 45586414 (the known foreign pin is named in the error), whose `motor_contract` is
    not `dropbear-wbc-motors-v1`, or whose order differs from the SDK slot order. `allow_name_mapping=True` accepts a
    different order and returns the by-name slot map. CLI:
    `python -m dropbear_wbc.sdk.embodiment_guard <embodiment.json> [--by-name]` (exit 1 = refused).
  - `deploy.config.load_sidecar` / `load_deploy_yaml` call it before any name becomes an SDK slot: `joint_names` must
    be distinct contract motors (passive `*_Revolute41`, other passive joints and neck screws are named as such);
    a recorded `usd_sha256` must be 45586414 (a prefix of 8+ hex digits is accepted);
    a recorded `motor_contract` (sidecar `dropbear_tracking.motor_contract`) must be `dropbear-wbc-motors-v1`;
    and a deploy.yaml that has both `joint_names` and `joint_ids_map` must agree by name.
  - The guard has no override. A real plant change updates `paths.USD_SHA256` and this section together.

## 2. Semantic ("PR"/serial output) joint space `dropbear-semantic-v1`

The semantic DOFs use G1 names and sign conventions, so G1/H1 motion maps by name:

```
left_hip_yaw left_hip_roll left_hip_pitch left_knee left_ankle_pitch left_ankle_roll
right_hip_yaw right_hip_roll right_hip_pitch right_knee right_ankle_pitch right_ankle_roll
left_shoulder_pitch left_shoulder_roll left_shoulder_yaw left_elbow left_wrist_roll
right_shoulder_pitch right_shoulder_roll right_shoulder_yaw right_elbow right_wrist_roll
```

- **World frame.** x forward, y left, z up. Each semantic angle is a rotation about the G1
  axis for that joint:
  - pitch about +y;
  - roll about +x;
  - yaw about +z;
  - knee flexion positive (G1 convention);
  - elbow: the exact G1 `*_elbow_joint` convention, which is **not** flexion-positive. 0 means the forearm
    points forward and +pi/2 means a straight arm (G1 shoulder-yaw and wrist-roll axes parallel). Positive
    is extension.
    - *Reason for change (motion pipeline, 2026-09-24):* the earlier wording said "elbow flexion
      positive", which contradicts G1. This was verified with MuJoCo and the numpy FK
      (`logs/motion_pipeline/probe_g1_elbow_convention.log`,
      `logs/motion_pipeline/probe_g1_elbow_straight_definitions.log`). The calibration uses the same
      convention (`calib_build.py` `conventions.elbow`).
- **Mapping G1 motion.** The semantic axes are idealised: exact +x/+y/+z, and hips and shoulders are
  YXZ Euler angles of zero-referenced segment frames. G1's own hip-roll axis is tilted 10 deg and its
  shoulder-pitch axis 16 deg, so a literal by-name copy of G1 joint values is off by up to ~15 deg at
  the shoulder.
  - `dropbear_wbc.motion.g1_to_dropbear` therefore converts G1 joint values into these segment-frame
    semantics (`joint_mapping="anatomical"`, the default). Knee, ankle, elbow and wrist roll still map
    by value.
  - `joint_mapping="by_name"` keeps the literal copy. Each clip's sidecar reports the per-joint
    difference between the two.
- **Semantic zero.** The Dropbear configuration closest to the G1 zero pose: legs straight
  vertical, feet flat, arms hanging down beside the body. Calibration measures the motor values
  at this pose.
- **Calibration output.** `data/calibration/dropbear_semantic_calibration.json`, schema
  `dropbear-semantic-calibration-v1`. It contains:
  - For each semantic DOF: the motors used, the map type (`linear` with sign/offset/scale, `lut1d`,
    or `lut2d` for the 2-motor ankle), forward tables (motor → semantic), inverse tables
    (semantic → motor), and the valid range.
  - `semantic_zero_motor_pos` (22).
  - `standing_motor_pos` (22): the pose used as the default and reset pose.
  - `key_bodies`: `root` (`world`), `anchor` (a chest-level body rigidly attached to the torso),
    plus pelvis, thigh, shank, foot, upper_arm, forearm, hand and head for each side, where
    applicable.
  - Rest-pose transforms, and measured segment lengths (hip→knee, knee→ankle, shoulder→elbow,
    elbow→wrist, standing hip height).
  - The provenance of every measurement: script, log and USD SHA.
- **Python API.** `dropbear_wbc.kinematics.semantic.SemanticMap.load(path)` provides
  `semantic_to_motor(q_sem[...,22]) -> q_motor[...,22]` and `motor_to_semantic(...)`. It is
  vectorized with numpy and clips to valid ranges while reporting saturation.

### 2.1 Calibration details (added by the calibration/settle component, 2026-09-24)

Reason: the measured plant needs one more map type, and consumers need the validity rules. Everything here is
additive, and the SemanticMap API is unchanged.

- **Where it comes from.** `tools/calibrate_semantics.py`: `--stage sweep` then `fit`, then `verify` and `fit`
  again. Logs of the current calibration (v3, CONTRACTS 0.2 plant): `logs/gpu_pipeline/calib_sweep_v3.log`,
  `calib_fit_v3_final.log`, `calib_verify_v3.log`. Logs of v2 (authored ankle): `logs/calibrate_settle/sweep_v2.log`,
  `fit_v2_final.log`, `verify_v2.log`.
  - The sweep runs on a gravity-free, root-fixed plant with the 0.1 fixes, 16/4 iterations and 128 parallel envs.
    It uses fixed ramp/hold stages and judges convergence by position and closure gap.
  - Samples with a loop-closure gap > 3 mm are outside the valid range: a `lut1d` is truncated and a `lut2d`
    node is marked invalid.
  - *Added 2026-09-24 (review fix).* `--raw` / `--verify-raw` have no hard-coded defaults any more (they pointed at the
    v2 authored-ankle evidence); omitted, they come from the provenance of the calibration at `--out`. GPU stages
    refuse to overwrite an existing raw without `--force`, and `fit` fails when the sweep and verify raws differ in
    plant variant (`calib_build.plant_variant_mismatch`: `authored_ankle_tierods`, `contract_fixes`, diagnostics).
    `robots.defaults.load_standing_motor_pos` fails closed on a calibration of the other ankle variant (a missing
    `authored_ankle_tierods` counts as authored, as for NPZs) or a DIAGNOSTIC `plant_variant`.
- **Map type `serial3`** (hips and shoulders).
  - It maps the three motors of a serial chain to (pitch, roll, yaw), the YXZ Euler angles of the segment's
    zero-referenced orientation. The mapping is exact, through the measured screw axes.
  - The `serial_groups.<side>_<hip|shoulder>` block holds `chain_motors`, `axes_root`, `slopes`, `R_rest`,
    `R_ref`, the linear guess (`role_motors`, `linear_scale`, `linear_offset`) and `semantic_box`.
  - Why it exists: Dropbear's hip chain runs roll -> yaw -> pitch, where G1 runs pitch -> roll -> yaw, and the
    hip yaw/pitch axes are tilted 10 deg. On the 82 physics verify poses, per-DOF linear hip maps were off by up
    to 22 deg; `serial3` stays within 0.23 deg (`logs/calibrate_settle/serial3_vs_linear_on_verify.log`).
  - The per-DOF `scale`/`offset` stay in the file as the linear approximation.
  - The `valid_range` of a `serial3` DOF is the bounding box over motor-limit combinations. `single_dof_range`
    is that DOF moved alone.
  - A request inside the box that needs out-of-limit motors is clipped in motor space. `SaturationReport.used`
    is then the orientation actually reached.
- **Semantic zero.** "Feet flat" means the sole bottom plane (a convex-hull fit) is horizontal. The authored rest
  pose has the soles pitched 3.3 deg toe-up.
  - At the semantic zero the knee crank is at 3.75 deg (straightest leg), and the elbow motor at 21 deg (G1
    elbow 0, forearm forward).
  - `standing_motor_pos` has knee 20 deg, hip pitch -6.3 deg, ankle pitch -13.5 deg (soles flat) and elbow
    72.8 deg (G1 convention).
- **Knee.** The knee is a polycentric four-bar: long rockers from the hip area carry the shank. The semantic
  knee is the rotation of the shank body relative to the thigh body.
  - `segment_lengths.hip_to_knee` and `knee_to_ankle` form a pivot model with the knee on the hip-ankle line.
    It reproduces the real ankle centre only to about 3 cm RMS over the full flexion range.
  - The exact leg length vs knee angle is in `geometry.per_side.<side>.hip_ankle_distance_vs_knee`.
- **Measured ranges** (deg; left side, right side mirrored):

  | joint | range |
  |---|---|
  | knee | -4.9..47.2, from the 0-30 deg crank; mean gain 1.76 |
  | elbow (G1 convention) | -32.8..88.5, i.e. 1.5..123 deg of flexion; gain -4.1 |
  | ankle pitch | -40.5..44.0 (right -44.2..42.7) |
  | ankle roll | -33.3..+23.0 at neutral pitch (\|pitch\| < 3 deg); -44.9..+32.7 over the whole grid. Right: -23.3..+37.3 and -30.3..+48.1 |
  | hip pitch / roll / yaw (single DOF) | -50..28 / -15..30 / -31..28 |

  *Updated 2026-09-24 (calibration v3, `logs/gpu_pipeline/calib_v3_vs_v2_report.log`).* The ankle rows are for the
  0.2 default plant with spherical tie rods. On the authored ankle (v2, snapshot `1a7161d3`), roll was about ±8 deg.
  The standing pose changed by at most 0.3 mrad.

  The G1 motion that exceeds these ranges is clipped by `semantic_to_motor` and reported per clip.

### 2.2 Derived serial model `dropbear_serial` (added by the serial-model/GMR component, 2026-09-24)

Reason: GMR, SONIC motion_lib, mjlab and ProtoMotions need a serial kinematic tree whose joints form the command
space. This section is additive. It gives downstream code a stable set of guarantees and does not change sections 0–2.

- **Status: DERIVED, NOT CANONICAL.** The model is `data/robot/dropbear_serial.xml`, plus `_motionlib.xml`, `_scene.xml`
  and the metadata file `dropbear_serial.json`. The USD remains the plant, and motors are reached only through
  `SemanticMap.semantic_to_motor`.
- **Regeneration.** Run `tools/build_serial_mjcf.py`. It builds the model from the current calibration and the raw
  sweep named in the calibration's provenance.
  - `dropbear_serial.json` records the calibration SHA-256 the model was built from.
  - `tests/test_serial_mjcf.py` fails when that SHA-256 no longer matches the current calibration.
- **Guarantees.**
  - The 22 hinge joints have the same names as the semantic DOFs, and their values are semantic angles.
  - The joint ranges are the SemanticMap valid ranges. For `serial3` and `lut2d` joints these are bounding boxes.
  - The free root is `pelvis`, placed at `rest_transforms.pelvis_in_root`. The USD root pose is recovered as
    `world = pelvis * inv(pelvis_in_root)`.
  - `usd_<body>` sites mark the key and tracked USD bodies of 5.1.
  - Every joint axis is an integer unit vector.
- **Accuracy** (docs/SERIAL_MODEL_AND_GMR.md section 4).
  - Orientations are exact to within 0.6 deg.
  - The pelvis, anchor, head and upper arms are exact to within 1.1 mm.
  - Hand positions are within 8 mm at p95.
  - Foot positions are 8–11 mm at p50 and up to about 47 mm at the maximum. The cause is structural: the hip chain
    order differs and the knee four-bar is polycentric.
  - Do not use serial-model FK where plant-accurate foot positions matter. Use `CalibrationFK` (MeasuredFK) instead.
- **GMR clips.** Clips retargeted by GMR on this model use `retarget_method` `gmr-serial-v1` and follow section 3
  unchanged. The shoulder comfort bounds and motor-limit constraints that the GMR runner adds are retargeting choices,
  recorded in each sidecar. They are not contract ranges.

## 3. Dropbear motion CSV `dropbear-motion-csv-v1` (retarget output → settle input)

- **File.** `data/motions/<source>/<clip>.csv`, with a header row.
- **Columns.** `root_x, root_y, root_z, root_qx, root_qy, root_qz, root_qw`, then the 22 motor angles
  (radians) in motor-contract order, with column names equal to the USD joint names.
  - Root = the pose of articulation root body `world` in the world frame, in meters, with an xyzw quaternion.
  - The settle tool corrects `root_z` against the ground, so it may be approximate.
- **Sidecar.** `<clip>.json` holds:
  - `fps`;
  - `source` and `source_file`;
  - `source_license`;
  - `retarget_method`;
  - `semantic_names` plus an optional `semantic_trajectory` path;
  - `contact_hint` (per-frame left/right foot contact booleans, if known);
  - `notes`;
  - *added 2026-09-24:* `calibration` provenance with `calibration_sha256`, `authored_ankle_tierods` and `plant_variant`
    of the calibration whose SemanticMap produced the motor columns. `tools/settle_motion.py` (v2.2) refuses a clip
    from the other ankle variant and records `meta.source_calibration` (sidecars without the fields: variant unknown).

### 3.1 Library v4 file versions (added by the foot_contact track, 2026-09-24)

Reason: the library was rebuilt with the foot-contact stage while a finished training run references a settled NPZ of
the previous CSV. Additive; the file formats are unchanged.

- `data/motions/<source>/<clip>.csv` / `.json` are the CURRENT (v4) retarget: foot-contact stage
  (`dropbear_wbc.motion.foot_contact`, DECISIONS 2026-09-24), 50 Hz, motor-step projection 0.18 rad/frame. The sidecar
  records the stage report (`g1_mapping.foot_contact_stage` or `metrics.foot_contact_stage`) and
  `metrics.plant_gates_predicted`.
- `<clip>_v3.csv` / `.json` are the previous CSVs (`tools/archive_motion_version.py`; sidecar `archived` block). A legacy
  `<clip>.npz` (e.g. `unitree_rl_lab_mimic/G1_Take_102.npz`) was settled from the v3 CSV, not from the current one.
- The v4 settle output is `<clip>_v4.npz` (`tools/settle_motion.py --out-suffix _v4`) with `<clip>_v4.validation.json`.
- `data/motions/catalog.json` (v4) lists per clip `npz`, `status` / `verdict` (validator), physics and predicted gates;
  the v3 catalog is `catalog_v3.json`.

## 4. Motion NPZ `dropbear-motion-npz-v1` (settle output → tracking env input)

This is a superset of the BeyondMimic NPZ. All frames are at the policy rate (50 Hz).

| key | shape | meaning |
|---|---|---|
| `fps` | () | 50 |
| `joint_pos`, `joint_vel` | (T, J) | ALL articulation joints (motors + passive + neck), Isaac joint order, physically settled |
| `body_pos_w` | (T, B, 3) | world frame, ground at z = 0, env origin at (0,0) |
| `body_quat_w` | (T, B, 4) | wxyz |
| `body_lin_vel_w`, `body_ang_vel_w` | (T, B, 3) | |
| `joint_names` | (J,) str | Isaac articulation order |
| `body_names` | (B,) str | Isaac articulation order |
| `motor_names` | (22,) str | motor contract |
| `closure_residual_m` | (T,) | worst loop-closure anchor gap after settle |
| `meta` | () str | JSON: source sidecar + settle parameters + USD SHA + tool versions |

The tracking env must verify `joint_names` and `body_names` against the live articulation and fail closed.

## 5. Tracking task `dropbear-tracking-v1` (BeyondMimic MDP port)

- **Gym ids.** `Dropbear-Tracking-Flat-v0` for training and `Dropbear-Tracking-Flat-Play-v0` for playback.
- **Actions.** `JointPositionAction` on the 22 motors only, with `preserve_order=True` and
  `use_default_offset=True`. The default is `standing_motor_pos` when available.
- **Observations.** Joint observations cover the 22 motors only. The command is the reference
  motor `joint_pos` + `joint_vel` (22 + 22).
- **Reset (RSI).** Write the FULL settled `joint_pos`/`joint_vel` row plus the root state from the NPZ.
  - Additive noise goes on the 22 motors only.
  - The `randomize_joint_default_pos` startup event is limited to the 22 motors.
- **Bodies.** The anchor is the chest-level torso body, not `world`, whose frame origin sits
  about 12.5 cm below the soles.
  - Terminations use the anchor and end-effector bodies (feet and hands).
  - Undesired contacts cover everything except the foot bodies
    (`LL/RL_skateboard_bearing_left_2`, `LL/RL_basis_left_1`) and the hands.
- **Timing.** dt 0.005, decimation 4 (50 Hz).
- **Solver.** 32 position / 4 velocity iterations by default. This is configurable, and its
  throughput impact must be measured.
  - *Measured (robot/task component, 2026-09-24; `logs/robot_task/throughput_matrix_run.log`).* Env-steps/s
    for the training config with zero actions, at 8/4, 16/4 and 32/4 iterations: 2118/2024/1605 at 256 envs,
    7501/6302/4693 at 1024 envs, 13493/11126/8066 at 2048 envs. Total GPU memory was 4.2, 5.1 and 6.4 GB.
    Loop-closure gaps while holding the stand had p95/max of 0.99/1.05 mm at 8/4, 0.40/0.55 mm at 16/4 and
    0.30/0.32 mm at 32/4. The worst closure is the ankle tie rod `*_Revolute112`.
  - *Recommendation.* Train at **8/4 with 2048 envs**. It is the cheapest setting and its gaps stay far
    below 3 mm. Replay and evaluate at 32/4 as a solver-slack check. The 32/4 default of `make_dropbear_cfg`
    is unchanged. Pass `--solver_iters 8 4` to `scripts/train.py`.

### 5.1 Tracking implementation details (added by the robot/task component)

Reason: deploy code and NPZ producers need the exact conventions the trained policies assume.
All of this is additive.

- **Code.**
  - Robot: `source/dropbear_wbc/robots/` (`dropbear_names.py` is pure Python).
  - Task: `source/dropbear_wbc/tasks/tracking/`.
  - Scripts: `scripts/train.py` and `scripts/play.py`. Evidence is in `logs/robot_task/`.
- **Anchor.** The anchor is `head_5mm_ujoint_base__5__1`, attached to `world` by the fixed joint
  `head_Platform_Base_Joint1` and sitting at z ≈ 1.64 m at rest. Verified rigid:
  < 0.002 mm / 5e-5° while the robot spins at 3.9 rad/s.
  - Observations and rewards use its **raw link frame**, as in BeyondMimic. Its rest orientation
    in the root frame is (0.5, 0.5, 0.5, 0.5), so the link's z axis points forward.
  - Only `bad_anchor_ori` uses the world-aligned frame `q_link * (0.5, -0.5, -0.5, -0.5)`, so that
    projected-gravity z detects roll as well as pitch.
- **Tracked bodies (14, in order).**
  1. Anchor.
  2. Left leg: `LL_RMD_X10_S2_MIR4__3_Stator_1` (thigh), `LL_double_bracket_10deg_MIR_MIR_MIR_1` (shank),
     `LL_skateboard_bearing_left_2` (foot).
  3. Right leg: the same bodies with the `RL_` prefix.
  4. Left arm: `LH_RMD_X8_Pro_MIR8_MIR1__3__1` (upper arm), `LH_6mm_bearing__4__1` (forearm),
     `LH_shoulder_ex_al_interface_1` (hand).
  5. Right arm: the same bodies with the `RH_` prefix.
  6. `head_u_joint_center__8__1` (head).

  A motor sweep confirmed which motor drives each body (`EXPECTED_BODY_DRIVERS`,
  `inspect_articulation_v3.json`).
- **End effectors (terminations).** Feet: `LL/RL_skateboard_bearing_left_2`. Hands:
  `LH/RH_shoulder_ex_al_interface_1`.
- **NPZ velocity convention.** `body_pos_w` and `body_quat_w` are link-frame poses.
  `body_lin_vel_w` is the **centre-of-mass** linear velocity of each body (Isaac Lab's
  `body_lin_vel_w`). This matters for `world`, whose frame origin is about 1.4 m below its CoM.
  - Reset writes the `world` row with `write_root_state_to_sim`: link pose plus CoM velocity.
  - Producers that differentiate link positions must convert: `v_com = v_link + w × r_com`.
- **Actions.** Per motor, `q* = default + scale * a`, with `scale = 0.25 * effort_limit / kp`
  (BeyondMimic's rule): arms 0.2, hips 0.333, knees 0.375, ankles 0.25.
- **Policy observations (125).**
  - `command` 44: reference motor positions (22), then velocities (22).
  - `motion_anchor_pos_b` 3 and `base_lin_vel` 3. Both are sim-only.
  - `motion_anchor_ori_b` 6 and `base_ang_vel` 3.
  - `joint_pos_rel` 22, `joint_vel_rel` 22 and `last_action` 22.
- **Export (`scripts/play.py --export`).**
  - `policy.json` in the `dropbear-policy-sidecar-v1` schema (6.1). It also has a
    `dropbear_tracking` block with the layout, normalizer, provenance and parity results.
  - `policy_motion.onnx` with BeyondMimic I/O (`obs`, `time_step`). The embedded reference holds
    the 22 motor columns and the 14 tracked bodies.
  - `policy.onnx` and `policy.pt`, which map obs to actions. The observation normalizer is baked in.
- **Fail-closed inputs (added 2026-09-24, robot/task continuation).** Reason: the calibration and settle
  components now write real files, and a stale or rejected file must not silently train a policy.
  - Motion NPZ (`motion_npz.validate_provenance`, called by the motion command): `meta.schema`, if present,
    must be `dropbear-motion-npz-v1`. `meta.status == "rejected"` (the `tools/settle_motion.py` quality
    gate) is refused unless `MotionCommandCfg.allow_rejected_motion`. `meta.usd_sha256`, if present, must be
    the contract SHA; the check is skipped when `$DROPBEAR_USD` overrides the plant. The name/order checks of
    section 4 run first. Extra keys (`frame_flags`, `motor_target`, ...) are ignored.
    *Added 2026-09-24 (0.2 adoption):* `meta.authored_ankle_tierods` (missing = authored) must match the env's
    plant variant (the spawn config's `spherical_joint_overrides`), otherwise the NPZ is refused.
  - Calibration (`robots.defaults.load_standing_motor_pos`): besides schema, completeness, finiteness and
    hard limits, `motor_names` (if present) must equal the motor contract **in order**, and `usd_sha256`
    (if present) must be the contract SHA (skipped under `$DROPBEAR_USD`). `$DROPBEAR_CALIBRATION_JSON`
    overrides the path. The calibration path, SHA-256, `created` and `plant_variant` are recorded in
    `run_info.json` (`default_pose_info`) and in the export sidecar.
  - *Added 2026-09-24 (review fixes).*
    - Validation verdict: a sibling `<clip>.validation.json` (`dropbear-motion-validation-v1`, written by
      `tools/validate_motion_npz.py --write-verdicts`, with the NPZ's `npz_sha256`) whose `verdict` is `rejected` is
      refused like `meta.status == "rejected"` (also when stale). An exploratory run needs
      `scripts/train.py --allow_rejected_motion` (recorded in `<run>/motion_acceptance.json`, inherited by resumed
      chunks, checked against the motion SHA-256); `run_info.json`, the play summary and the export sidecar
      provenance carry `motion_validation` and `allow_rejected_motion`.
    - Reference dynamics gate (`settle.quality.motor_dynamics`, in the validator and in `tools/settle_motion.py` v2.2
      `meta.status_reasons`): max |motor joint_vel| <= 10 rad/s (the USD motor cap) and max motor step <= 0.3 rad per
      50 Hz frame.
    - Chunked training state: `DropbearOnPolicyRunner` checkpoints `alg.learning_rate` and the motion command's
      `bin_failed_count`; `scripts/train.py --restore_train_state auto` restores them on resume (runs whose first
      chunk predates this keep their original restart-from-scratch behaviour).
  - A clip built by `tools/make_static_npz.py` records the default pose it was built for
    (`meta.default_motor_pos`). The env logs `npz_default_pose_max_abs_diff` and warns above 0.02 rad, which
    means the clip is stale relative to the current calibration.

### 5.2 Evaluation modes (added by review_fixes, 2026-09-24)

Reason: the Play config removes all randomization and the policy is deterministic, so every env of a play run follows
the same trajectory (16 envs are N = 1), and at the clip end the default resample wrote the NPZ frame-0 state back
into the sim, so "loop 2" restarted from the reference.

- `scripts/play.py --continuous_loop` (`MotionCommandCfg.continuous_loop`): at the clip end only the reference clock
  wraps; the robot keeps its state. Episode resets after a termination still write the reference.
- `scripts/play.py --perturbed [--seed N]`: the training randomization (pushes, friction, base CoM, default-pose
  offsets, observation noise) in play; envs then differ through their randomization draws.
- The play summary reports `eval_design` (randomization, loop mode, the reference jump at the wrap, the N = 1 note) and
  `falls` (per env, per loop, first fall step, 1-step episodes).
- Evidence: `logs/review_fixes/wave_eval_modes.json` (wave policy: nominal continuous and perturbed continuous, 16 envs x
  2 loops each, 0 falls).

### 5.3 Motion-library tracking `dropbear-tracking-library-v1` (added by the multiclip track, 2026-09-24)

Reason: BeyondMimic trains one policy per clip, which does not scale to a motion library. A library policy is the step
towards a SONIC-style general tracker, and its export has to accept any reference at runtime. Everything here is
additive: the single-clip task, its checkpoints and its exports are unchanged. Progress and evidence:
`logs/multiclip/PROGRESS.md`.

- **Manifest `dropbear-motion-library-v1`.** A JSON file: `{"schema", "name", "clips": [{"name", "npz", "weight"}]}`.
  Relative `npz` paths resolve against the manifest's directory. The first manifest is
  `data/motions/libraries/accepted_v0.json`: the 5 synthetic clips (stand, wave_right, arm_swing, weight_shift,
  squat_lite, 62 s in total). Kimodo `output_wave` is left out because the v4 motor-dynamics gate rejects it.
  - *Added 2026-09-24 21:35.* A clip entry may carry `"sha256"` (the NPZ bytes). `build_library` and
    `manifest_fingerprint` then refuse a file that changed since the manifest was built. Pins do not change the
    library identity.
  - *Generator.* `tools/build_motion_library_manifest.py` builds manifests from the validator verdicts:
    - every `*.validation.json` under `data/motions` (default excludes `smoke/**`, `**/archive/**`);
    - the verdict must be `accepted` and not stale, and the clip must pass this section's per-clip checks;
    - across clips, names must match, and a known calibration must equal the default calibration's SHA;
    - excluded clips are listed with reasons in `selection.excluded`, and every clip is pinned;
    - the base manifest's order is kept, and new clips are appended;
    - an unchanged selection writes nothing.

    The current manifest is `accepted_v1.json`, regenerated by the tool: 6 synthetic clips (the v0 set plus
    wave_right_v2), 73 s, library sha256 `a089f262ab48...`.
- **Loading fails closed** (`tasks/tracking/motion_library.build_library`).
  - Every clip passes the section 4 / 5.1 checks: names and order against the live articulation, fps equal to the
    policy rate, `validate_provenance` (schema, producer status, validator verdict, USD SHA, ankle variant).
  - Every clip needs a sibling `<clip>.validation.json` whose verdict is `accepted` and not stale.
    `allow_rejected_motion` lifts this (exploratory runs only; it is recorded as for single-clip).
  - Across clips, these must match: joint, body and motor names (with order), fps, `usd_sha256` and ankle variant.
    `calibration_sha256` must also match where a clip records it. Clips settled before v2.2 record none, and the
    library report lists them as "unknown".
- **Identity.** The library `sha256` hashes the clip names, NPZ SHA-256s and weights, in order
  (`library_fingerprint` / `manifest_fingerprint`). It does not depend on file paths. It is the run's
  `motion_sha256` for `motion_acceptance.json` and for resume checks.
- **Memory.** Clips are concatenated into one tensor per quantity, with per-clip `starts`/`lengths`. Frame `t` of
  clip `c` is row `starts[c] + t`. Only the root body and the 14 tracked bodies are kept: about 1.5 KB per frame,
  against about 5 KB with all 90 bodies.
- **Gym ids.** `Dropbear-Tracking-Library-v0` / `-Play-v0`, and `Dropbear-Tracking-Library-Future-v0` / `-Play-v0`.
  - The config is `config/dropbear/library_env_cfg.py`, and the command is `mdp/library_commands.MotionLibraryCommand`.
  - The PPO config is identical to single-clip. Its experiment directory is `logs/rsl_rl/dropbear_tracking_library`.
  - The MDP is section 5 / 5.1 unchanged: actions, rewards, terminations, randomization, timing and solver.
- **Command / observations.**
  - Library: the command is the 44-value single-clip layout, so the policy observation is the same 125-value vector
    as 5.1.
  - `-Future`: the command is `[q_t, dq_t, q_{t+5}, dq_{t+5}, q_{t+10}, dq_{t+10}]` (132 values; +0.1 and +0.2 s).
    Every `q`/`dq` is 22 motor values. Future frames come from the same clip and are clamped to its last frame.
    The policy observation has 213 values, and the critic carries the same command.
- **Sampling (RSI).** Every env carries `(clip_ids, time_steps)`. A reset draws `(clip, time-bin)` from
  `p(c) * p(b | c)`:
  - `p(b | c)`: BeyondMimic's rule per clip. Bins are `T_c // 50 + 1` (about 1 s). Each bin has a failure EMA
    (alpha 0.001), plus the uniform floor `0.1 / nb_c` and the optional look-ahead kernel.
  - `p(c) = (1 - rho) * prior_c + rho * h_c / sum(h)`, with `rho = clip_adaptive_ratio = 0.5`.
  - `prior_c` is proportional to `weight x frames` (`clip_weighting="duration"`, the default, which is
    time-uniform) or to `weight` alone (`"uniform"`).
  - `h_c` is the clip's failure hazard: the EMA of failures on the clip divided by the EMA of envs on it, per env
    step.
  - A one-clip library reproduces the single-clip sampler exactly (`tests/test_motion_library.py`).
  - At a clip end the env resamples `(clip, t)`, as upstream does at a clip end.
  - Play (`start_at_zero`): env `i` plays clip `i % N` (or `play_clips`) from frame 0. `continuous_loop` wraps that
    clip's clock.
- **Metrics** (`Metrics/motion/...`).
  - The single-clip error metrics, plus `sampling_entropy`, `sampling_top1_prob` and `sampling_top1_clip`.
  - Aggregates: `clip_prob_min`, `clip_fail_per_s_max` and `clip_err_joint_max`.
  - Per clip, for the first 32 clips: `clip_prob/<name>`, `clip_fail_per_s/<name>` (hazard x fps) and
    `clip_err_joint/<name>` (EMA of the mean motor-joint error of the envs on that clip).
  - `scripts/play.py` on a library task adds `per_clip` results to the summary: mean errors, falls, first fall.
- **Chunked training.** `runner.DropbearOnPolicyRunner` also checkpoints `command_extra`: the library SHA plus the
  clip EMAs. They are restored only for the same library and bin layout.
  - *Added 2026-09-24 21:35.* On a library task, the per-bin `bin_failed_count` is restored only together with a
    matching `command_extra`. So a warm start from another library, or from a single-clip run, with the same bin count
    starts the sampler fresh. `train_state_restore.bin_failed_count_skipped` records it.
- **CLI.** `scripts/train.py --motion_library <manifest>` and `scripts/play.py --motion_library <manifest>
  [--play_clips a,b]` take the manifest; `--motion_file` stays for single-clip tasks, and exactly one of the two is
  required. `tools/run_chunked_training.py --motion_library <manifest> --task Dropbear-Tracking-Library-v0`
  (optionally `--experiment_name`).
- **Export with a runtime reference** (`scripts/play.py --export` on a library task calls
  `tasks/tracking/export_library.export_library_policy`).
  - It writes `policy.onnx` (`obs -> actions`, normalizer baked in), `policy.pt` and `policy.json`.
    **No `policy_motion.onnx`**, so no reference is baked in.
  - Sidecar fields: `policy_onnx: policy.onnx`, `onnx_inputs.time_step: null`, `motion.source: "runtime"`,
    `motion.fps` and `motion.future_steps`.
  - `motion.requirements` lists what a reference fed at runtime must meet: `fps`, `usd_sha256`,
    `authored_ankle_tierods`, `motor_names`, `anchor_body_name`.
  - The command observation entry has `params.future_steps` for `-Future` policies.
  - `dropbear_tracking.export_type` is `"library_runtime_reference"`, and it carries the library report.
- **Deploy** (`tools/policy_runner.py --motion <clip.npz|clip.csv>`, REQUIRED for a `runtime` export).
  - `deploy.motion.load_runtime_motion` fails closed on:
    - another plant USD or ankle variant;
    - an NPZ fps other than the policy rate (a CSV is sampled at the nearest frame);
    - a clip that is `rejected` by its validator verdict or `meta.status` (unless `--allow-rejected-motion`).
  - Clips without a verdict are used and reported as `unvalidated`.
  - The export's anchor offset and alignment are kept. `motion_command` with `params.future_steps` reads the
    reference `k` policy steps ahead, clamped at the clip end like training.
  - Tests: `tests/test_library_export_runner.py`, on the real `export_library.py` via
    `scripts/emulate_tracking_export.py --library`.
- **GPU evidence (2026-09-24, `logs/multiclip/PROGRESS.md`).**
  - Env probe: the command, the future slices and the tracked bodies equal the NPZ at the sampled (clip, t), with
    error 0.0, and the play assignment is correct.
  - 20-iteration PPO smokes of both task ids: finite, with 11.9k / 12.0k env-steps/s at 2048 envs and 8/4, the same
    as single-clip.
  - Play and export: `tools/check_library_export.py` ok. The deploy runner fed an NPZ reproduces the Isaac command
    exactly.
  - Nothing yet on tracking quality.

### 5.3 Demo rendering, reference replay and warm start (added by demo_eval, 2026-09-24)

Reason: demo videos need to show the robot, not debug frames, and several views of one rollout; a policy for a new clip
of the same task should be able to start from an existing one. Everything here is additive; physics, observations,
actions and rewards are unchanged.

- **Clean render** (`dropbear_wbc.tasks.tracking.demo_render`). `apply_clean_render(env_cfg)` turns off every debug marker
  (motion-command frames, contact-sensor `debug_vis`, any other `debug_vis` flag on scene/command terms), replaces the
  lights (white dome 900 + white distant key light 2600 from the front-left) and tints the grid floor mid-grey.
  `DemoRecorder` records env 0 with its own USD cameras + replicator `rgb` annotators (not the gym `RecordVideo`
  viewport): `track` (front-right 3/4 view, 3.3 m, eye 1.45 m, look-at 0.95 m, low-pass root following), `front` and
  `side` (fixed, framing the clip's root xy extent), `feet` (low, tracking). One frame per 50 Hz policy step (50 fps =
  real time), ffmpeg libx264 crf 18, caption + clock burned in. Needs `--enable_cameras`.
- **CLI.** `scripts/play.py --clean_video [--video_cams track,front] [--video_res 1280x720] [--video_dir] [--video_tag]
  [--video_caption]` (exclusive with `--video`); the play summary JSON gets a `clean_video` block (cameras, outputs,
  render cfg). `scripts/render_reference.py --motion_file <npz>`: kinematic replay of a settled NPZ (full joint row +
  root state written per frame, `sim.render()` only, physics never stepped) with the same renderer, to show what a
  policy is asked to track (including floating reference feet). `tools/plot_reference_contacts.py`: per-foot lowest
  sole height vs the NPZ contact flags and the 15 mm gate.
- **Warm start.** `tools/run_chunked_training.py --init_run <run dir> [--init_checkpoint model_N.pt]`: chunk 1 of a NEW
  run calls `scripts/train.py --resume --load_run <init_run>` without `--continue_run` (new run dir; weights, optimizer
  and iteration counter from the checkpoint; the train-state restore skips a mismatched adaptive-sampling bin count).
  Valid only between runs with the identical 125-D observation / 22-D action layout of 5.1 (every clip of this task).
  `chunks.json` records `warm_start` on chunk 1; the train log prints the loaded checkpoint.
- **Media locations.** Demo media of the demo_eval track live in `logs/demo_eval/media/`; the gallery is `docs/DEMOS.md`.
- *Changed 2026-09-24 22:30 (demo_eval), reason: the first renders cropped head and feet, and 3 of 4 physics play renders
  returned 25-61 % blank frames (black or washed-out grey) while `empty_frames` stayed 0; every kinematic replay was
  clean (`logs/demo_eval/media/rejected_render_glitch/README.txt`).* Framing: 12 mm lens, `track` 4.4 m / eye 1.55 m /
  look-at 1.0 m, `front`/`side` at max(5 m, root extent + 4 m), `feet` keeps 18 mm. `demo_render.frame_is_valid`
  (colour + contrast) checks every captured frame; `DemoRecorder` re-renders invalid ones and reports `retried_frames` /
  `invalid_frames`. **Policy videos are rendered from the recorded rollout**: `scripts/play.py --record_rollout <npz>`
  (env 0's simulated state per policy step, contract NPZ with `meta.not_a_reference`, stored under `logs/`, never used for
  training) then `scripts/render_reference.py` on it; `tools/render_policy_clean.py --jobs <json> | --job <json>` chains
  both and writes `<tag>_frame_check.json`. Physics, observations and actions are unchanged.

## 6. Low-level SDK `dropbear_hg-v1` (Unitree LowCmd/LowState equivalent)

Unitree's `unitree_hg` has `MotorCmd{mode,q,dq,tau,kp,kd}` and
`MotorState{q,dq,ddq,tau_est,temperature}`. Dropbear uses the same shape:

- **Commands.** 22 motor slots in motor-contract order. Slots 22–27 are reserved for the neck.
- **LowState.** `{tick, imu{quat_wxyz, gyro, acc} on the torso body, motor_state[22]}`.
- **Motor law** (every simulator bridge and, later, the ESP32 gateway):
  `tau = tau_ff + kp*(q* - q) + kd*(dq* - dq)`, clipped to the effort limit.
- **Transport.** ZMQ + msgpack. State goes on `tcp://127.0.0.1:5556` (PUB). Commands go on
  `tcp://127.0.0.1:5555` (SUB). Rates: 500 Hz state, command rate set by the client.
- **Future.** CycloneDDS on Linux/Jetson, wire-compatible with `unitree_hg` IDL, is planned later.

### 6.1 Wire details and policy sidecar (added by the SDK/bridge component)

Reason: section 6 fixes the shape but not the bytes. The tracking export and any other client
needs these details to interoperate. They are additive; nothing above changes.

- **Implementation.** `source/dropbear_wbc/sdk/` (`types.py`, `transport.py`, `crc.py`, `motors.py`).
  The authoritative field lists are in the `types.py` docstrings.
- **Frames.** One ZMQ frame per message: `b"rt/lowstate\0"` or `b"rt/lowcmd\0"` followed by a
  msgpack map. The robot side (bridge, later the gateway) binds both sockets; clients connect.
- **Map keys.** `{"schema": "dropbear_hg-v1", "type": "LowCmd"|"LowState", "tick", "stamp_ns", ..., "crc"}`.
  Arrays are raw little-endian bytes: float32 values and uint8 `mode`.
- **LowCmd.** Carries `motor{mode,q,dq,tau,kp,kd}` and an optional `neck` block (slots 22–27; `null`
  keeps the current neck targets).
  - `mode` 1 enables the motor and 0 disables it (zero torque).
  - `tick` echoes the LowState tick the command was computed from.
- **LowState.** Carries `imu{quat_wxyz,gyro,acc,rpy}` of the root body `world`, `motor{mode,q,dq,ddq,tau_est,temperature}`,
  an optional `neck` block, and an optional `sim` block.
  - `tick` is the MCU / simulator **sample** counter at 500 Hz (time-driven). It must advance with the control
    period even when a publish is skipped. A publish-counted tick trails wall time under load and the deploy
    tick-lag gate trips on fresh frames (notes/280; item 282).
  - `gyro` is the body-frame angular velocity, in rad/s.
  - `acc` is the body-frame specific force, in m/s². It reads +9.81 on z when the robot is upright at rest.
  - `sim` holds privileged ground truth: the root pose and velocity in world, plus the poses of any requested bodies.
    Hardware never has it. A policy that needs it is sim-only and must say so.
  - *Added by local patch 0004 (item 137):* `imu.valid` (int 0/1) and `imu.age_us` (uint32, `0xFFFFFFFF` = unknown).
    `valid = 1` only for a live, configured sample; a default `IMUState` is invalid with unknown age, so its
    identity quaternion can never pass as "upright". `age_us` = sample time -> LowState publish. A LowState without
    these keys (pre-0004 sender) decodes as invalid. The deploy FSM refuses / leaves `POLICY` on an invalid or stale
    (> 60 ms default) IMU. The schema string stays `dropbear_hg-v1` (additive keys); see backlog for the version bump.
  - *Added for item 85:* `motor.tau_valid` (uint8[22]) and `motor.age_us` (uint32[22]). `tau_valid = 1` when
    `tau_est` is trusted. On hardware that means the MyActuator motion-mode (0x500) `t` field was strictly inside
    +-24 N·m (24 % of X10-S2 peak; knee `kp=500` rails at 48 mrad of error) on RMD protocol V3.9 motors; V4.4
    motors (X6-60, X8-120, X10-200) scale `t` to +-'Motor Max Torque', so the rail is per slot
    (`hw_motor_specs.motion_mode_tau_rails`, `nan` until read from the motor = never valid; item 436). At the rail, consumers must use
    `iq × Kt` from 0x9C / 0xA1 (`tau_est_with_iq_fallback`). Sim always sends `tau_valid = 1` (applied torque after
    clip) and `age_us = 0`. A message without the keys (pre-item-85 sender) decodes with `tau_valid = 1` and
    unknown age (fail-open, unlike IMU health) and CRC is checked over the legacy motor bytes. Neck slots carry
    the same keys. Schema string stays `dropbear_hg-v1`.
    Motion-mode `p` is also per protocol (item 437): +-12.5 rad / 16 bit on V3.9, +-12.566 rad on V4.4 (rev. k), so
    a V3.9-scaled decode of a V4.4 reply reads position x 0.99475 (5.3 mrad short at 1 rad); the HAL must pick the
    scale per slot (`hw_motor_specs.motion_mode_p_range_rad`; CEM unpublished). Sim2sim quantum per slot:
    `sensor_model.motion_mode_profile_for_map`. kd field stays 0..5 (V4.4 0-50 revision unverified, item 435).
  - *Added for item 325:* optional `motor.tau_src` (uint8[22]; neck likewise). 0 = `tau_est` is the producer's
    native torque (0x500 `t`, sim applied torque); 1 = the producer substituted `sign × iq × Kt` for a railed `t`.
    `tau_src = 1` with `tau_valid = 0` is rejected by `validate()`. Absent decodes as all 0.
  - *Added for item 413:* optional top-level `arm{nonce, armed}` (`ArmState`): `nonce` = uint32 the HAL accepted in its
    last `arm(nonce)` (0 = never armed), `armed` = 1 while that arm holds (0 after disarm / latched group fault).
    The deploy FSM's operator re-arm (item 201) requires `armed == 1`, `nonce` equal to the operator's nonce and
    different from the nonce armed when the L4 trip latched. Absent (pre-413 sender, Newton bridge without
    `--arm-file` / `--arm-nonce`) decodes as `None`;
    the key is omitted when `None`, so legacy bytes are unchanged. Schema string stays `dropbear_hg-v1`.
  - *Item 452:* while MoveToDefault / Hold / Policy run, an `arm` record seen with `armed == 1` that then reports
    `armed == 0`, another `nonce`, or is no longer sent latches PASSIVE (`arm_lost` / `arm_nonce_changed` /
    `arm_block_missing`, `fsm.arm_lost_gate`). Producers must keep sending the block once they started.
  - *Item 451:* sim producer: `newton_bridge --arm-file PATH` (`dropbear_wbc.sdk.sim_arm.SimArm`) starts at
    `{0, 0}`, takes operator `arm N` / `disarm`, echoes the accepted nonce + `armed`, refuses `arm` while armed
    (`already_armed`), keeps the nonce on disarm, and while disarmed ignores LowCmd (damping) and reports every motor
    `mode 0`. The firmware `ID_ARM_REQ` (item 161) should match these rules or this section must change.
  - *Item 461 (HAL arm rules, sim and firmware must match):* (a) `arm(N)` is refused unless N is greater than every
    nonce the HAL accepted since power-on (`nonce_not_increasing`; one uint32 of HAL state), so the HAL never re-arms
    on a reused or stale nonce even if the deploy FSM's own `nonce_stale` / `nonce_reused` check is off or the operator
    tool repeats a nonce. After a power cycle the record restarts at `{0, 0}`; the FSM trip nonce still guards reuse
    across a reboot. (b) The comm watchdog (no LowCmd for the HAL timeout; bridge `--watchdog-ms`, default 100 ms) sets
    `armed = 0` (nonce kept) in addition to damping / `mode 0`. LowCmd that resumes afterwards is ignored until an
    operator `arm` with a fresh nonce, which is what `fsm.arm_lost_gate` (452) and the entry gate (453) already expect.
    Sim: `sdk/sim_arm.py` `SimArm.arm` (`reject_reused`, the `nonce_not_increasing` check right after `already_armed`),
    `tools/newton_bridge.py` watchdog branch (`wd_disarm`, `disarm(source="watchdog")`); opt-outs for 451-style runs:
    `--arm-allow-nonce-reuse`, `--arm-keep-on-watchdog`. Firmware evidence (Hyperspawn/Dropbear f12629e,
    `Control System/Low Level Control/esp32_devkitc_v4_hybrid.ino`): the command timeout (`hyperspawnCommandTimeoutMs`
    250 ms, :441) already disarms (`requestStop` -> `playMode = false`, :1658-1669, :1257-1262), but with
    `hyperspawnAutoArm = true` (:443) the next complete command re-arms with no nonce (`markHyperspawnCommand`,
    :1405-1408). That auto-arm is incompatible with (a)/(b): the `dropbear_hg-v1` HAL must run with
    `HyperspawnAutoArm:0` and arm only on `ID_ARM_REQ` (item 161). Tests: `tests/test_bridge_arm_nonce.py` (461 block).
  - *Item 481 (which LowCmd follows an arm):* an `arm(N)` taken while state tick T is the newest published is
    followed only by a LowCmd with `tick >= T + 1`, the first state published with the arm (`tick >= T` for an arm taken
    before any state is out, or at start). A LowCmd computed before the arm, whether the client's step in flight or its
    wall-clock keepalive re-send of that command (`policy_runner.py` :639-646, `stamp_ns 0`), is ignored like one sent
    while disarmed (the client stays alive for the watchdog) and does not end damping / `mode 0`. Without the rule
    the first `mode 1` state depended on host load (tick 159 instead of 161 in 4 of 11 runs under 64 busy loops).
    The firmware must act on a LowCmd only if it was built from a state that carried the arm (the SDK tick echo).
    Sim: `sdk/sim_arm.py` `SimArm.follows_cmd` / `follow_from`, `tools/newton_bridge.py` `apply` and `poll_arm`.
  - *Item 482 (sim2sim lockstep):* the bridge re-publishes the current LowState (same tick) every
    `--lockstep-resend-ms` (50) while it waits for the command of a lockstep tick, the mirror of the runner's LowCmd
    keepalive. A ZMQ_CONFLATE PUB/SUB pair held back the last frame of a 10-frame burst in ~3 % of bursts until the next
    send; the bridge then waited for the command and the runner for the state until `--lockstep-timeout-ms`. A client
    must ignore a state whose tick it already handled (`policy_runner` steps only on `tick >= last + decim`).
  - *Item 465:* `motor.mode` (and `neck.mode`) is the HAL's per-motor "enabled and following LowCmd" flag, not a
    torque or gain flag. The HAL reports 1 for a slot as soon as it is armed (when it sends an `arm` block: `armed == 1`)
    and applying LowCmd `mode 1` on that slot, for any kp/kd, including the runner's Passive commands
    (`mode 1, kp 0, kd = passive_kd`) sent before any entry. It reports 0 while disarmed, on its comm watchdog, on
    a latched or motor fault, before the first followed LowCmd, and for LowCmd `mode 0`. Reason: MoveToDefault / Hold /
    Policy entry needs every gated motor at 1 (`motor_mode_off`, items 462/464), and the Passive commands carry
    kp 0, so a HAL that reports 1 only once kp > 0 never gets entered: the runner stays Passive, retries until
    `--arm-wait-s` and fails (`abandoned:arm_wait_timeout`, no trip; `tests/test_hal_mode_contract.py`). The Newton
    bridge implements this rule (`newton_bridge.published_mode`). Firmware: no `dropbear_hg-v1` LowState producer
    exists yet (neck/leg sketches up to local 044198a), so the HAL written for item 161 must follow this rule.
  - *Added for item 519:* optional top-level `cmd_rejects{count, last_reason, last_cmd_tick}` (`CmdRejects`).
    `count` = uint32 decoded LowCmds the producer rejected since start (saturates at 0xFFFFFFFF); `last_reason` =
    uint8 `CmdRejectReason`: 0 none, 1 shape, 2 non-finite, 3 kp < 0, 4 kp > 500, 5 kd < 0, 6 kd > 5,
    7 HAL inactive (timed out / aborted), 8 duplicate tick. Consumers keep unknown future codes and name them
    `unknown_<n>`. `last_cmd_tick` = uint32 tick of the latest rejected LowCmd. The count and last reason persist
    after a later accepted command. `None` (absent key) means the producer does not report rejections, which is
    different from a present block with count 0. The Newton bridge publishes the block in every LowState by default,
    including while it waits for the first command; `--no-cmd-rejects` omits it. Clamped or passed over-field gains
    and valid commands ignored by the arm gate are not counted. Frames dropped by the transport before decoding remain
    in the subscriber's `decode_errors` / `crc_errors`. HAL: `HalLowCmdWatchdog.cmd_rejects` records every rejected
    command; the HAL sets `LowState.cmd_rejects` from it. A HAL with its own validation uses
    `dropbear_wbc.sdk.cmd_rejects.CmdRejectTracker`. This block is telemetry only.
  - *Added for item 520:* optional top-level `cmd_decode_drops{crc_errors, decode_errors}` (`CmdDecodeDrops`).
    Both are cumulative saturating uint32 counts of LowCmd frames that the robot side's `ChannelSubscriber._decode`
    dropped: CRC mismatch, or other malformed frame. They are separate from `cmd_rejects` (decoded commands only).
    Frames that conflation or the socket queue discarded before reading are not counted. Absent = not reported.
    The Newton bridge publishes it by default; `--no-cmd-decode-drops` keeps `cmd_rejects` for 519-522 clients, and
    `--no-cmd-rejects` omits both for pre-519 clients. A HAL using `ChannelSubscriber` publishes
    `ChannelSubscriber.decode_drops()`. CRC: `<II cmd_decode_drops.crc_errors cmd_decode_drops.decode_errors>`
    (8 bytes) appended after `cmd_rejects`. An older receiver drops frames carrying this block as CRC errors.
    `tools/policy_runner.py`, `tools/teleop_arm.py` and `scripts/examples/dropbear_low_level_example.py` warn with the
    same rate limit and write `summary.cmd_decode_drops`. Telemetry only; dropped frames do not feed the watchdog.
    Item 523: teleop recordings store the cumulative `crc_errors + decode_errors` of each recorded LowState in
    `observation.cmd_decode_drops` (scalar float64; NaN if absent, 0 if reported and zero). Only the TELEOP phase is
    recorded frame by frame; HOME drops appear in `meta/teleop_session.json`, which also keeps the final separate counts.
    A change between successive reported values marks new drops or a counter restart; a training segment containing
    that change can be excluded. Treat NaN as unknown, not zero, and compare the next reported value with the last
    reported one. The first recorded value is the recording baseline.
    Item 526: `load_teleop_segments(path, split_on_skipped_steps=True)` and
    `tools/filter_teleop_dataset.py --split-on-skipped-steps` start a new training segment before each frame after
    the first whose `time.skipped_steps` is positive. Off by default; independent of the command-error filter.
    Item 530: `--clock wall` teleop records `time.skipped_steps` too (whole periods a step wakes late; the loop
    stays on the period grid instead of sending the missed periods back-to-back); before 530 it was always 0.
    Item 525: `dropbear_wbc.teleop.dataset.load_teleop_segments(path, filter_command_errors=True)` and
    `tools/filter_teleop_dataset.py --filter-command-errors` optionally exclude these changes and the same changes in
    `observation.cmd_rejects`, with guard windows and a keep/drop policy for unknown frames. Default loading keeps all
    frames; see docs/TELEOP.md section 7.
- **CRC.** Unitree's `crc32_core` is applied to the canonical bytes (`<I tick`, `<q stamp_ns`, then every
  array in field order), read as little-endian uint32 words. Patch 0004 appends `<II imu.valid imu.age_us` after
  `imu.rpy`; item 85 appends motor `tau_valid` (uint8×N) then `age_us` (uint32×N) after the motor field arrays
  (and the same for neck when present); item 325 appends `tau_src` (uint8×N) after `age_us` when the key is
  present. Item 413 appends `<IB arm.nonce arm.armed` last (after `sim`) when `arm` is present. A message without
  those keys is checked over the legacy bytes. Item 144 appends `sample_times` (6.6). Item 519 appends
  `<IBI cmd_rejects.count cmd_rejects.last_reason cmd_rejects.last_cmd_tick` (9 bytes) last. A receiver older than
  item 519 drops LowState frames that carry this block as CRC errors: upgrade the receivers first, or run
  `newton_bridge --no-cmd-rejects`.
- **Safety semantics.** The robot side holds the last command.
  - If no command arrives for more than 100 ms (wall clock), it switches to damping (`kp=0`, `kd=damping`).
  - The Newton bridge stays paused until the first command arrives.
- **Policy sidecar `dropbear-policy-sidecar-v1`.** A JSON file next to an exported ONNX, consumed by
  `tools/policy_runner.py --sidecar` (parser: `dropbear_wbc/deploy/config.py:load_sidecar`).
  - Keys: `schema`, `policy_onnx` (relative path), `onnx_inputs{obs, time_step|null}`, `step_dt`.
  - `joint_names`: the policy and action order, 22 motor-contract names.
  - `default_joint_pos`, `joint_stiffness`, `joint_damping`: in policy order.
  - `action_scale` (a scalar or 22 values). `action_offset` is optional and defaults to `default_joint_pos`.
    `action_clip` is optional.
  - `observations`: an ordered list of `{name, func, dim, scale, clip, history_length, params}`. `func` is an
    observation function name, for example `motion_command`, `motion_anchor_ori_b`, `motion_anchor_pos_b`,
    `base_lin_vel`, `base_ang_vel`, `projected_gravity`, `joint_pos_rel`, `joint_vel_rel` or `last_action`.
    Give `func` explicitly, because BeyondMimic's term *name* `joint_pos` means `joint_pos_rel`.
  - `obs_dim`.
  - `motion{source: "npz"|"onnx", npz, anchor_body_name, align, reference_joint_names, body_names, num_frames}`.
    - *Added by the SDK/bridge component (2026-09-24):* `anchor_offset_pos` (3) and `anchor_offset_quat`
      (4, wxyz). They give the rigid pose of the anchor body in the root (`world`) link frame. The tracking
      export writes them. The runner rebuilds the robot anchor as root pose (IMU quat + root position)
      composed with this offset. They are **required** when `body_names` does not contain `world`, which is
      the case for the export's 14 tracked bodies. Without them the runner now fails closed. Before this
      change it silently used the root frame.
      Evidence: `logs/sdk_bridge/export_emulated_negative_controls.log`, `tests/test_export_sidecar_runner.py`.
    - *Added by the multiclip track (2026-09-24; section 5.3):* `source: "runtime"` means that the export embeds no
      reference: `policy_onnx` is the plain `policy.onnx` and `onnx_inputs.time_step` is `null`. The runner then
      requires `--motion <npz|csv>`, which is checked against the new optional `motion.requirements`
      (`fps`, `usd_sha256`, `authored_ankle_tierods`, `motor_names`, `anchor_body_name`).
    - Also optional: `motion.fps`, `motion.future_steps`, `motion.library` (name, sha256, num_clips), and
      `params.future_steps` on a `motion_command` observation entry (future reference frames appended, see 5.3).
    - `--motion` also works with the other sources: it then replaces the configured or embedded reference.
  - Optional provenance: `task`, `usd_sha256`, `run_path`.
  - BeyondMimic ONNX metadata (`attach_onnx_metadata`) fills any key the sidecar omits.

- *Item 541, client publish finite check:* `ChannelPublisher.Write()` checks every `q`, `dq`, `tau`, `kp` and `kd`
  in `LowCmd.motor` and the optional `neck` block before sending. If any value is NaN or +-inf, it sends a whole-frame
  damping command instead: `kp = dq = tau = 0`, `kd = motors.DEFAULT_KD_MOTION_MODE` (6.9), finite `q` kept and
  non-finite `q` set to 0. `tick` and `stamp_ns` are preserved; motors with `mode = 0` stay disabled. The neck block is
  omitted, so the robot side keeps its current neck targets. The caller's arrays are not modified.
  `ChannelPublisher.stats["nonfinite_commands"]` counts replaced Write calls, including ones the socket later drops.
  `ChannelPublisher` latches on the first such frame (item 543), including when the socket drops it. Every later frame is
  damping until an explicit `ChannelPublisher.Rearm(state)`; Close() and Init() do not clear the latch.
  `nonfinite_commands` counts non-finite input frames; `summary.transport_finite.publisher_abort` gives the latch state
  and `latched_commands`, the finite frames suppressed while latched.
  Latched damping frames carry the optional CRC-covered key `nonfinite_abort: true`. `HalLowCmdWatchdog.on_lowcmd()`
  rejects these frames, and raw non-finite motor or neck values, latches `ABORTED` with `non_finite_lowcmd`, and does
  not feed the watchdog; `clear_latch()` clears the HAL after its minimum damping hold. The Newton bridge applies
  damping immediately for a marked frame, records a non-finite rejection, does not feed its watchdog, and disarms its
  arm record if one exists. A receiver older than item 543 rejects a marked frame as a CRC error and then damps when
  its watchdog times out; update the robot side together with the client.
  Re-arming: `ChannelPublisher.Rearm(state, ramp_s=2.0)` requires a finite current LowState or measured motor positions.
  The first active command starts at that pose and interpolates linearly to the requested commands over `ramp_s`.
  `DeployController.rearm_nonfinite_command()` and the low-level example's `Custom.rearm()` instead restart their own
  normal ramp (MoveToDefault, 2 s by default; Stage 1, 3 s). `teleop_arm.rearm_nonfinite_command()` uses the 2 s
  move-in time. The HAL latch is cleared separately with `HalLowCmdWatchdog.clear_latch()`.
  ``tools/policy_runner.py``, ``tools/teleop_arm.py`` and the low-level example stop on the first abort, send exit damping
  and end in passive with status ``tripped`` and return code 1; teleop skips its HOME movement.
  Raw ``ZmqPublisher`` and serialization (``LowCmd.to_bytes()``) still allow non-finite values.
  `ChannelSubscriber` counts decoded LowState frames with any non-finite motor, neck, IMU or simulation value in
  `stats["nonfinite_states"]` and delivers them unchanged to the consumer. Each frame is counted once, in polling and
  handler modes. The counters persist after Close(); `nonfinite_diagnostics()` gives fields and the latest affected tick.
  `tools/policy_runner.py` and `tools/teleop_arm.py` write these details to `summary["transport_finite"]`, also when the
  run aborts; their `publisher` / `subscriber` stats and the low-level example's `published` / `received` stats include
  the counters. Normal commands keep the previous wire bytes; the schema string is unchanged.

### 6.2 Control-loop timing on the robot computer (item 292)

- `policy_runner --clock wall` runs on a fixed 20 ms grid (`dropbear_wbc.deploy.rt.WallSchedule`). A step that starts
  one or more periods late skips the missed slots; it no longer runs them back-to-back. The old loop sent up to 4
  commands within ~4 ms after a 105 ms stall, built from the same LowState tick, and still reported ~50 Hz.
- `summary.loop_timing` gives `overrun_steps` (steps that started more than 5 ms late), `skipped_slots` and `late_ms`
  p50/p99/max. `--max-overrun-steps N` fails the run when more than N steps overrun.
- RT setup: `--rt-cpu C` pins the process to core C. `--rt-prio P` requests SCHED_FIFO priority P and needs
  CAP_SYS_NICE or `ulimit -r`. `--rt-lock-memory` calls mlockall. The wall clock also freezes the start-up objects out
  of the GC. Whatever did not take effect is listed in `summary.rt.errors`, and `--rt-required` makes it fatal.
  On the robot computer, isolate core C with `isolcpus=C nohz_full=C rcu_nocbs=C` and run with `--rt-required`.
- A real overrun now shows up in `loop_timing` instead of as an unexplained `state_stale` (notes/290: a 39.5 ms step
  faulted the gate with a robot publish gap of only 7.9 ms).
- First-power timing gate (item 312). `--timing-gate` runs the `tools/loop_timing_report.py` check on the run's own
  steps when the run ends: p99 late <= 2 ms, max late <= 5 ms, 0 overrun, 0 skipped and 0 duplicate slots. These are
  provisional 50 Hz limits. If any limit fails, `summary.status` becomes `failed`, the exit code is 1, and the report is
  saved in `summary.timing_gate`. Use `--timing-limit KEY=VALUE` to change one limit; giving it also turns the gate on.
  The order on the robot computer is:
  1. Baseline the isolated core with no runner: `cyclictest -m -p 90 -a C -i 1000 -D 10m -q`. Record max latency.
  2. Hold mode, 10 min, gate on, against the robot or HAL:
     `policy_runner.py --mode hold --clock wall --duration 600 --rt-cpu C --rt-prio 80 --rt-lock-memory --rt-required
     --timing-gate --log steps.jsonl --summary summary.json`. It must exit 0.
  3. Plot it: `loop_timing_report.py steps.jsonl --png timing.png --json timing.json`. This applies the same limits
     after the run and splits them by FSM state.
  4. Change a limit only from the step 1 and 2 measurements, and write the measured numbers next to the new value.
     Do not loosen a limit to make a run pass.

### 6.3 Approved ESP32 firmware & first-power firmware gate (item 473)

Before any first-power bus enable or motor command, every ESP32 node must be verified against the approved Behemoth
Low Level Control firmware list (`source/dropbear_wbc/sdk/firmware_guard.py`).

- **Approved firmware (Hyperspawn/Dropbear `Control System/Low Level Control/` + local hardening patches only):**

| `DROPBEAR_FIRMWARE_VERSION` | Sketch | Cmd / Telem | Control | Notes |
|---|---|---|---|---|
| `behemoth-observation-protocol-2026.09.54` | `firmware_full_libs_neck.ino` | `DB1` / `DB3` | Yes | Primary deployed neck/leg/center/head image (requires hardening patches: auto-arm off, boot disarmed, CAN arm nonce, WPA2+token portal, fault latch, CENTER IMU decoupled) |
| `hybrid-observation-protocol-2026.09.18` | `esp32_devkitc_v4_hybrid.ino` | `LEGACY` / `DB3` | Yes | DevKitC v4 hybrid leg/center image (same hardening patches required) |
| `legacy-v1-observation-protocol-2026.09.18` | `esp32_devkit_v1.ino` | `LEGACY` / `DB3` | Yes | Legacy DevKit v1 boards only (boot-disarmed, `wd` watchdog, WPA2+token portal) |
| `observation-safe-db2-protocol-2026.09.18` | `esp32_devkit_v1_observation_safe.ino` | `LEGACY` / `DB2` | **No** | Read-only observation bring-up; refused unless `--allow-observation-only` |

- **Explicitly forbidden -- never flash onto Dropbear hardware:**
  - `Hyperspawn/dropbear_control` `firmware/esp32` (`f48c8f0`): unsafe scaffold. `src/main.cpp:146-163` runs
    `SerialBridge` -> `MotorController::update()` -> `motorDriver->setPosition(targetPosition)`
    (`src/motor_controller.cpp:76`) with no bounds clamp (`maxVelocityLimit` / `maxTorqueLimit` stored at `:13-14`
    are unused), `lastHeartbeat` set in `initialize()` (`:55`) is never checked in `update()`, and
    `SafetySupervisor` (`src/safety/safety_supervisor.h`) is not wired into `main.cpp` or `MotorController`.
    It is harmless today only because `RMDXDriver::setPosition()` (`src/drivers/rmd_x_driver.cpp:76-81`) is a no-op
    stub. It also introduces a 3rd incompatible binary wire protocol (`myactuator::hostlink_v1`,
    `src/hostlink/hostlink_v1.h:11-20`: 72-B header, 4-B CRC32, up to 5000 Hz).
  - Unpatched upstream Behemoth builds with `hyperspawnAutoArm=true`, `playMode=true` on boot, or open SoftAP /
    unauthenticated HTTP portal.

- **First-power gate command:** save each node's `/api/version` + `/api/state` JSON into a fleet file and run:
  `python -m dropbear_wbc.sdk.firmware_guard fleet_preflight.json` (exits 0 only if every node matches an approved
  control image, `playMode=false`, `hyperspawnAutoArm=false`, WPA2 SoftAP, and portal token auth enabled).
  Tests: `tests/test_firmware_guard.py`.

### 6.4 Host DBI v1 IMU decoder & `LowState.imu` mapping (item 133)

The host-side DBI v1 decoder (`source/dropbear_wbc/sdk/dbi_imu.py`, stdlib + numpy only, zero pyzmq/sim deps)
decodes binary IMU frames emitted by `firmware_full_libs_neck.ino` (`imu stream on`) and maps them into
`LowState.imu` (`IMUState`) with fail-closed health gating:

- **Wire format (little-endian):** `0xDB 0x49`, `ver=1`, `len=N`, payload `[seq:u16, t_us:u32, cfg:u8, mask:u8,
  dropped:u8, per-channel (flags:u8, dt40:u8, ax..gz:6xi16)]`, trailing `crc16:u16` (CRC-16/CCITT-FALSE over
  `[ver .. payload end]`; check value `0x29B1` on `b"123456789"`). `DbiDemux` / `strip_dbi_frames()` split mixed
  ASCII/binary UART streams without losing console text and resync on stray `0xDB` or CRC/framing faults.
- **Clock sync (`McuClockSync`):** unwraps `uint32 t_us` across `2**32` us (~71.58 min) wraps, tracks MCU-to-host
  offset and crystal drift via a bucketed lower-envelope estimator resilient to asymmetric positive OS/UART RX
  jitter, and computes `age_us = (publish_ns - sample_host_ns) // 1000` for `t_sample = t_us - sample.dt_us`.
  Fails closed to `IMU_AGE_UNKNOWN` when unsynced, implausibly negative beyond jitter tolerance, or `>= 2**32 - 1`.
- **SI & mount rotation:** raw int16 counts convert to accel `[m/s^2]` (`g = 9.80665`) and gyro `[rad/s]` using
  `cfg` sensitivity bits, then rotate by `R_body_from_sensor` validated in SO(3) (`validate_mount_rotation`:
  finite 3x3, `||R^T R - I||_F < 1e-5`, `det(R) = +1`; `mount_rotation_from_axes()` builds signed axis
  permutations). Default is identity `I_3` until physical mount calibration (item 41).
- **Fail-closed `IMUState.valid` gate:** `sample_to_imu_state()` / `DbiToImuBridge` set `valid = 1` **only** when
  the target channel is present, `PRESENT | CONFIGURED | FRESH` (0x07) are all set, none of `UNKNOWN_WHO |
  SETTLING | SATURATED | VERIFY_FAIL` (0x78) are set, `age_us` is finite and non-unknown (and `<= max_age_us`
  when configured), and all SI/orientation values are finite. Any violation emits `valid = 0` so
  `DeployController` refuses/exits `POLICY`. Tests: `tests/test_dbi_imu.py`.
- **HAL torso decoder & item-41 lock (`HalImuDecoder`, `TorsoImuConfig`, item 148):**
  - Default `TorsoImuConfig()` sets `torso_channel = None` and `mount_calibrated = False` (item 41 open),
    so `HalImuDecoder.sample_at()` emits `LowState.imu.valid = 0` (`torso_channel_unidentified` /
    `mount_uncalibrated`) and `DeployController` refuses `POLICY` on hardware by design.
    `mount_calibrated = True` requires an explicit SO(3)-validated `mount_rotation`.
  - Only `torso_channel` drives `LowState.imu.valid` and `age_us`; faults on non-torso channels do not
    invalidate the torso channel. `require_orientation = True` (default) refuses placeholder `[1, 0, 0, 0]`
    quaternions (`orientation_missing`) until a host orientation estimator supplies `quat_wxyz`.
  - `sample_at(publish_ns)` evaluates `age_us` at each HAL publish tick (e.g. 200 Hz) via `McuClockSync`
    (`ImuAgeSource.CLOCK_MAP`), advancing age linearly across inter-frame ticks and UART stalls until
    `max_age_us` (default 60 ms) trips `age_stale` / `imu_stale`. When the clock map is disabled or
    unsynced, `age_us` falls back to `(publish_ns - host_rx_ns) // 1000` labelled
    `ImuAgeSource.ARRIVAL_LOWER_BOUND` (keeps `valid = 0` unless `allow_arrival_lower_bound_valid = True`).
  - Tests: `tests/test_hal_imu_decoder.py`.


- **Deploy IMU calibration, level trim, HOLD ZARU, and age-compensated forward prediction (`CalibratedImuPipeline`, `forward_predict_quat`, `compute_imu_age_budget`, items 140 & 143):**
  - `CalibratedImuPipeline` starts in `ImuCalibState.CALIBRATING` and requires a continuous 2.0 s supported still window (`gyro_std <= 0.5 deg/s`, `accel_std <= 0.05 m/s^2`, `||a|-g| <= 0.15 g`, `|bias| <= 25 deg/s`). Standing-balance sway (1.3-2.4 deg/s) fails the window by design; `>= 30 s` without a clean window latches `ImuCalibState.FAULT`. When attached to `HalImuDecoder(..., pipeline=...)`, `LowState.imu.valid` stays `0` (`imu_calibrating` / `imu_calibration_fault`) until `RUNNING`.
  - `apply_level_trim_from_stand(known_quat_wxyz)` absorbs residual mount tilt and accelerometer zero-g offset into a yaw-free roll/pitch trim quaternion at a kinematically known stand pose.
  - In `HOLD` (`in_hold=True`), ZARU re-estimates all 3 gyro bias axes (including yaw) on 1.0 s still windows (`gyro_std < 0.15 deg/s`, `|mean - bias| < 0.5 deg/s`), rejecting slow turns `> 0.5 deg/s` and clearing its buffer whenever `in_hold=False`.
  - Opt-in `TorsoImuConfig.forward_predict_orientation=True` advances `quat_wxyz` and `rpy` on SO(3) by `bias_corrected_gyro * min(age_s, max_predict_age_us * 1e-6)` when `age_source == CLOCK_MAP`. `compute_imu_age_budget()` tracks the UART/DLPF/USB/HAL-phase p50/p99 age budget (5-ch 100 Hz 115200 polled > 21 ms p99 vs torso-only 1-ch 200 Hz 921600 event-driven 8.75 ms p99 <= 15 ms target). Tests: `tests/test_imu_calib_zaru_predict.py`.

### 6.5 HAL L2 CAN safety-node client & 10 Hz status diagnostics (items 161, 166)

The HAL-side L2 safety protocol (`source/dropbear_wbc/sdk/safety_node.py`, stdlib-only, zero sim/pyzmq deps)
implements the per-leg CAN handshake and 10 Hz diagnostics with the ESP32 L2 safety node (`db_safety::Node`):

- **Wire IDs (11-bit standard, DLC 8, little-endian):** disjoint from RMD `0x140/0x240` and MIT `0x400/0x500`:
  - `0x7E0` (`ID_HB`, HAL -> bus, 200 Hz): `<BBHI` `[magic=0xDB, flags (bit0=armed_intent), seq:u16, session_nonce:u32]`.
  - `0x7E1` (`ID_ARM_REQ`, HAL -> bus): `<BBHI` `[magic=0xA1, reserved=0, crc16:u16, nonce:u32]` with CRC-16/CCITT-FALSE
    over the 8-byte frame with `crc16=0`.
  - `0x7E2` (`ID_ARM_ACK`, safety -> bus): `<BBBBI` `[magic=0xAC, nack:ArmNack, state:SafetyState, reserved=0, nonce_echo:u32]`.
  - `0x7E3` (`ID_TRIP`, safety -> bus): `<BBHI` `[magic=0x54, reason:TripReason, hb_gap_ms:u16, session_nonce:u32]`.
  - `0x7E5` (`ID_STATUS`, safety -> bus, 10 Hz, item 166): `<BBHHH` `[magic=0x53, state_flags_trip:u8, tilt_mrad:u16,
    hb_age_ms:u16, damp_tx:u16]`, where `state_flags_trip = (trip_reason << 4) | (relay_cmd << 3) | (relay_fb << 2) | state`.
    Unknown/disabled sentinels: `tilt_mrad = 0xFFFF`, `hb_age_ms = 0xFFFF`.
- **Fail-closed MIT TX gate (`SafetyNodeBusClient`, `MultiBusSafetyCoordinator`):**
  - `begin_arm(nonce, now_ns)` rejects zero and previously used nonces, emits `ID_ARM_REQ`, and holds
    `mit_tx_allowed() == False` until `ID_ARM_ACK(OK, ARMED, nonce_echo == nonce)` arrives within
    `arm_ack_timeout_ns` (default 50 ms) when `require_arm_ack=True` (default).
  - Receiving `ID_TRIP` immediately sets `mit_tx_allowed() = False` and latches L3 (`l3_tripped = True`) so HAL
    yields the bus to the safety node's 500 Hz MIT damp flood (~43.3% load instead of ~75.7% overload). As defense
    in depth against a dropped `ID_TRIP`, any `ID_STATUS` reporting `TRIP_DAMP` or `RELAY_OPEN` while armed also
    latches L3 and stops MIT TX. Re-arming requires `clear_trip()` and a fresh session nonce.
  - Tests: `tests/test_safety_node_hal.py`.

## 7. Velocity locomotion task `dropbear-velocity-v1` (H1 flat port; added by the locomotion component, 2026-09-24)

Reason: the classic Unitree H1/G1 capability (Isaac Lab `Isaac-Velocity-Flat-H1-v0`, unitree_rl_lab
`Unitree-H1-Velocity`) needs a task, a training/eval path and a deployable export on the contract plant. Additive:
nothing in sections 0-6 changes. Design, reasons and commands: `docs/LOCOMOTION.md`; evidence: `logs/locomotion/`.

- **Gym ids.** `Dropbear-Velocity-Flat-v0` (training: 2048 envs, PhysX 8/4) and `Dropbear-Velocity-Flat-Play-v0`
  (16 envs, 32/4, no randomization, curriculum off). Code: `source/dropbear_wbc/tasks/locomotion/`; registered by
  `dropbear_wbc.tasks.register()` after the tracking ids (guarded: a velocity import error cannot break tracking tools).
- **Plant / timing.** `make_dropbear_cfg` (sections 0.1-0.3), calibration `standing_motor_pos` as the default pose;
  dt 0.005, decimation 4 (50 Hz), 20 s episodes.
- **Actuator profile (added 2026-09-24, locomotion).** Reason: the legacy knee PD is too soft at the knee joint
  (62 N*m/rad reflected through the four-bar) and its 300 N*m crank effort is 3x the RMD-X10-S2 peak (docs/DECISIONS.md).
  - The velocity task applies `flat_env_cfg.ACTUATOR_PROFILES[<profile>]` on top of the legacy groups. The default is
    `stiff_knee_hw`: knee crank kp 600, kd 20, effort 100 N*m; every other motor is as in section 1 and `ACTUATOR_PARAMS`.
  - Every run records its profile in `run_info.json` (`actuator_profile`, `actuator_gains_sim`).
  - The export writes the live gains: sidecar `joint_stiffness` / `joint_damping`, plus `dropbear_velocity.effort_limit` /
    `.actuator_profile`.
  - Deploy code must use the sidecar gains, not `sdk.motors.DEFAULT_KP`, and should clip the knee at the sidecar effort
    (the Newton bridge still clips at `sdk.motors.EFFORT_LIMIT`, 300 N*m for the knees).
  - The tracking task (section 5) is unchanged.
- **Actions.** Same interface as section 5: `JointPositionAction` on the 22 motors, contract order, `use_default_offset`.
  Scale: legs `0.25 * effort / kp` (hips 0.333, knees 0.375, ankles 0.25 rad), arms **0.1 rad**.
- **Command.** `base_velocity` = `(vx, vy, wz)`: planar CoM velocity of the root body `world` in its yaw frame [m/s]
  and yaw rate [rad/s] (no heading control). Training ranges start at vx 0..0.5, vy ±0.2, wz ±0.5 and are widened by
  0.1 per curriculum success up to vx −0.3..1.0, vy ±0.4, wz ±1.0; the current ranges are stored in every checkpoint
  (`infos["dropbear_train_state"]["velocity_command_ranges"]`) and restored on a chunked resume.
- **Policy observations (78, in order).** `base_lin_vel` 3 (root CoM, root frame; **sim-only**), `base_ang_vel` 3,
  `projected_gravity` 3 (root frame), `velocity_commands` 3, `joint_pos` 22 (`joint_pos_rel`, motors), `joint_vel` 22
  (`joint_vel_rel`, motors), `actions` 22. Critic: the same terms without noise.
- **Reset.** Full joint row (all 91 DOFs) + root state of a settled standing contract NPZ (default
  `data/motions/smoke/dropbear_static_stand.npz`; fail-closed checks of section 5.1 incl. the validator verdict), a
  rigid yaw/x/y move, and noise on the 14 serial motors only (legs ±0.02, arms ±0.1 rad). Passive and closure-coupled
  joints are never perturbed. Measured: the zero-action robot collapses at the knees in ~0.7 s from this state (legacy
  knee PD), so the reset is grounded and closure-consistent but not a zero-action equilibrium (`probe_smoke_v1.json`).
- **Torso signals.** Height and orientation come from the anchor body (`ANCHOR_BODY`, world-aligned with
  `ANCHOR_FRAME_OFFSET_WXYZ`); never from the root frame height. Targets/thresholds come from the reset NPZ
  (anchor height 1.498 m; fall below NPZ − 0.30 m; tilt > 0.8 rad). Any ground contact of a non-foot body terminates.
- **Feet.** `FOOT_BODIES` grouped per foot (sole plate + ankle cross); a foot is in contact when either body is.
- **Export (`scripts/play_locomotion.py --export`).** `policy.onnx` (input `obs` (1, 78) -> `actions` (1, 22), normalizer
  baked in), `policy.pt`, and `policy.json` in `dropbear-policy-sidecar-v1` with `motion: null`,
  `onnx_inputs.time_step: null`, observation funcs `base_lin_vel, base_ang_vel, projected_gravity, velocity_commands,
  joint_pos_rel, joint_vel_rel, last_action`, plus a `dropbear_velocity` block (layout, normalizer, command ranges at
  export, reset NPZ, provenance, parity). `tools/policy_runner.py --sidecar ... --allow-privileged --velocity-cmd VX VY WZ`
  consumes it (`tests/test_locomotion_cpu.py`).

## 8. Tabletop task and GR00T dataset `dropbear-groot-tabletop-v1` (added by the tabletop track, 2026-09-24)

Reason: the first "useful task" and its imitation dataset are consumed by later GR00T fine-tunes and a closed-loop
evaluation client; their interface must not drift silently. Additive: nothing in sections 0-7 changes. Details, commands
and evidence: `docs/GROOT.md`, `logs/tabletop/`.

- **Gym id.** `Dropbear-Tabletop-Push-v0` (`source/dropbear_wbc/tasks/tabletop/`, registered by importing
  `dropbear_wbc.tasks.tabletop.config`). Contract plant (0.1-0.3) with `fix_root_link`, root at env (0, 0, -0.12) m;
  reset = the full settled joint row of `data/motions/smoke/dropbear_static_stand.npz` (section 1 rule, fail-closed checks
  as in section 7). 20 Hz control (dt 5 ms, decimation 10), PhysX 32/4.
- **Arm control.** Absolute position targets of the 10 arm motors (motor-contract order) from semantic arm angles via
  the calibration `SemanticMap`; teleop gains (shoulders 200/5, elbow motor 600/10, wrist 60/2), teleop gravity
  feed-forward as effort target, dq* = finite difference of the targets. Legs and neck hold the reset row.
- **Dataset.** Isaac-GR00T LeRobot v2 layout; `observation.state` / `action` = 10 semantic arm angles (section 2 names,
  left 5 then right 5; action ABSOLUTE in the file, RELATIVE in the GR00T config); `timestamp = frame_index / 20`;
  views `ego_view` (head camera on the anchor body, 640x480) and optional `left/right_wrist_view` (320x240); one
  instruction per episode via `task_index`; per-episode `success` in `meta/episodes.jsonl`. Only successful episodes by
  default; episodes failing the blank-frame or zone-render checks are dropped by the builder.
- **Splits.** `data/groot/placements/tabletop_push_v1.json`: 400 `train` + 50 `heldout` placements from disjoint seed
  streams. Data is collected on `train` only; `heldout` is for success rates (scripted baseline 42/50).

### 6.6 Per-block sample timestamps & phase-locked HAL timing (item 144)

- **Per-block sample timestamps (`SampleTimes` in `LowState.sample_times`):**
  - `LowState.stamp_ns` records publish time only (`time.perf_counter_ns()` at send) and hides 13-33 ms of upstream
    IMU and CAN transport lag (notes/39 F6). `LowState.sample_times` is an optional additive wire block
    (`"sample_times": {imu_sample_ns, motor_rx_ns, lowcmd_rx_ns, can_tx_ns}`, host monotonic int64 ns; `0` =
    `SAMPLE_TIME_UNKNOWN`) appended last to `LowState._canonical()` so pre-144 senders keep their exact CRC bytes.
  - `build_lowstate_sample_times()` populates `LowState.stamp_ns`, `LowState.sample_times`, `imu.age_us`, and
    `motor.age_us` from one set of host timestamps so wire ages and timestamps cannot diverge.
  - Consumers use `SampleTimes.end_to_end_imu_age_ms(consumer_ns)` and `end_to_end_motor_ages_ms(consumer_ns)` to
    measure true sensor-to-policy age, and `cmd_to_tx_us()` to measure LowCmd-to-CAN-TX dispatch latency.
- **Phase-locked 200 Hz HAL scheduler & immediate LowCmd TX (`source/dropbear_wbc/sdk/hal_timing.py`):**
  - `HalPhaseLockScheduler` phase-locks the 200 Hz CAN round grid to the 50 Hz policy tick with bounded per-round
    slew (`max_slew_us = 400`, keeping round period within 4.6-5.4 ms) and lead `phase_lead_us = 1500` so fresh
    motor replies arrive just before policy read.
  - On `LowCmd` arrival, `plan_lowcmd_tx()` dispatches CAN `0x400` immediately (subject to `min_tx_gap_us = 1500`
    guard interval against in-flight rounds), cutting action delay p99 by ~50% (~8.4 ms -> ~4.1 ms, notes/39 G).
  - Tests: `tests/test_hal_timing_and_sample_times.py`.

### 6.7 HAL slow-status round: RMD 0x9A / 0x9C, thermal + fault flags, item-84 interleave guard (item 158)

The motion-mode reply (`0x500 + ID`) carries p / v / t only, so the HAL adds a slow status round
(`source/dropbear_wbc/sdk/slow_status.py`, stdlib + numpy only, zero sim/pyzmq deps):

- **Frames (RMD protocol V3.9 / V4.2 sec 2.14-2.15, CAN 2.0A, DLC 8, little-endian):** request `0x140 + id`
  `[cmd, 0 x 7]`; reply `0x240 + id`.
  - `0x9A` reply: `[0x9A, temperature:int8 degC, 0, brake:u8 (0/1), voltage:u16 0.1 V, errorState:u16]`.
  - `0x9C` reply: `[0x9C, temperature:int8 degC, iq:int16 0.01 A, speed:int16 dps, angle:int16 deg]`.
  - Decoders reject a wrong reply ID range, DLC != 8, command-byte mismatch and brake byte > 1; the scheduler counts
    them in `rx_errors` and never raises into the RT loop. Unsolicited `0x9A` (RMD `0x20` error-status
    transmission, 100 ms while in error) is accepted and counted.
- **`errorState` (`RmdErrorFlag`):** 0x0002 stall, 0x0004 low voltage, 0x0008 over voltage, 0x0010 over current,
  0x0040 power overrun, 0x0080 calibration parameter write error, 0x0100 overspeed, 0x1000 motor over-temperature,
  0x2000 encoder calibration error. Default fatal mask (`fault` latches): manual level 1 (stall, over current,
  calibration write) + motor over-temperature + encoder calibration error; the rest are warnings (kept raw).
- **`LowState.motor` wire additions (optional, all-or-none):** `error_flags` (`<u2[n]`, raw `errorState`),
  `fault` (`u1[n]`, `MOTOR_FAULT_FAULTED = 1`: fatal `errorState`, thermal trip, status timeout or interleave drop)
  and `status_age_us` (`<u4[n]`, age of the last 0x9A/0x9C sample, `MOTOR_AGE_UNKNOWN` = none). Absent (fields
  `None`) the motor map and CRC are byte-identical to a pre-158 sender; present, they follow `tau_src` in the
  canonical CRC bytes and require `tau_valid` / `age_us` / `tau_src`. `LowState.motor.temperature` carries the
  last sampled temperature (unchanged layout). Absent decodes as "no slow-status data", never as healthy.
- **Scheduler (`SlowStatusScheduler`, `SlowStatusConfig`):** per-bus round-robin, 1 query per 200 Hz tick per bus,
  sent after that tick's MIT frames; default 3-bus map can0 = left leg (6), can1 = right leg (6), can2 = arms (10)
  (`MOTOR_CAN_IDS`). Modes `0x9A` only, `0x9C` only, or alternating (default; per lap). Temperature refresh
  6 x 5 = 30 ms on a leg bus, 50 ms on the arm bus; `errorState` / `iq` every 60 / 100 ms alternating (30 / 50 ms
  0x9A-only); worst-case detection = period + 1 tick. Thermal warn 85 C (5 K hysteresis), trip 100 C (notes/36,
  notes/362; latched). Status timeout: 3 laps without any reply while polling (90 ms legs, 150 ms arms).
  `apply_to_lowstate()` fills the four motor fields; `iq_a(now, max_age_us)` feeds `tau_est_with_iq_fallback`.
  `clear_faults()` (operator re-arm) keeps a slot faulted while its cause persists.
- **Item 84 bench gate (`InterleavePolicy`):** default `OFF_UNTIL_BENCH_VERIFIED` sends no 0x9A / 0x9C on a bus in
  motion mode (no timeout faults while suspended; `status_age_us` grows). `POLL_9A_ONLY` / `POLL_9A_AND_9C` may be
  set only after the bench shows the motor stays in motion mode. Then a drop detector latches
  `interleave_drop_detected`, faults the slot and suspends the bus (or motor) when a queried motor sends no `0x500`
  within `drop_detect_ticks = 3` ticks; only `resume_polling()` clears it.
- **Bus load (`compute_bus_load`, classical CAN 1 Mbit/s, DLC 8: 111 bit nominal, 135 bit worst-case stuffed incl.
  3-bit intermission):** leg bus MIT 32.4 % + L2 `0x7E0`/`0x7E5` 2.835 % + slow status 5.4 % = **40.6 %** worst
  (33.4 % nominal); arm bus MIT 54.0 % + slow 5.4 % = **59.4 %** worst (48.8 % nominal). With item 144 immediate
  LowCmd TX at its +50 rounds/s upper bound the arm bus reaches 72.9 % (> 70 % ceiling), and the legacy leg guard
  `min_tx_gap_us = 1500` is shorter than a 10-motor round (2970 us worst-case MIT + slow status, causing
  in-flight wire overlap). Use `build_bus_timing_specs()` / `MultiBusHalScheduler` (`sdk/hal_timing.py`, item 506):
  - **3-bus default (`DEFAULT_BUS_MAP`, `immediate_tx_policy="auto"`):** wire-safe `min_tx_gap_us`
    (`can_round_duration_us + 100 us`: 2125 us legs, 3070 us arms) and `phase_lead_us` (1770 us legs, 2850 us arms);
    `can0`/`can1` keep immediate LowCmd TX (**48.74 %** worst), while `can2` stays on the phase-locked 200 Hz grid
    (`immediate_lowcmd_tx=False`, **59.40 %** worst, 0 overlaps). Alternatively, `subsume_next_periodic=True` allows
    immediate TX on `can2` by skipping the next periodic slot (<= 200 rounds/s, **59.40 %** worst, max gap < 10 ms).
  - **4-bus hardware split (`SPLIT_ARM_BUS_MAP`, `can2` = left arm 5, `can3` = right arm 5):** every bus runs
    wire-safe immediate LowCmd TX well below the ceiling (**48.74 %** legs, **39.15 %** per arm bus), and arm
    slow-status refresh halves (25/50 ms vs 50/100 ms; timeout 75 ms vs 150 ms).
- **HAL `tau_src=1` substitution (`SlowStatusScheduler.apply_iq_substitution`, item 507):** when `kt_nm_per_a`
  is passed to `apply_to_lowstate()` (or via `apply_iq_substitution()`), any railed slot (`tau_valid == 0`) with
  fresh 0x9C `iq` (default ceiling: per-bus `status_timeout_ticks`, 90 ms legs / 150 ms arms) and positive finite
  `Kt` receives `tau_est = sign * iq * Kt`, `tau_valid = 1`, `tau_src = TAU_SRC_IQ_KT`; railed slots without fresh
  `iq` or known `Kt` keep `tau_valid = 0` and `tau_src = TAU_SRC_DIRECT`.
- **Deploy FSM consumption (`DeployController.observe_motor_status`, item 507):** `fsm.motor_status_gate` (default
  on) consumes `LowState.motor.fault` / `error_flags` / `status_age_us`. Any gated slot with `fault != 0` refuses
  entering active states (`MOVE_TO_DEFAULT` / `HOLD` / `POLICY`), refuses `request_rearm()`, and leaves any active
  state to `PASSIVE` damping on the same step (before policy evaluation). Non-fatal / unknown `error_flags` bits
  are edge-logged via `logging` and recorded in `status_warnings` without tripping. `fsm.motor_status_require`
  (default off = sim fail-open; `--motor-status-require` on hardware profiles = fail-closed) also faults when the
  slow-status group is absent (`motor_status_missing`) or effective `status_age_us` exceeds
  `fsm.motor_status_max_age_s` (default 155 ms, ~3 arm-bus laps).
- Tests: `tests/test_slow_status.py`, `tests/test_motor_status_fsm.py`.

### 6.8 HAL runtime liveness, LowCmd watchdog & cross-host tick freshness (items 200, 237, 262, 264, 278)

The real HAL and C++/Orin runner enforce five runtime liveness contracts (`source/dropbear_wbc/sdk/hal_guard.py`,
stdlib + numpy only, zero sim/pyzmq deps):

- **Request-anchored motor reply aging & separate HAL loop-overrun monitor (item 200):**
  - `MotorReplyAgeTracker` ages each motor's CAN reply against its **latest transmitted request**
    (`last_req_tx_ns`), never against wall-clock `now_ns - last_reply_rx_ns`. If a motor answered its latest
    request (`last_reply_rx_ns >= last_req_tx_ns`), its request-anchored age is `0 us` even if the host HAL
    thread later stalls (e.g., an 18.9 ms scheduler pause produces 0 false motor faults instead of latching all
    4 groups). A motor faults only on `consecutive_misses >= miss_trip_count` (default 3) or when unanswered
    across `last_req_tx_ns - last_reply_rx_ns > stale_request_age_us` (default 15 ms).
  - `HalLoopMonitor` tracks scheduler lateness separately (`period_us = 5000` at 200 Hz, `warn_overrun_factor = 1.5`,
    `trip_overrun_factor = 3.0`, `consecutive_warn_trip = 3`), incrementing `overrun_count` and latching
    `HAL_LOOP_OVERRUN` without misattributing host stalls to motor hardware.
- **HAL-side `LowCmd` persistence watchdog (item 264):**
  - `HalLowCmdWatchdog` guarantees that an active command (`kp > 0` / non-zero `tau_ff`) never persists if the
    runner crashes, hangs, or closes its socket without damping. Starts in `WAITING_FIRST_CMD` emitting safe
    MIT damping (`kp = 0`, `dq = 0`, `tau = 0`, `kd <= 5.0`); any non-finite field latches `ABORTED`; silence
    beyond `timeout_ms` (default 60 ms = 3 policy periods) latches `TIMED_OUT` and immediately overrides outgoing
    CAN commands to damping. Optional `require_tick_advance = True` rejects frozen-tick keepalive replay.
- **Repeatable damping flush on abort/exit (item 278):**
  - Neither the HAL nor the runner may rely on a single unconfirmed damping frame. `HalLowCmdWatchdog` holds
    damping for at least `min_damping_hold_ms` (default 50 ms) before `clear_latch()` can re-enable command
    acceptance. `RunnerDampingFlush` repeats `kp = 0` damping frames until `LowState` confirms
    `mode == MotorMode.DISABLE` across all gated motors (after at least 1 frame sent) or `min_hold_ms` (50 ms)
    elapses (capped by `max_wait_ms = 250 ms`).
- **Depth-1 latest-wins transport & cross-host tick freshness (items 237, 262):**
  - Both `LowState` and `LowCmd` channels must enforce **depth-1 (`ZMQ_CONFLATE`-equivalent) latest-wins**
    semantics so reader stalls never drain stale backlogs (notes/202).
  - `LowState.stamp_ns` is publisher `perf_counter_ns()` (same-host only). Across hosts, consumers must use
    `CrossHostTickFreshness`, which estimates state age strictly from `LowState.tick` and the consumer's own
    monotonic clock (`rx_ns`) using `tick_diff` / `TickUnwrapper`.
  - **Tick reset policy (item 262):** the real HAL resets `LowState.tick = 0` at boot. At 200 Hz a `uint32` wraps
    every 248.55 days (half-range `2**31` = 124.28 days; at 500 Hz, 99.42 / 49.71 days). `CrossHostTickFreshness`
    crosses genuine `2**32` wraps cleanly (`wrap_count++`, 0 faults) and flags any drop into the boot-reset band
    `[0, boot_reset_tick_max)` from outside the top wrap zone (`< 2**32 - 10_000`) as `HAL_REBOOT_DETECTED`,
    closing the `> 2**31` uptime restart ambiguity.
- Tests: `tests/test_hal_guard.py`.

### 6.9 Motion-mode field kd vs IdealPD plant kd: `kd_field` / `kd_sim` / `kd_side` (items 196, 199)

Two different damping numbers exist; only one may ever reach the wire (`source/dropbear_wbc/sdk/kd_field.py`, numpy only):

| name | meaning | where it lives | bound |
|---|---|---|---|
| `kd_field` | value of the MIT motion-mode kd field in `LowCmd.motor.kd` (HAL, ESP32, motor firmware) | `HW_GAINS` / `joint_hw_params()[j]["kd"]`, `motors.DEFAULT_KD_MOTION_MODE`, `motion_mode_field_kd()`, `DeployConfig.kd` | `0 <= kd_field <= KD_FIELD_MAX = 5.0` (= `MOTION_MODE_LIMITS["kd_max"]` = `MIT_MAX_FIELD_KD` = `motors.MOTION_MODE_KD_MAX`) |
| `kd_sim` | damping a sim plant applies at the joint output (Isaac IdealPD / DatasheetMotor `damping`, Newton plant) | `motors.DEFAULT_KD` (legacy plant: hips 5, knees 12, ankles 4, arms 2), `joint_hw_params()[j]["kd_sim"]`, sidecar `kd_sim`, `DeployConfig.kd_sim` | none (plant parameter) |

- **Conversion** (`kd_side`, notes/13 T5, item 60): `"output"` (default, `DEFAULT_KD_SIDE`): `kd_sim = kd_field`;
  `"motor"`: `kd_sim = kd_field * gear_ratio` (`kd_sim_from_kd_field` / `kd_field_from_kd_sim`, gear ratios from the
  motor map, `gear_ratios()`). Under `"motor"` the hw_v1 map gives knee 5 -> 150, hip pitch (X10-S2 1:35) 5 -> 175,
  hip roll (X10 1:7) 5 -> 35, arms (X8 Pro 1:9) 2 -> 18.
- **`motors.DEFAULT_KD` is plant damping, not a wire value** (item 199). Wire defaults use `motors.DEFAULT_KD_MOTION_MODE`
  (`DEFAULT_KD` clipped to 5: knees 12 -> 5; identical to `deploy.config.motion_mode_field_kd()`, never above the
  joint's `HW_GAINS` field kd). Plant-side users (`newton_sim/plant.py` presettle, `tools/newton_bridge.py`
  presettle, probe tools) may keep `DEFAULT_KD`; the bridge damping mode uses the HAL field value converted to plant
  damping since item 509 (below).
- **Sidecar kd block** (`kd_contract = "dropbear-kd-field-v1"`, written by `tasks/{tracking,locomotion}/export*.py` through
  `sidecar_kd_fields`): `kd_side`, `kd_field` (per joint, policy order), `kd_sim` (the live plant damping),
  `kd_gear_ratio`, `kd_map`, `kd_field_max`, and `joint_damping = kd_field` (so pre-0171 loaders also send the field
  value). If the plant damping needs a field value above 5 (legacy plant knees 12 under `"output"`) the export clamps
  the field to 5 and lists the joint under `kd_field_clamped` with `plant_damping_ratio_on_wire` (5/12 = 0.42).
- **Loader** (`load_sidecar` and `load_deploy_yaml` -> `parse_kd_block`): with `kd_field`, any value outside `[0, 5]`
  raises `WireKdError` (never clamped); `kd_sim` must equal the `kd_side` conversion except for joints declared in
  `kd_field_clamped`; `joint_damping` (sidecar) or SDK-slot-order `damping[motor_ids]` (`deploy.yaml`) must equal
  `kd_field` when present. In `deploy.yaml`, Dropbear `kd_field` / `kd_sim` / `kd_gear_ratio` are in policy order
  (matching `joint_names`) while Unitree `damping` stays in SDK slot order (22 values or scalar, sliced by
  `motor_ids`). A legacy config (only `joint_damping` / `damping`) is read as plant damping `kd_sim`, converted
  under its `kd_side` (default `"output"`), and a field value above 5 is clamped (pre-0171 / item 156 behaviour)
  with `meta["kd_contract"]["clamped"]` diagnostics, or rejected with `strict_kd=True` (CLI: `policy_runner.py --strict-kd`).
  `DeployConfig.kd` is always `kd_field`; `DeployConfig.kd_sim` / `kd_side` are carried for sim2sim and diagnostics.
- **Wire path**: `DeployConfig.validate()` refuses kd > 5; `DeployController` re-checks policy kd, `fsm.hold_kd` and
  `fsm.passive_kd` with `check_wire_kd` at construction, so no FSM state can emit IdealPD `kd_sim`. `check_wire_kd`
  names each offending joint and flags values whose `/ N` would fit as un-converted motor-side `kd_sim`.
- **Newton bridge** (sim robot side of `LowCmd`): `--kd-side {output,motor}` (default: the `--motor-profile`'s
  `kd_side` or output) applies `plant_kd_from_wire`, i.e. `kd_sim` from the received field kd and the profile map's gear
  ratios; `--kd-over-field {pass,clamp,reject}` handles kd > 5 like the HAL. Since item 509 (0176) the default is
  `reject`, as in the prototype HAL (`kd_over_field="reject"`): a LowCmd with any kd outside `[0, 5]` (or non-finite)
  is dropped whole, the previous command stays applied, the first 5 drops are logged, and the counts are in the report
  under `lowcmd_kd` (`over_field_cmds`, `rejected_cmds`). A rejected LowCmd does not refresh the comm watchdog
  (item 515, like the HAL, which stores `cmd_rx_ns` only for accepted commands), so a client that sends only
  rejected commands falls into damping after `--watchdog-ms`. `pass` (apply unchanged, pre-0171) and `clamp`
  (clip to 5) remain explicit opt-ins.
  Item 518: like the HAL `on_lowcmd`, the bridge also rejects a LowCmd whole on a wrong-size or non-finite
  q/dq/tau/kp/kd, kp < 0, kd < 0 or kp > 500 (motion-mode field max), before the arm gate; counted under
  `lowcmd_kd.invalid_cmds` / `invalid_reasons` (also in `rejected_cmds`), no watchdog feed. `pass` skips only the
  kp > 500 check; non-finite or negative values never reach the plant in any mode.
  Item 519: both rejection paths also update `LowState.cmd_rejects` (6.1). `tools/policy_runner.py` prints a
  rate-limited warning (first five updates, then at most one per second) and writes `summary.cmd_rejects`, with the
  count seen at connection kept separate as `initial`.
  Item 522: `tools/teleop_arm.py` (main loop and HOME) and `scripts/examples/dropbear_low_level_example.py`
  use `CmdRejectDisplay` around the same monitor and warning limits. Both write the same `summary.cmd_rejects`.
  Teleop recordings store the cumulative count of each recorded LowState in `observation.cmd_rejects` (NaN if
  absent), and `meta/teleop_session.json` holds the final summary, including rejections seen during HOME.
  Item 523: recordings also store `observation.cmd_decode_drops` per frame (6.1).
  Item 525: the optional teleop dataset filter uses changes in both recorded counters (6.1).
- **Newton bridge damping mode** (before the first LowCmd with `--no-wait-for-cmd`, comm watchdog, disarmed arm record;
  item 509, 0176): the plant gets the HAL's damping field kd, `motors.DEFAULT_KD_MOTION_MODE` (= `min(DEFAULT_KD, 5)`,
  the prototype HAL slot `kd_damp`: hips 5, knees 5, ankles 4, arms 2), converted to plant damping by `kd_side`
  (`plant_kd_from_wire`). Before 0176 it was `motors.DEFAULT_KD` plant-side (knees 12), which no HAL sends. `--damping-kd X`
  still overrides it with one plant-side value on every motor. `--legacy-kd-defaults` restores both pre-0176 defaults
  (`--kd-over-field pass`, damping kd `DEFAULT_KD`) to reproduce old sim2sim baselines; an explicit `--kd-over-field` or
  `--damping-kd` still wins. The report records the choice under `damping_kd` and `lowcmd_kd.legacy_kd_defaults`.
  `newton_sim/plant.py` presettle keeps `DEFAULT_KD` (plant-side initialisation with the root pinned, not a HAL state).
- Tests: `tests/test_kd_field_vs_sim.py`.
