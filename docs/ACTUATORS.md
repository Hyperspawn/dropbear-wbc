# Dropbear actuators

The motors Dropbear should be built with, the evidence for each one, and how the simulator models them. Current as of
2026-11-29. How we got here (including conclusions that turned out wrong) is in
[archive/ACTUATORS_HISTORY.md](archive/ACTUATORS_HISTORY.md).

## 1. Final build

Sim profile `hw_final` (map `final_2026_11_29` in `robots/hw_motor_specs.py`). All 22 MyActuator motors are listed;
the six neck steppers are not covered here. Margin rules are at the end of this section; section 2 has the evidence.
The public version is the Actuator Lab at hyperspawn.org/platform/actuators (any motor in any joint, checked against
the motions recorded by `tools/record_web_motions.sh`; data from the website repo's `scripts/actuators/build_lab_data.py`).

**CAD revision (2026-11-29, [dropbear_cad](https://github.com/Hyperspawn/dropbear_cad) `docs/CAD_FINAL_HARDWARE.md`).** Every motor was put into the CAD as
MyActuator's own 3D model and every bracket it touches re-made: the **elbow is an X8-120** (an X10-200 runs 9.5 mm into
the twist motor and a steel bearing in the upper arm), the **shoulder-pitch X10-200 sits 15.7 mm further out with the
whole arm** (to clear the neck steppers), and **three printed parts become machined 7075 aluminium**: the ankle cranks
(they bend far past PLA under the X6-60's torque) and the hip-roll and hip-pitch hubs (they carry the whole leg; PLA bolt
holes bear too hard). The hip-pitch motor's printed mount got its ring back where the generator had over-cleared it
for the hip-yaw hub (2026-11-30, +7 g a side): 2.3-2.7x on the conservative screen (was 1.2x), 4.2x even printed the
worst way. The ankle-B
X6-60's back ran into the 290 mm tie rod while walking (up to 2.9 mm left / 5.7 mm right), so **ankle motor B, its
crank and the 210 mm rod's top move 10 mm outboard** on a printed standoff (+12 g; the 210 mm rod turns 2.7 deg, same
length): 6.9 / 3.6 mm clear now (finite elements and the moving-parts check in dropbear_cad
`docs/CAD_FINAL_HARDWARE.md`). The plant here still has the old ankle: the moved one differs by at most 0.34 deg (left)
/ 0.58 deg (right) of motor B's angle over the 17 recorded motions (dropbear_cad `tools/ankle_b_linkage.py`).

| Joint (count) | Final motor | On the robot today | Action | Why |
|---|---|---|---|---|
| Hip roll, in the butt (2) | **X8-120 (V4)** | not installed | buy 2 | Build B; one-leg stance and kicks |
| Hip yaw, in the pelvis (2) | **X8-120 (V4)** | X10 1:7 | buy 2 | the X10 1:7 reaches its 40 N·m peak in the motion library once hands are on |
| Hip pitch (2) | **X8-120 (V4)** | CEM-60 | buy 2 | Build B |
| Knee (2) | **X10-200 (V4.1)** | CEM-60 | buy 2 | Build B; the most loaded leg motor (section 2) |
| Ankle, in the shank (4) | **X6-60 (V4)** | X8 Pro | buy 4 | the X8 Pro is over its rating just walking |
| Shoulder pitch (2) | **X10-200 (V4.1)** | X10 1:7 | buy 2 | reaching forward with a 1 kg hand needs the X10 1:7's whole rating; an X8-120 would not fit (section 2.5) |
| Shoulder roll (2) | **X8-120 (V4)** | X8 Pro | buy 2 | raising the arm sideways with a 1 kg hand needs 1.7× the X8 Pro's rating |
| Upper-arm twist (2) | X8 Pro (X8-25) | same | keep | 0.45× its rating with a 1 kg hand; an X6-60 would hit the elbow motor |
| Elbow (2) | **X8-120 (V4)** | X8 Pro | buy 2 | the 4.8× elbow linkage multiplies the load (the forearm alone needs 2.5× the X8 Pro's rating); the X10-200 does not fit the upper arm, and the X8-120 holds a 1 kg hand at 0.82× its rating in the worst pose |
| Wrist roll (2) | X8 Pro (X8-25) | same | keep | about 0.1× its rating |

- **To buy:** 10 × X8-120, 4 × X10-200 and 4 × X6-60. At market prices that is about $12,000 (10 × $645,
  4 × ~$899 and 4 × $490).
- **Freed:** the 4 CEM-60s, the 4 X10 1:7s and 8 of the 12 X8 Pros, as spares or for the hands later.
- **Mass:** the sim robot is 59.6 kg on `hw_final`, against 54.9 kg on Build B (`hw_v4`). Both are CAD masses plus the
  motor swaps; the real robot will be heavier.
- **In the CAD** (dropbear_cad `docs/CAD_FINAL_HARDWARE.md`, `out/cad/REPORT.md`): every motor slot has new or
  re-machined brackets, checked for strength and through 17 recorded motions:
  - hip roll, hip pitch, knee, ankles, shoulder roll, elbow: a new mount ring on the motor's bolt circle fused into
    the printed bracket that held the old motor, a hub pad on the driven part;
  - hip yaw: the aluminium plates re-machined for the X8-120 (bore, bolt circle); no printed change;
  - shoulder pitch: the X10-200 bolts through its back face; the arm sits 15.7 mm further out;
  - ankle cranks and the hip-roll / hip-pitch hubs: machined 7075 aluminium in the printed design's shape, not PLA;
  - every other new or changed printed part passes at 2.1x to 13x on the conservative screen (von Mises against
    PLA's across-layer strength, motions and motor stall), and at 3.5x or more even printed the worst way (finite
    elements with the real stress directions); the hip-pitch mount, the lowest at 1.2x, got its over-cleared ring
    back (2026-11-30): now 2.3-2.7x / 4.2x worst print direction, plain PLA. The elbow hub reads 1.3-1.4x on the
    screen at motor stall (bolt-hole compression) and 3.5x+ with the real stress directions: kept;
  - skateboard bearings (608, 8 x 22 mm): the knee linkage's two pivots and the foot pivot see 2.1-2.4 kN at their
    peaks (left leg, lunge) against one 608's 1.37 kN static rating (95th percentile about 0.45x): two 608s per
    pivot or a 6001 / 6201, with metal-sleeved seats. Every other bearing stays under 0.15x (dropbear_cad
    `tools/bearing_check.py`).
- **The elbow has a better fix than a bigger motor.** The linkage speeds the elbow up 3.5× (straight) to 5.3× (bent)
  over the motor, so the motor must give that many times the joint torque. The elbow motor turns slowly (under 1 % of
  its no-load speed while walking), so the speed-up buys nothing. With a 1:1 linkage, an X6-60 would hold a 1 kg hand
  plus a 2 kg object with the forearm level at about 0.5× its rating (estimated from the measured motor torque and the
  linkage ratio). With the linkage as it is, the X8-120 is the motor that fits; it has less margin than an X10-200
  would (0.82× rated holding a 1 kg hand level), so the linkage change is how the elbow gets its buffer back.
- **Three motor types** (X8-120, X10-200, X6-60), plus the X8 Pro twist and wrist. All three are V4 motors with CAN
  versions (`-C`); the X10-200's CAN version is still to confirm.

**Margin rules** used for every pick:
- **Holding a pose:** at most 0.6× the rated torque to hold it indefinitely; up to 1.0× only for a short time.
- **Moving:** RMS torque at most 0.6× rated on a typical motion and 0.9× on the hardest; 95th-percentile torque at
  most 0.8× the peak torque.
- Rated torque is a heat limit over minutes, so a few seconds above it is not damage. The rules keep room for a
  heavier robot, hands and warm motors.

## 2. Evidence

All simulation. Everything here is reproducible: `tools/arm_load_test.py`, `tools/eval_final_build.sh` and
`tools/final_build_report.py`; results in `logs/arm_load/`, `logs/final_build/` (final profile: `v3/`) and
`logs/final_build/REPORT.md`.

### 2.1 Arms holding poses with a hand (`tools/arm_load_test.py`)

The full closed-loop robot with the base fixed holds each pose; the motor limits are lifted so the test reads what the
pose needs. The hand is extra mass at the wrist, placed where the CAD's 0.65 kg finger-servo bank sits (about 9.5 cm
past the wrist). The servo bank stays in the model, so every case carries 0.65 kg more than a real hand would. Left
arm (section 2.4 explains why not the right). Final arm motors (`logs/arm_load/arm_load_final_v3.json`):

| Motor | Pose | No hand | 1 kg hand | + 1 kg object | + 2 kg object |
|---|---|---:|---:|---:|---:|
| Shoulder roll | arm straight out to the side | 11.7 N·m | 16.5 | 21.8 | 27.2 |
| Shoulder pitch | arm straight out in front | 11.7 | 16.6 | 21.4 | 26.1 |
| Elbow (motor) | upper arm down, forearm level | 25.5 | 35.3 | 45.6 | 54.9 |
| Upper-arm twist | arm to the side, elbow bent | 2.5 | 4.5 | 6.8 | 9.3 |
| Wrist roll | any pose | ≤ 1.2 | ≤ 1.2 | ≤ 1.2 | ≤ 1.2 |

As a share of each motor's rating (1 kg hand / hand + 2 kg object):

| Motor | Shoulder roll or pitch | Elbow | Twist |
|---|---|---|---|
| X8 Pro (10 / 25 N·m) | 1.66 / 2.72 | 3.5 / 5.5 | **0.45 / 0.93** |
| X10 1:7 (15 / 40 N·m) | 1.11 / 1.81 | | |
| X6-60 (20 / 60 N·m) | 0.83 / 1.36 | 1.77 / 2.75 | 0.22 / 0.46 |
| X8-120 (43 / 120 N·m) | **0.38 / 0.63** | 0.82 / 1.28 | |
| X10-200 (60 / 170 N·m) | **0.28 / 0.44** | **0.59 / 0.92** | |

### 2.2 Dance and motion library with hands (`tools/eval_final_build.sh`, `logs/final_build/v3/`)

The Build B library tracker that loads the motors hardest (`lib_v4_safe/27200`), replayed **unchanged** on all 138
clips, one robot per clip. It was trained on Build B with X8 Pro ankles and no hands. Scored on the clips it completes
without falling (98 of 138 on Build B, 96 on the final build with 1 kg hands), which include disco, dance step,
celebrate, cheer, jumping jacks, kicks, lunges, squats, walks, waves and pick-ups. Average torque ÷ rated, as "typical
clip / hardest clip", the larger of left and right (elbows: the left, section 2.4).

| Joint | Build B today, no hand | Final build, 1 kg hands | Final, hand + 1 kg object |
|---|---|---|---|
| Hip roll (X8-120) | 0.41 / 0.79 | 0.42 / 0.86 | 0.42 / 0.84 |
| Hip yaw | X10 1:7: 0.52 / 0.92 | **X8-120: 0.19 / 0.36** | X8-120: 0.18 / 0.40 |
| Hip pitch (X8-120) | 0.34 / 0.93 | 0.38 / 1.12 | 0.41 / 1.06 |
| Knee (X10-200) | 0.54 / 0.79 | 0.67 / 1.07 | 0.72 / 1.18 |
| **Ankle** | **X8 Pro: 1.43 / 1.84, at its peak** | X6-60: 0.77 / 1.23 | X6-60: 0.86 / 1.37 |
| Shoulder pitch | X10 1:7: 0.19 / 0.48 | X10-200: 0.07 / 0.20 | X10-200: 0.07 / 0.26 |
| Shoulder roll | X8 Pro: 0.43 / 1.05 | X8-120: 0.14 / 0.38 | X8-120: 0.16 / 0.47 |
| Upper-arm twist (X8 Pro) | 0.08 / 0.24 | 0.10 / 0.43 | 0.11 / 0.53 |
| **Elbow** (left) | **X8 Pro: 0.58 / 1.87** | X10-200: 0.14 / 0.46 (X8-120, scaled by rating: about 0.20 / 0.64) | X10-200: 0.17 / 0.57 (X8-120: about 0.24 / 0.80) |
| Wrist roll (X8 Pro) | 0.06 / 0.13 | 0.06 / 0.11 | 0.06 / 0.14 |

- **What still exceeds the margin rules** on the final build:
  - typical clip: the ankles (0.77–0.86) and the knee (0.67–0.72), still under their rating;
  - hardest clip only: the knee and hip pitch on half squat and squat (1.06–1.18), and the ankle "B" motors on
    walking-and-turning clips (1.2–1.4).

  The hardest clips last a few seconds against a rating set by heat over minutes.
- **The heat-aware tracker** (`lib_v4_cool/27000`, trained with the motor-heat penalty; run on the earlier final
  profile) with 1 kg hands keeps every motor under 0.6 typical. On the hardest clip it reaches knee 0.63, ankle 0.83
  and hip pitch 0.71. Most of the excess above comes from how the "safe" tracker moves (crouched, pressing on the inner
  edges of the feet), not from the motors.

### 2.3 Walking and pushes with hands

The default walker (`vel_push_v4/16050`), unchanged, on 9 walking and turning commands (2 robots each), average
torque ÷ rated:
- **Ankles:** X8 Pro on Build B 0.72–0.84, torque cut 0.6–1.4 % of the time. X6-60 on the final build with 1 kg hands:
  **0.37–0.51, cut under 0.05 % of the time**.
- **Knee:** 0.43–0.50, rising to 0.55–0.64 on the final build. The robot is about 7 kg heavier with the bigger motors
  and hands.
- **Hip yaw** on the X8-120: 0.09–0.12. **Every other motor:** at most 0.55. On Build B the right elbow X8 Pro was at
  0.84 and cut 11 % of the time (the binding model elbow, section 2.4); on the final build it is at 0.27.
- **Falls:** with no hands, none on Build B (18 runs). With 1 kg hands the unchanged walker falls in about 1 run in
  20 on either motor set, mostly on the sideways step: final profile 5 in 90 (three runs), Build B 2 in 36 on the same
  seed (`logs/final_build/v3/walk_push_*`). So the falls come from hand weight on a walker trained without hands, not
  from the motors, which all stay well inside their rating. The retrain on `hw_final` with hands has to clear them.
- **The walker that uses its arms for balance** (`vel_arms_x8_v4/22200`, earlier final profile) with 1 kg hands: no
  falls. Every motor is at most 0.56, except the left hip roll at 0.70.
- **Push test** (`scripts/robustness_bench.py`, earlier final profile with 1 kg hands, 61.3 kg in sim, against 54.9 kg
  on Build B):
  - walking survives 91 % of shoves (Build B: 86–90 %);
  - standing survives 80 % (Build B: 84–89 %), weaker when shoved from behind.

  One run per build; repeat runs vary by ±3–5 points. The walker was not retrained for the heavier robot.

### 2.4 The right elbow binds in the model

In every arm pose, even hanging straight down, the right elbow motor needs about 1.8× the left's torque for the same
pose, and its joint shows small constant velocity noise. Gravity cannot do that; the right elbow's closed linkage
fights itself in the plant USD. So the right-elbow overloads in earlier results (up to 2.5× rated) are partly a model
artifact. Sections 2.1 and 2.2 use the left elbow.

**Cause (2026-11-30, dropbear_cad `tools/elbow_fork_check.py`).** The forearm hangs from the X8 Pro's housing by a
forked rear hanger: two plates (`*_elbow_rear_hanger__1__1`, `*_elbow_rear_hanger_1`) on one pivot, with their other
ends on one pin, the forearm's two 6 mm bearings on `elbow_bridge_rear_1`. In the CAD the plates' bores and those
bearings are coaxial, mirrored exactly left to right. In the USD the two closure joints that pin the plates to the
forearm (`Revolute125`, `Revolute127`, excluded loop joints) are not on that axis: 3.5 / 4.7 mm off it on the left,
3.3 / 2.3 mm on the right, in different directions. So the two plates' pins are 1.46 mm apart on the left and 3.06 mm on
the right, and the plates only agree at the exported pose. Driven through its range with one plate, the other would
have to stretch 0.37 mm (left) / 0.78 mm (right) at 30° of the elbow link. In the 17 recorded motions PhysX leaves those
closures open by 0.42 / 0.76 mm (`Revolute125`, 95th percentile) and 0.27 / 0.51 mm (`Revolute127`): the right fights
about 1.8× as hard, the same factor as its torque, although it moved through less range (50° vs 67°). Every other
elbow-loop joint sits on its bearing to 0.00 mm (`Revolute123` 0.6–0.8 mm). The real fork has one pin, so the robot
should not bind.

**Fix (in the plant; I do not edit the P: USD):** on both arms put `Revolute125` and `Revolute127` on the forearm
bearings' axis, both anchors (`physics:localPos0` on the plate, `physics:localPos1` on the forearm). At rest that axis is at x = -21.9 mm,
z = 1278.7 mm (world; each joint keeps its own y), from `out/cad/elbow_fork.json`. Optionally move `Revolute123` the
0.6–0.8 mm onto its bearing too. Retrain after the fix (the left's linkage moves a little as well).

### 2.5 Fit in the CAD (`dropbear_cad/tools/actuator_fit.py`)

Each new motor goes on its joint axis in the CAD robot as a solid cylinder of its datasheet diameter × length, with its
output face where the old motor's was and its body growing back toward the old stator. Reported: how far it reaches
into parts the old motor did not touch (rest pose; joint ranges not swept; cosmetic skins the panels replace are left
out). Every candidate motor was tried in every slot (`out/actuators/fit.json`).

| Slot | Final motor | Reaches into | Other candidates |
|---|---|---|---|
| Hip roll | X8-120 | 1.5 mm, a butt magnet | |
| Hip yaw | X8-120 | nothing | |
| Hip pitch | X8-120 | 2 mm, the knee motor bracket | |
| Knee | X10-200 | nothing (the CAD has the larger X10-S2 there) | |
| Ankle | X6-60 | 5 mm, the bearing-sensor adapter | the X8 Pro fits as is |
| Shoulder pitch | X10-200 | 13 mm, the shoulder bracket and the neck stepper mount | X8-120 24 mm, X6-60 15 mm |
| Shoulder roll | X8-120 | nothing | |
| Upper-arm twist | X8 Pro | nothing | X6-60 12.5 mm, into the elbow motor |
| Elbow | X8-120 (CAD revision) | 20 mm, printed brackets only (re-made in dropbear_cad `tools/cad_redesign.py`) | X10-200 12.5 mm into brackets, and 9.5 mm into the twist motor and a steel bearing: does not fit |
| Wrist roll | X8 Pro | nothing | |

The panel set fitted to the old hardware (Mk.13) is also too tight in places: the shoulder cap 18 mm, the upper-arm
sleeve 17 mm, the shins 6–7 mm. Mk.14 is the same panel design regenerated around the final motors
(`dropbear_cad`, `CARAPACE_ROBOT_DATA=data/robot_final`).

### 2.6 From before (Build B, no hands)

- **Hip roll, one-leg stance** (session-6 one-foot specialist): median 31, p95 43, max 53 N·m against the X8-120's 43
  rated and 120 peak.
- **Knee:** Build B's X10-200 is at its peak 1 % of the time on the hardest motion. Build A's CEM-60 is there 13–16 %
  of the time, rising as training asks for more motion.
- **Standing hold:** at the old stand pose the knee holds 1.33× its rating on either build. The loaded-stand pose
  (`kinematics/loaded_stand.py`) brings it under 0.5×.
- **Ankle capacity:** the two ankle motors work together through the tie rods. Two X8 Pros give about 23 N·m
  front/back at their rating and 57 N·m at peak; two X6-60s give about 46 and 137. The motions ask about 18 N·m
  typical and 52 N·m on the hardest 1 %.

## 3. What this does and doesn't prove

**In simulation, on the final build** (all 27 loop closures, the datasheet motor model, the end-stop model):
- with 1 kg hands, every motor stays at or under 0.64× its rating while walking (the knee; hip yaw on the X8-120 at
  0.12×);
- the existing library tracker completes about as many clips as on Build B (96 against 98), and with 1 kg hands every
  arm motor stays within its margins;
- the arms hold a 1 kg hand plus a 2 kg object straight out to the side or front at 0.63× (shoulder roll) and 0.44×
  (shoulder pitch) of rating;
- the ankle X6-60s carry about half the load the X8 Pros did, relative to their rating, and almost never reach their
  limit.

**It doesn't prove:**
- **Anything on the real robot.** None of these motors has run in the robot's legs.
- **A policy trained for this robot.** Every policy above was trained on Build B without hands and replayed
  unchanged; with hands the walker falls in about 1 run in 20 on either motor set (section 2.3). The retrain on
  `hw_final` with hands comes next.
- **Real hands.** A hand is modelled as a lump of mass at the wrist. Grip forces, finger motors and contact with
  objects are not in the sim.
- **The motor model.** It is built from datasheets, with no bench measurements of the real torque curve, friction or
  delay.
- **Fit in motion.** The CAD check (section 2.5) is the rest pose only; the brackets it names have not been redesigned.

**What else decides whether Dropbear is robust in real life** (none of it is solved by choosing motors):
1. **Knee range.** The knee bends at most 47°, which caps the squat (6 of 18 cm), jumps and stairs above about
   10 cm. Only a new knee linkage changes this.
2. **Elbow linkage ratio** (section 1).
3. **Printed end stops.** Policies must keep the knees and ankles off their stops. The stop model measures 0 N·m in
   walking for the current walkers; older trackers put up to 3.9 kN on the knee-lock block.
4. **Ankle tie-rod tops are pins, not ball joints.** The sim assumes balls. Pins bind ankle roll at about ±8°.
   Either fit rod-end ball joints, or train with an 8° roll clamp (`--ankle_roll_bind_deg 8` on the
   `dropbear-brief/sim2real-hardening` branch, not merged or tested in Isaac yet).
5. **The robot's real weight.** At 65 kg the walker survives the hardest walking shoves 38 % of the time, against
   60 % at the sim's mass.
6. **A leg on the bench.** Measure the real torque curve, friction and command delay, so the twin matches the robot.

## 4. The robot today

| Joint (count) | On the robot | Notes |
|---|---|---|
| Hip roll, in the butt (2) | **not installed** | The butt is designed for a CEM-60; a 76 mm X8-120 fits where the CAD's X10-S2 (74 mm) was. |
| Hip yaw, facing down in the pelvis (2) | RMD-X10 1:7 (X10-40) | |
| Hip pitch (2) | CEM-60 | |
| Knee (2) | CEM-60 | Drives the knee through a four-bar (section 8). |
| Ankle, in the shank (4) | RMD-X8 Pro 1:9 (X8-25) | Two per foot, through tie rods. |
| Shoulder pitch (2) | RMD-X10 1:7 (X10-40) | |
| Shoulder roll, arm twist, elbow, wrist (8) | RMD-X8 Pro 1:9 (X8-25) | The elbow goes through a linkage (section 8). |
| Neck (6) | NEMA 17 steppers + lead screws | Not MyActuator. Held still in the sim. |

Bought in 2024: 4 CEM-60, 4 X10 1:7, 12 X8 Pro. The original CAD had RMD-X10-S2 1:35 (X10-100) at hip roll, hip pitch
and knee; MyActuator no longer offers it, which is why the legs have CEM-60s. The plant USD (`45586414`) still carries
the CAD's X10-S2 parts, so the sim corrects their mass (section 7).

## 5. The two leg builds compared

Only the six heavy joints differed. **Build B was chosen.**

| | Build A: `hw_cem6` | **Build B: `hw_v4`** (chosen) |
|---|---|---|
| Hip roll (2) | CEM-60 | X8-120 (V4) |
| Hip pitch (2) | CEM-60 (have) | X8-120 (V4) |
| Knee (2) | CEM-60 (have) | X10-200 (V4.1) |
| Mass of the six motors | 5.6 kg | 8.9 kg |
| Knee at peak torque, hardest motion | 13–16 % of the time | 1 % |
| Hip pitch at peak torque, hardest motion | 4–9 % | ≤ 2 % |
| Terrain walker | passes the hardware check | passes the hardware check |

**Why not Build A:**
- Its CEM-60 knee and hip pitch run into their limits more often as training asks for more motion, while Build B's
  barely touch theirs.
- The CEM-60's own numbers don't add up. Its rated point (60 N·m at 60 rpm) is 377 W, against a 330 W rating. The
  `hw_cem6_p330` profile bounds it from below with a line through 60 N·m at 40 rpm. That leaves 37.5 N·m at the knee's
  working speed (55 rpm), not 75, so the `hw_cem6` results may overstate the CEM-60 at speed.
- Hands will add load.

Build B costs 3.3 kg more motor mass and needs new mounts at the knee.

### Motor data

At the output shaft, 48 V. Prices are market prices (MyActuator sales and US stores, October 2026); Hyperspawn's
quotes are lower and kept private.

| Motor | Gear | Rated torque | Peak torque | Rated speed | No-load speed | Weight | Size Ø × L | Market price |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| X8-120, V4 (planetary) | 19.6:1 | 43 N·m | 120 N·m | 127 rpm | 158 rpm | 1.40 kg | 96 × 76 mm | $645 |
| X10-200, V4.1 (planetary) | 20:1 | 60 N·m | 170 N·m | 74 rpm | 80 rpm | 1.64 kg | 124 × 63.5 mm | ~$899 retail |
| X6-60, V4 (planetary) | 19.6:1 | 20 N·m | 60 N·m | 153 rpm | 176 rpm | 0.82 kg | 80 × 67.5 mm | $490 |
| X10 1:7, V3 (X10-40) | 7:1 | 15 N·m | 40 N·m | 165 rpm | 186 rpm | 1.15 kg | 122 × 53 mm | $645 |
| X8 Pro 1:9, V2 (X8-25) | 9:1 | 10 N·m | 25 N·m | 110 rpm | 160 rpm | 0.71 kg | 98 × 51 mm | $470 |
| CEM-60 (cycloid) | 30:1 ? | 60 N·m | 75 N·m (≤10 s) | 60 rpm | 80 rpm | 0.93 kg | 100 × 56 mm | $1,290 |
| *X10-S2 1:35 (CAD only)* | *35:1* | *50 N·m* | *100 N·m* | *50 rpm* | *54 rpm* | *1.70 kg* | *122 × 74 mm* | *not offered* |

- The X6-60's back-drive torque is 1.6 N·m, against about 0.6 for the X8 Pro.
- The CEM-60 line uses the user's rating (48 V, 330 W, 60 N·m and 60 rpm rated) and the vendor table's 75 N·m peak
  and 80 rpm.
- The datasheets themselves live in the Hyperspawn web repo (`data/actuators/datasheets/`).

## 6. What each joint needed (old sim motors)

The torque and speed the heavy motors used across 27 rollouts on the pre-2026-10-16 sim motors. Where a motor hit its
limit the true demand is higher. Section 2 has the Build B numbers.

| Joint | Average torque (RMS) | Peaks | Speed (99th pct.) |
|---|---|---|---|
| Hip roll | 20–32 N·m in hard motions | stuck at the old 40 N·m limit | ≤ 19 rpm |
| Hip pitch | 15–35 N·m | up to 100 N·m (squat, lunge); 45–75 walking | ≤ 36 rpm |
| Knee motor | 20–62 N·m | 75 N·m in almost every rollout | ≤ 55 rpm |
| Hip yaw | 4–11 N·m (one 23) | ≤ 40 N·m | ≤ 25 rpm |

## 7. How the simulator models a motor

Code: `source/dropbear_wbc/robots/hw_motor_specs.py` (numbers) and `robots/hw_actuators.py` (`DatasheetMotor`).

- **Torque limit:** the peak torque, and above it a straight line that falls to zero at the no-load speed and passes
  through the rated point.
- **Rotor inertia:** rotor inertia × gear ratio², set on the motor joint.
- **Friction:** a constant term equal to the back-drive torque plus a small speed term, both scaled by 0.5–1.5 at
  random each episode.
- **Control:** a PD loop at 200 Hz inside the motor's own command range (kp ≤ 500, kd ≤ 5), with a 0–10 ms command
  delay. Each new 50 Hz target is ramped over four control ticks (the `i` profiles).
- **Mass:** in `hw_cem6`, `hw_v4` and `hw_final`, each new motor's weight minus the CAD's X10-S2 (1.70 kg) is added to
  the body that holds it (pelvis for hip roll, thigh for hip pitch and knee), so the robot's mass is right for each
  build. `hw_v4_arms` and `hw_final` do the same for every other swapped motor, against the motor the USD has there
  (hip yaw, ankles, shoulders, elbow).
- **Hands:** `--hand_mass_kg` on the play, walker and bench scripts adds that mass to each wrist body, where the CAD's
  finger-servo bank sits (`mass_dr.WRIST_BODIES`).
- **End stops** (`--stop_model`): each stop is a stiff spring past the mechanical limit, so the load on printed stops
  is measurable (`tools/joint_loads.py`).

### Profiles

| Profile | What it is |
|---|---|
| `hw_final` | **The final build** (section 1). Pass `--hand_mass_kg` to add a hand and payload at each wrist. |
| `hw_final_armdr` | `hw_final` with the knee and shoulder pitch (X10-200) armature randomised per reset over 0.0677–0.227 kg·m² (V4.1 rotor to X10 V3 rotor, ×400). The V4.1 rotor inertia is not measured, so this covers the likely range. Stays explicit PD; stable at both ends. |
| `hw_v4` | Build B legs with the stock arms and ankles. The policies trained so far use it. |
| `hw_v4_arms` | `hw_v4` plus X8-120 at shoulder pitch and roll (session 9 study, +1.9 kg). |
| `hw_cem6`, `hw_cem6_p330` | Build A, with the vendor and the power-consistent CEM-60 curves. |
| `hw_v2ie` | Before 2026-10-16: wrong at the hips (X10-S2 hip pitch, X10 1:7 hip roll). The published policies and the live demo use it until new policies exist. |
| `hw_v1*`, `hw_v2`, `hw_v2i`, `hw_v2ie_r50`, `hw_v2ie_p330`, `hw_v1_cad`, `hw_v1_knee_x10s2` | Older versions, kept only so earlier policies replay. |

Pass the profile with `--actuator_profile` to the train and play scripts. `data/robot/dropbear_serial_hw_final.{xml,urdf,json}`
is the final build as a simplified MuJoCo / URDF model (no closed loops; `tools/export_serial_hw.py`).

## 8. Linkages

- **Knee:** the motor sits at the top of the thigh and turns the knee through a four-bar that speeds it up about 1.79×
  at standing (2.1–2.2× when deeply bent). So the knee joint gets the motor torque divided by that, and its range is
  0–47° (crank 0–30°).
- **Elbow:** a linkage that speeds the elbow up about 4.8× on average (3.5× straight to 5.3× bent, measured). With an
  X8 Pro the elbow joint gets only about 5 N·m peak; with an X8-120 or X10-200 at the motor, about 35 N·m. In the plant USD the right
  elbow's linkage binds (section 2.4).
- **Ankle:** two shank motors push the foot through tie rods. Both turning the same way pitches the foot; opposite ways
  rolls it. The rod tops on the robot are pins; the sim models ball joints (section 3).

## 9. Open questions

For MyActuator:
1. **X10-200 (V4.1):** price, and confirmation of the CAN (`-C`) version. Our bus is CAN. The final build needs four.
2. **X6-60 and X8-120:** confirm the CAN (`-C`) versions speak the same protocol as the X8 Pro wrists on the bus.
3. **V4 "Moment of Inertia":** is it the rotor's own inertia? The sim currently reads the X8-120's value as the rotor
   and the X10-200's as rotor × ratio.
4. **CEM-60** (only matters if the four are kept as spares): its 48 V torque-speed curve, gear ratio (30:1 or the
   drawing's 50:1), rotor inertia and back-drive torque.

For the robot:
- **Fit of each swap** in section 1 (sizes in its table).
- **Elbow linkage:** can its ratio come down to about 1:1? Then an X6-60 would do the elbow.
- **Right elbow:** answered from the CAD (section 2.4): mirrored like the left, one pin through the fork. The binding is
  two misplaced loop-joint anchors in the USD.
- **Shoulders and wrists:** where they really stop. The sim has no end stops there.
- **Weight:** weigh the robot. The CAD says 56.2 kg; estimates are 60–65 kg.
- **Firmware:** read it on every remaining X8 Pro. Some X8 Pro V2s on firmware 2023041301 are reported to buzz and
  stall-trip in motion mode, while 2022101701 is fine.

## 10. Where things are

- **Interactive map** of every motor on the 3D robot: `tools/build_actuator_viewer.py`.
- **Numbers per joint:** `source/dropbear_wbc/robots/hw_motor_specs.py`.
- **Hardware check of a rollout:** `tools/telemetry_issue_scan.py`. It flags thermal overload, torque clipping, and a
  joint resting on its end stop.
- **Per-motor loads:** `logs/final_build/REPORT.md` (final build, from `tools/eval_final_build.sh` and
  `tools/final_build_report.py`), `logs/arm_load/` (arm holds with hands, `tools/arm_load_test.py`),
  `logs/loads/s7_final/all_motors.json` (14 motions), `logs/loads/s10/` (walking), `tools/joint_loads.py` (joint and
  end-stop forces).
- **History and datasheet notes:** `archive/ACTUATORS_HISTORY.md` and `data/robot/actuators_datasheet_v1.json`.
- **Fit in the CAD and the panels** (dropbear_cad): `tools/actuator_fit.py` (every candidate motor on its joint
  axis), `tools/swap_actuators.py` (the robot with the final motors, `data/robot_final`), panel set Mk.14 built on it,
  renders in `out/renders/final_bare/` (motors coloured by type) and `out/renders/mk14/` (with panels).
- **Website** (hyperspawn.org/platform/actuators): `tools/export_web_actuators.py` writes its data;
  dropbear_cad `tools/export_web_glb.py` its 3D model.
