# Bench leg (gate 5)

Gate 5 in [ROADMAP](ROADMAP.md): one real leg on a bench, and its torque, friction, delay and position tracking match
the sim. Every number the policies are trained on comes from datasheets and guesses until this passes. This page is
the test plan. `tools/bench_leg_fit.py` reads the logs and checks each number against the motor twin
(`source/dropbear_wbc/robots/hw_motor_specs.py`), and `tools/bench_leg_run.py` runs a test and writes the log.
Nothing here has run on hardware yet.

## What to build

One leg of the final build (`hw_final`, [ACTUATORS](ACTUATORS.md) section 1):

| Joint | Motor name in the twin | Motor |
|---|---|---|
| Hip roll | `PG_left_leg_pitch` | X8-120 |
| Hip yaw | `PG_left_leg_roll` | X8-120 |
| Hip pitch | `LL_hip_joint` | X8-120 |
| Knee | `LL_knee_actuator_joint` | X10-200 |
| Ankle A, B | `LL_Revolute67`, `LL_Revolute81` | X6-60 |

At the market prices in ACTUATORS that is about $3,800 of motors. The smallest useful start is the knee and one ankle
motor (about $1,400): the knee is the most loaded leg motor and the ankle is where the twin's inertia readings are
least sure. Buying is your call.

The rig:

- The pelvis clamped to a frame, leg hanging, foot clear of the floor. Later a load cell under the foot for B4.
- For single-motor tests, a motor on its own with a test arm of known inertia and mass, so the leg's linkages do not
  mix into the fit.
- Logging from the driver at 500 Hz (the `LowState` rate in the SDK): `q`, `dq`, `tau_est`, temperature, plus what was
  commanded.
- An e-stop that cuts motor power, current limits set low for the first runs, and kp/kd inside the motion-mode
  limits (kp ≤ 500, kd ≤ 5).

## The tests

Each test checks one assumption in the twin. Run each on every motor of the leg where it applies.

| Test | What you do | What it checks in the twin | Tool test |
|---|---|---|---|
| B1 friction | Drive the joint at a slow sine (about ±0.6 rad/s), axis vertical or gravity removed from `tau` | Coulomb friction (the model uses the back-drive torque) and viscous friction | `friction` |
| B2a delay | Send a train of small steps (±0.05 rad every 0.5 s) and log the torque | Command latency, 0-10 ms in the sim (`LATENCY_STEPS`); torque jumps one latency after the step, position adds the PD's rise | `delay` |
| B2b inertia | On the test arm, a stiff kp only (kd 0, kp about 200), a 0.1 rad step that rings | Reflected rotor inertia: the datasheet reading or the "alt" reading (notes/13 T2) | `inertia` |
| B3 tracking | Replay a slice of a library clip's joint targets on the leg; replay the same targets on the sim leg | Position tracking real against sim | `track` |
| B4 load | Hold still against a known load (a mass on the test arm, or the load cell) | The driver's torque estimate | `load` |
| B5 kd side | kp 0, kd at a known field value, turn the joint by hand at a few steady speeds | Whether the kd field acts on output speed or motor speed (`kd_side`, notes/13 T5) | `damping` |
| B6 envelope | Short pushes near peak torque at a few speeds, inside thermal limits | The torque-speed line: the motor never delivers more than the twin allows | `envelope` |

Temperature during B4 and B6 goes in the log too. The tool does not check it yet; the motor-heat recipe in training
assumes the rated torque is the thermal limit.

## Running a test

`tools/bench_leg_run.py` drives one motor through the SDK (`rt/lowcmd`) with the profile for a test, disables every
other motor, and records `rt/lowstate` into the log format below. Run it against the sim bridge first (the default
host, 127.0.0.1), so the fit tool can be checked on logs from the twin itself before any real motor moves.

```
python tools/newton_bridge.py --fixed-base --motor-profile hw_final                 # sim bridge, robot hanging
python tools/bench_leg_run.py delay --joint LL_knee_actuator_joint --plan-only     # print the profile, send nothing
python tools/bench_leg_run.py delay --joint LL_knee_actuator_joint --out bench/sim/
```

`--fixed-base` hangs the robot so a disabled leg cannot drop it. In the bridge the motor moves the real leg under
gravity, not the 0.01 kg·m² test arm, so its inertia and friction numbers will not match the table below. Delay,
kd side and the torque-speed line should. Without `--motor-profile` the bridge runs the legacy PD, not the twin.

It keeps every target finite and 0.1 rad inside the motor's travel, refuses jumps over 0.1 rad per sample and
replays over 6 rad/s, refuses gains past the motion-mode limits, and will not start unless the motor reads inside its
stops. It settles to the first target at 0.5 rad/s at most. From then on it disables the motor when the tracking
error passes 0.3 rad, the joint leaves its stops, or no new state tick arrives for 0.1 s. Without `--armed` it needs
127.0.0.1 and a state stream with the simulator block, which hardware never sends, so a tunnel or gateway on the
same machine can't reach a real motor by mistake. B3 replays a clip slice from `--from-csv`; B6 has no profile, since
it needs someone watching torque and temperature. The robot-side command watchdog is still the real backstop: the
runner's DISABLE on exit can't arrive if the link is what failed.

## Logs

One CSV per motor and test, named `<motor name>__<test>.csv`, for example `LL_knee_actuator_joint__friction.csv`.

| Column | Unit | Needed for |
|---|---|---|
| `t` | s | all |
| `q`, `dq` | rad, rad/s | all |
| `tau` | N·m at the output | all |
| `q_cmd` | rad | delay, track |
| `q_sim` | rad | track |
| `tau_ref` | N·m | load |
| `kd` | motion-mode field | damping |

```
python tools/bench_leg_fit.py all bench/ --out bench/report.json
python tools/bench_leg_fit.py inertia bench/arm_step.csv --joint LL_knee_actuator_joint --kp 40 --load-inertia 0.012
```

The exit code is 0 only when every check passed.

## What the twin expects

`tools/bench_leg_twin.py --table` runs the same profiles through the motor twin (one motor on a 0.01 kg·m² test arm,
no gravity, 10 ms command delay) and fits the logs with the same tool. Every check passes and returns the twin's own
numbers to within a few percent, which is the self-check of the fit tool (`tests/test_bench_leg_twin.py`). These are
the numbers to put the real bench beside:

| Motor | Model | Coulomb N·m | Delay ms | Armature kg·m² | Reading | kd side |
|---|---|---:|---:|---:|---|---|
| `PG_left_leg_pitch`, `PG_left_leg_roll`, `LL_hip_joint` | X8-120 | 1.45 (model 1.5) | 9.4 (10) | 0.062 (0.058) | datasheet | output |
| `LL_knee_actuator_joint` | X10-200 | 0.97 (1.0) | 9.4 (10) | 0.069 (0.068) | datasheet | output |
| `LL_Revolute67`, `LL_Revolute81` | X6-60 | 1.54 (1.6) | 9.4 (10) | 0.027 (0.025) | datasheet | output |

The fit reads friction about 3% low (the model smooths Coulomb friction near zero speed) and armature 2-7% high.
Delay comes out within about 1.2 ms of what was set (1.0 for 0, 3.8 for 5, 9.4 for 10, 19.4 for 20 ms), so 20 ms fails the 10 ms bar.

## Pass bars

Two kinds. Most come from what the policies already train on, so passing means the real motor sits inside the
randomization the sim already covers:

| Check | Pass when |
|---|---|
| Coulomb friction | Inside `FRICTION_SCALE_RANGE` (0.5-1.5×) of the model |
| Delay | At most `LATENCY_STEPS[1]` × 5 ms = 10 ms |
| Inertia | Between 0.7× the alt reading and 1.3× the datasheet reading (the armature DR range, with margin) |
| kd side | The fitted damping is within 35% of kd (output) or kd × gear ratio (motor) |

The rest are proposed, not settled:

| Check | Proposed bar |
|---|---|
| Tracking | RMS real against sim at most 0.02 rad |
| Load | Torque estimate within 15% of the known load |
| Envelope | Measured torque at most 1.1× the torque-speed line |

## When a check fails

| Failure | Change |
|---|---|
| Friction outside the DR | Refit `coulomb_friction` in `MOTOR_MODELS`, or widen `FRICTION_SCALE_RANGE`; retrain |
| Delay over 10 ms | Widen `LATENCY_STEPS`; retrain |
| Inertia outside the range | Set the motor's `rotor_inertia` to the measured value; recheck the joints in `joints_unstable_at_alt` |
| kd side is "motor" | Set `DEFAULT_KD_SIDE = "motor"` (or per profile); every gain table needs a second look |
| Load error over 15% | Scale `tau` in the telemetry before the hardware gate reads it |
| Envelope over 1.1× | The twin is conservative there; raise `saturation_effort` only with more data |
| Tracking over the bar | Look at the other checks first; tracking is the sum of them |

Any change to the twin goes in [DECISIONS](DECISIONS.md) with the bench log it came from, and the policies trained
before it are replayed on the new profile before anything runs on the full robot (gate 6).
