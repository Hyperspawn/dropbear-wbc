# Single-GPU tracker: plan and gates

Goal: train the library tracker on one GPU, ideally the RTX 4080 laptop, so training stops waiting on cloud credits.
Nothing here has been run yet. This is the plan, what we already have, and the tests that decide each step.

## Why now

Three papers from this autumn report whole-body motion trackers trained on one GPU and transferred to a real Unitree G1.
The numbers are as the papers report them; none is reproduced here.

| Tracker | Reported training cost | Notes |
|---|---|---|
| SuperMimic (arXiv 2610.28480) | about 3 h on 1 GPU | Apache-2.0, real G1 transfer |
| ∇Mimic (arXiv 2610.41654) | about 5 min on 1 GPU | differentiable simulation |
| Holosoma-Tracker | about 6k GPU-hours | heavier, but publishes a sim-to-real checklist worth copying |

All three target serial robots. Dropbear has 27 loop closures (knee and elbow four-bars, parallel ankle, head
platform), so none of them runs on Dropbear unchanged.

## What we already have

| Piece | Where | State |
|---|---|---|
| Serial surrogate, hw_final motors | `data/robot/dropbear_serial_hw_final.xml` | The base serial MJCF compiles in MuJoCo 3.3-3.14; the hw_final variant is not separately checked. Feet off the plant by 8-11 mm p50, up to 47 mm at large angles ([SERIAL_MODEL_AND_GMR](SERIAL_MODEL_AND_GMR.md)) |
| motion_lib variant | `data/robot/dropbear_serial_motionlib.xml` | Loads in SONIC's `Humanoid_Batch`, FK matches MuJoCo to 1.2e-6 m |
| Closed-loop plant in MuJoCo | `source/dropbear_wbc/newton_sim/plant.py`, Newton 1.6 | 43 equality constraints. An Isaac-trained wave policy completes its one clip on CPU MuJoCo at the default 2 ms step with passive damping 0 and stiffer closures (`eq_solref` 0.004). One policy, one clip, not a library result. The stiff closures are a MuJoCo-C-only diagnostic so far; the GPU (MuJoCo Warp) path is **unverified** ([SDK](SDK.md) 8.6 addendum) |
| Library | 138 clips, `accepted_v7gen` | Isaac trackers: 94/138 with 0 falls (`lib_v7gen`, published); 99/138 (`lib_v8_nokstop_kstop3`), which keeps both feet planted on jumps and kicks ([RESULTS](RESULTS.md)) |
| Throughput baseline | [BREV](BREV.md) | Isaac, library task: 15.0k env-steps/s on the RTX 4080 laptop at 4096 envs; about 25.7k on one RTX 6000 Ada, but that is one clip at solver 16/4 ([OVERNIGHT_BREV](OVERNIGHT_BREV_2026-09-25.md)), not like-for-like with the laptop's 8/4 library figure |
| Scoring | `tools/telemetry_issue_scan.py`, `tools/task_horizon.py` | Hardware gate; task horizon once #12 merges |

## Routes

1. **Serial surrogate (fast, not deployable).** Train a SuperMimic-style tracker on `dropbear_serial_hw_final.xml`.
   Cheap to try, and it says whether the method learns this library at all. The surrogate collapses the loops, so
   a policy from here never goes to hardware alone ([SERIAL_MODEL_AND_GMR](SERIAL_MODEL_AND_GMR.md), the warning on training on the serial model).
2. **Closed-loop plant in MuJoCo Warp (deployable).** Same tracker on the Newton plant. Honest physics. The 2 ms step is enough on
   CPU MuJoCo with passive damping 0 and stiffer closures; the stiff closures still have to be ported to Warp.
3. **Both.** Pretrain on route 1, fine-tune on route 2, score in Isaac. Likely the one that ships, if route 2 is
   fast enough.

## Steps and gates

Each step has one pass test. A failed test stops the plan or changes the route; it does not get rerun until it passes.

| # | Step | Pass test | If it fails |
|---|---|---|---|
| 1 | MuJoCo Warp plant at 2 ms, passive damping 0, `eq_solref` 0.004 (port the closure stiffness to Warp first), zero-action rollout, 512-4096 envs on the laptop | Closure residual under 0.5 mm, and at least 5k env-steps/s (a third of Isaac's 15k on the same GPU) | Route 2 is out on this GPU. Route 1 only, plus Isaac for the final fine-tune |
| 2 | Replay the existing `lib_v7gen` ONNX policy in the step 1 setup on 16 clips that pass in Isaac | At least 12 of 16 complete with 0 falls (a proposed bar; sim2sim so far covers one clip) | The GPU plant disagrees with the CPU one. Fix that before training anything on it |
| 3 | Port the chosen tracker to the serial surrogate; train on the 138-clip library for at most 6 h on the laptop | 70 or more of 138 clips with 0 falls on the surrogate | The method does not fit this library; try the next tracker |
| 4 | Fine-tune the step 3 policy on the closed-loop plant (route 3) | At least 99/138 in the Isaac evaluation, the fidelity bar on the 14-clip set (ROADMAP gate 3, 0.7; the Isaac tracker is at 8/14), and the hardware gate | Keep the Isaac tracker; the single-GPU path is a data and prototyping tool only |
| 5 | Task horizon of the result (`tools/task_horizon.py`) against the Isaac tracker | Horizon at least as long, with overlapping or better interval | Report it anyway; the number is the point |

## Cost

Steps 1-3 run on the laptop. Step 4 is the only one that may need a rented GPU, for at most one day.

## What this does not settle

- Whether any of these trackers transfers to the real Dropbear. That needs the bench leg (ROADMAP gate 5) first.
- The papers' training times are for a G1 with a serial chain. Dropbear's closed loops will make every step slower.
