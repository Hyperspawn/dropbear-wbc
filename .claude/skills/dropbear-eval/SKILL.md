---
name: dropbear-eval
description: Evaluate a Dropbear tracking or walking policy in simulation and report it honestly - library play per clip, the hardware gate, and the task horizon. Use when asked to evaluate, compare or check a checkpoint, or before claiming a policy is better.
---

# Evaluate a Dropbear policy (simulation)

Every number this produces is simulation on a motor twin built from datasheets. Say so in the report. A finite
simulation is not success; a policy is better only if the numbers below say so.

## Before running anything

1. Read `docs/CONTRACTS.md` section 0 (Ground rules) and 0.1-0.3 (the plant) and the run's `run_info.json` next to the checkpoint. play.py
   takes the calibration, actuator profile and target clamp from there. Do not override `--actuator_profile`
   unless the comparison needs it, and write down when you do.
2. Isaac GPU jobs go through the GPU lock so two jobs never share the GPU:
   `python tools/gpu_lock_run.py --owner <name> --log <file> --timeout <s> -- <command>`. `--log` is required and
   the child is killed after `--timeout` (default 3600 s), so set it above the run's length.
3. Note the commit, checkpoint path and every flag. A result without them can't be compared later.

## 1. Library play, one env per clip

For the task horizon, use the default reset-at-wrap mode (no `--continuous_loop`) and `--steps` at least the
longest clip. For the published 94/138 comparison, use the full 138-clip library, not the QUICKSTART public one (122 clips):
`--motion_library data/motions_v6ts/libraries/accepted_v7gen.json --num_envs 138 --actuator_profile hw_v1ie
--steps 1700 --continuous_loop`.
Never mix the two in one table.

```bash
<isaac-python> -u scripts/play.py --task Dropbear-Tracking-Library-NoState-Play-v0 \
    --motion_library <manifest.json> --checkpoint <run>/model_<N>.pt \
    --num_envs <clips> --steps <frames of the longest clip> --solver_iters 32 4 --headless
```

The summary lands at `<run>/play_<stamp>.json`. Without `--perturbed` every env runs the same deterministic
trajectory: the env count is not a sample size.

## 2. Hardware gate

Record telemetry for one env (`--telemetry out.npz`, 20 s or more), then:

```bash
python tools/telemetry_issue_scan.py out.npz --md gate.md --json gate.json
```

The gate fails on any HIGH finding in fall, stop_load, stop_rest, thermal, clipped, speed, touchdown_skid,
foot_slip or scuff (`HW_GATE` in the script). Report the gate as PASS or FAIL with the failing checks by name.
Quality warnings (jitter, lag, asymmetry, sway) go in the report but do not fail it.

## 3. Task horizon

`tools/task_horizon.py` comes with PR #12; this step needs it merged.

```bash
python tools/task_horizon.py <run>/play_<stamp>.json --json horizon.json
```

Report the success horizon and the progress horizon with their 90 % intervals. When the tool returns no horizon,
report the reason it gives (all clips pass, all fail, all clips the same length, or longer clips are not
harder). Do not extrapolate one. If it prints `skipped N clips longer than the run`, those clips never reached
their end; rerun the play with `--steps` at least the longest clip rather than reporting the horizon without them.

## Report

One table per comparison, same flags on every row:

| checkpoint | profile | clips through | falls | body error | HW gate | horizon (90 % CI) |
|---|---|---|---|---|---|---|

Then, in plain sentences: what changed against the baseline, what you did not run, and anything marked
UNVERIFIED. Results go in `docs/RESULTS.md` only when the person asks.

## Stop

- The GPU lock is held by another job: wait, don't kill it.
- A run produces NaNs or every env falls at step 1: stop and report, it is a setup problem, not a result.
- Never edit a checkpoint, `data/motions` or `docs/CONTRACTS.md` as part of an evaluation.
