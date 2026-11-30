#!/bin/bash
# Record the motions behind the Hyperspawn actuators page and the printed-part load cases (dropbear_panels FEA):
# every link pose + per-motor telemetry (torque demand before/after the motor model, speed, joint wrenches, end-stop
# torque) of ONE env per clip, hw_final + 1 kg per hand, existing Build B policies unchanged (tools/web_motion_set.json).
# Then tools/export_web_motions.py packs them for the browser.
# usage (Git Bash, repo root): bash tools/record_web_motions.sh [out_dir]    (resumable; 60 s rest between Isaac runs)
set -u
cd "$(dirname "$0")/.."
OUT=${1:-logs/web_motions}
mkdir -p "$OUT"
ISAACPY=$(PYTHONPATH=source python -c "from dropbear_wbc import paths; print(paths.isaac_python())")
export DROPBEAR_CALIBRATION_JSON=${DROPBEAR_CALIBRATION_JSON:-data/calibration/snapshots/dropbear_semantic_calibration_e51033d4.json}
COOL=${COOL_S:-60}
SAFE=logs/brev/remote_s7/dbw1/logs/rsl_rl/dropbear_tracking_library/2026-10-17_12-37-51_lib_v4_safe/model_27200.pt
WALK=logs/brev/remote_s8/dbw0/logs/rsl_rl/dropbear_velocity/2026-10-19_00-00-00_vel_push_v4/model_16050.pt
LIB=data/motions_v6ts/libraries/accepted_v7gen.json
PROFILE=${PROFILE:-hw_final}
HAND=${HAND:-1.0}

run() {  # tag, then the script and its arguments
  local tag=$1; shift
  if [ -f "$OUT/$tag/summary.json" ]; then echo "== $tag: done"; return; fi
  mkdir -p "$OUT/$tag"
  echo "== $(date -Is) START $tag"
  python tools/gpu_lock_run.py --owner web_motions --log "$OUT/$tag/run.log" --timeout 1800 -- "$ISAACPY" -u "$@" --headless
  echo "== $(date -Is) END $tag rc=$? $( [ -f "$OUT/$tag/summary.json" ] && echo ok || echo MISSING)"
  sleep "$COOL"
}

# walking policy: stand -> 0.3 m/s -> turn -> sideways -> 0.5 m/s -> stop (play_locomotion's default script)
run walker scripts/play_locomotion.py --checkpoint "$WALK" --actuator_profile "$PROFILE" --hand_mass_kg "$HAND" \
  --stop_model --solver_iters 32 4 --num_envs 1 --scripted --steps 1000 --warmup_s 0 \
  --telemetry "$OUT/walker/telemetry.npz" --record_rollout "$OUT/walker/rollout.npz" --out "$OUT/walker/summary.json"

# tracking policy, one clip per run
python -c "import json;[print(m['tag'], m['clip'], m['frames']) for m in json.load(open('tools/web_motion_set.json'))]" | tr -d '\r' |
while read -r tag clip frames; do
  run "$tag" scripts/play.py --task Dropbear-Tracking-Library-NoState-Play-v0 --motion_library "$LIB" \
    --play_clips "$clip" --checkpoint "$SAFE" --actuator_profile "$PROFILE" --hand_mass_kg "$HAND" --stop_model \
    --num_envs 1 --steps "$((frames - 1))" --solver_iters 32 4 \
    --telemetry "$OUT/$tag/telemetry.npz" --record_rollout "$OUT/$tag/rollout.npz" --summary_out "$OUT/$tag/summary.json" </dev/null
done
echo "== WEB_MOTIONS_DONE $(date -Is)"
