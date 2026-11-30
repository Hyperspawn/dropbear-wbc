#!/bin/bash
# Final-build check (docs/ACTUATORS.md section 1): replay existing Build B policies UNCHANGED on hw_final (X6-60 at the
# ankles, shoulder rolls and elbows) with and without hand mass, plus a baseline on hw_v4, and record every motor's load.
# Policies were trained on hw_v4 (or hw_v4_arms) with X8 Pros there: this checks the motors, it is not a retrain.
# usage (Git Bash, repo root): bash tools/eval_final_build.sh [out_dir]   (resumable: finished runs are skipped)
set -u
cd "$(dirname "$0")/.."
OUT=${1:-logs/final_build}
mkdir -p "$OUT"
ISAACPY=$(PYTHONPATH=source python -c "from dropbear_wbc import paths; print(paths.isaac_python())")
export DROPBEAR_CALIBRATION_JSON=${DROPBEAR_CALIBRATION_JSON:-data/calibration/snapshots/dropbear_semantic_calibration_e51033d4.json}
COOL=${COOL_S:-60}  # rest between Isaac runs (this laptop powers off under long sustained load)

SAFE=logs/brev/remote_s7/dbw1/logs/rsl_rl/dropbear_tracking_library/2026-10-17_12-37-51_lib_v4_safe/model_27200.pt
COOLCK=logs/brev/remote_s7/dbw0/logs/rsl_rl/dropbear_tracking_library/2026-10-17_18-18-35_lib_v4_cool/model_27000.pt
WALK=logs/brev/remote_s8/dbw0/logs/rsl_rl/dropbear_velocity/2026-10-19_00-00-00_vel_push_v4/model_16050.pt
ARMS=logs/brev/remote_s9/dbw2/logs/rsl_rl/dropbear_velocity/2026-10-20_00-00-02_vel_arms_x8_v4/model_22200.pt
LIB=data/motions_v6ts/libraries/accepted_v7gen.json

run() {  # tag, then the script and its arguments
  local tag=$1; shift
  if [ -f "$OUT/$tag.json" ]; then echo "== $tag: done"; return; fi
  echo "== $(date -Is) START $tag"
  python tools/gpu_lock_run.py --owner final_build --log "$OUT/$tag.log" --timeout 3600 -- "$ISAACPY" -u "$@" --headless
  echo "== $(date -Is) END $tag rc=$? $( [ -f "$OUT/$tag.json" ] && echo ok || echo MISSING)"
  sleep "$COOL"
}
lib() {  # tag, checkpoint, profile, hand kg (or "")
  local tag=$1 ck=$2 prof=$3 hand=$4
  run "$tag" scripts/play.py --task Dropbear-Tracking-Library-NoState-Play-v0 --motion_library "$LIB" --checkpoint "$ck" \
    --actuator_profile "$prof" ${hand:+--hand_mass_kg "$hand"} --stop_model --num_envs 138 --steps 1700 \
    --solver_iters 32 4 --continuous_loop --summary_out "$OUT/$tag.json"
}
walk() {  # tag, checkpoint, profile, hand kg (or "")
  local tag=$1 ck=$2 prof=$3 hand=$4
  run "$tag" scripts/play_locomotion.py --checkpoint "$ck" --actuator_profile "$prof" ${hand:+--hand_mass_kg "$hand"} \
    --stop_model --solver_iters 32 4 --steps 750 --out "$OUT/$tag.json"
}

lib lib_safe_v4 "$SAFE" hw_v4 ""
lib lib_safe_final "$SAFE" hw_final ""
lib lib_safe_final_h1 "$SAFE" hw_final 1.0
lib lib_safe_final_h2 "$SAFE" hw_final 2.0
lib lib_cool_final_h1 "$COOLCK" hw_final 1.0
walk walk_push_v4 "$WALK" hw_v4 ""
walk walk_push_final_h1 "$WALK" hw_final 1.0
walk walk_arms_final_h1 "$ARMS" hw_final 1.0
run push_final_h1 scripts/robustness_bench.py --mode push --checkpoint "$WALK" --actuator_profile hw_final \
  --hand_mass_kg 1.0 --stop_model --out "$OUT/push_final_h1.json"
echo "== FINAL_BUILD_EVAL_DONE $(date -Is)"
