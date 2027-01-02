"""Unitree-deploy-style policy runner for Dropbear over ``dropbear_hg-v1`` (client side).

Connects to ``rt/lowstate`` / ``rt/lowcmd`` (CONTRACTS section 6) and runs the FSM
``Passive -> MoveToDefault (2 s) -> Hold -> Policy`` of
:mod:`dropbear_wbc.deploy.fsm` at the control rate (``step_dt``, 0.02 s).

Modes:
    * ``hold``: no ONNX. Passive for ``--passive-s``, MoveToDefault, then Hold for the
      rest of ``--duration``. Default pose: ``--default-pose legacy`` (DROPBEAR_CFG
      init pose; hip rolls not mirror-symmetric, item 370), ``calibration`` (repo calibration) or a semantic
      calibration JSON (``standing_motor_pos``). The MoveToDefault/Hold target is the loaded stand unless
      ``--hold-pose default``; an asymmetric target (> 3 deg semantic mirror error) is warned about (item 376).
    * ``policy``: needs ``--deploy-yaml`` (unitree_rl_lab ``deploy.yaml`` format) or
      ``--sidecar`` (``dropbear-policy-sidecar-v1`` JSON next to an ONNX export),
      and switches Hold -> Policy after ``--hold-s``.
    * Reference for tracking policies: embedded in the export (``policy_motion.onnx``, single-clip BeyondMimic) or
      fed at runtime with ``--motion <clip.npz|clip.csv>``. A motion-library export (sidecar ``motion.source:
      runtime``, CONTRACTS 5.3) embeds none and REQUIRES ``--motion``: any clip meeting the sidecar's
      ``motion.requirements`` (plant USD, ankle variant, fps; a validator-rejected clip needs
      ``--allow-rejected-motion``).

Clocks:
    * ``--clock sim`` (default): one control step whenever the LowState tick has
      advanced by ``step_dt / tick_dt`` ticks (policy runs at 50 Hz of *simulated*
      time even when the bridge is slower or faster than real time).
    * ``--clock wall``: fixed wall-clock period like the Unitree C++ deploy.

Operator re-arm after an L4 trip (item 201): ``--rearm-file PATH``. Each newline-terminated nonce written to the file
(``echo 7 > PATH``; decimal or 0x hex, the one the robot side was armed with) is one request: the runner deletes the
file and calls ``DeployController.request_rearm`` once:
accepted only after the robot side disarmed and re-armed, with no IMU / state / tilt fault and a nonce not used before;
then MoveToDefault -> Hold. The runner never enters Policy again after a re-arm. A request present at start-up is
deleted unused.

Scheduled transitions (item 455): the MoveToDefault entry at ``--passive-s`` is retried every control step while the FSM
refuses it with ``arm_not_armed`` (``LowState.arm`` present, HAL not armed yet) or ``motor_mode_off`` (no ``arm`` block, a
gated motor not at mode 1 yet, item 462), for at most ``--arm-wait-s`` controller
seconds after the scheduled time; a late entry shifts the Policy entry by the same delay (full ``--move-s`` +
``--hold-s``). Any other refusal (a motor-mode latch: only an operator re-arm clears it) is not retried. A scheduled
MoveToDefault or Policy entry that came due and was never accepted makes an otherwise ``executed`` run ``failed``
(``summary["schedule"]``).

Writes a JSONL step log and a JSON summary (loop rates, latency, per-motor
tracking error, fall time from the privileged sim block when present).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "source"), str(ROOT / "third_party" / "pydeps")]

import numpy as np  # noqa: E402

from dropbear_wbc.deploy import quat as Q  # noqa: E402
from dropbear_wbc.deploy.config import (DEFAULT_POSE_CHOICES_HELP, DeployConfig,  # noqa: E402
                                        LoadedStandCalibrationMismatch, default_pose_calibration_path, hold_config,
                                        load_deploy_yaml, load_loaded_stand_pose, load_sidecar, pose_mirror_report,
                                        default_pose_record, resolve_default_pose)
from dropbear_wbc.deploy.fsm import DeployController, FsmState  # noqa: E402
from dropbear_wbc.deploy.rt import WallSchedule, apply_rt  # noqa: E402
from dropbear_wbc.sdk import motors  # noqa: E402
from dropbear_wbc.sdk.cli_args import finite_float, require_finite  # noqa: E402
from dropbear_wbc.sdk.finite_guard import command_abort_count, transport_finite_summary  # noqa: E402
from dropbear_wbc.sdk.signals import StopRequest, install_stop_handler, write_damping_burst  # noqa: E402
from dropbear_wbc.sdk.transport import LOWCMD, LOWSTATE, ChannelPublisher, ChannelSubscriber, Endpoints  # noqa: E402
from dropbear_wbc.sdk.cmd_rejects import CmdDecodeDropsDisplay, CmdRejectMonitor, reason_name  # noqa: E402
from dropbear_wbc.sdk.types import (  # noqa: E402
    MOTOR_AGE_UNKNOWN, LowCmd, LowState, MotorCmdBlock, MotorMode, TickStallWatch, TickUnwrapper,
)


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["hold", "policy"], default="hold")
    ap.add_argument("--deploy-yaml", type=Path)
    ap.add_argument("--sidecar", type=Path)
    ap.add_argument("--onnx", type=Path, help="override the policy path of the yaml/sidecar")
    ap.add_argument("--default-pose", default="legacy",
                    help="hold mode: " + DEFAULT_POSE_CHOICES_HELP)
    ap.add_argument("--hold-pose", default="loaded",
                    help="MoveToDefault/Hold target: 'loaded' (default; data/calibration/dropbear_loaded_stand.json, "
                         "knee crank ~3 deg, static knee ~0.35x rated, item 241), 'default' (the config's default pose "
                         "= pre-241 behaviour; calibration standing_motor_pos holds ~80 N*m on each knee crank), or a "
                         "dropbear-loaded-stand-v1 JSON path. Overrides a yaml/sidecar hold_pose. Its calibration_sha256 must "
                         "match --default-pose (hold mode) or the config's default_joint_pos calibration (policy "
                         "mode, item 389), else the repo calibration.")
    ap.add_argument("--allow-loaded-stand-mismatch", action="store_true",
                    help="load a loaded stand (--hold-pose or yaml/sidecar hold_pose) whose calibration_sha256 does "
                         "not match the calibration in use, with a WARNING instead of refusing (experiments only; "
                         "item 378)")
    ap.add_argument("--allow-privileged", action="store_true", help="allow sim-only observation terms")
    ap.add_argument("--strict-kd", action="store_true",
                    help="reject legacy/clamped sidecar or deploy.yaml kd above the motion-mode ceiling (5.0) "
                         "instead of clamping (CONTRACTS 6.9, item 510)")
    ap.add_argument("--live_dir", type=Path, default=None,
                    help="LIVE reference (deploy.motion.LiveMotion): --motion plays first and is the idle clip; every "
                    "contract NPZ dropped into this folder (tools/text_to_motion.py) is checked like --motion and "
                    "spliced at the playhead; docs/TEXT_TO_MOTION.md")
    ap.add_argument("--motion", type=Path, default=None,
                    help="reference fed at runtime (contract NPZ or motion CSV): REQUIRED for a motion-library export "
                    "(sidecar motion.source='runtime'); for other exports it replaces the configured reference. Checked "
                    "against the sidecar's motion.requirements (plant USD, ankle variant, fps, validator verdict)")
    ap.add_argument("--motion-fps", type=finite_float, default=None, help="frame rate of a --motion CSV without a sidecar")
    ap.add_argument("--allow-rejected-motion", action="store_true",
                    help="accept a --motion clip whose validator verdict / meta.status is 'rejected' (experiments)")
    ap.add_argument("--velocity-cmd", type=finite_float, nargs=3, default=(0.0, 0.0, 0.0), metavar=("VX", "VY", "WZ"))
    ap.add_argument("--clock", choices=["sim", "wall"], default="sim")
    ap.add_argument("--tick-dt", type=finite_float, default=0.002, help="bridge tick period (sim clock without sim block)")
    ap.add_argument("--duration", type=finite_float, default=10.0, help="controller seconds to run (sim or wall clock)")
    ap.add_argument("--passive-s", type=finite_float, default=0.1)
    ap.add_argument("--hold-s", type=finite_float, default=1.0, help="policy mode: time in Hold before Policy")
    ap.add_argument("--move-s", type=finite_float, default=None, help="override MoveToDefault duration [s]")
    ap.add_argument("--arm-wait-s", type=finite_float, default=10.0,
                    help="item 455: retry the scheduled MoveToDefault entry every step while it is refused with "
                         "arm_not_armed (HAL arm not landed yet) or motor_mode_off (no arm block, a motor not at "
                         "mode 1 yet, item 462), for at most this many controller seconds after "
                         "--passive-s; then give up and fail the run (0 = no retry)")
    ap.add_argument("--no-bad-orientation", action="store_true", help="disable Policy->Passive tilt check")
    ap.add_argument("--imu-max-age-ms", type=finite_float, default=None,
                    help="IMU staleness gate [ms] for POLICY (default: config / 60; <= 0 disables the age check)")
    ap.add_argument("--imu-frozen-steps", type=int, default=None,
                    help="leave/refuse POLICY after N steps of bit-identical gyro+accel (default: config / 0 = off)")
    ap.add_argument("--no-imu-gate", action="store_true",
                    help="disable the IMU valid/age/frozen gate (replaying pre-0004 logs only; unsafe on hardware)")
    ap.add_argument("--fall-tilt-rad", type=finite_float, default=1.0, help="summary: tilt counted as a fall")
    ap.add_argument("--fall-height-m", type=finite_float, default=None, help="summary: root z counted as a fall")
    ap.add_argument("--state-max-age-ms", type=finite_float, default=None,
                    help="override fsm.state_max_age_ms (LowState freshness gate, item 236); <= 0 disables the age "
                         "and lag checks")
    ap.add_argument("--no-state-gate", action="store_true", help="disable the LowState freshness gate (item 236)")
    ap.add_argument("--cross-host", action="store_true",
                    help="LowState stamp_ns is another host's clock: ignore it, gate on tick re-use and tick lag only "
                         "(stamp age is used only with --clock wall)")
    ap.add_argument("--rt-cpu", type=int, default=None,
                    help="pin the runner to this core (isolate it with isolcpus=/nohz_full= on the robot computer)")
    ap.add_argument("--rt-prio", type=int, default=None, help="SCHED_FIFO priority 1..99 (needs CAP_SYS_NICE)")
    ap.add_argument("--rt-lock-memory", action="store_true", help="mlockall so page faults cannot stall a step")
    ap.add_argument("--rt-required", action="store_true",
                    help="fail before connecting if any requested --rt-* setting did not take effect")
    ap.add_argument("--max-overrun-steps", type=int, default=None,
                    help="--clock wall: mark the summary failed when more steps than this start >1/4 period late")
    ap.add_argument("--timing-gate", action="store_true",
                    help="--clock wall: run the tools/loop_timing_report.py check (p99/max late, overrun, skipped and "
                         "duplicate slots) on this run's steps and mark the summary failed on any limit (item 312)")
    ap.add_argument("--timing-limit", action="append", default=[], metavar="KEY=VALUE",
                    help="override one --timing-gate limit, e.g. max_p99_late_ms=3 (repeatable)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--cmd-port", type=int, default=5555)
    ap.add_argument("--state-port", type=int, default=5556)
    ap.add_argument("--connect-timeout-s", type=finite_float, default=600.0, help="wait for the first LowState")
    ap.add_argument("--state-timeout-s", type=finite_float, default=5.0, help="abort if LowState stops")
    ap.add_argument("--tick-stall-s", type=finite_float, default=5.0,
                    help="--clock sim: abort if LowState keeps arriving but its tick does not advance for this long "
                         "(frozen sim/HAL); <=0 disables")
    ap.add_argument("--log", type=Path, help="JSONL per-step log")
    ap.add_argument("--summary", type=Path, help="JSON summary")
    ap.add_argument("--settle-window-s", type=finite_float, default=1.0, help="tracking stats over the last N s of Hold")
    ap.add_argument("--no-motor-mode-gate", action="store_true",
                    help="do not fail the summary when LowState.motor.mode never reaches ENABLE=1 "
                         "(debug only; default fails — notes/46 F1 / item 156)")
    ap.add_argument("--no-motor-mode-fsm-gate", action="store_true",
                    help="disable the FSM L4 gate (Passive + latch when an armed motor reports mode != 1; item 157)")
    ap.add_argument("--motor-mode-grace-steps", type=int, default=None, help="override fsm.motor_mode_grace_steps")
    ap.add_argument("--rearm-file", type=Path, default=None,
                    help="operator re-arm after an L4 trip (item 201): 'echo NONCE > PATH' is one re-arm request "
                         "(consumed; MoveToDefault -> Hold, never Policy); a request present at start is dropped")
    ap.add_argument("--rearm-require-arm-nonce", action="store_true",
                    help="refuse a --rearm-file request when LowState carries no arm block (item 413; real HAL)")
    ap.add_argument("--motor-tau-gate", action="store_true",
                    help="enable the optional FSM POLICY gate on motor.tau_valid / age_us (item 314; default off)")
    ap.add_argument("--motor-tau-max-age-ms", type=finite_float, default=None,
                    help="motor tau-health stale threshold [ms] (default: config / 60; <= 0 disables the age check)")
    ap.add_argument("--motor-tau-max-bad", type=int, default=None,
                    help="trip POLICY when more than this many gated slots are railed or stale (default: config / 0)")
    ap.add_argument("--motor-tau-invalid-steps", type=int, default=None,
                    help="rail debounce: a slot counts as railed in POLICY only after this many consecutive railed "
                         "LowState ticks (item 321; default: config / 4; 1 = no debounce; stale is never debounced)")
    ap.add_argument("--motor-tau-trust-iq", action="store_true",
                    help="count iq*Kt-substituted torque slots (LowState motor.tau_src=1) as valid in the motor tau "
                         "gate (item 327; default: config / off = treat them as railed until Kt is bench-confirmed)")
    ap.add_argument("--motor-tau-trust-iq-models", default=None,
                    help="comma-separated motor names and/or motor model names (e.g. EPS-CEM-60) whose iq*Kt torque "
                         "the motor tau gate trusts; the rest stay untrusted (item 328; overrides config)")
    ap.add_argument("--no-motor-status-gate", action="store_true",
                    help="disable the FSM slow-status fault/warning gate (item 507; default on)")
    ap.add_argument("--motor-status-require", action="store_true",
                    help="hardware profile fail-closed mode: treat absent slow-status or stale status_age_us as a "
                         "fault (item 507; default off = sim fail-open)")
    ap.add_argument("--motor-status-max-age-ms", type=finite_float, default=None,
                    help="slow-status freshness ceiling [ms] when --motor-status-require is set (default: config / 155; "
                         "<= 0 disables the age check)")
    args = ap.parse_args(argv)
    if (args.timing_gate or args.timing_limit) and args.clock != "wall":
        ap.error("--timing-gate/--timing-limit need --clock wall (sim-clock steps carry no slot or lateness)")
    if args.timing_limit:
        args.timing_gate = True
    try:
        args.timing_limits = _parse_timing_limits(args.timing_limit)
    except ValueError as e:
        ap.error(str(e))
    return args


def _loop_timing_report():
    import importlib.util
    spec = importlib.util.spec_from_file_location("loop_timing_report", ROOT / "tools" / "loop_timing_report.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _parse_timing_limits(items: list[str]) -> dict:
    """KEY=VALUE overrides of loop_timing_report.DEFAULT_LIMITS (item 312); unknown keys are an error."""
    defaults = _loop_timing_report().DEFAULT_LIMITS
    limits = dict(defaults)
    for it in items:
        key, sep, val = it.partition("=")
        if not sep or key not in defaults:
            raise ValueError(f"--timing-limit {it!r}: expected KEY=VALUE with KEY in {sorted(defaults)}")
        limits[key] = type(defaults[key])(val)
        if isinstance(limits[key], float) and not math.isfinite(limits[key]):
            raise ValueError(f"--timing-limit {it!r}: must be a finite number")
    return limits


LOADED_STAND_JSON = ROOT / "data/calibration/dropbear_loaded_stand.json"
CALIBRATION_JSON = ROOT / "data/calibration/dropbear_semantic_calibration.json"


def default_pose_calibration(args) -> Path | None:
    """Hold-mode ``--default-pose`` -> calibration JSON (``None`` = legacy pose); 'calibration' = the repo file.
    Parsed by the shared :func:`dropbear_wbc.deploy.config.default_pose_calibration_path` (item 394; same parser as
    the low-level example and tools/probe_newton_plant.py); no file is read here."""
    calib, source = default_pose_calibration_path(getattr(args, "default_pose", "legacy"), CALIBRATION_JSON)
    return None if source == "legacy" else calib


def hold_calibration(args, calibration_path: Path | None = None) -> tuple[Path, str]:
    """Calibration the hold target is judged against -> (path, source). Hold mode: ``--default-pose`` (a calibration
    JSON); policy mode: ``calibration_path`` = the loaded config's ``default_joint_pos {"calibration"}``
    (``DeployConfig.stand_calibration``); otherwise the repo calibration. Shared by the ``--hold-pose`` sha check and
    the hold-target mirror check (item 391)."""
    if getattr(args, "mode", None) == "hold":
        calib, source = default_pose_calibration(args), "--default-pose"
    else:
        calib, source = calibration_path, "config default_joint_pos"
    if calib is None:
        calib, source = CALIBRATION_JSON, "repo"
    return Path(calib), source


def resolve_hold_pose_checked(args, calibration_path: Path | None = None) -> tuple[np.ndarray | None, dict | None]:
    """``--hold-pose`` -> (SDK-order hold target or None = the config's default pose, check record or None).

    The loaded stand's ``calibration_sha256`` must match the calibration of the default pose it replaces as the hold
    target: hold mode -> ``--default-pose`` (a calibration JSON); policy mode -> ``calibration_path`` = the loaded
    config's ``default_joint_pos {"calibration"}`` (``DeployConfig.stand_calibration``, item 389; before, policy mode
    always used the repo calibration, so a config on another calibration got its hold target and its action offset
    from different calibrations). Otherwise the repo calibration. A mismatch, a record without sha or a missing
    calibration file refuses unless ``--allow-loaded-stand-mismatch`` (WARNING, ``sha_match`` false)."""
    choice = getattr(args, "hold_pose", "default")
    if choice in (None, "default"):
        return None, None
    path = LOADED_STAND_JSON if choice == "loaded" else Path(choice)
    calib, source = hold_calibration(args, calibration_path)
    check = {"hold_pose": f"--hold-pose {choice}", "loaded_stand": path.as_posix(), "calibration": calib.as_posix(),
             "calibration_source": source, "sha_match": True, "allowed_mismatch": False}
    try:
        if not calib.is_file():
            raise LoadedStandCalibrationMismatch(f"--hold-pose {choice}: calibration {calib} ({source}) not found, "
                                                 f"cannot check the loaded stand's calibration_sha256")
        return load_loaded_stand_pose(path, calib), check
    except LoadedStandCalibrationMismatch as e:
        if not getattr(args, "allow_loaded_stand_mismatch", False):
            raise LoadedStandCalibrationMismatch(f"{e} (--hold-pose {choice} checked against the {source} "
                                                 f"calibration; override: --allow-loaded-stand-mismatch)") from e
        print(f"[runner] WARNING: {e}; holding it anyway (--allow-loaded-stand-mismatch)", flush=True)
        check["sha_match"], check["allowed_mismatch"] = False, True
        return load_loaded_stand_pose(path), check


def resolve_hold_pose(args, calibration_path: Path | None = None) -> np.ndarray | None:
    """``--hold-pose`` -> SDK-order hold target (None = the config's default pose); see :func:`resolve_hold_pose_checked`."""
    return resolve_hold_pose_checked(args, calibration_path)[0]


def hold_target_symmetry(cfg: DeployConfig, calibration_path: Path | None = None,
                         calibration_source: str = "repo", default_pose: dict | None = None) -> dict | None:
    """Mirror check of the FSM MoveToDefault/Hold target (item 376); warns, never refuses. None = calibration missing.

    ``calibration_path`` = the calibration from :func:`hold_calibration` (same one as the ``--hold-pose`` sha check;
    item 391: before, always the repo calibration, so a config on another calibration was mirrored with the wrong
    semantic map). None -> the repo calibration.

    ``default_pose`` = the ``default_pose`` block already printed (hold mode, item 395). When the hold target is that
    default pose, judged against the same calibration, and its asymmetry was already warned about, the second WARNING
    is replaced by a NOTE (item 396); the report is kept and gets ``warning_duplicate_of`` = "default_pose"."""
    calib = Path(calibration_path) if calibration_path is not None else CALIBRATION_JSON
    if calibration_path is None:
        calibration_source = "repo"
    if not calib.exists():
        print(f"[runner] NOTE: hold target mirror check skipped: calibration {calib} ({calibration_source}) not found",
              flush=True)
        return None
    rep = pose_mirror_report(cfg.hold_target_sdk, calib)
    rep["calibration_source"] = calibration_source
    if rep["asymmetric"] and default_pose_already_warned(cfg, calib, default_pose):
        rep["warning_duplicate_of"] = "default_pose"
        print(f"[runner] NOTE: hold target = default pose ({default_pose['source']}); its mirror error "
              f"{rep['max_err_deg']:.1f} deg was reported in the default pose WARNING above", flush=True)
    elif rep["asymmetric"]:
        print(f"[runner] WARNING: hold target is not left/right symmetric: max semantic mirror error "
              f"{rep['max_err_deg']:.1f} deg ({rep['worst']}; hip roll {rep['hip_roll_deg']}). The legacy default pose "
              f"rolls both hips the same way (item 370); a symmetric stand: --hold-pose loaded or --default-pose "
              f"calibration", flush=True)
    return rep


def default_pose_already_warned(cfg: DeployConfig, calibration: Path, default_pose: dict | None) -> bool:
    """True when the hold target is the default pose whose asymmetry WARNING was already printed (item 396): no
    ``--hold-pose`` override, same pose, same calibration, and the ``default_pose`` mirror report is asymmetric."""
    if not isinstance(default_pose, dict) or cfg.hold_pose_sdk is not None:
        return False
    mirror = default_pose.get("mirror")
    if not isinstance(mirror, dict) or not mirror.get("asymmetric"):
        return False
    if default_pose.get("calibration") is None or Path(default_pose["calibration"]) != Path(calibration):
        return False
    return bool(np.array_equal(np.asarray(default_pose.get("default_pose_sdk"), float), cfg.hold_target_sdk))


def policy_default_pose_record(args, cfg: DeployConfig) -> dict:
    """Policy mode ``default_pose`` block (item 395): the default pose comes from the loaded config
    (``default_joint_pos``); ``--default-pose`` is not used. A non-legacy ``--default-pose`` prints a NOTE so a run
    log never suggests that a calibration pose was used."""
    choice = getattr(args, "default_pose", "legacy")
    if choice not in (None, "legacy"):
        print(f"[runner] NOTE: --default-pose {choice} ignored in policy mode (default pose from the config "
              f"default_joint_pos)", flush=True)
    calib = cfg.stand_calibration
    return {"choice": choice, "source": "config default_joint_pos", "used": False,
            "calibration": Path(calib).as_posix() if calib is not None else None, "mirror": None,
            "default_pose_sdk": cfg.default_pose_sdk.tolist()}


_FLOAT_ARGS = ("motion_fps", "tick_dt", "duration", "passive_s", "hold_s", "move_s", "arm_wait_s", "imu_max_age_ms",
               "fall_tilt_rad", "fall_height_m", "state_max_age_ms", "connect_timeout_s", "state_timeout_s",
               "tick_stall_s", "settle_window_s", "motor_tau_max_age_ms", "motor_status_max_age_ms")


def check_finite_args(args) -> None:
    """ValueError for NaN/+-inf in a Namespace built directly (the CLI already rejects them; item 539).
    None = use the config/default. Finite zero and negative values keep their existing meanings."""
    for name in _FLOAT_ARGS:
        value = getattr(args, name, None)
        if value is not None:
            require_finite("--" + name.replace("_", "-"), float(value))
    for value in np.asarray(getattr(args, "velocity_cmd", (0.0, 0.0, 0.0)), dtype=float).reshape(-1):
        require_finite("--velocity-cmd", float(value))


def build(args) -> tuple[DeployConfig, DeployController]:
    check_finite_args(args)
    if args.mode == "hold":
        # shared resolver (item 394): legacy -> sdk motors.DEFAULT_POS (= hold_config(None)); a non-finite
        # standing_motor_pos now refuses (before: accepted, NaN MoveToDefault/Hold target). Item 395: the
        # default_pose block (choice, source, calibration, mirror; warn only) as the example and the probe record it.
        pose, pose_rec = default_pose_record(getattr(args, "default_pose", "legacy"), "[runner]", CALIBRATION_JSON)
        hold_pose, hold_check = resolve_hold_pose_checked(args)
        cfg = hold_config(pose, hold_pose)
        cfg.meta["default_pose"] = {**pose_rec, "used": True}
        if hold_check is not None:
            cfg.meta["hold_pose_check"] = hold_check
        policy = motion = None
    else:
        from dropbear_wbc.deploy.motion import OnnxMotion, load_motion
        from dropbear_wbc.deploy.policy import OnnxPolicy

        allow_mm = getattr(args, "allow_loaded_stand_mismatch", False)
        load_kw: dict = {"allow_loaded_stand_mismatch": allow_mm}
        if getattr(args, "strict_kd", False):
            load_kw["strict_kd"] = True
        if args.sidecar:
            onnx_meta = None
            cfg = load_sidecar(args.sidecar, **load_kw)
            onnx_path = args.onnx or cfg.policy_path
            policy = OnnxPolicy(onnx_path, cfg.onnx_obs_input, cfg.onnx_time_input)
            if policy.metadata:
                onnx_meta = policy.metadata
                cfg = load_sidecar(args.sidecar, onnx_meta, **load_kw)
        elif args.deploy_yaml:
            cfg = load_deploy_yaml(args.deploy_yaml, **load_kw)
            onnx_path = args.onnx or cfg.policy_path
            if onnx_path is None:
                raise SystemExit("policy mode needs an ONNX path (--onnx or 'policy:' in the yaml)")
            policy = OnnxPolicy(onnx_path)
        else:
            raise SystemExit("policy mode needs --deploy-yaml or --sidecar")
        if policy.action_dim is not None and policy.action_dim != cfg.num_actions:
            raise SystemExit(f"ONNX action dim {policy.action_dim} != config joints {cfg.num_actions}")
        motion = None
        if getattr(args, "motion", None) is not None:
            from dropbear_wbc.deploy.config import MotionCfg
            from dropbear_wbc.deploy.motion import load_runtime_motion

            base = cfg.motion if cfg.motion is not None else MotionCfg(source="runtime")
            if base.source not in ("runtime", "npz", "csv"):
                print(f"[runner] --motion {args.motion} replaces the export's {base.source!r} reference", flush=True)
            motion, report = load_runtime_motion(base, args.motion, cfg.joint_names, cfg.step_dt,
                                                 allow_rejected=args.allow_rejected_motion, fps=args.motion_fps)
            if getattr(args, "live_dir", None) is not None:
                import dataclasses

                from dropbear_wbc.deploy.motion import LiveMotion

                motion = LiveMotion(dataclasses.replace(base, file=Path(args.motion).resolve(), source="npz"),
                                    cfg.joint_names, cfg.step_dt, watch_dir=args.live_dir,
                                    allow_rejected=args.allow_rejected_motion)
                print(f"[runner] LIVE reference: watching {args.live_dir} (idle clip {Path(args.motion).name})",
                      flush=True)
            cfg.meta["runtime_motion"] = report
            print(f"[runner] runtime reference {report['file']} ({report['num_frames']} frames, "
                  f"verdict {report['checks'].get('validation')})", flush=True)
        elif cfg.motion is not None:
            if cfg.motion.source == "runtime":
                raise SystemExit("this export embeds no reference (motion.source='runtime', motion-library policy): "
                                 "pass --motion <clip.npz|clip.csv>")
            if cfg.motion.source == "onnx":
                if not policy.has_reference:
                    raise SystemExit("motion.source=onnx but the ONNX has no time_step/reference outputs")
                side = json.loads(args.sidecar.read_text(encoding="utf-8")) if args.sidecar else {}
                mside = side.get("motion", {})
                ref_joints = mside.get("reference_joint_names") or _meta_list(policy.metadata, "joint_names")
                bodies = mside.get("body_names") or _meta_list(policy.metadata, "body_names")
                nframes = int(mside.get("num_frames", 0)) or int(1e9)
                motion = OnnxMotion(cfg.motion, cfg.joint_names, cfg.step_dt, policy.reference, ref_joints, bodies,
                                    nframes)
            else:
                motion = load_motion(cfg.motion, cfg.joint_names, cfg.step_dt)
    if args.move_s is not None:
        cfg.fsm.move_to_default_s = args.move_s
    if args.no_bad_orientation:
        cfg.fsm.bad_orientation_rad = None
    if args.imu_max_age_ms is not None:
        cfg.fsm.imu_max_age_s = None if args.imu_max_age_ms <= 0 else args.imu_max_age_ms * 1e-3
    if args.imu_frozen_steps is not None:
        cfg.fsm.imu_frozen_steps = max(0, int(args.imu_frozen_steps))
    if args.no_imu_gate:
        cfg.fsm.imu_gate = False
    if args.state_max_age_ms is not None:
        cfg.fsm.state_max_age_s = None if args.state_max_age_ms <= 0 else args.state_max_age_ms * 1e-3
    if args.no_state_gate:
        cfg.fsm.state_gate = False
        print("[runner] WARNING: IMU valid/age gate disabled (--no-imu-gate)", flush=True)
    if args.no_motor_mode_fsm_gate:
        cfg.fsm.motor_mode_gate = False
    if args.motor_mode_grace_steps is not None:
        cfg.fsm.motor_mode_grace_steps = int(args.motor_mode_grace_steps)
    if args.rearm_require_arm_nonce:
        cfg.fsm.rearm_require_arm_nonce = True
    if args.motor_tau_gate:
        cfg.fsm.motor_tau_gate = True
    if args.motor_tau_max_age_ms is not None:
        cfg.fsm.motor_tau_max_age_s = None if args.motor_tau_max_age_ms <= 0 else args.motor_tau_max_age_ms * 1e-3
    if args.motor_tau_max_bad is not None:
        cfg.fsm.motor_tau_max_bad = int(args.motor_tau_max_bad)
    if args.motor_tau_invalid_steps is not None:
        if args.motor_tau_invalid_steps < 1:
            raise SystemExit("--motor-tau-invalid-steps must be >= 1")
        cfg.fsm.motor_tau_invalid_steps = int(args.motor_tau_invalid_steps)
    if args.motor_tau_trust_iq and args.motor_tau_trust_iq_models:
        raise SystemExit("--motor-tau-trust-iq and --motor-tau-trust-iq-models are exclusive")
    if args.motor_tau_trust_iq:
        cfg.fsm.motor_tau_trust_iq = True
    if args.no_motor_status_gate:
        cfg.fsm.motor_status_gate = False
    if args.motor_status_require:
        cfg.fsm.motor_status_require = True
    if args.motor_status_max_age_ms is not None:
        cfg.fsm.motor_status_max_age_s = None if args.motor_status_max_age_ms <= 0 else args.motor_status_max_age_ms * 1e-3
    if args.motor_tau_trust_iq_models:
        from dropbear_wbc.deploy.config import trust_iq_from
        try:
            cfg.fsm.motor_tau_trust_iq = trust_iq_from(args.motor_tau_trust_iq_models)
        except ValueError as e:
            raise SystemExit(str(e))
    if cfg.target_interp_steps:
        print(f"[runner] NOTE: trained with each new target ramped over {cfg.target_interp_steps} x 5 ms; the robot "
              f"side must ramp too (newton_bridge.py --target-ramp-ms {5 * cfg.target_interp_steps}; ESP32 firmware)",
              flush=True)
    if cfg.target_clip is not None:
        print("[runner] motor targets clipped to the sidecar's target_clip (as in training)", flush=True)
    if args.mode != "hold":
        # checked against the loaded config's calibration (default_joint_pos {"calibration"}), not the repo's (item 389)
        cfg.hold_pose_sdk, runner_check = resolve_hold_pose_checked(args, cfg.stand_calibration)
        cfg.validate()
        config_check = cfg.meta.get("hold_pose_check")
        if config_check is not None:  # the yaml/sidecar hold_pose was checked, then replaced
            cfg.meta["hold_pose_check"]["replaced_by"] = f"--hold-pose {args.hold_pose}"
        if runner_check is not None:
            cfg.meta["hold_pose_check"] = {**runner_check, "replaces": config_check}
    if args.mode != "hold":
        cfg.meta["default_pose"] = policy_default_pose_record(args, cfg)
    print(f"[runner] hold target: {'loaded stand' if cfg.hold_pose_sdk is not None else 'default pose'} "
          f"(--hold-pose {args.hold_pose})", flush=True)
    # mirrored with the same calibration as the --hold-pose sha check (item 391)
    sym_calib, sym_source = hold_calibration(args, None if args.mode == "hold" else cfg.stand_calibration)
    # item 396: no second WARNING when the hold target is the default pose already warned about (hold mode)
    cfg.meta["hold_target_symmetry"] = hold_target_symmetry(cfg, sym_calib, sym_source, cfg.meta.get("default_pose"))
    if isinstance(cfg.meta.get("hold_pose_check"), dict):
        cfg.meta["hold_pose_check"]["mirror_calibration"] = sym_calib.as_posix()
    ctrl = DeployController(cfg, policy, motion, allow_privileged=args.allow_privileged,
                            velocity_command=np.asarray(args.velocity_cmd))
    return cfg, ctrl


def _trust_meta(trust) -> bool | list[str]:
    """Run-metadata form of fsm.motor_tau_trust_iq: the bool, or the trusted motor names (item 328)."""
    if isinstance(trust, (bool, np.bool_)):
        return bool(trust)
    from dropbear_wbc.deploy.config import trusted_iq_slots
    return trusted_iq_slots(trust)


def _age_ms(age_s: float | None) -> float | None:
    """JSON-safe IMU age [ms] (``None`` when absent or unknown)."""
    return None if age_s is None or age_s == float("inf") else 1e3 * age_s


def _meta_list(meta: dict, key: str) -> list[str]:
    v = meta.get(key, "")
    return [s.strip() for s in v.split(",") if s.strip()] if isinstance(v, str) else list(v)


def _take_rearm_request(path: Path) -> int | str | None:
    """Consume one operator re-arm request (item 201): the file holds one newline-terminated nonce (decimal or 0x hex).

    Returns ``None`` when there is no complete request (absent, or not yet newline-terminated, i.e. still being
    written); otherwise deletes the file and returns the nonce, or the raw text when it does not parse (the FSM refuses
    it as ``nonce_invalid``). Deleting makes every write exactly one request.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None
    if not text.endswith("\n"):
        return None
    try:
        path.unlink()
    except OSError:
        pass
    text = text.strip()
    try:
        return int(text, 0)
    except ValueError:
        return text


def main(argv=None) -> int:
    args = parse_args(argv)
    summary: dict = {"status": "failed", "args": {k: str(v) for k, v in vars(args).items()}}
    stop = StopRequest()
    # Item 268: SIGTERM/SIGHUP used to kill the runner with the last hold/policy LowCmd still on the robot.
    # Item 270: the handler records which signal stopped the run (summary["stop"], status "interrupted").
    install_stop_handler(stop.handler)
    tick_unwrap = TickUnwrapper()  # item 258: uint32 LowState.tick wraps after 99.4 days
    pub = sub = None
    logf = None
    timing_rows = None
    reject_monitor = CmdRejectMonitor()  # item 519
    reject_warn = {"n": 0, "t": 0.0}
    decode_drops = CmdDecodeDropsDisplay("runner")  # item 520

    def observe_rejects(state):
        """Telemetry only: warn about dropped LowCmds; never changes what the runner sends."""
        decode_drops.update(state)
        delta = reject_monitor.update(state)
        if delta:
            now = time.perf_counter()
            if reject_warn["n"] < 5 or now - reject_warn["t"] >= 1.0:
                last = reject_monitor.last
                print(f"[runner] WARNING: robot side rejected {delta} new LowCmd(s) "
                      f"(total {last.count}; last reason {reason_name(last.last_reason)}, "
                      f"command tick {last.last_cmd_tick})", flush=True)
                reject_warn["n"] += 1
                reject_warn["t"] = now
        return state
    try:
        cfg, ctrl = build(args)
        # Item 292: RT setup before connecting. A best-effort failure is logged in summary["rt"]; --rt-required fails.
        rt = apply_rt(args.rt_cpu, args.rt_prio, args.rt_lock_memory, freeze_gc=args.clock == "wall")
        summary["rt"] = rt
        if rt["errors"]:
            print(f"[runner] WARNING: RT setup incomplete: {rt['errors']}", flush=True)
            if args.rt_required:
                raise RuntimeError(f"--rt-required: {rt['errors']}")
        summary["config"] = {"source": cfg.source, "runtime_motion": cfg.meta.get("runtime_motion"),
                             "joint_names": list(cfg.joint_names), "step_dt": cfg.step_dt,
                             "default_pose_sdk": cfg.default_pose_sdk.tolist(),
                             "default_pose": cfg.meta.get("default_pose"),
                             "hold_target_sdk": cfg.hold_target_sdk.tolist(),
                             "hold_target_symmetry": cfg.meta.get("hold_target_symmetry"),
                             "hold_pose_check": cfg.meta.get("hold_pose_check"),
                             "hold_kp": cfg.fsm.hold_kp.tolist(), "hold_kd": cfg.fsm.hold_kd.tolist(),
                             "move_to_default_s": cfg.fsm.move_to_default_s,
                             "imu_gate": cfg.fsm.imu_gate, "imu_max_age_s": cfg.fsm.imu_max_age_s,
                             "imu_frozen_steps": cfg.fsm.imu_frozen_steps,
                             "state_gate": cfg.fsm.state_gate, "state_max_age_s": cfg.fsm.state_max_age_s,
                             "state_stale_grace_steps": cfg.fsm.state_stale_grace_steps,
                             "motor_tau_gate": cfg.fsm.motor_tau_gate,
                             "motor_tau_max_age_s": cfg.fsm.motor_tau_max_age_s,
                             "motor_tau_max_bad": cfg.fsm.motor_tau_max_bad,
                             "motor_tau_invalid_steps": cfg.fsm.motor_tau_invalid_steps,
                             "motor_tau_trust_iq": _trust_meta(cfg.fsm.motor_tau_trust_iq),
                             "motor_status_gate": cfg.fsm.motor_status_gate,
                             "motor_status_require": cfg.fsm.motor_status_require,
                             "motor_status_max_age_s": cfg.fsm.motor_status_max_age_s,
                             "observations": [t.__dict__ for t in cfg.observations],
                             "motion_mode_gains_clamped": cfg.meta.get("motion_mode_gains_clamped")}
        ep = Endpoints(args.host, args.cmd_port, args.state_port)
        sub = ChannelSubscriber(LOWSTATE, LowState, endpoints=ep, role="client")
        pub = ChannelPublisher(LOWCMD, LowCmd, endpoints=ep, role="client")
        sub.Init()
        pub.Init()
        if args.log:
            args.log.parent.mkdir(parents=True, exist_ok=True)
            logf = open(args.log, "w", encoding="utf-8")

        print(f"[runner] waiting for rt/lowstate on {ep.for_channel(LOWSTATE)} ...", flush=True)
        st = tick_unwrap.state(sub.Read(timeout=args.connect_timeout_s))
        if st is not None:
            observe_rejects(st)
        if st is None:
            raise TimeoutError("no LowState received")
        tick_dt = args.tick_dt
        decim = max(1, int(round(cfg.step_dt / tick_dt)))
        ctrl.state_tick_dt_s = tick_dt
        # Transport age from stamp_ns only in real time and only when the publisher shares this host's clock: the
        # sim clock follows ticks (the bridge may run slower or faster than real time), and a stamp from another
        # host or a placeholder stamp reads as seconds of age. Tick re-use and tick lag are gated either way.
        stamp_age = args.clock == "wall" and not args.cross_host
        age0_s = (time.perf_counter_ns() - st.stamp_ns) * 1e-9 if st.stamp_ns else None
        age0_valid = age0_s is not None and 0.0 <= age0_s < 1.0
        if stamp_age and not age0_valid:
            print(f"[runner] WARNING: first LowState stamp age {age0_s} s is not a same-host perf_counter stamp; "
                  "gating on tick re-use and tick lag only (as --cross-host)", flush=True)
            stamp_age = False
        t0_tick = st.tick
        t0_wall = time.perf_counter()
        ctrl_time = lambda s: ((s.tick - t0_tick) * tick_dt) if args.clock == "sim" else time.perf_counter() - t0_wall  # noqa: E731
        print(f"[runner] connected at tick {st.tick}; mode={args.mode} clock={args.clock} step={cfg.step_dt}s "
              f"({decim} ticks)", flush=True)

        schedule = [(args.passive_s, FsmState.MOVE_TO_DEFAULT)]
        policy_at = None
        if args.mode == "policy":
            policy_at = args.passive_s + cfg.fsm.move_to_default_s + args.hold_s
        steps, wall_steps, state_age_ms, compute_ms, tick_gaps, policy_ms = 0, [], [], [], [], []
        state_age_invalid = 0  # frames whose stamp was not a same-host age (not in state_age_ms)
        hold_err: list[np.ndarray] = []
        transitions, fall = [], None
        motor_mode_max = 0
        motor_mode_enable_steps = 0
        last_tick = st.tick - decim
        last_rx = time.perf_counter()
        stall = TickStallWatch(st.tick, args.tick_stall_s)  # item 263: frames arrive but the tick is frozen
        last_cmd: LowCmd | None = None
        last_pub = time.perf_counter()
        keepalives = 0
        state_faults: dict[str, int] = {}
        state_hold_last = 0
        state_lag_max = 0.0
        sched = WallSchedule(cfg.step_dt) if args.clock == "wall" else None
        timing_rows = [] if (sched is not None and args.timing_gate) else None
        seq_i = 0
        # Item 455: one record per scheduled request; a refused request used to be dropped (seq_i advanced anyway), so
        # an arm landing after --passive-s left the run Passive for its whole duration with status "executed".
        sched_log = [{"state": s.value, "t_sched": float(ts), "attempts": 0, "refusals": {}, "first_refusal_t": None,
                      "t_accepted": None, "outcome": "pending"} for ts, s in schedule]
        policy_attempts, policy_refusals = 0, 0
        if args.rearm_file is not None and _take_rearm_request(args.rearm_file) is not None:
            print(f"[runner] ignored a re-arm request present at start-up ({args.rearm_file})", flush=True)
        stamp_fallback = None  # item 281: first frame whose stamp stopped being a same-host perf_counter stamp
        command_tripped = False

        def trip_published_command() -> None:
            nonlocal command_tripped
            tc = ctrl_time(st)
            tr = ctrl.trip_nonfinite_command(st, tc)
            ctrl._pending.pop()  # recorded here; the runner exits without another controller step
            transitions.append({"t": tc, "tick": st.tick, "transition": tr})
            command_tripped = True
            print(f"[runner] FAIL: t={tc:6.3f}s {tr}; publisher stays in damping until an explicit re-arm",
                  flush=True)

        while not stop.flag:
            # ---- acquire the state for this step
            if args.clock == "sim":
                while True:
                    new = tick_unwrap.state(sub.Read(timeout=0.05))
                    if new is not None:
                        observe_rejects(new)
                        st, last_rx = new, time.perf_counter()
                        if st.tick >= last_tick + decim:
                            break
                    if time.perf_counter() - last_rx > args.state_timeout_s:
                        raise TimeoutError(f"LowState stopped for {args.state_timeout_s} s")
                    stall.check(st.tick, time.perf_counter())
                    if stop.flag:
                        break
                    # Keepalive: re-send the last command while the sim tick does not advance. This
                    # breaks the start-up deadlock (paused bridge + lost first command, ZMQ slow joiner)
                    # and keeps the bridge watchdog fed when the simulation runs slowly.
                    if last_cmd is not None and time.perf_counter() - last_pub > 0.05:
                        last_cmd.stamp_ns = 0
                        pub.Write(last_cmd)
                        last_pub = time.perf_counter()
                        keepalives += 1
                        if command_abort_count(pub):
                            trip_published_command()
                            break
            else:
                # Item 292: a step that starts a full period late skips the missed slots (no back-to-back catch-up
                # commands from the same LowState) and every late step is counted in summary["loop_timing"].
                # Item 311: counted only once the duration check below lets a command follow it.
                step_late_s = sched.wait(record=False)
                new = tick_unwrap.state(sub.Read(timeout=0.0))
                if new is not None:
                    observe_rejects(new)
                    st, last_rx = new, time.perf_counter()
                elif time.perf_counter() - last_rx > args.state_timeout_s:
                    raise TimeoutError(f"LowState stopped for {args.state_timeout_s} s")
            if command_tripped:
                break
            t_rx_ns = time.perf_counter_ns()
            age_s = (t_rx_ns - st.stamp_ns) * 1e-9 if (stamp_age and st.stamp_ns) else None
            t = ctrl_time(st)
            if age_s is not None and not (0.0 <= age_s < 1.0):
                # Item 281: the publisher's clock changed mid-run (restart on another host, placeholder stamp, clock
                # step). A negative age was silently read as 0 and a seconds-old foreign stamp tripped state_stale on a
                # fresh frame. Same rule as the first-frame check: drop transport age for the rest of the run and gate
                # on tick re-use and tick lag only (a frame that is really stale still trips the tick-lag gate).
                print(f"[runner] WARNING: LowState stamp age {age_s:.3f} s at tick {st.tick} (t={t:.3f}s) is not a "
                      "same-host perf_counter stamp; gating on tick re-use and tick lag only from here on", flush=True)
                stamp_fallback = {"t": t, "tick": int(st.tick), "age_s": float(age_s), "step": steps}
                stamp_age, age_s = False, None
            if t >= args.duration:
                stop.request("duration")
                break
            if sched is not None:
                sched.record()
            if seq_i < len(schedule) and t >= schedule[seq_i][0] and ctrl.state == FsmState.PASSIVE:
                ent = sched_log[seq_i]
                ent["attempts"] += 1
                n_refused = ctrl.refusal_count  # item 456: ctrl.refused is run-length encoded, count refusals instead
                if ctrl.request(schedule[seq_i][1], st, t):
                    ent["t_accepted"], ent["outcome"] = t, "accepted"
                    seq_i += 1
                    if ent["attempts"] > 1:
                        print(f"[runner] t={t:6.3f}s scheduled {ent['state']} accepted after {ent['attempts']} attempts "
                              f"({1e3 * (t - ent['t_sched']):.0f} ms late; refusals {ent['refusals']})", flush=True)
                        if policy_at is not None:  # keep the full MoveToDefault + Hold before Policy
                            policy_at = t + cfg.fsm.move_to_default_s + args.hold_s
                else:
                    if ctrl.latched is not None:
                        why = "motor_mode_latched"
                    elif ctrl.refusal_count > n_refused:
                        why = str(ctrl.refused[-1].get("reason") or "unknown")
                    else:
                        why = "unknown"
                    if why not in ent["refusals"]:
                        print(f"[runner] t={t:6.3f}s scheduled {ent['state']} refused: {why}", flush=True)
                    ent["refusals"][why] = ent["refusals"].get(why, 0) + 1
                    if ent["first_refusal_t"] is None:
                        ent["first_refusal_t"] = t
                    # Only "HAL not armed yet" (arm record or, without one, motor modes; item 462) is waited for.
                    # A latch needs an operator re-arm (request_rearm then enters MoveToDefault itself); retrying it
                    # would never clear it and an unknown refusal is not ours to override.
                    if why not in ("arm_not_armed", "motor_mode_off"):
                        ent["outcome"] = f"abandoned:{why}"
                        seq_i += 1
                    elif t - ent["t_sched"] >= args.arm_wait_s:
                        ent["outcome"] = "abandoned:arm_wait_timeout"
                        seq_i += 1
                        print(f"[runner] FAIL: t={t:6.3f}s scheduled {ent['state']} still refused ({why}) "
                              f"{t - ent['t_sched']:.3f} s after its time (--arm-wait-s {args.arm_wait_s}); staying "
                              "Passive, the run will fail", flush=True)
            if policy_at is not None and t >= policy_at and ctrl.state == FsmState.HOLD:
                policy_attempts += 1
                if ctrl.request(FsmState.POLICY, st, t, state_age_s=age_s):  # refused on an IMU, state or tilt fault: retry next step
                    policy_at = None
                else:
                    policy_refusals += 1
            nonce = _take_rearm_request(args.rearm_file) if args.rearm_file is not None else None
            if nonce is not None:
                ok, why = ctrl.request_rearm(nonce, st, t, state_age_s=age_s)
                print(f"[runner] t={t:6.3f}s re-arm request: {why}", flush=True)
                if ok:
                    policy_at = None  # item 201: a re-armed robot goes MoveToDefault -> Hold, never back to Policy
            a = time.perf_counter()
            cmd, info = ctrl.step(st, t, state_age_s=age_s)
            pub.Write(cmd)
            last_cmd, last_pub = cmd, time.perf_counter()
            if command_abort_count(pub):
                for tr in info.transitions:
                    transitions.append({"t": t, "tick": st.tick, "transition": tr})
                steps += 1
                trip_published_command()
                break
            compute_ms.append((time.perf_counter() - a) * 1e3)
            # Item 283: only a same-host stamp is an age. A foreign / placeholder stamp (fallback, first-frame warning,
            # --cross-host) read as hours of "age" and polluted the steps log and the summary percentiles.
            raw_age_s = (t_rx_ns - st.stamp_ns) * 1e-9 if st.stamp_ns else None
            step_age_ms = None
            if (raw_age_s is not None and not args.cross_host and stamp_fallback is None and age0_valid
                    and 0.0 <= raw_age_s < 1.0):
                step_age_ms = raw_age_s * 1e3
                state_age_ms.append(step_age_ms)
            else:
                state_age_invalid += 1
            wall_steps.append(time.perf_counter())
            tick_gaps.append(st.tick - last_tick)
            last_tick = st.tick
            if info.extra.get("state_fault"):
                state_faults[info.extra["state_fault"]] = state_faults.get(info.extra["state_fault"], 0) + 1
            if info.extra.get("state_hold_last"):
                state_hold_last += 1
            state_lag_max = max(state_lag_max, float(info.extra.get("state_lag_s") or 0.0))
            if info.policy_ms:
                policy_ms.append(info.policy_ms)
            if info.extra.get("rearm_disarm_seen"):
                print(f"[runner] t={t:6.3f}s robot side disarmed after the trip; re-arm possible", flush=True)
            for tr in info.transitions:  # all of this step's transitions (request + trip keep both, item 260)
                transitions.append({"t": t, "tick": st.tick, "transition": tr})
                print(f"[runner] t={t:6.3f}s {tr}", flush=True)
            q = st.motor.q.astype(float)
            err = q - info.q_des
            mode_u8 = np.asarray(st.motor.mode)
            motor_mode_max = max(motor_mode_max, int(mode_u8.max()) if mode_u8.size else 0)
            if np.any(mode_u8 == MotorMode.ENABLE):
                motor_mode_enable_steps += 1
            tilt = Q.tilt_angle(st.imu.quat_wxyz.astype(float))
            root_z = float(st.sim.root_pos_w[2]) if st.sim is not None else None
            if info.state == FsmState.HOLD and ctrl.state == FsmState.HOLD:
                hold_err.append(np.concatenate([[t], err]))
            if fall is None and (tilt > args.fall_tilt_rad or (args.fall_height_m is not None and root_z is not None
                                                                and root_z < args.fall_height_m)):
                fall = {"t": t, "tick": st.tick, "tilt_rad": tilt, "root_z": root_z, "fsm": info.state.value}
                print(f"[runner] FALL detected at t={t:.3f}s tilt={tilt:.2f} rad root_z={root_z}", flush=True)
            if timing_rows is not None:
                timing_rows.append({"step": steps, "t": t, "slot": sched.slot, "late_ms": 1e3 * step_late_s,
                                    "fsm": info.state.value})
            if logf is not None:
                rec = {"step": steps, "t": t, "tick": st.tick,
                       "slot": sched.slot if sched is not None else None,
                       "late_ms": 1e3 * step_late_s if sched is not None else None,
                       "fsm": info.state.value, "tilt": tilt,
                       "root_z": root_z, "state_age_ms": step_age_ms, "imu_valid": info.extra.get("imu_valid"),
                       "imu_age_ms": _age_ms(info.extra.get("imu_age_s")), "imu_fault": info.extra.get("imu_fault"),
                       "state_lag_ms": 1e3 * float(info.extra.get("state_lag_s") or 0.0),
                       "state_fault": info.extra.get("state_fault"),
                       "q": q.tolist(),
                       "q_des": info.q_des.tolist(), "tau_est": st.motor.tau_est.astype(float).tolist(),
                       "tau_valid": st.motor.tau_valid.astype(int).tolist(),
                       "tau_src": st.motor.tau_src.astype(int).tolist(),
                       "motor_age_us": [None if a == MOTOR_AGE_UNKNOWN else int(a) for a in st.motor.age_us],
                       "motor_mode": mode_u8.astype(int).tolist()}
                if info.action is not None:
                    rec["action"] = info.action.tolist()
                logf.write(json.dumps(rec) + "\n")
            steps += 1

        # ---- leave the robot in damping (Passive) like Unitree deploy on exit
        exit_cmd = LowCmd(tick=st.tick)
        exit_cmd.motor = MotorCmdBlock.from_arrays(motors.NUM_MOTORS, q=st.motor.q, kp=0.0, kd=cfg.fsm.passive_kd)
        summary["exit_damping_frames"] = write_damping_burst(pub, exit_cmd)  # item 478: ~100 ms burst, not 1 frame

        if command_abort_count(pub) and not command_tripped:  # non-finite exit damping command
            trip_published_command()

        wall = np.diff(wall_steps)
        herr = np.asarray(hold_err)
        tracking = None
        if len(herr):
            t_end = herr[-1, 0]
            win = herr[herr[:, 0] >= t_end - args.settle_window_s, 1:]
            tracking = {"window_s": args.settle_window_s, "samples": int(len(win)),
                        "per_motor_rms_rad": dict(zip(motors.MOTOR_NAMES, np.sqrt((win ** 2).mean(0)).tolist())),
                        "per_motor_max_abs_rad": dict(zip(motors.MOTOR_NAMES, np.abs(win).max(0).tolist())),
                        "overall_rms_rad": float(np.sqrt((win ** 2).mean())),
                        "overall_max_abs_rad": float(np.abs(win).max())}
        mode_ok = motor_mode_enable_steps > 0 or args.no_motor_mode_gate or steps == 0
        status = "executed" if mode_ok else "failed"
        if mode_ok and (ctrl.latched is not None or ctrl.trips):
            status = "tripped"  # FSM L4 gate fired (item 157); stays "tripped" after an operator re-arm (item 201)
        if status == "executed" and stop.by_signal:
            status = "interrupted"  # item 270: a SIGINT/SIGTERM/SIGHUP stop is not a completed --duration run
        # Item 455: a scheduled transition that came due and was never accepted is not an executed run.
        sched_fail = [f"{e['state']} at {e['t_sched']:.3f} s: {e['outcome']} after {e['attempts']} attempts "
                      f"(refusals {e['refusals']})" for e in sched_log if e["attempts"] and e["outcome"] != "accepted"]
        if policy_at is not None and policy_attempts:
            sched_fail.append(f"policy at {policy_at:.3f} s: never accepted after {policy_attempts} attempts")
        if status == "executed" and sched_fail:
            status = "failed"
        if command_abort_count(pub):
            status = "tripped"
        summary.update({
            "status": status, "steps": steps, "controller_time_s": ctrl_time(st),
            "motor_mode_max": motor_mode_max,
            "motor_mode_enable_steps": motor_mode_enable_steps,
            "runner_hz_wall": float(1.0 / wall.mean()) if len(wall) else None,
            "step_interval_wall_ms": {"p50": float(np.percentile(wall, 50) * 1e3) if len(wall) else None,
                                      "p99": float(np.percentile(wall, 99) * 1e3) if len(wall) else None},
            "ticks_per_step": {"mean": float(np.mean(tick_gaps[1:])) if len(tick_gaps) > 1 else None,
                               "max": int(np.max(tick_gaps[1:])) if len(tick_gaps) > 1 else None,
                               "expected": decim},
            "state_age_ms": {"p50": float(np.percentile(state_age_ms, 50)), "p99": float(np.percentile(state_age_ms, 99)),
                             "max": float(np.max(state_age_ms))} if state_age_ms else None,
            "state_age_invalid_frames": state_age_invalid,
            "compute_ms": {"p50": float(np.percentile(compute_ms, 50)), "p99": float(np.percentile(compute_ms, 99))}
            if compute_ms else None,
            "policy_ms_p50": float(np.percentile(policy_ms, 50)) if policy_ms else None,
            "transitions": transitions, "fall": fall, "hold_tracking": tracking,
            "state_gate": {"enabled": bool(cfg.fsm.state_gate), "max_age_s": cfg.fsm.state_max_age_s,
                           "stamp_age": bool(stamp_age), "stamp_fallback": stamp_fallback,
                           "fault_steps": state_faults,
                           "hold_last_steps": state_hold_last, "lag_max_ms": 1e3 * state_lag_max},
            "motor_mode_gate": {"enabled": bool(cfg.fsm.motor_mode_gate),
                                "grace_steps": int(cfg.fsm.motor_mode_grace_steps),
                                "arm_timeout_s": cfg.fsm.motor_mode_arm_timeout_s,
                                "rearm_require_arm_nonce": bool(cfg.fsm.rearm_require_arm_nonce),
                                "arm_lost_gate": bool(cfg.fsm.arm_lost_gate),
                                "latched": ctrl.latched, "refused": ctrl.refused,
                                "refusal_count": ctrl.refusal_count,
                                "trips": ctrl.trips, "rearms": ctrl.rearms},
            "motor_status_gate": {"enabled": bool(cfg.fsm.motor_status_gate),
                                  "require": bool(cfg.fsm.motor_status_require),
                                  "max_age_s": cfg.fsm.motor_status_max_age_s,
                                  "warning_count": len(ctrl.status_warnings),
                                  "warnings": ctrl.status_warnings[-50:]},
            "loop_timing": sched.summary() if sched is not None else None,
            "schedule": {"arm_wait_s": args.arm_wait_s, "entries": sched_log, "policy_at": policy_at,
                         "policy_attempts": policy_attempts, "policy_refusals": policy_refusals,
                         "failures": sched_fail},
            "final_fsm": ctrl.state.value, "subscriber": sub.stats, "publisher": pub.stats, "keepalives": keepalives,
            "privileged_terms": ctrl.obs_builder.privileged_terms if ctrl.obs_builder else [],
        })
        if status == "failed" and sched_fail and mode_ok:
            summary["error"] = "scheduled transition never accepted: " + "; ".join(sched_fail)
            print(f"[runner] FAIL: {summary['error']}", flush=True)
        if (sched is not None and args.max_overrun_steps is not None and summary["status"] in ("executed", "tripped")
                and sched.overrun_steps > args.max_overrun_steps):
            summary["status"] = "failed"
            summary["error"] = (f"{sched.overrun_steps} control steps started >{1e3 * sched.late_threshold:.1f} ms late "
                                f"(limit {args.max_overrun_steps}, {sched.skipped_slots} slots skipped): the control "
                                "loop is not real-time on this host (pin it with --rt-cpu/--rt-prio, item 292)")
            print(f"[runner] FAIL: {summary['error']}", flush=True)
        if timing_rows is not None:
            # Item 312: the post-run steps.jsonl check, applied in-process so one first-power command is the gate.
            rep = _loop_timing_report().check(timing_rows, 1e3 * sched.period, args.timing_limits,
                                              1e3 * sched.late_threshold)
            summary["timing_gate"] = rep
            if rep["failures"] and summary["status"] in ("executed", "tripped"):
                summary["status"] = "failed"
                summary["error"] = (f"timing gate: {'; '.join(rep['failures'])} (limits {rep['limits']}): the control "
                                    "loop is not real-time on this host (pin it with --rt-cpu/--rt-prio, item 292)")
                print(f"[runner] FAIL: {summary['error']}", flush=True)
        if not mode_ok:
            summary["error"] = (
                "LowState.motor.mode never reached ENABLE=1; robot side never armed or every LowCmd was "
                "refused (e.g. hold_kd > motion-mode kd field 5 — notes/46 F1 / item 156), or the HAL reports mode 1 only "
                "while kp > 0 (Passive is sent as mode 1, kp 0; it must already report 1, CONTRACTS 6.1 item 465). "
                f"motor_mode_max={motor_mode_max}, steps={steps}. Pass --no-motor-mode-gate to bypass."
            )
            print(f"[runner] FAIL: {summary['error']}", flush=True)
    except Exception:  # noqa: BLE001
        summary["error"] = traceback.format_exc()
        print(summary["error"], file=sys.stderr, flush=True)
        # Item 263: an abort (state timeout, tick stall, any exception) used to skip the damping exit command and
        # leave the last LowCmd (hold/policy gains) as the robot's final command. Best effort: damping now.
        st_x, cfg_x = locals().get("st"), locals().get("cfg")
        if pub is not None and st_x is not None and cfg_x is not None:
            try:
                exit_cmd = LowCmd(tick=st_x.tick)
                exit_cmd.motor = MotorCmdBlock.from_arrays(motors.NUM_MOTORS, q=st_x.motor.q, kp=0.0,
                                                           kd=cfg_x.fsm.passive_kd)
                summary["abort_damping_frames"] = write_damping_burst(pub, exit_cmd)  # item 478
                summary["abort_damping_sent"] = True
            except Exception:  # noqa: BLE001
                summary["abort_damping_sent"] = False
    finally:
        if command_abort_count(pub):
            c, st_f, time_f = locals().get("ctrl"), locals().get("st"), locals().get("ctrl_time")
            if c is not None and c.latched is None and st_f is not None and time_f is not None:
                # The abort path's exit damping command was itself non-finite.
                c.trip_nonfinite_command(st_f, time_f(st_f))
            if c is not None:
                summary["final_fsm"] = c.state.value
            summary["status"] = "tripped"
        finite = transport_finite_summary(pub, sub)  # item 541, also for aborted runs
        if finite is not None:
            summary["transport_finite"] = finite
        summary["cmd_rejects"] = reject_monitor.summary()
        summary["cmd_decode_drops"] = decode_drops.summary()
        summary["stop"] = stop.to_dict() | {"cause": stop.cause or ("error" if "error" in summary else None)}
        if logf is not None:
            logf.close()
        for ch in (pub, sub):
            if ch is not None:
                ch.Close()
        if args.summary:
            args.summary.parent.mkdir(parents=True, exist_ok=True)
            args.summary.write_text(json.dumps(summary, indent=2, default=str) + "\n")
        print(json.dumps({k: summary.get(k) for k in ("status", "steps", "runner_hz_wall", "fall", "error")},
                         default=str), flush=True)
    if summary["status"] == "interrupted":
        return stop.exit_code()  # 128 + signum, as a shell reports a signalled process
    return 0 if summary["status"] == "executed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
