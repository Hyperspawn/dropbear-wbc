"""Newton <-> ``dropbear_hg-v1`` bridge: Dropbear in simulation behind a Unitree-style low-level API.

The bridge is the "robot side" of CONTRACTS section 6. It binds
``rt/lowstate`` (PUB, ``tcp://127.0.0.1:5556``) and ``rt/lowcmd`` (SUB,
``tcp://127.0.0.1:5555``), publishes a LowState every control tick (500 Hz by
default: ``--sim-dt 0.002 --substeps 1``) and applies the newest LowCmd with the
motor law ``tau = tau_ff + kp*(q* - q) + kd*(dq* - dq)`` (clipped to the effort
limits) on the 22 body motors each physics step. The last command is held
(zero-order hold).

Safety/time semantics (mirroring a Unitree robot):
    * Until the first LowCmd arrives the simulation is paused and tick-0 state is
      published at 50 Hz (``--no-wait-for-cmd`` starts immediately in damping mode).
    * Watchdog: no LowCmd for more than ``--watchdog-ms`` (wall clock) switches all
      motors to damping (``kp = 0``, ``kd = --damping-kd`` or the HAL damping field kd
      ``motors.DEFAULT_KD_MOTION_MODE`` converted to plant damping by ``--kd-side``; item 509).
    * LowCmd kd above the motion-mode field max 5 is rejected (dropped, counted) by default, like the HAL
      (``--kd-over-field pass|clamp`` opt in to the older handling; ``--legacy-kd-defaults`` restores both
      pre-0176 defaults). A rejected LowCmd does not feed the watchdog (item 515, as in the HAL).
    * Like the HAL ``on_lowcmd``, a LowCmd with a wrong-size or non-finite q/dq/tau/kp/kd, kp < 0, kd < 0 or
      kp above the motion-mode field max 500 is rejected whole (dropped, counted per reason, no watchdog feed),
      checked before the arm gate (item 518). ``--kd-over-field pass`` skips only the kp > 500 range check.
    * Every LowState carries ``cmd_rejects{count, last_reason, last_cmd_tick}`` (item 519), so a client sees dropped
      commands before the watchdog trips. ``cmd_decode_drops{crc_errors, decode_errors}`` separately reports frames the
      transport could not decode (item 520). ``--no-cmd-decode-drops`` omits only the latter (519-522 clients);
      ``--no-cmd-rejects`` omits both (pre-519 wire bytes, for older clients).
    * ``--realtime`` throttles to wall-clock time when the simulation is faster;
      when it is slower the bridge runs as fast as it can and reports the
      real-time factor. ``--lockstep-ticks N`` instead blocks after every N-th
      tick until a command computed from that tick arrives (deterministic sim2sim).

GPU lock: acquired before the plant is built and always released (CONTRACTS 0). Under
``tools/gpu_lock_run.py`` pass ``--gpu-lock-held`` so the bridge does not wait on its own caller.

Example (hanging bench test, headless, 10 s of simulated time)::

    .venv-newton/Scripts/python.exe tools/newton_bridge.py --fixed-base --duration 10 \
        --report logs/sdk_bridge/bridge_fixed.json --trace logs/sdk_bridge/bridge_fixed_trace.npz

Measured-sensor sim2sim (ages at policy rate; see ``--sensor-profile``)::

    .venv-newton/Scripts/python.exe tools/newton_bridge.py --fixed-base --duration 10 \
        --sensor-profile motion_mode --sensor-seed 0 \
        --report logs/sdk_bridge/bridge_motion_mode.json
    # or --sensor-profile center_0010 for the Dropbear-0010 FS/LSB set
    # add --sensor-map final_2026_11_27 for the per-motor motion-mode q quantum (V4.4 slots 3.835e-4 rad)

HAL arm record (item 451): ``--arm-file PATH`` publishes ``LowState.arm`` (``ArmState{nonce, armed}``, item 413) like
the real HAL. The bridge starts disarmed (``nonce 0, armed 0``; ``--arm-nonce N`` starts armed with N). The operator
writes ``arm N`` / ``N`` / ``disarm`` lines to PATH (``echo 'arm 7' > PATH``; the bridge deletes it when taken, see
``dropbear_wbc.sdk.sim_arm``). While disarmed the bridge ignores LowCmd, holds damping and reports every motor mode 0;
after ``arm N`` the next LowCmd is followed again. With it ``policy_runner --rearm-require-arm-nonce`` works in sim2sim.
Item 461: ``arm N`` needs N greater than every nonce accepted since start (``nonce_not_increasing``;
``--arm-allow-nonce-reuse`` = 451 behaviour) and the comm watchdog disarms the record (``--arm-keep-on-watchdog`` =
451 behaviour), so a client that went silent and comes back is ignored until a fresh ``arm``.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "source"), str(ROOT / "third_party" / "pydeps")]

import numpy as np  # noqa: E402

from dropbear_wbc.newton_sim.gpu_lock import GpuLock  # noqa: E402
from dropbear_wbc.sdk import motors  # noqa: E402
from dropbear_wbc.sdk.cli_args import finite_float, require_finite  # noqa: E402
from dropbear_wbc.sdk.sim_arm import SimArm, take_arm_requests  # noqa: E402
from dropbear_wbc.sdk.transport import LOWCMD, LOWSTATE, ChannelPublisher, ChannelSubscriber, Endpoints  # noqa: E402
from dropbear_wbc.sdk.cmd_rejects import CmdRejectTracker, reason_code  # noqa: E402
from dropbear_wbc.sdk.types import CmdRejectReason, LowCmd, LowState, MotorMode  # noqa: E402



def bridge_sensor_model(args):
    """The bridge's raw SensorErrorModel from parsed args (--sensor-profile/-seed/-policy-hz/-map)."""
    from dropbear_wbc.newton_sim.sensor_gate import make_sensor_model
    return make_sensor_model(args.sensor_profile, seed=args.sensor_seed, policy_hz=args.sensor_policy_hz,
                             joint_map=args.sensor_map)

def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--usd", type=Path, default=None, help="plant USD (default $DROPBEAR_USD / contract path)")
    ap.add_argument("--fixed-base", action="store_true", help="weld the torso to the world (hanging bench mode)")
    ap.add_argument("--hang-clearance", type=finite_float, default=0.30, help="fixed base: feet clearance [m]")
    ap.add_argument("--viewer", choices=["null", "gl"], default="null")
    ap.add_argument("--render-hz", type=finite_float, default=30.0)
    ap.add_argument("--realtime", action="store_true", help="throttle to wall clock")
    ap.add_argument("--duration", type=finite_float, default=0.0, help="simulated seconds to run (0 = until Ctrl-C)")
    ap.add_argument("--max-wall-s", type=finite_float, default=0.0, help="wall-clock limit after start (0 = none)")
    ap.add_argument("--sim-dt", type=finite_float, default=0.002)
    ap.add_argument("--substeps", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--mujoco-cpu", action="store_true", help="MuJoCo C backend instead of MuJoCo Warp")
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--iterations", type=int, default=100)
    ap.add_argument("--ls-iterations", type=int, default=50)
    ap.add_argument("--collisions", choices=["convex-hull", "box"], default="convex-hull")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--cmd-port", type=int, default=5555)
    ap.add_argument("--state-port", type=int, default=5556)
    ap.add_argument("--watchdog-ms", type=finite_float, default=100.0)
    ap.add_argument("--motor-profile", default=None,
                    help="training motor twin in the plant (hw_v1, hw_v1i, hw_v1_knee_x10s2, ...): per-motor armature, "
                         "peak torque, torque-speed envelope and friction (robots.hw_motor_specs.hw_motor_torque); "
                         "default: legacy PD clipped to the legacy effort limits")
    ap.add_argument("--target-ramp-ms", type=finite_float, default=0.0,
                    help="ramp each new position target linearly over this time instead of a step, as the motor side "
                         "must for policies trained with target interpolation (sidecar target_interp_steps x 5 ms, "
                         "e.g. 20 for hw_v1i; dropbear_wbc.sdk.target_ramp). 0 = zero-order hold")
    ap.add_argument("--damping-kd", type=finite_float, default=None,
                    help="damping-mode kd, plant-side kd_sim applied to every motor (default: the HAL damping field "
                         "kd motors.DEFAULT_KD_MOTION_MODE = min(DEFAULT_KD, 5) converted to plant damping by "
                         "--kd-side / the profile's kd_side; with --legacy-kd-defaults: motors.DEFAULT_KD)")
    ap.add_argument("--kd-side", choices=("output", "motor"), default=None,
                    help="how LowCmd field kd maps to plant damping (CONTRACTS 6.9): output = kd_field, motor = "
                         "kd_field x gear ratio of the --motor-profile map; default: the profile's kd_side or output")
    ap.add_argument("--kd-over-field", choices=("pass", "clamp", "reject"), default=None,
                    help="LowCmd kd above the motion-mode field max 5: reject (default since item 509) = drop the "
                         "command like the HAL (kd_over_field=reject), clamp = clip to 5, pass = apply unchanged "
                         "(pre-0171); counted in the summary")
    ap.add_argument("--legacy-kd-defaults", action="store_true",
                    help="item 509: reproduce the pre-0176 bridge defaults (--kd-over-field pass and damping-mode kd "
                         "= motors.DEFAULT_KD plant-side, knees 12) for old sim2sim baselines; an explicit "
                         "--kd-over-field / --damping-kd still wins")
    ap.add_argument("--no-cmd-rejects", action="store_true",
                    help="item 519: omit LowState.cmd_rejects and cmd_decode_drops; publishes the pre-519 wire format "
                         "for older clients")
    ap.add_argument("--no-cmd-decode-drops", action="store_true",
                    help="item 520: omit only LowState.cmd_decode_drops; keeps cmd_rejects for 519-522 clients")
    ap.add_argument("--no-wait-for-cmd", action="store_true")
    ap.add_argument("--wait-timeout-s", type=finite_float, default=300.0)
    ap.add_argument("--lockstep-ticks", type=int, default=0)
    ap.add_argument("--lockstep-timeout-ms", type=finite_float, default=1000.0)
    ap.add_argument("--lockstep-resend-ms", type=finite_float, default=50.0,
                    help="item 482: while lockstep waits for the command, re-publish the current LowState (same tick) "
                         "every this many ms. A ZMQ_CONFLATE PUB/SUB pair loses the LAST frame of a burst in ~3 %% of "
                         "10-frame bursts until the next send; with the lockstep bridge silent that frame never "
                         "comes (client waits for the state, bridge for the command) until --lockstep-timeout-ms. "
                         "The client's own keepalive covers the LowCmd direction. 0 = off")
    ap.add_argument("--no-sim-block", action="store_true", help="do not publish privileged sim ground truth")
    ap.add_argument("--sim-bodies", default="", help="comma-separated extra body names for the sim block")
    ap.add_argument("--trace", type=Path, default=None, help="write a per-tick trace (npz)")
    ap.add_argument("--trace-every", type=int, default=5)
    ap.add_argument("--report", type=Path, default=None)
    ap.add_argument("--status-every-s", type=finite_float, default=1.0)
    ap.add_argument("--passive-damping", type=finite_float, default=None, help="override passive-joint damping")
    ap.add_argument("--raw-usd", action="store_true",
                    help="skip the CONTRACTS 0.1 in-memory plant fixes (diagnostic only)")
    ap.add_argument("--start-npz", type=Path, default=None,
                    help="free-base sim2sim: pre-settle at the motor pose of this motion NPZ frame (root pinned) "
                         "and start from it (PlantConfig.start_motor_q)")
    ap.add_argument("--start-frame", type=int, default=0)
    ap.add_argument("--presettle-s", type=finite_float, default=1.5)
    ap.add_argument("--diag-eq-solref", type=finite_float, nargs=2, default=None, metavar=("TIMECONST", "DAMPRATIO"),
                    help="DIAGNOSTIC (--mujoco-cpu only): MuJoCo eq_solref for the loop-closure equalities")
    ap.add_argument("--authored-ankle", action="store_true",
                    help="keep the authored revolute ankle tie rods (CONTRACTS 0.2 opt-out; default spherical, "
                         "or $DROPBEAR_AUTHORED_ANKLE=1)")
    ap.add_argument("--no-gpu-lock", action="store_true",
                    help="only for pure-CPU runs: --device cpu --mujoco-cpu with CUDA_VISIBLE_DEVICES=-1")
    ap.add_argument("--gpu-lock-held", action="store_true",
                    help="the caller (tools/gpu_lock_run.py) already holds .locks/gpu.lock; do not acquire it again")
    ap.add_argument("--arm-file", type=Path, default=None,
                    help="item 451: publish LowState.arm and take operator 'arm N' / 'disarm' lines from this file "
                         "(start disarmed unless --arm-nonce)")
    ap.add_argument("--arm-allow-nonce-reuse", action="store_true",
                    help="item 461 opt-out: accept 'arm N' with N <= a nonce already accepted (default: refused "
                         "nonce_not_increasing)")
    ap.add_argument("--arm-keep-on-watchdog", action="store_true",
                    help="item 461 opt-out: the comm watchdog leaves the arm record armed (default: it disarms)")
    ap.add_argument("--arm-nonce", type=lambda v: int(v, 0), default=None,
                    help="item 451: publish LowState.arm, armed from the start with this nonce (1..0xFFFFFFFF)")
    from dropbear_wbc.newton_sim.sensor_model import PROFILES as _SENSOR_PROFILES
    _profiles = sorted(_SENSOR_PROFILES)
    ap.add_argument("--sensor-profile", default=None, choices=_profiles, metavar="NAME",
                    help="apply SensorErrorModel profile to published LowState (measured sensors). "
                         f"Choices: {', '.join(_profiles)}. Default: perfect sensors (no model). "
                         "CRITICAL: SensorErrorModel ages are in POLICY ticks (see --sensor-policy-hz); "
                         "the bridge advances the model once per policy step and holds measured "
                         "quat/gyro/accel/motor q/dq between those steps. Calling the model every "
                         "bridge tick (500 Hz) would shrink ages 10x (notes/39).")
    from dropbear_wbc.robots.hw_motor_specs import JOINT_MOTOR_MAPS as _JOINT_MAPS
    _maps = sorted(_JOINT_MAPS)
    ap.add_argument("--sensor-map", default=None, choices=_maps, metavar="MAP",
                    help="with --sensor-profile: per-motor motion-mode q quantum of this hw_motor_specs map "
                         "(V3.9 slots 0.38e-3 rad, V4.4 slots 3.835e-4; LowState motor order = MOTOR_NAMES). "
                         f"Choices: {', '.join(_maps)}. Default: the profile's scalar quantum. Motion-mode "
                         "profiles only (motion_mode, center_0010); a1_reply/deployed_054 are refused.")
    ap.add_argument("--sensor-seed", type=int, default=None,
                    help="RNG seed for SensorErrorModel episode sampling (default: nondeterministic)")
    ap.add_argument("--sensor-policy-hz", type=finite_float, default=50.0,
                    help="rate at which SensorErrorModel is advanced [Hz] (default 50). "
                         "Model tick_dt = 1/this; ages (e.g. IMU 0.35-1.7 steps) are in these ticks. "
                         "Between advances the last measured sensors are reused for LowState")
    args = ap.parse_args(argv)
    if args.no_gpu_lock and not (args.device == "cpu" and args.mujoco_cpu
                                 and os.environ.get("CUDA_VISIBLE_DEVICES") == "-1"):
        ap.error("--no-gpu-lock requires --device cpu --mujoco-cpu and CUDA_VISIBLE_DEVICES=-1")
    if args.sensor_profile is not None:
        from dropbear_wbc.newton_sim.sensor_gate import bridge_sensor_tick_error
        err = bridge_sensor_tick_error(args.sim_dt, args.substeps, args.sensor_policy_hz)
        if err:
            ap.error(err)
    if args.arm_nonce is not None and not 0 < args.arm_nonce <= 0xFFFFFFFF:
        ap.error(f"--arm-nonce {args.arm_nonce} is not in 1..0xFFFFFFFF")
    if args.sensor_map is not None:
        if args.sensor_profile is None:
            ap.error("--sensor-map requires --sensor-profile")
        from dropbear_wbc.newton_sim.sensor_model import motion_mode_profile_for_map
        try:
            motion_mode_profile_for_map(args.sensor_map, base=args.sensor_profile)
        except ValueError as e:
            ap.error(f"--sensor-map {args.sensor_map} with --sensor-profile {args.sensor_profile}: {e}")
    return args


def pct(values, q) -> float | None:
    return float(np.percentile(values, q)) if len(values) else None


class Trace:
    """Decimated per-tick record written as npz."""

    def __init__(self, every: int):
        self.every = every
        self.rows: dict[str, list] = {k: [] for k in (
            "tick", "time_s", "wall_s", "root_pos_w", "root_quat_wxyz", "root_lin_vel_w", "motor_q", "motor_dq",
            "motor_tau", "q_des", "kp", "kd", "damping", "cmd_tick", "neck_q", "body_pos_w", "body_quat_wxyz")}
        self.body_names: tuple[str, ...] = ()

    def add(self, r, wall_s: float, q_des, kp, kd, damping: bool, cmd_tick: int) -> None:
        if r.tick % self.every:
            return
        for k, v in (("tick", r.tick), ("time_s", r.time_s), ("wall_s", wall_s), ("root_pos_w", r.root_pos_w),
                     ("root_quat_wxyz", r.root_quat_wxyz), ("root_lin_vel_w", r.root_lin_vel_w),
                     ("motor_q", r.motor_q), ("motor_dq", r.motor_dq), ("motor_tau", r.motor_tau),
                     ("q_des", q_des), ("kp", kp), ("kd", kd), ("damping", damping), ("cmd_tick", cmd_tick),
                     ("neck_q", r.neck_q), ("body_pos_w", r.body_pos_w), ("body_quat_wxyz", r.body_quat_wxyz)):
            self.rows[k].append(np.array(v, copy=True))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, motor_names=np.array(motors.MOTOR_NAMES), body_names=np.array(self.body_names),
                            **{k: np.asarray(v) for k, v in self.rows.items()})


def _npz_motor_pose(path: Path, frame: int) -> tuple[float, ...]:
    """22 motor positions (motor-contract order) of ``frame`` of a ``dropbear-motion-npz-v1`` file."""
    import numpy as np

    from dropbear_wbc.sdk import motors as _motors

    with np.load(path, allow_pickle=False) as d:
        names = [str(n) for n in d["joint_names"]]
        q = np.asarray(d["joint_pos"][frame], dtype=float)
    return tuple(float(q[names.index(n)]) for n in _motors.MOTOR_NAMES)



def published_mode(applied_mode: np.ndarray, damping: bool) -> np.ndarray:
    """LowState.motor.mode as the HAL reports it (notes/46): 1 only while the motor follows LowCmd.

    The plant keeps its PD enabled in damping (kp=0, kd=damping_kd), but the bridge is then NOT following LowCmd
    (watchdog / waiting for the first command), so it publishes 0 like the HAL does on watchdog or before arm.
    Before item 157 the bridge published 1 in damping, so a sim run could never exercise the FSM motor-mode gate.
    """
    return np.zeros_like(applied_mode) if damping else applied_mode


def main(argv=None) -> int:
    args = parse_args(argv)
    report: dict = {"status": "failed", "args": {k: str(v) for k, v in vars(args).items()}}
    stop = {"flag": False}
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__("flag", True))
    lock = GpuLock(owner="sdk_bridge/newton_bridge")
    trace = Trace(args.trace_every) if args.trace else None
    pub = sub = viewer = None
    try:
        if args.gpu_lock_held:
            if not lock.path.exists():
                raise RuntimeError(f"--gpu-lock-held given but {lock.path} does not exist")
            report["gpu_lock"] = "held by caller: " + lock.path.read_text(encoding="utf-8", errors="replace")
        elif not args.no_gpu_lock:
            lock.acquire()
            report["gpu_lock_wait_s"] = lock.waited_s
        from dropbear_wbc.newton_sim.imu import LowStateAssembler
        from dropbear_wbc.newton_sim.plant import DEFAULT_USD, DropbearNewtonPlant, PlantConfig

        bodies = tuple(b for b in args.sim_bodies.split(",") if b)
        cfg = PlantConfig(usd_path=args.usd or DEFAULT_USD, fixed_base=args.fixed_base,
                          hang_clearance=args.hang_clearance, sim_dt=args.sim_dt, substeps=args.substeps,
                          device=args.device, mujoco_cpu=args.mujoco_cpu, use_cuda_graph=not args.no_graph,
                          iterations=args.iterations, ls_iterations=args.ls_iterations, collisions=args.collisions,
                          extra_bodies=bodies, usd_fixes=not args.raw_usd, motor_profile=args.motor_profile,
                          authored_ankle_tierods=True if args.authored_ankle else None,
                          start_motor_q=_npz_motor_pose(args.start_npz, args.start_frame) if args.start_npz else None,
                          presettle_s=args.presettle_s,
                          diag_eq_solref=tuple(args.diag_eq_solref) if args.diag_eq_solref else None)
        if args.passive_damping is not None:
            cfg.passive_damping = args.passive_damping
        t_build = time.perf_counter()
        plant = DropbearNewtonPlant(cfg, log=lambda m: print(m, flush=True))
        if trace is not None:
            trace.body_names = tuple(plant.extra_body_names)
        report["build_s"] = time.perf_counter() - t_build
        report["plant"] = plant.report
        tick_dt = cfg.tick_dt
        sensor_model = None
        if args.sensor_profile is not None:
            from dropbear_wbc.newton_sim.sensor_gate import PolicyGatedSensorModel, policy_steps_per_bridge
            raw = bridge_sensor_model(args)
            spp = policy_steps_per_bridge(tick_dt, args.sensor_policy_hz)
            sensor_model = PolicyGatedSensorModel(raw, spp)
            report["sensor_profile"] = args.sensor_profile
            report["sensor_seed"] = args.sensor_seed
            report["sensor_map"] = args.sensor_map
            report["sensor_joint_q_lsb"] = (list(raw.cfg.joint_q_lsb) if isinstance(raw.cfg.joint_q_lsb, tuple)
                                            else float(raw.cfg.joint_q_lsb))
            report["sensor_policy_hz"] = args.sensor_policy_hz
            report["sensor_steps_per_policy"] = spp
            report["sensor_episode"] = {"imu_lag": raw.ep.imu_lag, "joint_lag": raw.ep.joint_lag}
            print(f"[bridge] sensor-profile={args.sensor_profile} sensor-map={args.sensor_map} seed={args.sensor_seed} "
                  f"policy_hz={args.sensor_policy_hz} steps/policy={spp} "
                  f"imu_lag={raw.ep.imu_lag:.3f} joint_lag={raw.ep.joint_lag:.3f} policy-ticks", flush=True)
        asm = LowStateAssembler(tick_dt, publish_sim=not args.no_sim_block, body_names=bodies,
                                sensor_model=sensor_model)

        if args.viewer == "gl":
            import newton
            viewer = newton.viewer.ViewerGL()
            viewer.set_model(plant.model)

        ep = Endpoints(args.host, args.cmd_port, args.state_port)
        pub = ChannelPublisher(LOWSTATE, LowState, endpoints=ep, role="robot")
        sub = ChannelSubscriber(LOWCMD, LowCmd, endpoints=ep, role="robot")
        pub.Init()
        sub.Init()
        print(f"[bridge] rt/lowstate PUB {ep.for_channel(LOWSTATE)} | rt/lowcmd SUB {ep.for_channel(LOWCMD)} | "
              f"tick {1e3 * tick_dt:.1f} ms | fixed_base={cfg.fixed_base}", flush=True)

        n = motors.NUM_MOTORS
        # CONTRACTS 6.9: LowCmd carries motion-mode FIELD kd; the plant applies kd_sim = kd_field (x N if motor side)
        from dropbear_wbc.robots.hw_motor_specs import HW_PROFILE_MAPS, HW_PROFILE_OPTIONS, MOTION_MODE_LIMITS
        from dropbear_wbc.sdk.kd_field import WireKdError, gear_ratios, normalize_kd_side, plant_kd_from_wire

        kd_side = normalize_kd_side(args.kd_side or (HW_PROFILE_OPTIONS.get(args.motor_profile or "") or {}).get("kd_side"))
        kd_gear = gear_ratios(motors.MOTOR_NAMES, HW_PROFILE_MAPS.get(args.motor_profile or ""))
        legacy_kd = bool(args.legacy_kd_defaults)
        kd_over_field = args.kd_over_field or ("pass" if legacy_kd else "reject")
        kd_wire_stats = {"kd_side": kd_side, "over_field_policy": kd_over_field, "over_field_cmds": 0,
                         "rejected_cmds": 0, "legacy_kd_defaults": legacy_kd, "invalid_cmds": 0, "invalid_reasons": {}}
        kp_field_max = float(MOTION_MODE_LIMITS["kp_max"])

        def lowcmd_invalid(m) -> str | None:
            # Item 518: the HAL on_lowcmd (notes/46 hal.py:166-168) rejects a LowCmd whole on a wrong-size or
            # non-finite q/dq/tau/kp/kd, kp < 0, kp > KP_MAX or kd < 0, before cmd_rx_ns is stored. Pass mode keeps
            # the pre-0176 field-range leniency for kp only; non-finite / negative / wrong-size never reach the plant.
            for key in ("q", "dq", "tau", "kp", "kd"):
                a = np.asarray(getattr(m, key), float)
                if a.shape != (n,):
                    return f"{key} shape"
                if not np.all(np.isfinite(a)):
                    return f"{key} non-finite"
            kp = np.asarray(m.kp, float)
            if np.any(kp < 0.0):
                return "kp < 0"
            if kd_over_field != "pass" and np.any(kp > kp_field_max):
                return "kp > field max"
            if np.any(np.asarray(m.kd, float) < 0.0):
                return "kd < 0"
            return None
        # Item 509: damping mode mirrors the HAL, which damps with the field kd min(DEFAULT_KD, 5) (prototype HAL
        # slot kd_damp; notes/46), converted to plant damping by kd_side. Before 0176 it was motors.DEFAULT_KD
        # (plant-side, knees 12), which no HAL can send.
        hal_damping_field_kd = np.asarray(motors.DEFAULT_KD_MOTION_MODE, float)
        if args.damping_kd is not None:
            damping_kd, damping_src = np.full(n, require_finite('--damping-kd', float(args.damping_kd))), "--damping-kd (plant-side)"
        elif legacy_kd:
            damping_kd, damping_src = np.asarray(motors.DEFAULT_KD, float), "legacy motors.DEFAULT_KD (plant-side)"
        else:
            damping_kd = plant_kd_from_wire(hal_damping_field_kd, kd_gear, kd_side, over_field="reject")[0]
            damping_src = "HAL damping field kd motors.DEFAULT_KD_MOTION_MODE -> plant via kd_side"
        damping_kd = np.asarray(damping_kd, float)
        report["damping_kd"] = {"source": damping_src, "kd_side": kd_side, "plant_kd": damping_kd.tolist(),
                                "hal_field_kd": hal_damping_field_kd.tolist()}
        print(f"[bridge] kd: over-field policy {kd_over_field}; damping-mode plant kd from {damping_src} "
              f"(knees {damping_kd[3]:g}/{damping_kd[9]:g})", flush=True)
        cur = {"q": np.zeros(n), "dq": np.zeros(n), "tau": np.zeros(n), "kp": np.zeros(n), "kd": damping_kd.copy(),
               "mode": np.ones(n, np.int32)}
        damping = True
        plant.set_motor_command(cur["q"], cur["dq"], cur["tau"], cur["kp"], cur["kd"], cur["mode"])
        r0 = plant.initial_readout()
        # Item 451: HAL arm record (None = no LowState.arm block, pre-451 behaviour).
        sim_arm = None
        if args.arm_file is not None or args.arm_nonce is not None:
            sim_arm = SimArm(args.arm_nonce or 0, armed=args.arm_nonce is not None,
                             reject_reused=not args.arm_allow_nonce_reuse)
            report["arm"] = {"file": str(args.arm_file) if args.arm_file else None, "start_nonce": args.arm_nonce,
                             "reject_reused": sim_arm.reject_reused, "watchdog_disarms": not args.arm_keep_on_watchdog}
        cmds_ignored_disarmed = 0
        reject_tracker = CmdRejectTracker()

        def enter_damping() -> None:
            """Stop following LowCmd: kp 0, damping kd, published mode 0 (watchdog, item 451 disarm)."""
            nonlocal damping
            damping = True
            ramp.cancel()
            cur.update(kp=np.zeros(n), kd=damping_kd.copy(), tau=np.zeros(n), dq=np.zeros(n),
                       mode=np.ones(n, np.int32))
            plant.set_motor_command(cur["q"], cur["dq"], cur["tau"], cur["kp"], cur["kd"], cur["mode"])

        def poll_arm(tick: int, follow_from: int) -> None:
            """Item 451: apply the operator's arm mailbox; a disarm drops the plant into damping at once."""
            if sim_arm is None or args.arm_file is None:
                return
            for line in take_arm_requests(args.arm_file):
                was = sim_arm.follows
                ok, why = sim_arm.apply_request(line, tick, follow_from=follow_from)
                print(f"[bridge] arm request {line.strip()!r} at tick {tick}: {why} -> "
                      f"nonce={sim_arm.nonce} armed={sim_arm.armed}", flush=True)
                if was and not sim_arm.follows and not damping:
                    enter_damping()

        def lowstate(r, mode_now) -> LowState:
            st = asm.build(r, mode_now)
            if sim_arm is not None:
                st.arm = sim_arm.state()
            if not args.no_cmd_rejects:
                st.cmd_rejects = reject_tracker.state()
                if not args.no_cmd_decode_drops:
                    st.cmd_decode_drops = sub.decode_drops()  # item 520
            return st
        from dropbear_wbc.sdk.target_ramp import TargetRamp

        ramp = TargetRamp.from_ms(args.target_ramp_ms, tick_dt)
        report["target_ramp"] = {"ms": args.target_ramp_ms, "ticks": ramp.n}

        # ---------------------------------------------------------------- wait for the first command
        first_cmd: LowCmd | None = None
        if not args.no_wait_for_cmd:
            print("[bridge] paused: waiting for the first LowCmd", flush=True)
            t_wait = time.perf_counter()
            while first_cmd is None and not stop["flag"]:
                poll_arm(0, 0)  # the state published right after carries the arm
                pub.Write(lowstate(r0, published_mode(cur["mode"], True)))  # not following LowCmd yet
                first_cmd = sub.Read(timeout=0.02)
                if time.perf_counter() - t_wait > args.wait_timeout_s:
                    raise TimeoutError(f"no LowCmd within {args.wait_timeout_s} s")
            report["waited_for_first_cmd_s"] = time.perf_counter() - t_wait
            # Same sensor_model instance: recreating the assembler must not reset the episode.
            asm = LowStateAssembler(tick_dt, publish_sim=not args.no_sim_block, body_names=bodies,
                                    sensor_model=sensor_model)

        # ---------------------------------------------------------------- main loop
        tick_wall, step_ms, cmd_lat_ticks, cmd_lat_ms, watchdog_events = [], [], [], [], []
        cmds_applied, last_cmd_tick = 0, -1
        last_cmd_wall = time.perf_counter()
        t_start = time.perf_counter()
        next_status = t_start + args.status_every_s
        next_render = t_start
        status_ticks0, status_t0 = 0, t_start
        lockstep_timeouts = 0
        lockstep_state_resends = 0
        lockstep_timeout_ticks: list[int] = []  # first 50 ticks where lockstep gave up waiting (item 479)
        lockstep_read_overruns: list[dict] = []  # item 482: LowCmd reads that returned > 250 ms past their timeout

        def apply(cmd: LowCmd) -> None:
            nonlocal damping, cmds_applied, last_cmd_tick, last_cmd_wall, cmds_ignored_disarmed
            now_ns = time.perf_counter_ns()
            m = cmd.motor
            why = lowcmd_invalid(m)
            if why is None and cmd.nonfinite_abort:
                # Item 543: the client replaced a non-finite command with damping. Damp immediately and count the
                # frame as rejected; it does not feed the watchdog, as in HalLowCmdWatchdog.
                kd_wire_stats["invalid_cmds"] += 1
                kd_wire_stats["rejected_cmds"] += 1
                reasons = kd_wire_stats["invalid_reasons"]
                reasons["non-finite"] = reasons.get("non-finite", 0) + 1
                reject_tracker.record(CmdRejectReason.NON_FINITE, cmd.tick)
                enter_damping()
                if sim_arm is not None and sim_arm.armed == 1:
                    sim_arm.disarm(plant.tick, source="non_finite_lowcmd")
                return
            if why is not None:
                kd_wire_stats["invalid_cmds"] += 1
                kd_wire_stats["rejected_cmds"] += 1
                reasons = kd_wire_stats["invalid_reasons"]
                reasons[why] = reasons.get(why, 0) + 1
                reject_tracker.record(reason_code(why), cmd.tick)
                if kd_wire_stats["invalid_cmds"] <= 5:
                    print(f"[bridge] LowCmd tick {cmd.tick} rejected ({why}; previous command kept, "
                          f"{kd_wire_stats['invalid_cmds']} invalid so far)", flush=True)
                return  # item 518: no watchdog feed, as in the HAL
            try:
                kd_plant, n_over = plant_kd_from_wire(m.kd.astype(float), kd_gear, kd_side,
                                                      over_field=kd_over_field)
            except WireKdError as exc:
                kd_wire_stats["over_field_cmds"] += 1
                kd_wire_stats["rejected_cmds"] += 1
                reject_tracker.record(CmdRejectReason.KD_OVER_FIELD, cmd.tick)
                if kd_wire_stats["rejected_cmds"] <= 5:
                    print(f"[bridge] LowCmd tick {cmd.tick} rejected (kd over field, policy reject; previous command "
                          f"kept, {kd_wire_stats['rejected_cmds']} so far): {exc}", flush=True)
                # Item 515: like the HAL (on_lowcmd returns before cmd_rx_ns is stored), a rejected LowCmd does not
                # feed the comm watchdog, so a stream of only rejected commands times out into damping.
                return
            if sim_arm is not None and not sim_arm.follows_cmd(cmd.tick):
                # item 451: a disarmed HAL does not follow LowCmd; the client is alive (no watchdog), plant stays damped.
                # Item 481: neither does an armed one for a command computed before the arm (cmd.tick < follow_from)
                cmds_ignored_disarmed += 1
                last_cmd_tick = cmd.tick
                last_cmd_wall = time.perf_counter()
                return
            kd_wire_stats["over_field_cmds"] += int(n_over > 0)
            cur.update(q=m.q.astype(float), dq=m.dq.astype(float), tau=m.tau.astype(float), kp=m.kp.astype(float),
                       kd=kd_plant, mode=(m.mode != MotorMode.DISABLE).astype(np.int32))
            q_now = ramp.on_command(cur["q"], snap=damping)  # cur["q"] = the commanded target, q_now = applied
            plant.set_motor_command(q_now, cur["dq"], cur["tau"], cur["kp"], cur["kd"], cur["mode"])
            if cmd.neck is not None:
                plant.set_neck_targets(cmd.neck.q.astype(float))
            if damping and watchdog_events and watchdog_events[-1].get("recovered_tick") is None:
                watchdog_events[-1]["recovered_tick"] = plant.tick
            damping = False
            cmds_applied += 1
            last_cmd_tick = cmd.tick
            last_cmd_wall = time.perf_counter()
            cmd_lat_ticks.append(plant.tick - cmd.tick)
            if cmd.stamp_ns:
                cmd_lat_ms.append((now_ns - cmd.stamp_ns) * 1e-6)

        if first_cmd is not None:
            apply(first_cmd)
        r = r0
        while not stop["flag"]:
            if args.duration and plant.time_s >= args.duration - 1e-9:
                break
            if args.max_wall_s and time.perf_counter() - t_start > args.max_wall_s:
                report["stopped_by"] = "max_wall_s"
                break
            t_tick = time.perf_counter()
            poll_arm(plant.tick, plant.tick + 1)  # state tick plant.tick is already out, without this arm
            cmd = sub.Read(timeout=0.0)
            if cmd is not None:
                apply(cmd)
            elif not damping and (time.perf_counter() - last_cmd_wall) * 1e3 > args.watchdog_ms:
                enter_damping()
                wd_disarm = sim_arm is not None and sim_arm.armed == 1 and not args.arm_keep_on_watchdog
                if wd_disarm:  # item 461: like the firmware's requestStop; resumed LowCmd needs a fresh arm
                    sim_arm.disarm(plant.tick, source="watchdog")
                watchdog_events.append({"tick": plant.tick, "time_s": plant.time_s,
                                        "silence_ms": (time.perf_counter() - last_cmd_wall) * 1e3,
                                        "recovered_tick": None, "disarmed": wd_disarm})
                print(f"[bridge] WATCHDOG: no LowCmd for {args.watchdog_ms:.0f} ms at t={plant.time_s:.3f}s -> "
                      "damping mode", flush=True)
            q_ramp = ramp.tick() if not damping else None
            if q_ramp is not None:
                plant.set_motor_command(q_ramp, cur["dq"], cur["tau"], cur["kp"], cur["kd"], cur["mode"])
            a = time.perf_counter()
            plant.step()
            r = plant.readout()
            step_ms.append((time.perf_counter() - a) * 1e3)
            if not (np.isfinite(r.motor_q).all() and np.isfinite(r.root_pos_w).all()):
                raise FloatingPointError(f"non-finite plant state at tick {r.tick}")
            pub.Write(lowstate(r, published_mode(cur["mode"], damping)))
            if trace is not None:
                trace.add(r, time.perf_counter() - t_start, cur["q"], cur["kp"], cur["kd"], damping, last_cmd_tick)
            # Lockstep: block for the command computed from this tick, unless the watchdog already
            # declared the client gone (damping), so a vanished client cannot stall the simulation. Item 451: with an
            # arm record, damping from a disarm (or an arm that no LowCmd has followed yet) keeps lockstep while the
            # client still sends; only a silent client (watchdog window) releases it.
            arm_alive = (sim_arm is not None and cmds_applied + cmds_ignored_disarmed > 0
                         and (time.perf_counter() - last_cmd_wall) * 1e3 <= args.watchdog_ms)
            if args.lockstep_ticks and r.tick % args.lockstep_ticks == 0 and (not damping or arm_alive):
                deadline = time.perf_counter() + args.lockstep_timeout_ms * 1e-3
                if args.max_wall_s:  # item 482: --max-wall-s bounds the run even inside a lockstep wait
                    deadline = min(deadline, t_start + args.max_wall_s)
                while True:
                    remaining = deadline - time.perf_counter()
                    if remaining <= 0 or stop["flag"]:
                        if stop["flag"]:
                            break
                        lockstep_timeouts += 1
                        if len(lockstep_timeout_ticks) < 50:
                            lockstep_timeout_ticks.append(int(r.tick))
                        if lockstep_timeouts <= 5:
                            print(f"[bridge] lockstep: no LowCmd with tick >= {r.tick} within "
                                  f"{args.lockstep_timeout_ms:.0f} ms (last LowCmd tick {last_cmd_tick})", flush=True)
                        break
                    resend_s = args.lockstep_resend_ms * 1e-3
                    want_s = min(remaining, resend_s) if resend_s > 0 else remaining
                    t_read = time.perf_counter()
                    c = sub.Read(timeout=want_s)
                    over_ms = (time.perf_counter() - t_read - want_s) * 1e3
                    if over_ms > 250.0:
                        # item 482: a poll that returned far past its timeout (seen once at 184 s under 64 busy
                        # loops: tick 1310, tick_wall max 183852 ms). Logged, so the stall is visible in the report.
                        lockstep_read_overruns.append({"tick": int(r.tick), "want_ms": round(want_s * 1e3, 3),
                                                       "over_ms": round(over_ms, 1), "got_cmd": c is not None})
                        print(f"[bridge] lockstep: LowCmd read at tick {r.tick} returned {over_ms:.0f} ms after its "
                              f"{want_s * 1e3:.0f} ms timeout", flush=True)
                    if c is not None:
                        apply(c)
                        if c.tick >= r.tick:
                            break
                    elif resend_s > 0 and not stop["flag"]:
                        # item 482: no command for resend_s -> publish this tick's state again (a conflated PUB may
                        # be holding the last frame of the burst; a client that already has the tick ignores it)
                        pub.Write(lowstate(r, published_mode(cur["mode"], damping)))
                        lockstep_state_resends += 1
            if viewer is not None and time.perf_counter() >= next_render:
                viewer.begin_frame(plant.time_s)
                viewer.log_state(plant.current_state())
                viewer.end_frame()
                next_render += 1.0 / args.render_hz
                if not viewer.is_running():
                    break
            if args.realtime:
                target = t_start + plant.tick * tick_dt
                while (slack := target - time.perf_counter()) > 0:
                    time.sleep(slack - 3e-4) if slack > 1e-3 else None
            tick_wall.append(time.perf_counter() - t_tick)
            now = time.perf_counter()
            if now >= next_status:
                hz = (plant.tick - status_ticks0) / (now - status_t0)
                print(f"[bridge] t_sim={plant.time_s:7.3f}s tick={plant.tick} {hz:6.1f} Hz "
                      f"RTF={hz * tick_dt:5.2f} root_z={r.root_pos_w[2]:+.3f} cmds={cmds_applied} "
                      f"damping={damping}" + ("" if sim_arm is None else f" armed={sim_arm.armed}"), flush=True)
                status_ticks0, status_t0 = plant.tick, now
                next_status = now + args.status_every_s

        wall = time.perf_counter() - t_start
        tw = np.asarray(tick_wall) * 1e3
        if sim_arm is not None:
            report["arm"].update(sim_arm.report(), cmds_ignored_disarmed=cmds_ignored_disarmed)
        report.update({
            "status": "executed",
            "ticks": plant.tick, "sim_time_s": plant.time_s, "wall_s": wall,
            "bridge_hz": plant.tick / wall if wall > 0 else None,
            "realtime_factor": plant.time_s / wall if wall > 0 else None,
            "tick_wall_ms": {"mean": float(tw.mean()) if len(tw) else None, "p50": pct(tw, 50), "p99": pct(tw, 99),
                             "max": float(tw.max()) if len(tw) else None},
            "physics_step_ms": {"mean": float(np.mean(step_ms)) if step_ms else None, "p50": pct(step_ms, 50),
                                "p99": pct(step_ms, 99)},
            "commands": {"applied": cmds_applied, "latency_ticks": {"mean": float(np.mean(cmd_lat_ticks))
                         if cmd_lat_ticks else None, "p50": pct(cmd_lat_ticks, 50), "p99": pct(cmd_lat_ticks, 99),
                         "max": int(np.max(cmd_lat_ticks)) if cmd_lat_ticks else None},
                         "transport_ms": {"p50": pct(cmd_lat_ms, 50), "p99": pct(cmd_lat_ms, 99),
                                          "max": float(np.max(cmd_lat_ms)) if cmd_lat_ms else None},
                         "subscriber": sub.stats},
            "publisher": pub.stats, "watchdog_events": watchdog_events, "lockstep_timeouts": lockstep_timeouts,
            "lockstep_timeout_ticks": lockstep_timeout_ticks, "lockstep_state_resends": lockstep_state_resends,
            "lockstep_read_overruns": lockstep_read_overruns[:50], "lowcmd_kd": kd_wire_stats,
            "final": {"root_pos_w": r.root_pos_w.tolist(), "root_quat_wxyz": r.root_quat_wxyz.tolist(),
                      "damping": damping, "finite": bool(plant.is_finite()),
                      "max_closure_residual_m": float(plant.closure_residuals_m().max())},
        })
    except Exception:  # noqa: BLE001
        report["error"] = traceback.format_exc()
        print(report["error"], file=sys.stderr, flush=True)
    finally:
        for ch in (pub, sub):
            if ch is not None:
                ch.Close()
        if viewer is not None:
            viewer.close()
        lock.release()
        if trace is not None:
            trace.save(args.trace)
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(report, indent=2, default=str) + "\n")
        print(json.dumps({k: report.get(k) for k in ("status", "ticks", "sim_time_s", "wall_s", "bridge_hz",
                                                      "realtime_factor", "error")}, default=str), flush=True)
    return 0 if report["status"] == "executed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
