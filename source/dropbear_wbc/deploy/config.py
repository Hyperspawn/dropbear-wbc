"""Deployment configuration for the Dropbear policy runner.

Two input formats map onto one :class:`DeployConfig`:

1. **Unitree ``deploy.yaml``** as written by unitree_rl_lab (``joint_ids_map``,
   ``step_dt``, ``stiffness``, ``damping``, ``default_joint_pos``,
   ``actions.JointPositionAction.{scale,offset,clip}``, ordered
   ``observations: {func_name: {scale, clip, history_length, params}}``), plus
   optional Dropbear keys: ``joint_names`` (preferred over ``joint_ids_map``),
   ``policy`` (ONNX path relative to the YAML), ``motion`` and ``fsm``.
   As in unitree_rl_lab, ``joint_ids_map[i]`` is the SDK slot of policy joint ``i``.
   ``stiffness``/``damping`` are in **SDK slot order** (22 values or a scalar; 0 for slots
   outside the policy). ``default_joint_pos`` and the action ``scale``/``offset``/``clip`` are
   in **policy order**.
   ``default_joint_pos`` may also be ``"legacy"`` (``DROPBEAR_CFG`` init pose) or
   ``{"calibration": <path>}`` (``standing_motor_pos`` of the semantic calibration).
   ``hold_pose: {"loaded_stand": <path>}`` (both formats) must have been derived from that calibration, or from the
   repo calibration when ``default_joint_pos`` names none (sha check, item 378; ``allow_loaded_stand_mismatch``).

2. **Policy sidecar JSON** ``dropbear-policy-sidecar-v1`` written next to an
   exported ONNX (schema in :data:`SIDECAR_SCHEMA` and CONTRACTS section 6.1).

All per-joint arrays in a DeployConfig are in *policy order* (the order of
``joint_names``); ``motor_ids[i]`` is the SDK slot of policy joint ``i``. Motors
not driven by the policy are held at the default pose with the hold gains.

Both loaders refuse foreign embodiments first (:mod:`dropbear_wbc.sdk.embodiment_guard`, CONTRACTS section 1.1):
non-contract ``joint_names`` (e.g. the dropbear_control elbow ``*_Revolute41``), a recorded ``usd_sha256`` other
than the contract plant, a recorded ``motor_contract`` other than ``dropbear-wbc-motors-v1``, and a deploy.yaml whose
``joint_ids_map`` disagrees with its ``joint_names``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ..sdk import embodiment_guard, motors
from ..sdk.cli_args import require_finite

SIDECAR_SCHEMA = "dropbear-policy-sidecar-v1"

# BeyondMimic's policy ObsGroup attribute names -> observation function names. Used only when
# a sidecar/ONNX metadata entry gives a term name without an explicit "func".
BEYONDMIMIC_ALIASES: dict[str, str] = {
    "command": "motion_command",
    "motion_anchor_pos_b": "motion_anchor_pos_b",
    "motion_anchor_ori_b": "motion_anchor_ori_b",
    "base_lin_vel": "base_lin_vel",
    "base_ang_vel": "base_ang_vel",
    "joint_pos": "joint_pos_rel",
    "joint_vel": "joint_vel_rel",
    "actions": "last_action",
}


@dataclass
class ObsTermCfg:
    """One observation term, concatenated in list order.

    Attributes:
        name: term label (as in the source file).
        func: observation function key in :mod:`dropbear_wbc.deploy.observations`.
        scale: scalar or per-element multiplier (applied after ``clip``, as in Isaac Lab).
        clip: optional ``(lo, hi)``.
        history_length: number of stacked frames (oldest first); 1 = no history.
        params: extra parameters (e.g. ``command_name``).
        dim: expected per-frame dimension if known (validated at runtime).
    """

    name: str
    func: str
    scale: Any = 1.0
    clip: tuple[float, float] | None = None
    history_length: int = 1
    params: dict = field(default_factory=dict)
    dim: int | None = None


@dataclass
class MotionCfg:
    """Reference motion for tracking policies.

    Attributes:
        file: contract NPZ (``dropbear-motion-npz-v1``) or Unitree-style CSV; ``None`` when the
            reference comes from the ONNX outputs (``source="onnx"``).
        source: ``"npz"``/``"csv"`` (read ``file``) or ``"onnx"`` (BeyondMimic export outputs).
        anchor_body: anchor body name (CONTRACTS section 5: chest-level torso body).
        fps: frame rate of ``file`` (NPZ carries its own ``fps``).
        time_start, time_end: playback window [s].
        align: ``"yaw_xy"`` (default), ``"yaw"`` or ``"none"`` alignment of the reference to the
            robot's anchor when the policy starts (like unitree_rl_lab's ``State_Mimic``).
        anchor_offset_pos, anchor_offset_quat: rigid anchor pose in the root (``world``) body
            frame; derived from the NPZ when ``None``.
    """

    file: Path | None = None
    source: str = "npz"
    anchor_body: str | None = None
    fps: float | None = None
    time_start: float = 0.0
    time_end: float | None = None
    align: str = "yaw_xy"
    anchor_offset_pos: tuple[float, float, float] | None = None
    anchor_offset_quat: tuple[float, float, float, float] | None = None
    requirements: dict = field(default_factory=dict)
    """``source="runtime"`` exports (motion-library policies, CONTRACTS 5.3/6.1): what a reference fed at runtime must
    satisfy (``fps``, ``usd_sha256``, ``authored_ankle_tierods``, ``motor_names``, ``anchor_body_name``); checked by
    :func:`dropbear_wbc.deploy.motion.load_runtime_motion`."""



MOTION_SOURCE_RUNTIME = "runtime"
"""``motion.source`` of an export that embeds no reference: the runner needs ``--motion <npz|csv>``."""


def motion_mode_field_kd(values: Any = None) -> np.ndarray:
    """SDK-order kd clipped to the motion-mode field (PROTO_V39 / CEM V4.4: 0..5).

    Legacy ``motors.DEFAULT_KD`` puts 12 on both knees (IdealPD plant damping), which the MIT
    12-bit kd field cannot carry; HAL reject mode then drops every LowCmd (notes/46 F1 / item 156).
    ``values=None`` returns :data:`motors.DEFAULT_KD_MOTION_MODE` (CONTRACTS 6.9). Clipping is for legacy
    callers; converting plant damping ``kd_sim`` to the wire is :func:`dropbear_wbc.sdk.kd_field.kd_gains_from_sim`.
    """
    from ..robots.hw_motor_specs import MOTION_MODE_LIMITS

    arr = np.asarray(motors.DEFAULT_KD_MOTION_MODE if values is None else values, dtype=float).reshape(-1)
    return np.clip(arr, 0.0, MOTION_MODE_LIMITS["kd_max"])


def motion_mode_field_kp(values: Any = None) -> np.ndarray:
    """SDK- or policy-order kp clipped to the motion-mode field (0..500)."""
    from ..robots.hw_motor_specs import MOTION_MODE_LIMITS

    arr = np.asarray(motors.DEFAULT_KP if values is None else values, dtype=float).reshape(-1)
    return np.clip(arr, 0.0, MOTION_MODE_LIMITS["kp_max"])


def clamp_deploy_motion_mode_gains(cfg: "DeployConfig") -> list[dict]:
    """Clamp every on-wire gain (policy kp/kd + FSM hold/passive) to :data:`MOTION_MODE_LIMITS`.

    Same numeric gate as :func:`dropbear_wbc.robots.hw_motor_specs._check_motion_mode_gains` /
    ``make_hw_motor_groups``, but clamps instead of raising so legacy sidecars / ``DEFAULT_KD``
    still load. Returns a list of ``{name, field, before, after}`` for anything that moved;
    stored on ``cfg.meta["motion_mode_gains_clamped"]``.
    """
    from ..robots.hw_motor_specs import MOTION_MODE_LIMITS

    kd_max = float(MOTION_MODE_LIMITS["kd_max"])
    kp_max = float(MOTION_MODE_LIMITS["kp_max"])
    log: list[dict] = []

    def _clip_sdk(arr: np.ndarray, hi: float, field: str) -> np.ndarray:
        out = arr.astype(float, copy=True)
        for i, name in enumerate(motors.MOTOR_NAMES):
            before = float(out[i])
            after = float(np.clip(before, 0.0, hi))
            if after != before:
                log.append({"name": name, "field": field, "before": before, "after": after})
                out[i] = after
        return out

    def _clip_policy(arr: np.ndarray, hi: float, field: str) -> np.ndarray:
        out = arr.astype(float, copy=True)
        for j, name in enumerate(cfg.joint_names):
            before = float(out[j])
            after = float(np.clip(before, 0.0, hi))
            if after != before:
                log.append({"name": name, "field": field, "before": before, "after": after})
                out[j] = after
        return out

    cfg.fsm.passive_kd = _clip_sdk(np.asarray(cfg.fsm.passive_kd, float), kd_max, "fsm.passive_kd")
    cfg.fsm.hold_kd = _clip_sdk(np.asarray(cfg.fsm.hold_kd, float), kd_max, "fsm.hold_kd")
    cfg.fsm.hold_kp = _clip_sdk(np.asarray(cfg.fsm.hold_kp, float), kp_max, "fsm.hold_kp")
    cfg.kp = _clip_policy(np.asarray(cfg.kp, float), kp_max, "kp")
    cfg.kd = _clip_policy(np.asarray(cfg.kd, float), kd_max, "kd")
    if log:
        cfg.meta = dict(cfg.meta or {})
        cfg.meta["motion_mode_gains_clamped"] = log
    return log


@dataclass
class FsmCfg:
    """Unitree-deploy-style state machine parameters (SDK slot order, 22 entries each).

    Attributes:
        move_to_default_s: MoveToDefault interpolation time [s] (Unitree FixStand ``ts``).
        passive_kd: damping used in Passive [N*m*s/rad].
        hold_kp, hold_kd: gains for MoveToDefault/Hold and for motors outside the policy.
        bad_orientation_rad: Policy -> Passive when the torso tilt exceeds this [rad]
            (unitree_rl_lab ``bad_orientation(1.0)``); ``None`` disables the check.
        imu_gate: refuse ``POLICY`` and leave it for ``PASSIVE`` when ``LowState.imu.valid != 1`` (item 137;
            without it a dead IMU's default identity quaternion reads as "upright" forever and the tilt trip can
            never fire). Disable only for replaying pre-0004 logs that carry no ``valid`` field.
        imu_max_age_s: ``POLICY`` needs ``imu.age_us`` (+ time the same LowState tick has been re-used) at or
            below this [s]; ``None`` disables. Default 0.060 s = modelled worst target-path IMU age 33 ms
            (notes/39) + one missed 50 Hz DBI frame (20 ms), rounded up. A 20 ms gate false-trips on the
            modelled real path (13.6-33 ms) and on the sim sensor profiles (7-34 ms + up to 18 ms policy-gate hold).
        imu_frozen_steps: leave/refuse ``POLICY`` when gyro+accel are bit-identical for this many consecutive
            new-tick control steps (a sensor left in SLEEP returns a constant register image, notes/37). 0 = off
            (default: a fixed-base noise-free simulation is legitimately constant). Use ~25 (0.5 s) on hardware.
        state_gate: LowState freshness gate (item 236, notes/202): refuse/leave ``POLICY`` on a stale or
            tick-regressed LowState (see :meth:`DeployController.observe_state`). Independent of ``imu_gate``.
        state_max_age_s: stale threshold [s] for transport age, tick re-use time and tick lag; ``None`` keeps only
            the tick-regression check. Default 0.030 = 1.5 policy steps at 50 Hz (box loopback p99 1.4-5.9 ms,
            notes/48; with CONFLATE the first read after a stall is 0.6-2.4 ms old, notes/202).
        state_stale_grace_steps: consecutive stale steps in ``POLICY`` that re-send the last policy target before
            the FSM goes to ``PASSIVE`` (1 = one missed 50 Hz frame is bridged).
        state_drift_ppm: clock drift between the HAL tick and the controller clock absorbed by the lag baseline.
        motor_mode_gate: L4 gate on ``LowState.motor.mode`` (notes/46 F2, item 157). In MoveToDefault / Hold /
            Policy, once the robot side has armed a gated motor (reported mode 1), that motor reporting mode != 1
            for more than ``motor_mode_grace_steps`` consecutive controller steps sends the FSM to Passive and
            latches it (``request`` refuses every non-Passive state until :meth:`DeployController.clear_latch`;
            the operator path is :meth:`DeployController.request_rearm`, item 201).
        motor_mode_grace_steps: consecutive mode != 1 steps tolerated per motor (1 = "> 1 step" trips).
        motor_mode_arm_timeout_s: partial arm: once ANY gated motor reported mode 1, every gated motor must have
            reported mode 1 within this many seconds of entering an active state; ``None`` disables. Item 466: a
            ``LowState.arm`` record reporting ``armed`` 1 starts the same clock, so an armed record with every gated
            motor at mode 0 trips ``motor_mode_never_armed`` (only reachable with ``motor_mode_entry_gate`` off). A
            source that never reports mode 1 and sends no arm record (legacy logs, mode-less sims) is not tripped
            here; policy_runner's item-156 summary gate fails that run instead.
        motor_mode_mask: SDK-order bool mask of gated motors (``None`` = all 22; every motor is hold- or
            policy-controlled in the active states).
        rearm_require_arm_nonce: item 413. Refuse ``request_rearm`` (``arm_nonce_unknown``) when the LowState carries
            no ``arm`` block. Default off (Newton bridge / legacy producers do not send it); turn on for the real HAL
            once it fills ``arm``. With ``arm`` present the nonce equality check always applies.
        arm_lost_gate: item 452 (needs ``motor_mode_gate``). While MoveToDefault / Hold / Policy, a HAL arm record
            that was seen armed and then reports ``armed`` 0 (``arm_lost``), a different nonce while still armed
            (``arm_nonce_changed``) or no ``arm`` block any more (``arm_block_missing``) latches Passive
            like an L4 motor-mode trip, on the first such step (no grace: the HAL record is not a noisy per-motor
            reply). No effect while the producer never sends ``arm``. Default on.
        arm_entry_gate: item 453. ``request`` of MoveToDefault / Hold / Policy is refused (``arm_not_armed``, state
            unchanged, logged in ``refused``) while ``LowState.arm`` is present and reports ``armed`` != 1 or nonce 0.
            Before, such a request was accepted and the FSM streamed targets into a disarmed group: no motor-mode
            trip when modes never read 1, none at all when stale modes read 1. No effect without an ``arm`` block.
            Default on.
        motor_mode_entry_gate: item 462 (needs ``motor_mode_gate``). ``request`` of MoveToDefault / Hold / Policy is
            refused (``motor_mode_off``, state unchanged, logged in ``refused`` with ``motors_off``) while the LowState
            has any gated motor at mode != 1. Before, a disarmed producer (all modes 0)
            was entered and streamed targets: ``motor_mode_arm_timeout_s`` needs one mode-1 motor, so nothing tripped,
            and an arm landing later snapped the robot to the target. Item 464: applies with an ``arm`` block too (after
            ``arm_entry_gate``): a record that says armed while every gated motor is at mode 0 was entered and never
            tripped.
            A source that never reports mode 1 needs ``motor_mode_gate`` off (it already fails the item-156 run
            gate). Default on.
        motor_tau_gate: optional POLICY gate on ``LowState.motor.tau_valid`` / ``age_us`` (item 314, follow-up of
            item 85). When on, refuse ``POLICY`` and leave it for ``PASSIVE`` in the same step when more than
            ``motor_tau_max_bad`` gated slots are railed (``tau_valid != 1``) or stale (``age_us`` unknown /
            above ``motor_tau_max_age_s``, plus LowState-tick re-use time). **Default off**: Newton / legacy
            producers send ``tau_valid=1`` with unknown age (item 85 fail-open); enabling without a producer that
            fills real ages false-trips every slot. Turn on once the HAL fills health (item 313).
        motor_tau_max_age_s: per-slot stale threshold [s]; ``None`` disables the age check (``tau_valid`` only).
            Default 0.060 matches the IMU gate (notes/39 band + one missed frame).
        motor_tau_max_bad: trip when the number of gated bad slots is **strictly greater** than this (0 = any
            single railed/stale slot trips).
        motor_tau_mask: SDK-order bool mask of gated motors (``None`` = all 22). Restrict to knees/hips when
            only those slots have a real 0x500 ``t`` path. Note: in the notes/31 inverse-dynamics traces both knee
            cranks sit above the +-24 N*m rail on 100 % of stance frames (stand 79 N*m), so a gated knee keeps
            ``tau_valid=0`` for any debounce; leave the knees out of the mask until the iq*Kt path exists.
        motor_tau_invalid_steps: rail debounce (item 321). A gated slot counts as railed only after ``tau_valid != 1``
            on this many **consecutive new LowState ticks** seen by the FSM (one per step at ``step_dt``); a valid
            sample resets it, a re-used tick does not advance it. ``1`` = trip on the first railed sample (0066
            behaviour). Stale ages are never debounced, and ``request(POLICY)`` still refuses on any currently railed
            gated slot. Default 4 (80 ms at 50 Hz): rejects every non-sustained streak in the notes/31 replay (max
            3 frames) and the notes/313 knee step (rail 5-10 ms = at most 1 FSM sample); sustained rails
            (>= 100 frames) still trip after 80 ms.
        motor_tau_trust_iq: item 327. When ``False`` (default) a gated slot whose ``LowState.motor.tau_src`` is
            ``TAU_SRC_IQ_KT`` (HAL replaced a railed 0x500 ``t`` with ``sign * iq * Kt``, item 324/325) counts as
            railed exactly like ``tau_valid != 1`` (same debounce, same entry refusal): Kt is not bench-confirmed
            (notes/324: 0.32 * 35 = 11.2 vs 7.455 N*m/A, bench E2). Set ``True`` only after E2 confirms Kt per
            model. Has no effect while ``motor_tau_gate`` is off or on producers that never send ``tau_src=1``.
            Item 328: may also be an SDK-order bool[22] array (per-slot trust). YAML accepts a bool, a list of 22
            bools, or a list of motor names and/or motor model names (``hw_motor_specs.MOTOR_MODELS`` keys, e.g.
            ``EPS-CEM-60``) resolved through ``motor_tau_trust_iq_map`` (default ``user_2026_09_25``), so E2 can
            trust one confirmed model (e.g. the CEM-60 knees) while the others stay untrusted.
    """

    move_to_default_s: float = 2.0
    passive_kd: np.ndarray = field(default_factory=motion_mode_field_kd)
    hold_kp: np.ndarray = field(default_factory=motion_mode_field_kp)
    hold_kd: np.ndarray = field(default_factory=motion_mode_field_kd)
    bad_orientation_rad: float | None = 1.0
    imu_gate: bool = True
    imu_max_age_s: float | None = 0.060
    imu_frozen_steps: int = 0
    state_gate: bool = True
    state_max_age_s: float | None = 0.030
    state_stale_grace_steps: int = 1
    state_drift_ppm: float = 500.0
    motor_mode_gate: bool = True
    motor_mode_grace_steps: int = 1
    motor_mode_arm_timeout_s: float | None = 0.5
    motor_mode_mask: np.ndarray | None = None
    rearm_require_arm_nonce: bool = False
    arm_lost_gate: bool = True
    arm_entry_gate: bool = True
    motor_mode_entry_gate: bool = True
    motor_tau_gate: bool = False
    motor_tau_max_age_s: float | None = 0.060
    motor_tau_max_bad: int = 0
    motor_tau_mask: np.ndarray | None = None
    motor_tau_invalid_steps: int = 4
    motor_tau_trust_iq: bool | np.ndarray = False
    motor_status_gate: bool = True
    motor_status_require: bool = False
    motor_status_max_age_s: float | None = 0.155
    motor_status_mask: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.check_finite()

    def check_finite(self) -> None:
        """Item 539: reject NaN/+-inf times and thresholds, including values assigned after construction.
        None keeps its meaning (the corresponding age/tilt check is disabled)."""
        for name in ("move_to_default_s", "bad_orientation_rad", "imu_max_age_s", "state_max_age_s",
                     "motor_mode_arm_timeout_s", "motor_tau_max_age_s", "motor_status_max_age_s"):
            value = getattr(self, name)
            if value is not None:
                require_finite(f"fsm.{name}", float(value))


@dataclass
class DeployConfig:
    """Everything the runner needs besides the ONNX weights. Arrays in policy order."""

    joint_names: tuple[str, ...]
    motor_ids: np.ndarray
    step_dt: float
    kp: np.ndarray
    kd: np.ndarray
    default_joint_pos: np.ndarray
    action_scale: np.ndarray
    action_offset: np.ndarray
    action_clip: float | None = None
    target_clip: np.ndarray | None = None
    """(n, 2) motor position-target limits [rad] applied after scale + offset (sidecar ``target_clip``; the policy was
    trained with them). ``None`` = unclipped."""
    ankle_roll_bind: dict | None = None
    """Sidecar ``ankle_roll_bind`` ({roll_limit_deg, margin_deg}): after ``target_clip``, each ankle's calf-motor targets
    are clamped to semantic |roll| <= limit - margin (``kinematics.ankle_bind``; pinned tie rods). ``None`` = off."""
    target_interp_steps: int = 0
    """Sidecar ``target_interp_steps``: the policy was trained with each new target ramped linearly over this many
    5 ms physics steps. The 50 Hz FSM cannot do it; the motor-side loop must (``tools/newton_bridge.py --target-ramp-ms``;
    on the robot, the ESP32 / motor firmware). 0 = step targets (zero-order hold)."""
    observations: list[ObsTermCfg] = field(default_factory=list)
    policy_path: Path | None = None
    onnx_obs_input: str | None = None
    onnx_time_input: str | None = None
    motion: MotionCfg | None = None
    fsm: FsmCfg = field(default_factory=FsmCfg)
    default_pose_sdk: np.ndarray = field(default_factory=lambda: np.asarray(motors.DEFAULT_POS, float))
    hold_pose_sdk: np.ndarray | None = None
    """MoveToDefault / Hold target (22, SDK order). ``None`` = ``default_pose_sdk`` (the pre-item-241 behaviour). The
    policy action offset and the motors outside the policy keep using the defaults; only the FSM stand target moves.
    Set from ``data/calibration/dropbear_loaded_stand.json`` (:func:`load_loaded_stand_pose`, item 241)."""
    obs_dim: int | None = None
    source: str = ""
    meta: dict = field(default_factory=dict)
    stand_calibration: Path | None = None
    kd_sim: np.ndarray | None = None
    """Policy-order plant damping the policy was trained with (sidecar ``kd_sim``; CONTRACTS 6.9). ``kd`` is always the
    motion-mode FIELD value sent on the wire; ``kd_sim`` is for sim2sim plants and diagnostics only. ``None`` = unknown
    (YAML / built-in configs)."""
    kd_side: str = "output"
    """Sidecar ``kd_side`` (``"output"`` | ``"motor"``): how the firmware's field kd maps to joint-output damping."""
    """Calibration JSON named by the config's ``default_joint_pos: {"calibration": <path>}`` (resolved), i.e. the
    calibration of the default pose / action offset. ``None`` = the config names none (legacy pose, explicit list,
    ONNX metadata, ``hold`` mode). A loaded stand used as the hold target must carry this calibration's sha (the
    runner ``--hold-pose`` check, item 389); ``None`` -> the repo calibration."""

    @property
    def hold_target_sdk(self) -> np.ndarray:
        """FSM MoveToDefault / Hold target (SDK order)."""
        return self.default_pose_sdk if self.hold_pose_sdk is None else self.hold_pose_sdk

    @property
    def num_actions(self) -> int:
        return len(self.joint_names)

    def validate(self) -> None:
        self.fsm.check_finite()
        n = self.num_actions
        for name in ("kp", "kd", "default_joint_pos", "action_scale", "action_offset"):
            arr = getattr(self, name)
            if arr.shape != (n,):
                raise ValueError(f"{name}: expected ({n},), got {arr.shape}")
        if len(set(self.joint_names)) != n or any(j not in motors.MOTOR_NAMES for j in self.joint_names):
            raise ValueError(f"joint_names must be distinct motor-contract names: {self.joint_names}")
        if self.default_pose_sdk.shape != (motors.NUM_MOTORS,):
            raise ValueError("default_pose_sdk must have 22 entries")
        if self.hold_pose_sdk is not None and (self.hold_pose_sdk.shape != (motors.NUM_MOTORS,)
                                               or not np.all(np.isfinite(self.hold_pose_sdk))):
            raise ValueError("hold_pose_sdk must have 22 finite entries")
        if not 0.001 <= self.step_dt <= 0.1:
            raise ValueError(f"implausible step_dt {self.step_dt}")
        if self.target_clip is not None and (self.target_clip.shape != (n, 2)
                                             or np.any(self.target_clip[:, 0] > self.target_clip[:, 1])):
            raise ValueError(f"target_clip: expected ({n}, 2) with lo <= hi, got {self.target_clip.shape}")
        if self.ankle_roll_bind is not None:
            b = self.ankle_roll_bind
            if not (isinstance(b, dict) and {"roll_limit_deg", "margin_deg"} <= set(b)
                    and 0.0 < float(b["roll_limit_deg"]) - float(b["margin_deg"]) < 45.0):
                raise ValueError(f"ankle_roll_bind: expected {{roll_limit_deg, margin_deg}} with 0 < limit - margin < 45, got {b}")
        if self.target_interp_steps < 0:
            raise ValueError(f"target_interp_steps must be >= 0, got {self.target_interp_steps}")
        from ..robots.hw_motor_specs import MOTION_MODE_LIMITS
        kd_max = MOTION_MODE_LIMITS["kd_max"]
        kp_max = MOTION_MODE_LIMITS["kp_max"]
        if np.any(np.asarray(self.fsm.passive_kd) > kd_max) or np.any(np.asarray(self.fsm.hold_kd) > kd_max):
            raise ValueError(
                f"fsm.passive_kd/hold_kd must be <= motion-mode kd field {kd_max} "
                f"(call clamp_deploy_motion_mode_gains); knee DEFAULT_KD=12 is not wire-legal"
            )
        if self.kd_sim is not None and np.asarray(self.kd_sim).reshape(-1).shape[0] != len(self.joint_names):
            raise ValueError(f"kd_sim: expected {len(self.joint_names)} values, got {np.asarray(self.kd_sim).shape}")
        if self.kd_side not in ("output", "motor"):
            raise ValueError(f"kd_side must be 'output' or 'motor', got {self.kd_side!r}")
        if np.any(np.asarray(self.fsm.hold_kp) > kp_max) or np.any(np.asarray(self.kp) > kp_max)                 or np.any(np.asarray(self.kd) > kd_max):
            raise ValueError(
                f"policy/hold gains must be inside motion-mode limits {MOTION_MODE_LIMITS} "
                f"(call clamp_deploy_motion_mode_gains before validate)"
            )


def trust_iq_from(value: Any, map_name: str | None = None) -> bool | np.ndarray:
    """Parse ``fsm.motor_tau_trust_iq`` (item 328): bool -> bool; list of 22 bools -> bool[22]; list of motor
    names and/or motor model names -> SDK-order bool[22] (models expanded through ``JOINT_MOTOR_MAPS[map_name]``).
    Unknown names raise; an empty list means trust nothing (False)."""
    if value is None or isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str):
        value = [x.strip() for x in value.split(",") if x.strip()]
    if isinstance(value, np.ndarray) or (isinstance(value, (list, tuple)) and value
                                         and not isinstance(value[0], str)):
        v = np.asarray(value, dtype=bool).reshape(-1)
        if v.shape[0] != motors.NUM_MOTORS:
            raise ValueError(f"fsm.motor_tau_trust_iq: need {motors.NUM_MOTORS} values, got {v.shape[0]}")
        return v
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"fsm.motor_tau_trust_iq: bad value {value!r}")
    if not value:
        return False
    from ..robots import hw_motor_specs as hw

    mname = map_name or hw.BASE_ARM_MAP
    if mname not in hw.JOINT_MOTOR_MAPS:
        raise ValueError(f"fsm.motor_tau_trust_iq_map: unknown map {mname!r}")
    jm = hw.JOINT_MOTOR_MAPS[mname]
    names = np.asarray(motors.MOTOR_NAMES)
    out = np.zeros(motors.NUM_MOTORS, bool)
    bad = []
    for x in value:
        if x in motors.MOTOR_NAMES:
            out |= names == x
        elif x in hw.MOTOR_MODELS:
            out |= np.array([jm.get(m) == x for m in motors.MOTOR_NAMES])
        else:
            bad.append(x)
    if bad:
        raise ValueError(f"fsm.motor_tau_trust_iq: unknown motor/model names {bad}")
    return out


def trusted_iq_slots(trust: bool | np.ndarray) -> list[str]:
    """Motor names whose iq*Kt torque the gate trusts (for run metadata)."""
    v = np.broadcast_to(np.asarray(trust, dtype=bool), (motors.NUM_MOTORS,))
    return [m for m, t in zip(motors.MOTOR_NAMES, v) if t]


def _vec(value: Any, n: int, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=float).reshape(-1)
    if arr.size == 1:
        arr = np.full(n, float(arr[0]))
    if arr.shape != (n,):
        raise ValueError(f"{name}: expected {n} values, got {arr.size}")
    return arr


def _csv_or_list(value: Any) -> Any:
    """ONNX metadata stores lists as comma-separated strings (BeyondMimic ``list_to_csv_str``)."""
    if isinstance(value, str):
        parts = [p.strip() for p in value.split(",") if p.strip()]
        try:
            return [float(p) for p in parts]
        except ValueError:
            return parts
    return value


def load_standing_pose(calibration_path: Path) -> np.ndarray:
    """``standing_motor_pos`` (22, SDK order) from ``dropbear-semantic-calibration-v1``."""
    data = json.loads(Path(calibration_path).read_text(encoding="utf-8"))
    pose = np.asarray(data["standing_motor_pos"], dtype=float)
    if pose.shape != (motors.NUM_MOTORS,):
        raise ValueError(f"standing_motor_pos in {calibration_path} has shape {pose.shape}")
    return pose


POSE_MIRROR_WARN_DEG = 3.0
"""Semantic left/right mirror error above which a commanded stand pose is reported as asymmetric (item 376). The
calibration standing pose and the loaded stand are < 0.05 deg; the legacy pose (sdk ``motors.DEFAULT_POS``) has both
hip rolls at -0.1 rad motor = left -5.9 / right -5.6 deg semantic, mirror error 11.5 deg (item 370)."""


def pose_mirror_report(q_sdk, calibration_path: Path | None = None) -> dict:
    """Left/right semantic mirror check of a 22-motor SDK-order pose (numpy only; deploy-computer safe).

    Returns ``max_err_deg`` / ``worst`` over all semantic joints, ``asymmetric`` (> :data:`POSE_MIRROR_WARN_DEG`),
    the per-joint errors above the threshold, and the semantic hip rolls in degrees. Mirror convention as
    ``tasks.locomotion.symmetry.semantic_mirror``: left_* <-> right_*, roll/yaw change sign.
    """
    from ..kinematics.semantic import DEFAULT_CALIBRATION, SemanticMap

    path = Path(calibration_path) if calibration_path is not None else DEFAULT_CALIBRATION
    calib = json.loads(path.read_text(encoding="utf-8"))
    if list(calib["motor_names"]) != list(motors.MOTOR_NAMES):
        raise ValueError(f"{path}: motor order differs from sdk motors.MOTOR_NAMES")
    q = np.asarray(q_sdk, dtype=float)
    if q.shape != (motors.NUM_MOTORS,):
        raise ValueError(f"pose has shape {q.shape}, expected ({motors.NUM_MOTORS},)")
    names = list(calib["semantic_names"])
    s = np.asarray(SemanticMap(calib).motor_to_semantic(q, clip=False), dtype=float)
    partner = [names.index(n.replace("left_", "\0").replace("right_", "left_").replace("\0", "right_")) for n in names]
    sign = np.array([-1.0 if ("roll" in n or "yaw" in n) else 1.0 for n in names])
    err = np.degrees(np.abs(sign * s[partner] - s))
    k = int(np.argmax(err))
    bad = {n: round(float(e), 3) for n, e in zip(names, err) if e > POSE_MIRROR_WARN_DEG}
    hip = {n: round(float(np.degrees(s[names.index(n)])), 3) for n in ("left_hip_roll", "right_hip_roll") if n in names}
    return {"max_err_deg": float(err[k]), "worst": names[k], "asymmetric": bool(err[k] > POSE_MIRROR_WARN_DEG),
            "over_threshold_deg": bad, "hip_roll_deg": hip, "threshold_deg": POSE_MIRROR_WARN_DEG,
            "calibration": path.as_posix()}



DEFAULT_POSE_CHOICES_HELP = ("'legacy' (default; sdk motors.DEFAULT_POS, both hip rolls -0.1 rad, NOT mirror-symmetric, "
                             "item 370), 'calibration' (repo data/calibration/dropbear_semantic_calibration.json "
                             "standing_motor_pos) or a semantic calibration JSON path")


def default_pose_calibration_path(choice: str | None = "legacy",
                                  repo_calibration: Path | None = None) -> tuple[Path, str]:
    """``--default-pose`` -> (calibration JSON, source label) without reading any file: the one parser of the choice.

    'legacy' / None -> (repo calibration, "legacy"; the pose is sdk ``motors.DEFAULT_POS``, the calibration is only the
    mirror-check map); 'calibration' -> (repo calibration, "calibration"); anything else -> (``Path(choice)``, "path").
    ``repo_calibration`` None = ``kinematics.semantic.DEFAULT_CALIBRATION``. Used by :func:`resolve_default_pose` and
    by tools/policy_runner.py ``default_pose_calibration`` (item 394), which needs the path before the file is read."""
    if repo_calibration is None:
        from ..kinematics.semantic import DEFAULT_CALIBRATION as repo_calibration
    repo_calibration = Path(repo_calibration)
    if choice in (None, "legacy"):
        return repo_calibration, "legacy"
    if choice == "calibration":
        return repo_calibration, "calibration"
    return Path(choice), "path"


def resolve_default_pose(choice: str | None = "legacy",
                         repo_calibration: Path | None = None) -> tuple[np.ndarray, Path, str]:
    """``--default-pose`` -> (pose, SDK order; calibration it is mirror-checked against; source label).

    'legacy' = sdk ``motors.DEFAULT_POS`` (checked against the repo calibration); 'calibration' = the repo calibration
    ``standing_motor_pos``; anything else = a semantic calibration JSON path (missing/invalid file raises).
    ``repo_calibration`` None = ``kinematics.semantic.DEFAULT_CALIBRATION``. Shared by the low-level example
    (item 377), tools/probe_newton_plant.py (item 393) and tools/policy_runner.py hold mode (item 394)."""
    calib, source = default_pose_calibration_path(choice, repo_calibration)
    if source == "legacy":
        return np.asarray(motors.DEFAULT_POS, dtype=float).copy(), calib, source
    pose = load_standing_pose(calib)
    if not np.all(np.isfinite(pose)):
        raise ValueError(f"standing_motor_pos in {calib} is not finite")
    return pose, calib, source


def default_pose_symmetry(pose, calibration: Path, source: str, tag: str = "[deploy]") -> dict | None:
    """Left/right mirror report of a ``--default-pose`` target (warn only, as the runner's hold target check, item
    376). None = calibration file missing (NOTE printed). ``tag`` prefixes the printed lines."""
    calibration = Path(calibration)
    if not calibration.is_file():
        print(f"{tag} NOTE: default pose mirror check skipped: calibration {calibration} not found", flush=True)
        return None
    rep = pose_mirror_report(pose, calibration)
    rep["default_pose_source"] = source
    if rep["asymmetric"]:
        print(f"{tag} WARNING: default pose ({source}) is not left/right symmetric: max semantic mirror error "
              f"{rep['max_err_deg']:.1f} deg ({rep['worst']}; hip roll {rep['hip_roll_deg']}). The legacy pose rolls "
              f"both hips the same way (item 370); symmetric: --default-pose calibration", flush=True)
    return rep


def default_pose_record(choice: str | None, tag: str = "[deploy]",
                        repo_calibration: Path | None = None) -> tuple[np.ndarray, dict]:
    """Resolve ``--default-pose`` and mirror-check it -> (pose, ``default_pose`` summary block)."""
    pose, calib, source = resolve_default_pose(choice, repo_calibration)
    mirror = default_pose_symmetry(pose, calib, source, tag)
    print(f"{tag} default pose: {source} ({calib.as_posix() if source != 'legacy' else 'sdk motors.DEFAULT_POS'})",
          flush=True)
    return pose, {"choice": choice, "source": source, "calibration": calib.as_posix(), "mirror": mirror,
                  "default_pose_sdk": pose.tolist()}

LOADED_STAND_SCHEMA = "dropbear-loaded-stand-v1"


class LoadedStandCalibrationMismatch(ValueError):
    """A ``dropbear-loaded-stand-v1`` record whose ``calibration_sha256`` is not the sha of the calibration in use."""


def load_loaded_stand_pose(path: Path, calibration_path: Path | None = None) -> np.ndarray:
    """``loaded_standing_motor_pos`` (22, SDK order) from ``dropbear-loaded-stand-v1`` (tools/derive_loaded_stand.py).

    With ``calibration_path`` the record's ``calibration_sha256`` must match that file: a loaded stand derived from
    another calibration puts the knees and ankles at the wrong motor angles.
    """
    import hashlib

    rec = json.loads(Path(path).read_text(encoding="utf-8"))
    if rec.get("schema") != LOADED_STAND_SCHEMA:
        raise ValueError(f"{path}: schema {rec.get('schema')!r}, expected {LOADED_STAND_SCHEMA!r}")
    if calibration_path is not None:
        sha = hashlib.sha256(Path(calibration_path).read_bytes()).hexdigest()
        if sha != rec.get("calibration_sha256"):
            raise LoadedStandCalibrationMismatch(
                f"{path} was derived from calibration {str(rec.get('calibration_sha256'))[:8]}, "
                f"not {calibration_path} ({sha[:8]}); re-run tools/derive_loaded_stand.py")
    pose = np.asarray(rec["loaded_standing_motor_pos"], dtype=float)
    if pose.shape != (motors.NUM_MOTORS,):
        raise ValueError(f"loaded_standing_motor_pos in {path} has shape {pose.shape}")
    return pose


def config_calibration(default_value: Any, base: Path) -> Path | None:
    """The config's ``default_joint_pos: {"calibration": <path>}`` resolved relative to ``base``; else ``None``."""
    if isinstance(default_value, dict) and "calibration" in default_value:
        return (base / default_value["calibration"]).resolve()
    return None


def hold_pose_calibration(default_value: Any, base: Path) -> Path:
    """Calibration a yaml/sidecar ``hold_pose`` loaded stand is checked against (item 378): the config's
    ``default_joint_pos: {"calibration": <path>}`` (relative to the config) if given, else the repo calibration."""
    named = config_calibration(default_value, base)
    if named is not None:
        return named
    from ..kinematics.semantic import DEFAULT_CALIBRATION

    return Path(DEFAULT_CALIBRATION)


def _resolve_hold_pose(value: Any, base: Path, calibration_path: Path | None = None,
                       allow_mismatch: bool = False) -> tuple[np.ndarray | None, dict | None]:
    """YAML / sidecar ``hold_pose``: absent or ``"default"`` -> (None, None); ``{"loaded_stand": <path>}`` -> (that
    pose, check record). The loaded stand's ``calibration_sha256`` must match ``calibration_path``
    (:func:`hold_pose_calibration`; before item 378 it was not checked at all). ``allow_mismatch`` loads a mismatched
    (or unverifiable: calibration file missing) loaded stand with a WARNING instead of refusing."""
    if value is None or value == "default":
        return None, None
    if not (isinstance(value, dict) and "loaded_stand" in value):
        raise ValueError(f"hold_pose: expected 'default' or {{'loaded_stand': <path>}}, got {value!r}")
    path = (base / value["loaded_stand"]).resolve()
    calib = Path(calibration_path) if calibration_path is not None else hold_pose_calibration(None, base)
    check = {"loaded_stand": path.as_posix(), "calibration": calib.as_posix(), "sha_match": True}
    try:
        if not calib.is_file():
            raise LoadedStandCalibrationMismatch(f"hold_pose loaded stand {path}: calibration {calib} not found, "
                                                 f"cannot check its calibration_sha256")
        pose = load_loaded_stand_pose(path, calib)
    except LoadedStandCalibrationMismatch as e:
        if not allow_mismatch:
            raise LoadedStandCalibrationMismatch(f"{e} (hold_pose in the yaml/sidecar; override: "
                                                 f"allow_loaded_stand_mismatch / --allow-loaded-stand-mismatch)") from e
        print(f"[config] WARNING: {e}; loading it anyway (allow_loaded_stand_mismatch)", flush=True)
        pose, check["sha_match"] = load_loaded_stand_pose(path), False
    return pose, check


LOADED_STAND_KEY = "loaded_standing_motor_pos"


def load_motor_pose_json(path: Path, key: str = LOADED_STAND_KEY, calibration_path: Path | None = None,
                         allow_mismatch: bool = False) -> tuple[list[float], dict]:
    """22 motor angles (SDK order) under ``key`` of a JSON, + check record (tools/hw_stand_test.py --motor_pose_json).

    ``key == "loaded_standing_motor_pos"``: the file is a ``dropbear-loaded-stand-v1`` record and its
    ``calibration_sha256`` must match ``calibration_path`` (default: the repo calibration) - item 387, same rule as the
    yaml/sidecar ``hold_pose`` (item 378). Mismatch, missing sha or missing calibration file refuse
    (:class:`LoadedStandCalibrationMismatch`) unless ``allow_mismatch`` (WARNING, ``sha_match`` False). Any other key
    is read as before, unchecked (``checked`` False)."""
    path = Path(path)
    check: dict = {"motor_pose_json": path.as_posix(), "key": key, "checked": False, "calibration": None,
                   "sha_match": None, "allowed_mismatch": False}
    if key != LOADED_STAND_KEY:
        pose = [float(x) for x in json.loads(path.read_text(encoding="utf-8"))[key]]
    else:
        calib = Path(calibration_path) if calibration_path is not None else hold_pose_calibration(None, path.parent)
        check.update(checked=True, calibration=calib.as_posix(), sha_match=True)
        try:
            if not calib.is_file():
                raise LoadedStandCalibrationMismatch(f"{path}: calibration {calib} not found, cannot check its "
                                                     f"calibration_sha256")
            pose = load_loaded_stand_pose(path, calib).tolist()
        except LoadedStandCalibrationMismatch as e:
            if not allow_mismatch:
                raise LoadedStandCalibrationMismatch(f"{e} (--motor_pose_json; override: "
                                                     f"--allow_loaded_stand_mismatch)") from e
            print(f"[hw_stand_test] WARNING: {e}; using it anyway (--allow_loaded_stand_mismatch)", flush=True)
            pose = load_loaded_stand_pose(path).tolist()
            check.update(sha_match=False, allowed_mismatch=True)
    if len(pose) != motors.NUM_MOTORS:
        raise ValueError(f"{path}:{key} has {len(pose)} values, not {motors.NUM_MOTORS}")
    return pose, check


def _resolve_default(value: Any, joint_names: tuple[str, ...], base: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return (policy-order default, SDK-order full default pose)."""
    full = np.asarray(motors.DEFAULT_POS, dtype=float)
    ids = [motors.MOTOR_NAMES.index(j) for j in joint_names]
    if value is None or value == "legacy":
        return full[ids].copy(), full
    if isinstance(value, dict) and "calibration" in value:
        full = load_standing_pose((base / value["calibration"]).resolve())
        return full[ids].copy(), full
    pol = _vec(_csv_or_list(value), len(joint_names), "default_joint_pos")
    full = full.copy()
    full[ids] = pol
    return pol, full


def _fsm_from(d: dict | None) -> FsmCfg:
    fsm = FsmCfg()
    if not d:
        return fsm
    n = motors.NUM_MOTORS
    if "move_to_default_s" in d:
        fsm.move_to_default_s = float(d["move_to_default_s"])
    for key in ("passive_kd", "hold_kp", "hold_kd"):
        if key in d:
            setattr(fsm, key, _vec(d[key], n, f"fsm.{key}"))
    if "bad_orientation_rad" in d:
        fsm.bad_orientation_rad = None if d["bad_orientation_rad"] is None else float(d["bad_orientation_rad"])
    if "imu_gate" in d:
        fsm.imu_gate = bool(d["imu_gate"])
    if "imu_max_age_ms" in d:
        fsm.imu_max_age_s = None if d["imu_max_age_ms"] is None else float(d["imu_max_age_ms"]) * 1e-3
    if "imu_frozen_steps" in d:
        fsm.imu_frozen_steps = int(d["imu_frozen_steps"])
        if fsm.imu_frozen_steps < 0:
            raise ValueError(f"fsm.imu_frozen_steps must be >= 0, got {fsm.imu_frozen_steps}")
    if "state_gate" in d:
        fsm.state_gate = bool(d["state_gate"])
    if "state_max_age_ms" in d:
        fsm.state_max_age_s = None if d["state_max_age_ms"] is None else float(d["state_max_age_ms"]) * 1e-3
    if "state_stale_grace_steps" in d:
        fsm.state_stale_grace_steps = int(d["state_stale_grace_steps"])
        if fsm.state_stale_grace_steps < 0:
            raise ValueError("fsm.state_stale_grace_steps must be >= 0")
    if "motor_mode_gate" in d:
        fsm.motor_mode_gate = bool(d["motor_mode_gate"])
    if "motor_mode_grace_steps" in d:
        fsm.motor_mode_grace_steps = int(d["motor_mode_grace_steps"])
        if fsm.motor_mode_grace_steps < 0:
            raise ValueError("fsm.motor_mode_grace_steps must be >= 0")
    if "arm_lost_gate" in d:
        fsm.arm_lost_gate = bool(d["arm_lost_gate"])
    if "arm_entry_gate" in d:
        fsm.arm_entry_gate = bool(d["arm_entry_gate"])
    if "motor_mode_entry_gate" in d:
        fsm.motor_mode_entry_gate = bool(d["motor_mode_entry_gate"])
    if "rearm_require_arm_nonce" in d:
        fsm.rearm_require_arm_nonce = bool(d["rearm_require_arm_nonce"])
    if "motor_mode_arm_timeout_s" in d:
        v = d["motor_mode_arm_timeout_s"]
        fsm.motor_mode_arm_timeout_s = None if v is None else float(v)
    if d.get("motor_mode_mask") is not None:
        m = d["motor_mode_mask"]
        if isinstance(m, (list, tuple)) and m and isinstance(m[0], str):  # motor names
            bad = [x for x in m if x not in motors.MOTOR_NAMES]
            if bad:
                raise ValueError(f"fsm.motor_mode_mask: unknown motor names {bad}")
            fsm.motor_mode_mask = np.isin(np.asarray(motors.MOTOR_NAMES), m)
        else:
            fsm.motor_mode_mask = _vec(m, n, "fsm.motor_mode_mask").astype(bool)
    if "motor_tau_gate" in d:
        fsm.motor_tau_gate = bool(d["motor_tau_gate"])
    if "motor_tau_max_age_ms" in d:
        fsm.motor_tau_max_age_s = None if d["motor_tau_max_age_ms"] is None else float(d["motor_tau_max_age_ms"]) * 1e-3
    if "motor_tau_max_bad" in d:
        fsm.motor_tau_max_bad = int(d["motor_tau_max_bad"])
        if fsm.motor_tau_max_bad < 0:
            raise ValueError(f"fsm.motor_tau_max_bad must be >= 0, got {fsm.motor_tau_max_bad}")
    if "motor_tau_invalid_steps" in d:
        fsm.motor_tau_invalid_steps = int(d["motor_tau_invalid_steps"])
        if fsm.motor_tau_invalid_steps < 1:
            raise ValueError(f"fsm.motor_tau_invalid_steps must be >= 1, got {fsm.motor_tau_invalid_steps}")
    if "motor_tau_trust_iq" in d:
        fsm.motor_tau_trust_iq = trust_iq_from(d["motor_tau_trust_iq"], d.get("motor_tau_trust_iq_map"))
    if d.get("motor_tau_mask") is not None:
        m = d["motor_tau_mask"]
        if isinstance(m, (list, tuple)) and m and isinstance(m[0], str):
            bad = [x for x in m if x not in motors.MOTOR_NAMES]
            if bad:
                raise ValueError(f"fsm.motor_tau_mask: unknown motor names {bad}")
            fsm.motor_tau_mask = np.isin(np.asarray(motors.MOTOR_NAMES), m)
        else:
            fsm.motor_tau_mask = _vec(m, n, "fsm.motor_tau_mask").astype(bool)
    if "motor_status_gate" in d:
        fsm.motor_status_gate = bool(d["motor_status_gate"])
    if "motor_status_require" in d:
        fsm.motor_status_require = bool(d["motor_status_require"])
    if "motor_status_max_age_ms" in d:
        v = d["motor_status_max_age_ms"]
        fsm.motor_status_max_age_s = None if v is None else float(v) * 1e-3
    if d.get("motor_status_mask") is not None:
        m = d["motor_status_mask"]
        if isinstance(m, (list, tuple)) and m and isinstance(m[0], str):
            bad = [x for x in m if x not in motors.MOTOR_NAMES]
            if bad:
                raise ValueError(f"fsm.motor_status_mask: unknown motor names {bad}")
            fsm.motor_status_mask = np.isin(np.asarray(motors.MOTOR_NAMES), m)
        else:
            fsm.motor_status_mask = _vec(m, n, "fsm.motor_status_mask").astype(bool)
    fsm.check_finite()
    return fsm


def _motion_from(d: dict | None, base: Path) -> MotionCfg | None:
    if not d:
        return None
    file = d.get("file") or d.get("npz") or d.get("motion_file")
    off_p, off_q = d.get("anchor_offset_pos"), d.get("anchor_offset_quat")
    return MotionCfg(
        file=None if file is None else (base / file).resolve(),
        source=d.get("source", "onnx" if file is None else ("csv" if str(file).endswith(".csv") else "npz")),
        anchor_body=d.get("anchor_body") or d.get("anchor_body_name"), fps=d.get("fps"),
        time_start=float(d.get("time_start", 0.0)),
        time_end=None if d.get("time_end") is None else float(d["time_end"]), align=d.get("align", "yaw_xy"),
        anchor_offset_pos=None if off_p is None else tuple(float(v) for v in off_p),
        anchor_offset_quat=None if off_q is None else tuple(float(v) for v in off_q),
        requirements=dict(d.get("requirements") or {}))


def _obs_from_mapping(obs: dict) -> list[ObsTermCfg]:
    """Unitree ``deploy.yaml``: ordered ``{func_name: {params, clip, scale, history_length}}``."""
    terms = []
    for name, spec in (obs or {}).items():
        spec = spec or {}
        clip = spec.get("clip")
        terms.append(ObsTermCfg(name=name, func=spec.get("func", name), scale=spec.get("scale", 1.0) or 1.0,
                                clip=None if clip is None else (float(clip[0]), float(clip[1])),
                                history_length=int(spec.get("history_length", 1) or 1),
                                params=dict(spec.get("params") or {}), dim=spec.get("dim")))
    return terms


def load_deploy_yaml(path: Path, allow_loaded_stand_mismatch: bool = False,
                     strict_kd: bool = False) -> DeployConfig:
    """Parse a unitree_rl_lab-style ``deploy.yaml`` (with optional Dropbear extensions).

    kd (CONTRACTS 6.9, item 510): Unitree ``damping`` is in SDK slot order (sliced by ``motor_ids``); optional
    Dropbear ``kd_field`` / ``kd_sim`` / ``kd_gear_ratio`` are in policy order (matching ``joint_names`` and
    :func:`load_sidecar`). ``cfg.kd`` is always the wire ``kd_field``; ``cfg.kd_sim`` the plant damping. An
    explicit ``kd_field`` above 5 is rejected; legacy ``damping`` above 5 is clamped with
    ``meta["kd_contract"]["clamped"]`` diagnostics, or rejected when ``strict_kd=True``.
    """
    path = Path(path)
    base = path.parent
    d = yaml.safe_load(path.read_text(encoding="utf-8"))
    if "joint_names" in d:
        joint_names = tuple(d["joint_names"])
    elif "joint_ids_map" in d:
        joint_names = tuple(motors.MOTOR_NAMES[int(i)] for i in d["joint_ids_map"])
    else:
        joint_names = motors.MOTOR_NAMES
    embodiment_guard.check_joint_names(joint_names, f"{path}: joint_names")
    if "joint_names" in d and "joint_ids_map" in d:
        by_name = [motors.MOTOR_NAMES.index(j) for j in joint_names]
        if [int(i) for i in d["joint_ids_map"]] != by_name:
            raise embodiment_guard.ForeignEmbodimentError(
                f"{path}: joint_ids_map {list(d['joint_ids_map'])} disagrees with joint_names (by name: {by_name}); "
                f"the ids were written against another motor order")
    embodiment_guard.check_usd_sha256(d.get("usd_sha256"), f"{path}: usd_sha256")
    embodiment_guard.check_motor_contract(d.get("motor_contract"), f"{path}: motor_contract")
    n = len(joint_names)
    motor_ids = [motors.MOTOR_NAMES.index(j) for j in joint_names]
    default_pol, default_full = _resolve_default(d.get("default_joint_pos"), joint_names, base)
    hold_pose, hold_check = _resolve_hold_pose(d.get("hold_pose"), base,
                                               hold_pose_calibration(d.get("default_joint_pos"), base),
                                               allow_loaded_stand_mismatch)
    act = (d.get("actions") or {}).get("JointPositionAction", {}) or {}
    offset = act.get("offset")
    # unitree_rl_lab writes stiffness/damping in *SDK slot order* (export_deploy_cfg.py:
    # ``stiffness[joint_ids_map] = default_joint_stiffness``; deploy C++ ``joint_stiffness; // sdk order``,
    # applied as ``motor_cmd()[i].kp() = joint_stiffness[i]``). Every other per-joint array is in policy order.
    sdk_kp = _vec(d.get("stiffness", motors.DEFAULT_KP), motors.NUM_MOTORS, "stiffness (SDK slot order)")
    from ..sdk.kd_field import parse_kd_block

    kd_src: dict[str, Any] = {k: d[k] for k in ("kd_side", "kd_map", "kd_field_clamped") if k in d}
    for k in ("kd_field", "kd_sim", "kd_gear_ratio"):
        if d.get(k) is not None:
            kd_src[k] = _vec(d[k], n, k)
    if d.get("damping") is not None:
        sdk_kd = _vec(d["damping"], motors.NUM_MOTORS, "damping (SDK slot order)")
        kd_src["damping"] = sdk_kd[motor_ids]
    elif "kd_field" not in kd_src:
        sdk_kd = _vec(motors.DEFAULT_KD, motors.NUM_MOTORS, "damping (SDK slot order)")
        kd_src["damping"] = sdk_kd[motor_ids]
    kd_gains = parse_kd_block(kd_src, joint_names, legacy_key="damping", strict=strict_kd, source_name="deploy.yaml")
    cfg = DeployConfig(
        joint_names=joint_names,
        motor_ids=np.asarray(motor_ids, dtype=np.int64),
        step_dt=float(d.get("step_dt", 0.02)),
        kp=sdk_kp[motor_ids],
        kd=kd_gains.kd_field.copy(),
        kd_sim=kd_gains.kd_sim.copy(), kd_side=kd_gains.kd_side,
        default_joint_pos=default_pol,
        action_scale=_vec(act.get("scale", 0.25), n, "actions.scale"),
        action_offset=default_pol.copy() if offset is None else _vec(offset, n, "actions.offset"),
        action_clip=None if act.get("clip") is None else float(np.max(np.abs(act["clip"]))),
        observations=_obs_from_mapping(d.get("observations")),
        policy_path=None if d.get("policy") is None else (base / d["policy"]).resolve(),
        motion=_motion_from(d.get("motion"), base), fsm=_fsm_from(d.get("fsm")), default_pose_sdk=default_full,
        hold_pose_sdk=hold_pose, source=str(path),
        meta={**({} if hold_check is None else {"hold_pose_check": hold_check}),
              "kd_contract": {"source": kd_gains.source, "kd_side": kd_gains.kd_side,
                              "clamped": [dict(x) for x in kd_gains.diagnostics]}},
        stand_calibration=config_calibration(d.get("default_joint_pos"), base))
    clamp_deploy_motion_mode_gains(cfg)
    cfg.validate()
    return cfg


def load_sidecar(path: Path, onnx_metadata: dict[str, str] | None = None,
                 allow_loaded_stand_mismatch: bool = False, strict_kd: bool = False) -> DeployConfig:
    """Parse a ``dropbear-policy-sidecar-v1`` JSON (see module docstring and CONTRACTS 6.1).

    ``onnx_metadata`` (BeyondMimic ``attach_onnx_metadata`` keys) fills fields the sidecar omits.
    kd (CONTRACTS 6.9): ``cfg.kd`` is the wire ``kd_field``; ``cfg.kd_sim`` the plant damping. An explicit ``kd_field``
    above 5 is rejected; a legacy ``joint_damping`` above 5 is clamped with ``meta["kd_contract"]["clamped"]``
    diagnostics, or rejected when ``strict_kd``.
    """
    path = Path(path)
    base = path.parent
    d = json.loads(path.read_text(encoding="utf-8"))
    if d.get("schema") != SIDECAR_SCHEMA:
        raise ValueError(f"{path}: schema {d.get('schema')!r} != {SIDECAR_SCHEMA!r}")
    meta = {k: _csv_or_list(v) for k, v in (onnx_metadata or {}).items()}
    get = lambda k, alt=None: d.get(k, meta.get(alt or k))  # noqa: E731
    joint_names = tuple(get("joint_names"))
    embodiment_guard.check_joint_names(joint_names, f"{path}: joint_names")
    embodiment_guard.check_usd_sha256(d.get("usd_sha256"), f"{path}: usd_sha256")
    recorded_contract = d.get("motor_contract", (d.get("dropbear_tracking") or {}).get("motor_contract"))
    embodiment_guard.check_motor_contract(recorded_contract, f"{path}: motor_contract")
    n = len(joint_names)
    default_pol, default_full = _resolve_default(get("default_joint_pos"), joint_names, base)
    hold_pose, hold_check = _resolve_hold_pose(d.get("hold_pose"), base,
                                               hold_pose_calibration(get("default_joint_pos"), base),
                                               allow_loaded_stand_mismatch)
    terms = []
    for t in d.get("observations") or [{"name": nm} for nm in meta.get("observation_names", [])]:
        func = t.get("func") or BEYONDMIMIC_ALIASES.get(t["name"], t["name"])
        clip = t.get("clip")
        terms.append(ObsTermCfg(name=t["name"], func=func, scale=t.get("scale", 1.0) or 1.0,
                                clip=None if clip is None else (float(clip[0]), float(clip[1])),
                                history_length=int(t.get("history_length", 1) or 1),
                                params=dict(t.get("params") or {}), dim=t.get("dim")))
    offset = d.get("action_offset")
    from ..sdk.kd_field import parse_kd_block

    kd_src = {k: d[k] for k in ("kd_field", "kd_sim", "kd_side", "kd_gear_ratio", "kd_map", "kd_field_clamped") if k in d}
    if get("joint_damping") is not None:
        kd_src["joint_damping"] = get("joint_damping")
    kd_gains = parse_kd_block(kd_src, joint_names, strict=strict_kd)
    onnx_in = d.get("onnx_inputs") or {}
    motion = dict(d.get("motion") or {})
    if "anchor_body_name" not in motion and meta.get("anchor_body_name"):
        motion["anchor_body_name"] = meta["anchor_body_name"][0] if isinstance(meta["anchor_body_name"], list) \
            else meta["anchor_body_name"]
    cfg = DeployConfig(
        joint_names=joint_names,
        motor_ids=np.asarray([motors.MOTOR_NAMES.index(j) for j in joint_names], dtype=np.int64),
        step_dt=float(d.get("step_dt", 0.02)),
        kp=_vec(get("joint_stiffness"), n, "joint_stiffness"),
        kd=kd_gains.kd_field.copy(),
        kd_sim=kd_gains.kd_sim.copy(), kd_side=kd_gains.kd_side,
        default_joint_pos=default_pol,
        action_scale=_vec(get("action_scale"), n, "action_scale"),
        action_offset=default_pol.copy() if offset is None else _vec(offset, n, "action_offset"),
        action_clip=None if d.get("action_clip") is None else float(d["action_clip"]),
        target_clip=None if d.get("target_clip") is None else np.asarray(d["target_clip"], dtype=float).reshape(-1, 2),
        ankle_roll_bind=d.get("ankle_roll_bind") or None,
        target_interp_steps=int(d.get("target_interp_steps") or 0),
        observations=terms,
        policy_path=None if d.get("policy_onnx") is None else (base / d["policy_onnx"]).resolve(),
        onnx_obs_input=onnx_in.get("obs"), onnx_time_input=onnx_in.get("time_step"),
        motion=_motion_from(motion or None, base), fsm=_fsm_from(d.get("fsm")), default_pose_sdk=default_full,
        hold_pose_sdk=hold_pose, obs_dim=d.get("obs_dim"), source=str(path),
        meta={**{k: d[k] for k in ("task", "usd_sha256", "run_path") if k in d},
              **({} if hold_check is None else {"hold_pose_check": hold_check}),
              "kd_contract": {"source": kd_gains.source, "kd_side": kd_gains.kd_side,
                              "clamped": [dict(x) for x in kd_gains.diagnostics]}},
        stand_calibration=config_calibration(get("default_joint_pos"), base))
    clamp_deploy_motion_mode_gains(cfg)
    cfg.validate()
    return cfg


def hold_config(default_pose_sdk: np.ndarray | None = None, hold_pose_sdk: np.ndarray | None = None) -> DeployConfig:
    """A policy-less configuration for the ``hold`` mode (all 22 motors, motion-mode-safe gains).

    Legacy ``DEFAULT_KD`` knees are 12 (IdealPD); the MIT kd field max is 5, so hold/passive defaults
    are clipped via :func:`clamp_deploy_motion_mode_gains` (notes/46 F1 / item 156).
    """
    full = np.asarray(motors.DEFAULT_POS if default_pose_sdk is None else default_pose_sdk, dtype=float)
    cfg = DeployConfig(joint_names=motors.MOTOR_NAMES, motor_ids=np.arange(motors.NUM_MOTORS), step_dt=0.02,
                       kp=motion_mode_field_kp(), kd=motion_mode_field_kd(),
                       default_joint_pos=full.copy(), action_scale=np.zeros(motors.NUM_MOTORS),
                       action_offset=full.copy(), default_pose_sdk=full, source="builtin:hold",
                       hold_pose_sdk=None if hold_pose_sdk is None else np.asarray(hold_pose_sdk, dtype=float))
    clamp_deploy_motion_mode_gains(cfg)
    cfg.validate()
    return cfg
