"""Pre-training arm-duty screen for reference motion clips (backlog item 50, ISSUES #10/#24/#28c, FINDINGS #7).

The X8 Pro elbow drives a four-bar with |G| = d elbow / d motor = 3.7-5.5, worst (5.3-5.5) at the straight arm, so a
straight arm held raised (forearm horizontal) costs ~1.9 N*m at the joint and up to ~10.5 N*m at the motor: the
X8 Pro's rated (continuous) torque, with no payload. Clips that hold that pose train policies into thermal duty the
hardware cannot sustain. This tool flags them BEFORE training, from the reference alone.

Per clip, per arm motor (shoulder pitch/roll/yaw, elbow, wrist roll), on the serial MJCF surrogate
(``data/robot/dropbear_serial.xml``) with the clip's own root orientation:

* ``static``   quasi-static gravity load: qvel = qacc = 0, tau = g(q), mapped to the motor by J^T (J = d sem / d motor
               from ``SemanticMap``, so the elbow LUT ratio is included). Robust to noisy clip derivatives.
* ``dynamic``  inverse dynamics with the clip's joint + root velocities/accelerations: finite differences of a
               ``--lp-hz`` (6 Hz) zero-phase Gaussian low-pass of the reference (raw 50 Hz differences of a clip that
               reaches a joint stop in one frame give >1000 rad/s^2 and a 280 N*m elbow "demand").
               Arm dofs see no contact force in a tree, so no GRF model is needed for these motors.
               Rotor inertia (item 207) is added per motor in MOTOR space: ``armature(--map motor) * qdd_motor`` with
               qdd_motor from the same low-pass of the clip's motor trajectory. The plant's semantic-joint armature is
               zeroed: ``dropbear_serial.xml`` carries the legacy ``surrogate_actuators`` (DROPBEAR_CFG) values, 0.36x
               the hw value on every arm joint, and even the hw exports hold it at the standing J (the elbow four-bar
               |G| runs 3.7-5.5), so neither is the motor's reflected inertia along a clip. The result records the
               per-motor armature under ``rotor_inertia``.

Both bases run with every MuJoCo constraint disabled (``SCREEN_DISABLE``): the serial MJCF's geoms cannot collide
(conaffinity 0), but its hinge ranges are limit constraints, and ``mj_inverse`` on a reference pose outside a range adds
the stop's soft-constraint reaction to ``qfrc_inverse`` (right arm adducted to RH_pitch = +90 deg, i.e. shoulder roll
+90 vs range [-180, 10] deg: 10.1 kN*m instead of 9.9 N*m gravity). A joint stop is not motor torque. Reference frames
outside an arm joint's MJCF range by more than ``LIMIT_REPORT_TOL_DEG`` are reported per clip instead
(``limit_violation_frames``, ``limit_violation_max_deg``; only when non-zero), not gated.

Metrics (motor side, per motor model of ``--map``): ``peak`` = max |tau| / peak, ``rms`` = whole-clip RMS / rated (the
duty if the clip is looped), ``sus`` = worst sliding ``--window`` s RMS / rated (a held pose inside a longer clip),
``over_s`` = longest run with |tau| > rated, ``over_frac`` = share of frames above rated. A clip shorter than the window
uses its whole-clip RMS for ``sus``.

Severity (``thresholds(ambient_C)``): dynamic ``sus`` >= the max continuous ratio at ``--ambient_C`` warn (the
window's duty, held, reaches the winding trip; 1.09 / 1.02 / 0.93 at 25 / 35 / 45 C, ``dropbear_wbc.robots.thermal``),
>= the ratio that trips in ``SUS_HIGH_TRIP_S`` (17.35 min, the trip time of the old fixed 1.3x from a 25 C soak) from a
soak at ``--ambient_C`` HIGH (1.30 / 1.21 / 1.11 at 25 / 35 / 45 C); ``--ambient_C`` defaults to ``DESIGN_AMBIENT_C``
(45 C, ASSUMED). Before item 363 these were fixed 1.0 / 1.3 x rated (no ambient). Unchanged: dynamic ``peak`` >= 1.0
HIGH (the reference asks for more than the motor's peak: tracking error by construction);
static ``sus`` >= 0.8 warn, >= 1.0 HIGH (gravity-only pose hold; with zero payload the worst X8 Pro elbow pose is
~0.93x rated, so any payload or brace pushes a warned hold over rated). ``--fail-on high|warn`` exits 1 when any clip reaches that level. This is a REFERENCE screen: the
trained policy can brace differently (ISSUES #10), so ``telemetry_issue_scan`` (``thermal`` + ``sustained``) remains the
gate on rollouts.

Payload (``--payload_kg``, default 0 = the bare CAD arm, outputs unchanged): a point mass per hand, rigidly welded to
each wrist-roll link (``PAYLOAD_BODIES``) ``--payload_dist_m`` (default 0.095 m, the 1 kg hand of main's
tools/arm_load_test.py) beyond the wrist-roll joint along that link's centre-of-mass direction (the forearm axis), the
same placement as arm_load_test.py. It is ON TOP of the CAD's 0.65 kg wrist servo bank. Because it is part of the MJCF
model, both bases see it: ``static`` adds its gravity torque, ``dynamic`` adds gravity plus its m*a (the point's linear
acceleration from the clip's joint and root motion; a point has no rotational inertia).

usage: python tools/motion_duty_screen.py <clip.npz | dir | library.json> [...] [--map user_2026_09_25]
       [--window 2.0] [--ambient_C 45] [--payload_kg 0] [--payload_dist_m 0.095] [--md out.md] [--json out.json]
       [--fail-on high]
Needs mujoco (requirements/tests-cpu.txt).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "source") not in sys.path:
    sys.path.insert(0, str(REPO / "source"))

from dropbear_wbc.robots.thermal import (  # noqa: E402,F401  (re-exported)
    DESIGN_AMBIENT_C, SUS_HIGH_REF, SUS_TRIP_DT, ThermalModel, duty_screen_thermal, duty_sus_thresholds,
    sus_high_trip_s,
)

ARM_SUFFIX = ("_yaw", "_pitch", "_roll", "_elbow_joint", "_wrist_roll")
THRESH_FIXED = {"peak": (1.0, 1.0), "static_sus": (0.8, 1.0)}  # instantaneous / gravity-hold: not ambient-scaled
# ``sus`` HIGH keeps the endurance the old fixed 1.3x rated had at room temperature: the trip time of 1.3x held from a
# soak at 25 C under the thermal model (17.35 min); at another ambient HIGH is the ratio with that same trip time.
# SUS_HIGH_REF / SUS_TRIP_DT / sus_high_trip_s / the sus thresholds live in dropbear_wbc.robots.thermal (item 368).
SUS_TRIP_MAX_S = 3600.0  # per-motor sus_trip_s horizon
DEFAULT_WINDOW_S = 2.0
DEFAULT_LP_HZ = 6.0  # zero-phase Gaussian low-pass before differentiating (50 Hz clips hit joint stops in one frame)
J_REFRESH = 5  # frames between motor-Jacobian refreshes (arm LUTs are smooth)
PAYLOAD_BODIES = ("left_wrist_roll_link", "right_wrist_roll_link")  # most distal arm links of the serial MJCF
DEFAULT_PAYLOAD_DIST_M = 0.095  # beyond the wrist-roll joint: the 1 kg hand of tools/arm_load_test.py LOADS
# Shoulder gimbal lock (item 429). The semantic shoulder triple is the YXZ Euler decomposition of the segment
# orientation, singular at roll = +-90 deg: with the measured axes ~4e-5 rad off ideal, pitch and yaw drift from the
# motor angles by ~3e-6 rad^2 / d (d = distance to the lock): 0.01 deg at 1 deg, 1 deg at 0.01 deg, ~90 deg on it. The
# serial MJCF then rotates its intermediate shoulder links (0.34 + 1.2 kg) away from the real motor chain, and the
# finite-difference J = d sem / d motor is unbounded (156 N*m static shoulder roll at the lock vs 9.6 next to it).
# The screen therefore evaluates the plant at the linear (motor-chain) triple near the lock, blended smoothly into the
# exact triple between LOCK_LO_DEG and LOCK_HI_DEG from it; beyond LOCK_HI_DEG nothing changes. Only for groups whose
# exact and linear triples agree to LOCK_LINEAR_TOL rad away from the lock (the shoulders; not the 10 deg-tilted hips).
LOCK_LO_DEG = 1.0
LOCK_HI_DEG = 5.0
LOCK_LINEAR_TOL = 1e-3
# mj_inverse must return the torque the joints need, not joint-stop / contact reactions (item 432): all constraints off.
SCREEN_DISABLE = "mjDSBL_CONSTRAINT"
# Reported range excess must exceed this: box clips sit on the elbow range end to float32 rounding (<= 3e-8 deg) and
# cross the +-180 deg shoulder pitch/yaw ends by Euler wrap (<= 0.014 deg); neither is a pose outside the range.
LIMIT_REPORT_TOL_DEG = 0.05


# ---------------------------------------------------------------- pure numpy helpers (unit-tested without mujoco)
def window_rms_max(x: np.ndarray, n: int) -> np.ndarray:
    """Max over sliding windows of length ``n`` frames of the RMS of ``x`` (T, k) -> (k,). n >= T -> whole RMS."""
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    T = len(x)
    if T == 0:
        return np.full(x.shape[1], np.nan)
    if n >= T or n < 1:
        return np.sqrt((x ** 2).mean(0))
    c = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(x ** 2, axis=0)])
    return np.sqrt(((c[n:] - c[:-n]) / n).max(0))


def gaussian_lp(x: np.ndarray, dt: float, fc_hz: float | None) -> np.ndarray:
    """Zero-phase Gaussian low-pass along axis 0, -3 dB at ``fc_hz`` (sigma = 0.1325 / fc). None/<=0 = passthrough."""
    x = np.asarray(x, dtype=float)
    if not fc_hz or fc_hz <= 0 or len(x) < 3:
        return x
    sig = 0.1325 / fc_hz / dt  # frames
    r = max(1, int(np.ceil(4 * sig)))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sig) ** 2)
    k /= k.sum()
    pad = np.pad(x, [(r, r)] + [(0, 0)] * (x.ndim - 1), mode="edge")
    out = np.empty_like(x)
    flat = pad.reshape(len(pad), -1)
    o = out.reshape(len(x), -1)
    for j in range(flat.shape[1]):
        o[:, j] = np.convolve(flat[:, j], k, mode="valid")
    return out


def longest_run(mask: np.ndarray) -> np.ndarray:
    """Longest run of True along axis 0, (T, k) -> (k,) frames."""
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim == 1:
        mask = mask[:, None]
    out = np.zeros(mask.shape[1], dtype=int)
    for j in range(mask.shape[1]):
        best = cur = 0
        for v in mask[:, j]:
            cur = cur + 1 if v else 0
            best = max(best, cur)
        out[j] = best
    return out


_sus_thresholds = duty_sus_thresholds


def thresholds(ambient_C: float = DESIGN_AMBIENT_C) -> dict:
    """Severity thresholds at ``ambient_C``: ``sus`` from the thermal model, ``peak`` / ``static_sus`` fixed."""
    return {"sus": _sus_thresholds(float(ambient_C)), **THRESH_FIXED}


def severity(metric: str, value: float, thresh: dict | None = None) -> str:
    warn, high = (thresh or thresholds())[metric]
    if not np.isfinite(value):
        return ""
    if value >= high:
        return "HIGH"
    return "warn" if value >= warn else ""


def duty_metrics(tau: np.ndarray, dt: float, rated: np.ndarray, peak: np.ndarray, window_s: float) -> dict:
    """Per-motor duty metrics of a (T, k) motor-torque series."""
    a = np.abs(np.asarray(tau, dtype=float))
    over = a > rated[None, :]
    n = max(1, int(round(window_s / dt)))
    return {
        "peak": a.max(0) / peak,
        "rms": np.sqrt((a ** 2).mean(0)) / rated,
        "sus": window_rms_max(a, n) / rated,
        "over_s": longest_run(over) * dt,
        "over_frac": over.mean(0),
        "window_covered": len(a) > n,
    }


# ---------------------------------------------------------------- clip loading
def clip_paths(args: list[str]) -> list[Path]:
    out: list[Path] = []
    for a in args:
        p = Path(a)
        if p.suffix == ".json":
            lib = json.loads(p.read_text(encoding="utf-8"))
            for c in lib.get("clips", []):
                q = Path(c["npz"])
                q = q if q.is_absolute() else (p.parent / q)
                out.append(q.resolve())
        elif p.is_dir():
            out.extend(sorted(p.rglob("*.npz")))
        else:
            out.append(p)
    seen, uniq = set(), []
    for p in out:
        if p not in seen:
            seen.add(p)
            uniq.append(p)
    return uniq


def load_clip(path: Path) -> dict:
    z = np.load(path, allow_pickle=True)
    need = ("fps", "motor_target", "motor_names", "body_pos_w", "body_quat_w")
    miss = [k for k in need if k not in z.files]
    if miss:
        raise KeyError(f"{path.name}: missing {miss}")
    body = [str(b) for b in z["body_names"]] if "body_names" in z.files else []
    if body and body[0] != "world":
        raise ValueError(f"{path.name}: body 0 is {body[0]!r}, expected the USD 'world' (= MJCF pelvis) root")
    out = {
        "name": path.stem, "path": str(path), "fps": float(z["fps"]),
        "qm": np.asarray(z["motor_target"], dtype=float),
        "motor_names": [str(n) for n in z["motor_names"]],
        "root_pos": np.asarray(z["body_pos_w"][:, 0], dtype=float),
        "root_quat": np.asarray(z["body_quat_w"][:, 0], dtype=float),  # wxyz
    }
    for k in ("body_lin_vel_w", "body_ang_vel_w"):
        if k in z.files:
            out[k] = np.asarray(z[k][:, 0], dtype=float)
    return out


# ---------------------------------------------------------------- plant
def _linear_matches_exact(g, n: int = 200, seed: int = 0) -> bool:
    """True when a serial3 group's linear triple equals its exact Euler triple to LOCK_LINEAR_TOL rad at random
    motor poses >= LOCK_HI_DEG from the lock (near-ideal axes in the Euler order), i.e. near the lock the linear
    triple is the same mechanism."""
    rng = np.random.default_rng(seed)
    m = rng.uniform(-1.5, 1.5, (n, 22))
    lin = g.linear(m)
    keep = np.degrees(np.arcsin(np.minimum(1.0, np.abs(np.cos(lin[:, 1]))))) >= LOCK_HI_DEG
    return bool(keep.any()) and float(np.abs(g.fwd(m[keep]) - lin[keep]).max()) < LOCK_LINEAR_TOL


class ArmDutyPlant:
    def __init__(self, xml: Path | None = None, calib: Path | None = None, payload_kg: float = 0.0,
                 payload_dist_m: float = DEFAULT_PAYLOAD_DIST_M):
        import mujoco

        from dropbear_wbc.kinematics.semantic import MOTOR_NAMES, SEMANTIC_NAMES, SemanticMap

        self.mj = mujoco
        xml_path = str(xml or REPO / "data/robot/dropbear_serial.xml")
        payload_kg = float(payload_kg)
        if not np.isfinite(payload_kg) or payload_kg < 0.0:
            raise ValueError(f"payload_kg must be >= 0, got {payload_kg}")
        self.payload_kg = payload_kg
        self.payload_dist_m = float(payload_dist_m)
        self.payload_points: dict[str, list[float]] = {}
        if payload_kg > 0.0:
            # point mass welded to each wrist-roll link (no joint), placed like tools/arm_load_test.py: dist beyond the
            # wrist-roll joint (the link origin) along the link's CoM direction. Inside the model, so mj_inverse sees
            # its gravity (static) and its gravity + m*a (dynamic).
            spec = mujoco.MjSpec.from_file(xml_path)
            for b in PAYLOAD_BODIES:
                body = spec.body(b)
                if body is None:
                    raise ValueError(f"payload body {b!r} not in {xml_path}")
                u = np.asarray(body.ipos, dtype=float)
                pos = self.payload_dist_m * u / np.linalg.norm(u)
                pl = body.add_body(name=f"{b}_payload", pos=pos.tolist())
                pl.mass = payload_kg
                pl.ipos = [0.0, 0.0, 0.0]  # MjSpec otherwise leaves ipos = pos (CoM 2x too far out)
                pl.iquat = [1.0, 0.0, 0.0, 0.0]
                pl.inertia = [0.0, 0.0, 0.0]
                pl.explicitinertial = True
                self.payload_points[b] = [float(x) for x in pos]
            self.m = spec.compile()
        else:
            self.m = mujoco.MjModel.from_xml_path(xml_path)
        self.m.opt.disableflags |= int(getattr(mujoco.mjtDisableBit, SCREEN_DISABLE))
        # item 207: rigid-body plant only. Rotor inertia enters per motor in motor space (screen_torques
        # ``rotor_armature``), never as the MJCF's semantic-joint armature (legacy surrogate values in
        # dropbear_serial.xml, stand-J values in the hw exports). Kept for audits as ``plant_armature``.
        self.xml_path = xml_path
        self.plant_armature = self.m.dof_armature.copy()
        self.m.dof_armature[:] = 0.0
        self.d = mujoco.MjData(self.m)
        self.sm = SemanticMap(json.loads(Path(calib or REPO / "data/calibration/dropbear_semantic_calibration.json")
                                         .read_text(encoding="utf-8")))
        self.motor_names = list(MOTOR_NAMES)
        self.sem_names = list(SEMANTIC_NAMES)
        self.arm_motors = [i for i, n in enumerate(self.motor_names)
                           if n.startswith(("LH_", "RH_")) and n.endswith(ARM_SUFFIX)]
        self.sem_qadr = np.array([self.m.jnt_qposadr[self.m.joint(n).id] for n in self.sem_names])
        self.sem_dadr = np.array([self.m.jnt_dofadr[self.m.joint(n).id] for n in self.sem_names])
        # Clip body 0 is the USD 'world' body; in the MJCF it is the site ``usd_world`` on the pelvis (offset ~1.1 m,
        # same orientation). Convert clip root poses to the pelvis free joint through it.
        sid = self.m.site("usd_world").id
        if not np.allclose(self.m.site_quat[sid], [1.0, 0.0, 0.0, 0.0], atol=1e-6):
            raise ValueError("usd_world site is rotated in the pelvis frame; root conversion assumes identity")
        self.root_site_off = self.m.site_pos[sid].copy()
        arm_pos = set(self.arm_motors)
        # limited semantic joints moved by an arm motor (the dofs whose stop reaction used to leak into the screen)
        arm_sem = sorted({i for i, n in enumerate(self.sem_names) if n.startswith(("left_", "right_"))
                          and any(k in n for k in ("shoulder", "elbow", "wrist"))})
        self.limit_sem = [i for i in arm_sem if self.m.jnt_limited[self.m.joint(self.sem_names[i]).id]]
        self.limit_range = np.array([self.m.jnt_range[self.m.joint(self.sem_names[i]).id] for i in self.limit_sem])
        self.lock_groups = [g for g in self.sm._serial if all(j in arm_pos for j in g.chain)
                            and _linear_matches_exact(g)]
        # lut1d arm motors (elbows): J is differenced inside the table grid (the table is flat outside it -> J = 0)
        from dropbear_wbc.kinematics.semantic import _Lut1d
        self.lut_grid = {obj.m: (float(obj.mg[0]), float(obj.mg[-1])) for _, obj in self.sm._single
                         if isinstance(obj, _Lut1d) and obj.m in arm_pos}

    def to_sem(self, qm: np.ndarray) -> np.ndarray:
        s = self.sm.motor_to_semantic(qm, clip=False)
        return np.asarray(s[0] if isinstance(s, tuple) else s, dtype=float)

    def lock_weight(self, qm: np.ndarray) -> np.ndarray:
        """Per lock group: weight of the exact Euler triple (1 beyond LOCK_HI_DEG from the lock, 0 within
        LOCK_LO_DEG, C1 smoothstep between), from the linear roll so it is itself smooth in the motors."""
        w = []
        for g in self.lock_groups:
            d = np.degrees(np.arcsin(min(1.0, abs(float(np.cos(g.linear(qm)[1]))))))
            x = min(1.0, max(0.0, (d - LOCK_LO_DEG) / (LOCK_HI_DEG - LOCK_LO_DEG)))
            w.append(x * x * (3.0 - 2.0 * x))
        return np.array(w)

    def to_sem_screen(self, qm: np.ndarray) -> np.ndarray:
        """Semantic pose the screen evaluates: :meth:`to_sem`, except the shoulder triples near the gimbal lock,
        which blend into the linear motor-chain triple (see LOCK_LO_DEG)."""
        s = self.to_sem(qm)
        for g, w in zip(self.lock_groups, self.lock_weight(qm)):
            if w < 1.0:
                lin = g.linear(qm)
                s[g.sem] = lin + w * (s[g.sem] - lin)
        return s

    def jac_arm(self, qm: np.ndarray, h: float = 1e-4) -> np.ndarray:
        """J[:, j] = d sem / d motor_j of :meth:`to_sem_screen` for the arm motors only, (n_sem, n_arm). lut1d motors
        outside their table grid take the end-segment slope."""
        J = np.zeros((len(self.sem_names), len(self.arm_motors)))
        for c, j in enumerate(self.arm_motors):
            a = qm.copy()
            if j in self.lut_grid:
                lo, hi = self.lut_grid[j]
                a[j] = min(max(a[j], lo + h), hi - h)
            b = a.copy()
            a[j] += h; b[j] -= h
            J[:, c] = (self.to_sem_screen(a) - self.to_sem_screen(b)) / (2 * h)
        return J

    def limit_excess(self, qs: np.ndarray) -> np.ndarray:
        """(T, n_limit) [rad] by which each limited arm semantic joint is outside its MJCF range (0 inside)."""
        x = np.atleast_2d(qs)[:, self.limit_sem]
        lo, hi = self.limit_range[:, 0], self.limit_range[:, 1]
        return np.maximum(lo - x, 0.0) + np.maximum(x - hi, 0.0)

    def _set(self, root_pos, root_quat, qs, qd_s=None, root_v=None, root_w_local=None):
        d = self.d
        d.qpos[:] = 0.0
        qn = root_quat / np.linalg.norm(root_quat)
        R = np.zeros(9)
        self.mj.mju_quat2Mat(R, qn)
        d.qpos[0:3] = root_pos - R.reshape(3, 3) @ self.root_site_off
        d.qpos[3:7] = qn
        d.qpos[self.sem_qadr] = qs
        d.qvel[:] = 0.0
        if qd_s is not None:
            d.qvel[self.sem_dadr] = qd_s
        if root_v is not None:
            d.qvel[0:3] = root_v
        if root_w_local is not None:
            d.qvel[3:6] = root_w_local

    def screen_torques(self, clip: dict, dynamic: bool = True, lp_hz: float | None = DEFAULT_LP_HZ,
                       rotor_armature: np.ndarray | None = None) -> dict:
        """(T, n_arm) motor torques: static gravity and (optionally) dynamic inverse dynamics.

        ``rotor_armature`` (n_arm,) [kg*m^2]: reflected rotor inertia of each arm motor (``MotorModel.armature``,
        rotor x ratio^2); the dynamic basis adds ``rotor_armature * qdd_motor`` (item 207). None = rigid body only
        (the plant carries no armature). Returned as ``dynamic_rotor`` when given."""
        mj, m, d = self.mj, self.m, self.d
        names = clip["motor_names"]
        if names != self.motor_names:
            idx = [names.index(n) for n in self.motor_names]
            qm_all = clip["qm"][:, idx]
        else:
            qm_all = clip["qm"]
        T, dt = len(qm_all), 1.0 / clip["fps"]
        qs = np.stack([self.to_sem_screen(q) for q in qm_all])
        n_blend = int(sum(bool((self.lock_weight(q) < 1.0).any()) for q in qm_all))
        lut_out = {j: int(((qm_all[:, j] < lo) | (qm_all[:, j] > hi)).sum()) for j, (lo, hi) in self.lut_grid.items()}
        qsf = gaussian_lp(qs, dt, lp_hz)
        qd = np.gradient(qsf, dt, axis=0) if T > 2 else np.zeros_like(qs)
        qdd = np.gradient(gaussian_lp(qd, dt, lp_hz), dt, axis=0) if T > 2 else np.zeros_like(qs)
        v = clip.get("body_lin_vel_w")
        if v is None:
            v = np.gradient(gaussian_lp(clip["root_pos"], dt, lp_hz), dt, axis=0) if T > 2 else np.zeros((T, 3))
        v = gaussian_lp(v, dt, lp_hz)
        a_lin = np.gradient(v, dt, axis=0) if T > 2 else np.zeros((T, 3))
        w_world = clip.get("body_ang_vel_w")
        if w_world is None:
            w_world = np.zeros((T, 3))
        w_world = gaussian_lp(w_world, dt, lp_hz)
        a_ang = np.gradient(w_world, dt, axis=0) if T > 2 else np.zeros((T, 3))
        arm_d = self.sem_dadr  # all semantic dofs; the motor map picks the arm part
        tau_r = None
        if dynamic and rotor_armature is not None:
            ra = np.asarray(rotor_armature, dtype=float)
            if ra.shape != (len(self.arm_motors),) or not np.all(np.isfinite(ra)) or np.any(ra < 0.0):
                raise ValueError(f"rotor_armature must be {len(self.arm_motors)} finite values >= 0, got {ra!r}")
            qm_arm = gaussian_lp(qm_all[:, self.arm_motors], dt, lp_hz)
            qd_m = np.gradient(qm_arm, dt, axis=0) if T > 2 else np.zeros_like(qm_arm)
            qdd_m = np.gradient(gaussian_lp(qd_m, dt, lp_hz), dt, axis=0) if T > 2 else np.zeros_like(qm_arm)
            tau_r = qdd_m * ra
        tau_s = np.zeros((T, len(self.arm_motors)))
        tau_d = np.zeros_like(tau_s)
        J = None
        R = np.zeros(9)
        for i in range(T):
            if J is None or i % J_REFRESH == 0:
                J = self.jac_arm(qm_all[i])
            self._set(clip["root_pos"][i], clip["root_quat"][i], qs[i])
            d.qacc[:] = 0.0
            mj.mj_inverse(m, d)
            tau_s[i] = J.T @ d.qfrc_inverse[arm_d]
            if dynamic:
                mj.mju_quat2Mat(R, d.qpos[3:7] / np.linalg.norm(d.qpos[3:7]))
                Rm = R.reshape(3, 3)
                self._set(clip["root_pos"][i], clip["root_quat"][i], qsf[i], qd[i], v[i], Rm.T @ w_world[i])
                d.qacc[:] = 0.0
                d.qacc[0:3] = a_lin[i]
                d.qacc[3:6] = Rm.T @ a_ang[i]
                d.qacc[self.sem_dadr] = qdd[i]
                mj.mj_inverse(m, d)
                tau_d[i] = J.T @ d.qfrc_inverse[arm_d]
        ex = self.limit_excess(qs)
        if dynamic:
            ex = np.maximum(ex, self.limit_excess(qsf))
        ex = np.where(ex > np.deg2rad(LIMIT_REPORT_TOL_DEG), ex, 0.0)
        out = {"dt": dt, "static": tau_s, "qs": qs, "lock_blend_frames": n_blend,
               "lut_out_of_grid_frames": {self.motor_names[j]: n for j, n in lut_out.items() if n},
               "limit_violation_frames": {self.sem_names[s]: int((ex[:, k] > 0).sum())
                                          for k, s in enumerate(self.limit_sem) if (ex[:, k] > 0).any()},
               "limit_violation_max_deg": {self.sem_names[s]: float(np.degrees(ex[:, k].max()))
                                           for k, s in enumerate(self.limit_sem) if (ex[:, k] > 0).any()}}
        if dynamic:
            if tau_r is not None:
                tau_d = tau_d + tau_r
                out["dynamic_rotor"] = tau_r
            out["dynamic"] = tau_d
        return out

    def fk_check(self, clip: dict, z_path: Path, frames: int = 5) -> dict:
        """Max |MJCF ``usd_<body>`` site - clip body_pos_w| [m] per tracked body over a few frames (validates the
        root-orientation convention and the semantic map on this clip)."""
        mj, m, d = self.mj, self.m, self.d
        z = np.load(z_path, allow_pickle=True)
        body = [str(b) for b in z["body_names"]]
        sites = [(m.site(k).name, m.site(k).name[4:]) for k in range(m.nsite) if m.site(k).name.startswith("usd_")]
        worst = {b: 0.0 for _, b in sites if b in body}
        for i in np.linspace(0, len(clip["qm"]) - 1, frames).astype(int):
            self._set(clip["root_pos"][i], clip["root_quat"][i], self.to_sem(clip["qm"][i]))
            mj.mj_kinematics(m, d)
            for site, b in sites:
                if b in worst:
                    e = float(np.linalg.norm(d.site_xpos[m.site(site).id] - z["body_pos_w"][i, body.index(b)]))
                    worst[b] = max(worst[b], e)
        return worst


def screen(paths: list[Path], map_name: str = "user_2026_09_25", window_s: float = DEFAULT_WINDOW_S,
           dynamic: bool = True, plant: ArmDutyPlant | None = None, lp_hz: float | None = DEFAULT_LP_HZ,
           ambient_C: float = DESIGN_AMBIENT_C, payload_kg: float | None = None,
           payload_dist_m: float = DEFAULT_PAYLOAD_DIST_M) -> dict:
    """``payload_kg`` None = whatever ``plant`` carries (0 for a new plant); a value must match a given plant's."""
    from dropbear_wbc.robots.hw_motor_specs import JOINT_MOTOR_MAPS, MOTOR_MODELS

    tm = ThermalModel(ambient_C)
    thresh = thresholds(ambient_C)
    if plant is None:
        plant = ArmDutyPlant(payload_kg=payload_kg or 0.0, payload_dist_m=payload_dist_m)
    elif payload_kg is not None and (float(payload_kg) != plant.payload_kg
                                     or (plant.payload_kg > 0 and float(payload_dist_m) != plant.payload_dist_m)):
        raise ValueError(f"payload {payload_kg} kg @ {payload_dist_m} m != the plant's {plant.payload_kg} kg @ "
                         f"{plant.payload_dist_m} m")
    pkg = float(getattr(plant, "payload_kg", 0.0))
    mmap = JOINT_MOTOR_MAPS[map_name]
    arm = [plant.motor_names[j] for j in plant.arm_motors]
    models = [MOTOR_MODELS[mmap[n]] for n in arm]
    rated = np.array([mm.rated_torque for mm in models])
    peak = np.array([mm.peak_torque for mm in models])
    rotor = np.array([mm.armature for mm in models])  # reflected rotor inertia, motor space (item 207)
    clips, errors = [], []
    for p in paths:
        try:
            c = load_clip(p)
            t = plant.screen_torques(c, dynamic=dynamic, lp_hz=lp_hz, rotor_armature=rotor if dynamic else None)
        except (OSError, KeyError, ValueError) as e:
            errors.append({"clip": str(p), "error": str(e)})
            continue
        rec = {"clip": c["name"], "path": c["path"], "frames": len(c["qm"]), "seconds": len(c["qm"]) * t["dt"],
               "motors": {}, "findings": []}
        # keys only when used, so clips away from the shoulder lock / inside the elbow LUT keep their old output
        if t.get("lock_blend_frames"):
            rec["lock_blend_frames"] = t["lock_blend_frames"]
        if t.get("lut_out_of_grid_frames"):
            rec["lut_out_of_grid_frames"] = t["lut_out_of_grid_frames"]
        if t.get("limit_violation_frames"):  # reference outside an arm joint's MJCF range (not gated; item 432)
            rec["limit_violation_frames"] = t["limit_violation_frames"]
            rec["limit_violation_max_deg"] = t["limit_violation_max_deg"]
        for kind in ("static", "dynamic"):
            if kind not in t:
                continue
            mt = duty_metrics(t[kind], t["dt"], rated, peak, window_s)
            for k, n in enumerate(arm):
                r = rec["motors"].setdefault(n, {"model": models[k].name, "rated": rated[k], "peak": peak[k]})
                r[kind] = {key: (float(val[k]) if isinstance(val, np.ndarray) else bool(val)) for key, val in mt.items()}
        gate_kind = "dynamic" if dynamic else "static"
        for n, r in rec["motors"].items():
            g = r[gate_kind]
            for metric in ("sus", "peak"):
                sev = severity(metric, g[metric], thresh)
                if sev:
                    rec["findings"].append({"motor": n, "metric": metric, "value": round(g[metric], 3),
                                            "severity": sev, "basis": gate_kind})
            # thermal: the worst window held from a soak at ambient (inf below the continuous ratio: never trips) and
            # the steady winding temperature of the looped clip
            sus_trip = (tm.time_to_trip(g["sus"], dt=SUS_TRIP_DT, t_max=SUS_TRIP_MAX_S, interpolate=True)
                        if g["sus"] >= thresh["sus"][0] else float("inf"))
            tw_ss = float(tm.steady_winding_C(g["rms"]))
            # None: no trip within SUS_TRIP_MAX_S / thermal runaway
            r["thermal"] = {"basis": gate_kind, "sus_trip_s": sus_trip if np.isfinite(sus_trip) else None,
                            "rms_steady_winding_C": tw_ss if np.isfinite(tw_ss) else None}
            sev = severity("static_sus", r["static"]["sus"], thresh)  # gravity-only pose hold (straight arm raised)
            if sev:
                rec["findings"].append({"motor": n, "metric": "static_sus", "value": round(r["static"]["sus"], 3),
                                        "severity": sev, "basis": "static"})
        sevs = {f["severity"] for f in rec["findings"]}
        rec["worst"] = "HIGH" if "HIGH" in sevs else ("warn" if "warn" in sevs else "ok")
        clips.append(rec)
    thermal = duty_screen_thermal(ambient_C)
    res = {"schema": "dropbear-motion-duty-screen-v2", "map": map_name, "window_s": window_s, "lp_hz": lp_hz,
           "basis": "dynamic" if dynamic else "static", "payload_kg": pkg, "ambient_C": float(ambient_C),
           "thresh": thresh, "thermal": thermal, "clips": clips, "errors": errors}
    if dynamic:  # item 207: where the dynamic basis takes rotor inertia from
        res["rotor_inertia"] = {"basis": "motor_space", "armature_kgm2": {n: float(a) for n, a in zip(arm, rotor)},
                                "plant_armature": "zeroed (dropbear_serial.xml legacy surrogate values not used)"}
    if pkg > 0.0:  # extra keys only with a payload: payload-0 output stays byte-identical to before item 426
        res["payload"] = {"kg_per_hand": pkg, "dist_m": plant.payload_dist_m, "points_body": plant.payload_points,
                          "note": "point mass per hand on top of the CAD 0.65 kg wrist servo bank; static = its "
                                  "gravity, dynamic = gravity + m*a"}
    return res


def _payload_label(res: dict) -> str:
    pkg = float(res.get("payload_kg", 0.0))
    if pkg <= 0.0:
        return "payload 0 kg"
    return f"payload {pkg:g} kg per hand at {res['payload']['dist_m']:g} m past the wrist-roll joint"


def to_markdown(res: dict) -> str:
    sw, sh = res["thresh"]["sus"]
    L = [f"# Arm duty screen (map {res['map']}, window {res['window_s']} s, basis {res['basis']}, {_payload_label(res)})", "",
         f"Ambient {res['ambient_C']:g} C (thermal constants ASSUMED): sus warn >= {sw:.3f}x rated (max continuous), "
         f"HIGH >= {sh:.3f}x rated (trips in {res['thermal']['sus_high_trip_s'] / 60:.2f} min from a soak).", "",
         f"Dynamic = inverse dynamics on a {res.get('lp_hz')} Hz zero-phase low-passed reference; static = gravity only. "
         "Columns are motor-side ratios: sus = worst-window RMS / rated, rms = whole-clip RMS / rated, peak = max / peak.",
         "", "| clip | s | worst | elbow L dyn sus / rms / peak | elbow R dyn sus / rms / peak | elbow L/R static sus | other findings |",
         "|---|---|---|---|---|---|---|"]
    b = res["basis"]
    for c in sorted(res["clips"], key=lambda c: -max(c["motors"][n][b]["sus"] for n in c["motors"])):
        def el(n):
            r = c["motors"][n][b]
            return f"{r['sus']:.2f} / {r['rms']:.2f} / {r['peak']:.2f}"
        other = ", ".join(f"{f['motor']} {f['metric']} {f['value']:.2f} {f['severity']}" for f in c["findings"]
                          if "elbow" not in f["motor"])
        st = " / ".join(f"{c['motors'][n]['static']['sus']:.2f}" for n in ("LH_elbow_joint", "RH_elbow_joint"))
        L.append(f"| {c['clip']} | {c['seconds']:.1f} | {c['worst']} | {el('LH_elbow_joint')} | {el('RH_elbow_joint')} | "
                 f"{st} | {other or '-'} |")
    for e in res["errors"]:
        L.append(f"\nERROR {e['clip']}: {e['error']}")
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("inputs", nargs="+", help="clip .npz, directory of clips, or a library manifest .json")
    ap.add_argument("--map", default="user_2026_09_25")
    ap.add_argument("--window", type=float, default=DEFAULT_WINDOW_S, help="sustained-RMS window [s]")
    ap.add_argument("--ambient_C", type=float, default=DESIGN_AMBIENT_C,
                    help=f"ambient / enclosure temperature for the sus thresholds [C] "
                         f"(default {DESIGN_AMBIENT_C:g}, ASSUMED)")
    ap.add_argument("--static-only", action="store_true", help="gravity only (skip finite-difference dynamics)")
    ap.add_argument("--lp-hz", type=float, default=DEFAULT_LP_HZ, help="reference low-pass before differentiating; 0 = raw")
    ap.add_argument("--payload_kg", type=float, default=0.0,
                    help="point mass per hand at each wrist-roll link [kg] (default 0 = bare CAD arm)")
    ap.add_argument("--payload_dist_m", type=float, default=DEFAULT_PAYLOAD_DIST_M,
                    help=f"payload distance beyond the wrist-roll joint along the forearm [m] "
                         f"(default {DEFAULT_PAYLOAD_DIST_M:g}, arm_load_test.py's hand)")
    ap.add_argument("--md"); ap.add_argument("--json")
    ap.add_argument("--fail-on", choices=("high", "warn"), default=None)
    a = ap.parse_args(argv)
    res = screen(clip_paths(a.inputs), a.map, a.window, dynamic=not a.static_only, lp_hz=a.lp_hz,
                 ambient_C=a.ambient_C, payload_kg=a.payload_kg, payload_dist_m=a.payload_dist_m)
    md = to_markdown(res)
    print(md)
    if a.md:
        Path(a.md).write_text(md, encoding="utf-8")
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1), encoding="utf-8")
    worst = {c["worst"] for c in res["clips"]}
    if res["errors"]:
        return 2
    if a.fail_on == "high" and "HIGH" in worst:
        return 1
    if a.fail_on == "warn" and worst & {"HIGH", "warn"}:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
