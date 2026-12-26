"""Pose-dependent semantic limits and motor-space torque enforcement for DERIVED serial models (item 206).

Why: dropbear_serial_hw_*.{xml,urdf,json} map motor limits through the constant Jacobian J = dm/ds at
standing_semantic_pos. Away from the stand pose:

* Four-bar closed loops (knees, elbows): |J(q)| varies by 1.43-1.61x across the valid ROM (e.g.
  left_knee |J| drops from 0.558 at stand to 0.463 at deep flexion, so a constant stand-J surrogate
  over-allows torque by +20.5% in a squat and under-allows torque / over-allows speed near full extension).
* Parallel-linkage ankles (pitch, roll): two calf motors drive two semantic DOFs through a pose-dependent
  2x2 Jacobian J(q_p, q_r) whose column L1 norms vary by 1.8-2.3x even inside the +-8 deg roll bind.
  Worse, an independent [-effort_p, +effort_p] x [-effort_r, +effort_r] box allows corners where both pitch
  and roll simultaneously claim 100% of both calf motors (~2x the true feasible parallelogram area).

This module provides:

1. ClosedLoop1DLut -- pose-dependent J(q), effort_peak(q), effort_rated(q), effort_saturation(q),
   velocity(q), armature(q), and torque-speed envelope for each four-bar joint.
2. Ankle2DLut -- 2D J(q_p, q_r) LUT on the calibration inverse ankle grid, exact feasible torque
   parallelogram, and motor-space torque clipping (tau_m = J^{-T} tau_sem, clip per motor, J^T tau_m).
3. SerialMotorLimitEnforcer -- fast, vectorized 22-DOF motor-space torque-speed enforcer for MuJoCo,
   mjlab, SONIC, or Newton serial-MJCF simulation loops, plus JSON export/import (SCHEMA).

Motor space (hw_motor_specs) remains the source of truth; virtual work tau_sem . dq == tau_m . dm holds
by construction.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..robots import hw_motor_specs as hw
from .semantic import DEFAULT_CALIBRATION, MOTOR_NAMES, SEMANTIC_NAMES

SCHEMA = "dropbear-pose-limits-v1"
CLOSED_LOOP_1D_JOINTS = ("left_knee", "right_knee", "left_elbow", "right_elbow")
CLOSED_LOOP_2D_ANKLES = (
    ("left", "left_ankle_pitch", "left_ankle_roll"),
    ("right", "right_ankle_pitch", "right_ankle_roll"),
)
_MODES = ("envelope", "peak", "rated")
_DET_EPS = 1e-9


def _motor_limit(
    dq_m: np.ndarray,
    peak: float | np.ndarray,
    rated: float | np.ndarray,
    sat: float | np.ndarray,
    no_load: float | np.ndarray,
    mode: str,
) -> np.ndarray:
    """Motor-space torque limit [N*m] at motor speed dq_m [rad/s]."""
    if mode == "peak":
        return np.broadcast_to(np.asarray(peak, dtype=np.float64), np.shape(dq_m)).copy()
    if mode == "rated":
        return np.broadcast_to(np.asarray(rated, dtype=np.float64), np.shape(dq_m)).copy()
    if mode == "envelope":
        line = sat * (1.0 - np.abs(dq_m) / no_load)
        return np.maximum(0.0, np.minimum(peak, line))
    raise ValueError(f"unknown limit mode {mode!r}; expected one of {_MODES}")


@dataclass(frozen=True)
class ClosedLoop1DLut:
    """Pose-dependent 1D closed-loop surrogate LUT (knee or elbow four-bar)."""

    joint: str
    motor: str
    motor_model: str
    q_grid: np.ndarray
    jacobian: np.ndarray
    effort_peak: np.ndarray
    effort_rated: np.ndarray
    effort_saturation: np.ndarray
    velocity: np.ndarray
    armature: np.ndarray
    motor_peak_torque: float
    motor_rated_torque: float
    motor_saturation_effort: float
    motor_no_load_speed: float
    motor_armature: float

    @classmethod
    def from_calibration(
        cls,
        joint: str,
        cal: dict[str, Any],
        map_name: str = "user_2026_09_25",
    ) -> "ClosedLoop1DLut":
        d = cal["dofs"][joint]
        if d.get("type") != "lut1d":
            raise ValueError(f"{joint!r} is not a lut1d closed-loop joint (got {d.get('type')!r})")
        motor = d["motors"][0]
        model_name = hw.JOINT_MOTOR_MAPS[map_name][motor]
        spec = hw.MOTOR_MODELS[model_name]

        m_grid = np.asarray(d["motor_grid"], dtype=np.float64)
        s_vals = np.asarray(d["semantic_values"], dtype=np.float64)
        order = np.argsort(s_vals)
        q_grid = np.ascontiguousarray(s_vals[order])
        m_sorted = np.ascontiguousarray(m_grid[order])
        if np.any(np.diff(q_grid) <= 0.0):
            raise ValueError(f"{joint!r}: semantic_values must be strictly monotonic")

        jac = np.gradient(m_sorted, q_grid)
        abs_j = np.abs(jac)
        if np.any(abs_j <= _DET_EPS):
            raise ValueError(f"{joint!r}: degenerate zero Jacobian in calibration table")

        return cls(
            joint=joint,
            motor=motor,
            motor_model=model_name,
            q_grid=q_grid,
            jacobian=jac,
            effort_peak=abs_j * spec.peak_torque,
            effort_rated=abs_j * spec.rated_torque,
            effort_saturation=abs_j * spec.saturation_effort,
            velocity=spec.no_load_speed / abs_j,
            armature=(jac ** 2) * spec.armature,
            motor_peak_torque=float(spec.peak_torque),
            motor_rated_torque=float(spec.rated_torque),
            motor_saturation_effort=float(spec.saturation_effort),
            motor_no_load_speed=float(spec.no_load_speed),
            motor_armature=float(spec.armature),
        )

    def jacobian_at(self, q: float | np.ndarray) -> np.ndarray:
        """Signed J(q) = dm/dq (clamped to valid calibration bounds)."""
        return np.asarray(np.interp(q, self.q_grid, self.jacobian), dtype=np.float64)

    def limits_at(self, q: float | np.ndarray) -> dict[str, np.ndarray]:
        """Pose-dependent scalar limits at semantic angle q [rad]."""
        j = self.jacobian_at(q)
        abs_j = np.abs(j)
        return {
            "jacobian": j,
            "effort_peak": abs_j * self.motor_peak_torque,
            "effort_rated": abs_j * self.motor_rated_torque,
            "effort_saturation": abs_j * self.motor_saturation_effort,
            "velocity": self.motor_no_load_speed / abs_j,
            "armature": (j ** 2) * self.motor_armature,
        }

    def envelope_effort(
        self,
        q: float | np.ndarray,
        dq: float | np.ndarray = 0.0,
        mode: str = "envelope",
    ) -> np.ndarray:
        """Exact semantic torque limit [N*m] at pose q [rad] and speed dq [rad/s]."""
        j = self.jacobian_at(q)
        dq_m = j * np.asarray(dq, dtype=np.float64)
        tau_m_lim = _motor_limit(
            dq_m,
            self.motor_peak_torque,
            self.motor_rated_torque,
            self.motor_saturation_effort,
            self.motor_no_load_speed,
            mode,
        )
        return np.abs(j) * tau_m_lim

    def clip_semantic_torque(
        self,
        q: float | np.ndarray,
        tau_sem: float | np.ndarray,
        dq: float | np.ndarray = 0.0,
        mode: str = "envelope",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Enforce motor-space torque limit on a 1D four-bar joint.

        Returns (tau_sem_clipped, tau_m_req, tau_m_clipped, clipped_mask).
        """
        j = self.jacobian_at(q)
        tau_s = np.asarray(tau_sem, dtype=np.float64)
        dq_s = np.asarray(dq, dtype=np.float64)
        dq_m = j * dq_s
        tau_m_req = tau_s / j
        tau_m_lim = _motor_limit(
            dq_m,
            self.motor_peak_torque,
            self.motor_rated_torque,
            self.motor_saturation_effort,
            self.motor_no_load_speed,
            mode,
        )
        tau_m_clipped = np.clip(tau_m_req, -tau_m_lim, tau_m_lim)
        clipped = np.abs(tau_m_req) > tau_m_lim + 1e-12
        tau_sem_out = j * tau_m_clipped
        return tau_sem_out, tau_m_req, tau_m_clipped, clipped

    def stand_comparison(self, q_stand: float) -> dict[str, float]:
        """Quantify constant stand-J error across the full calibrated ROM."""
        j_stand = float(self.jacobian_at(q_stand))
        abs_stand = abs(j_stand)
        abs_min = float(np.min(np.abs(self.jacobian)))
        abs_max = float(np.max(np.abs(self.jacobian)))
        ep_stand = abs_stand * self.motor_peak_torque
        ep_min = abs_min * self.motor_peak_torque
        ep_max = abs_max * self.motor_peak_torque
        return {
            "q_stand_rad": float(q_stand),
            "j_stand": j_stand,
            "abs_j_min": abs_min,
            "abs_j_max": abs_max,
            "j_ratio_max_min": abs_max / abs_min,
            "effort_peak_stand_nm": ep_stand,
            "effort_peak_min_nm": ep_min,
            "effort_peak_max_nm": ep_max,
            "stand_over_allows_pct": (ep_stand / ep_min - 1.0) * 100.0,
            "stand_under_allows_pct": (1.0 - ep_stand / ep_max) * 100.0,
            "velocity_stand_rad_s": self.motor_no_load_speed / abs_stand,
            "velocity_min_rad_s": self.motor_no_load_speed / abs_max,
            "velocity_max_rad_s": self.motor_no_load_speed / abs_min,
            "armature_ratio_max_min": (abs_max / abs_min) ** 2,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "joint": self.joint,
            "motor": self.motor,
            "motor_model": self.motor_model,
            "q_grid": self.q_grid.tolist(),
            "jacobian": self.jacobian.tolist(),
            "effort_peak": self.effort_peak.tolist(),
            "effort_rated": self.effort_rated.tolist(),
            "effort_saturation": self.effort_saturation.tolist(),
            "velocity": self.velocity.tolist(),
            "armature": self.armature.tolist(),
            "motor_peak_torque": self.motor_peak_torque,
            "motor_rated_torque": self.motor_rated_torque,
            "motor_saturation_effort": self.motor_saturation_effort,
            "motor_no_load_speed": self.motor_no_load_speed,
            "motor_armature": self.motor_armature,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ClosedLoop1DLut":
        return cls(
            joint=str(d["joint"]),
            motor=str(d["motor"]),
            motor_model=str(d["motor_model"]),
            q_grid=np.asarray(d["q_grid"], dtype=np.float64),
            jacobian=np.asarray(d["jacobian"], dtype=np.float64),
            effort_peak=np.asarray(d["effort_peak"], dtype=np.float64),
            effort_rated=np.asarray(d["effort_rated"], dtype=np.float64),
            effort_saturation=np.asarray(d["effort_saturation"], dtype=np.float64),
            velocity=np.asarray(d["velocity"], dtype=np.float64),
            armature=np.asarray(d["armature"], dtype=np.float64),
            motor_peak_torque=float(d["motor_peak_torque"]),
            motor_rated_torque=float(d["motor_rated_torque"]),
            motor_saturation_effort=float(d["motor_saturation_effort"]),
            motor_no_load_speed=float(d["motor_no_load_speed"]),
            motor_armature=float(d["motor_armature"]),
        )


def _finite_diff_2d_valid(arr: np.ndarray, valid: np.ndarray, dp: float, dr: float) -> tuple[np.ndarray, np.ndarray]:
    """Central / one-sided finite differences of arr[p, r] restricted to valid cells."""
    np_, nr = arr.shape
    d_dp = np.full((np_, nr), np.nan, dtype=np.float64)
    d_dr = np.full((np_, nr), np.nan, dtype=np.float64)
    for i in range(np_):
        for j in range(nr):
            if not valid[i, j]:
                continue
            has_pm = i > 0 and valid[i - 1, j]
            has_pp = i + 1 < np_ and valid[i + 1, j]
            if has_pm and has_pp:
                d_dp[i, j] = (arr[i + 1, j] - arr[i - 1, j]) / (2.0 * dp)
            elif has_pp:
                d_dp[i, j] = (arr[i + 1, j] - arr[i, j]) / dp
            elif has_pm:
                d_dp[i, j] = (arr[i, j] - arr[i - 1, j]) / dp

            has_rm = j > 0 and valid[i, j - 1]
            has_rp = j + 1 < nr and valid[i, j + 1]
            if has_rm and has_rp:
                d_dr[i, j] = (arr[i, j + 1] - arr[i, j - 1]) / (2.0 * dr)
            elif has_rp:
                d_dr[i, j] = (arr[i, j + 1] - arr[i, j]) / dr
            elif has_rm:
                d_dr[i, j] = (arr[i, j] - arr[i, j - 1]) / dr
    return d_dp, d_dr


def _fill_nearest_valid(j_mat: np.ndarray, valid_j: np.ndarray) -> np.ndarray:
    """Fill invalid cells with nearest valid cell (Euclidean index distance) so bilinear lookup never NaNs."""
    out = j_mat.copy()
    v_idx = np.argwhere(valid_j)
    if v_idx.size == 0:
        raise ValueError("ankle inverse grid has no valid Jacobian cells")
    inv_idx = np.argwhere(~valid_j)
    if inv_idx.size == 0:
        return out
    diff = inv_idx[:, None, :] - v_idx[None, :, :]
    nearest = np.argmin(np.sum(diff * diff, axis=-1), axis=1)
    src = v_idx[nearest]
    out[inv_idx[:, 0], inv_idx[:, 1]] = j_mat[src[:, 0], src[:, 1]]
    return out


@dataclass(frozen=True)
class Ankle2DLut:
    """2D parallel-linkage ankle Jacobian LUT and exact motor-space torque enforcer."""

    side: str
    pitch_joint: str
    roll_joint: str
    motors: tuple[str, str]
    motor_models: tuple[str, str]
    pitch_grid: np.ndarray
    roll_grid: np.ndarray
    valid: np.ndarray
    j_mat: np.ndarray  # (Np, Nr, 2, 2): rows = (motor_a, motor_b), cols = (pitch, roll)
    motor_peak_torque: tuple[float, float]
    motor_rated_torque: tuple[float, float]
    motor_saturation_effort: tuple[float, float]
    motor_no_load_speed: tuple[float, float]
    motor_armature: tuple[float, float]

    @classmethod
    def from_calibration(
        cls,
        side: str,
        cal: dict[str, Any],
        map_name: str = "user_2026_09_25",
    ) -> "Ankle2DLut":
        ap = cal["ankle_pairs"][side]
        inv = ap["inverse"]
        motors = (str(ap["motors"][0]), str(ap["motors"][1]))
        mm = hw.JOINT_MOTOR_MAPS[map_name]
        models = (mm[motors[0]], mm[motors[1]])
        specs = (hw.MOTOR_MODELS[models[0]], hw.MOTOR_MODELS[models[1]])

        p_grid = np.asarray(inv["pitch_grid"], dtype=np.float64)
        r_grid = np.asarray(inv["roll_grid"], dtype=np.float64)
        a_arr = np.asarray([[np.nan if x is None else float(x) for x in row] for row in inv["a"]], dtype=np.float64)
        b_arr = np.asarray([[np.nan if x is None else float(x) for x in row] for row in inv["b"]], dtype=np.float64)
        valid = np.asarray(inv["valid"], dtype=bool) & np.isfinite(a_arr) & np.isfinite(b_arr)

        dp = float(p_grid[1] - p_grid[0])
        dr = float(r_grid[1] - r_grid[0])
        da_dp, da_dr = _finite_diff_2d_valid(a_arr, valid, dp, dr)
        db_dp, db_dr = _finite_diff_2d_valid(b_arr, valid, dp, dr)

        raw_j = np.stack(
            [
                np.stack([da_dp, da_dr], axis=-1),
                np.stack([db_dp, db_dr], axis=-1),
            ],
            axis=-2,
        )
        valid_j = valid & np.all(np.isfinite(raw_j), axis=(-2, -1))
        filled_j = _fill_nearest_valid(raw_j, valid_j)

        return cls(
            side=side,
            pitch_joint=f"{side}_ankle_pitch",
            roll_joint=f"{side}_ankle_roll",
            motors=motors,
            motor_models=models,
            pitch_grid=p_grid,
            roll_grid=r_grid,
            valid=valid_j,
            j_mat=filled_j,
            motor_peak_torque=(float(specs[0].peak_torque), float(specs[1].peak_torque)),
            motor_rated_torque=(float(specs[0].rated_torque), float(specs[1].rated_torque)),
            motor_saturation_effort=(float(specs[0].saturation_effort), float(specs[1].saturation_effort)),
            motor_no_load_speed=(float(specs[0].no_load_speed), float(specs[1].no_load_speed)),
            motor_armature=(float(specs[0].armature), float(specs[1].armature)),
        )

    def _cell_coords(self, q_pitch: np.ndarray, q_roll: np.ndarray):
        p = np.clip(np.asarray(q_pitch, dtype=np.float64), self.pitch_grid[0], self.pitch_grid[-1])
        r = np.clip(np.asarray(q_roll, dtype=np.float64), self.roll_grid[0], self.roll_grid[-1])
        p, r = np.broadcast_arrays(p, r)
        np_, nr = len(self.pitch_grid), len(self.roll_grid)
        fp = (p - self.pitch_grid[0]) / (self.pitch_grid[-1] - self.pitch_grid[0]) * (np_ - 1)
        fr = (r - self.roll_grid[0]) / (self.roll_grid[-1] - self.roll_grid[0]) * (nr - 1)
        ip = np.clip(np.floor(fp).astype(np.intp), 0, np_ - 2)
        ir = np.clip(np.floor(fr).astype(np.intp), 0, nr - 2)
        wp = fp - ip
        wr = fr - ir
        return ip, ir, wp, wr

    def is_valid(self, q_pitch: float | np.ndarray, q_roll: float | np.ndarray) -> np.ndarray:
        """True where (q_pitch, q_roll) lies inside a fully valid calibration grid cell."""
        p = np.asarray(q_pitch, dtype=np.float64)
        r = np.asarray(q_roll, dtype=np.float64)
        in_box = (
            (p >= self.pitch_grid[0]) & (p <= self.pitch_grid[-1]) &
            (r >= self.roll_grid[0]) & (r <= self.roll_grid[-1])
        )
        ip, ir, _, _ = self._cell_coords(p, r)
        corners = (
            self.valid[ip, ir] & self.valid[ip + 1, ir] &
            self.valid[ip, ir + 1] & self.valid[ip + 1, ir + 1]
        )
        return in_box & corners

    def jacobian_at(self, q_pitch: float | np.ndarray, q_roll: float | np.ndarray) -> np.ndarray:
        """Bilinearly interpolated 2x2 Jacobian J(q_p, q_r) with shape (..., 2, 2)."""
        ip, ir, wp, wr = self._cell_coords(np.asarray(q_pitch, float), np.asarray(q_roll, float))
        w00 = ((1.0 - wp) * (1.0 - wr))[..., None, None]
        w10 = (wp * (1.0 - wr))[..., None, None]
        w01 = ((1.0 - wp) * wr)[..., None, None]
        w11 = (wp * wr)[..., None, None]
        return (
            w00 * self.j_mat[ip, ir]
            + w10 * self.j_mat[ip + 1, ir]
            + w01 * self.j_mat[ip, ir + 1]
            + w11 * self.j_mat[ip + 1, ir + 1]
        )

    def motor_velocity(
        self,
        q_pitch: float | np.ndarray,
        q_roll: float | np.ndarray,
        dq_pitch: float | np.ndarray,
        dq_roll: float | np.ndarray,
    ) -> np.ndarray:
        """Motor velocities (dm_a, dm_b) = J(q) @ (dq_p, dq_r) with shape (..., 2)."""
        j = self.jacobian_at(q_pitch, q_roll)
        dq = np.stack(np.broadcast_arrays(np.asarray(dq_pitch, float), np.asarray(dq_roll, float)), axis=-1)
        return np.einsum("...ij,...j->...i", j, dq)

    def clip_semantic_torque(
        self,
        q_pitch: float | np.ndarray,
        q_roll: float | np.ndarray,
        tau_pitch: float | np.ndarray,
        tau_roll: float | np.ndarray,
        dq_pitch: float | np.ndarray = 0.0,
        dq_roll: float | np.ndarray = 0.0,
        mode: str = "envelope",
        preserve_direction: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Enforce coupled 2-motor torque limits on (tau_pitch, tau_roll).

        Maps tau_m = J(q)^{-T} tau_sem, clips each calf motor to its datasheet limit at dq_m = J(q) dq,
        and maps back tau_sem_out = J(q)^T tau_m_clipped.

        Returns (tau_pitch_out, tau_roll_out, tau_m_req, tau_m_clipped, clipped_mask).
        """
        qp, qr, tp, tr, dqp, dqr = np.broadcast_arrays(
            np.asarray(q_pitch, float),
            np.asarray(q_roll, float),
            np.asarray(tau_pitch, float),
            np.asarray(tau_roll, float),
            np.asarray(dq_pitch, float),
            np.asarray(dq_roll, float),
        )
        j = self.jacobian_at(qp, qr)
        dq_s = np.stack([dqp, dqr], axis=-1)
        dq_m = np.einsum("...ij,...j->...i", j, dq_s)

        j00, j01 = j[..., 0, 0], j[..., 0, 1]
        j10, j11 = j[..., 1, 0], j[..., 1, 1]
        det = j00 * j11 - j01 * j10
        safe_det = np.where(np.abs(det) < _DET_EPS, np.where(det >= 0.0, _DET_EPS, -_DET_EPS), det)
        tm_a = (j11 * tp - j10 * tr) / safe_det
        tm_b = (-j01 * tp + j00 * tr) / safe_det
        tau_m_req = np.stack([tm_a, tm_b], axis=-1)

        peak = np.asarray(self.motor_peak_torque, dtype=np.float64)
        rated = np.asarray(self.motor_rated_torque, dtype=np.float64)
        sat = np.asarray(self.motor_saturation_effort, dtype=np.float64)
        nl = np.asarray(self.motor_no_load_speed, dtype=np.float64)
        tau_m_lim = _motor_limit(dq_m, peak, rated, sat, nl, mode)

        if preserve_direction:
            ratio = np.where(
                tau_m_lim > 0.0,
                np.abs(tau_m_req) / np.maximum(tau_m_lim, 1e-12),
                np.where(np.abs(tau_m_req) > 0.0, np.inf, 0.0),
            )
            max_ratio = np.max(ratio, axis=-1, keepdims=True)
            scale = np.where(max_ratio > 1.0, 1.0 / max_ratio, 1.0)
            tau_m_clipped = np.where(tau_m_lim > 0.0, tau_m_req * scale, 0.0)
        else:
            tau_m_clipped = np.clip(tau_m_req, -tau_m_lim, tau_m_lim)

        clipped = np.any(np.abs(tau_m_req) > tau_m_lim + 1e-12, axis=-1)
        tau_sem_out = np.einsum("...ji,...j->...i", j, tau_m_clipped)
        return tau_sem_out[..., 0], tau_sem_out[..., 1], tau_m_req, tau_m_clipped, clipped

    def feasible_polygon(
        self,
        q_pitch: float,
        q_roll: float,
        dq_pitch: float = 0.0,
        dq_roll: float = 0.0,
        mode: str = "envelope",
    ) -> dict[str, Any]:
        """Exact feasible semantic torque parallelogram J^T [-tau_a, tau_a] x [-tau_b, tau_b]."""
        j = self.jacobian_at(q_pitch, q_roll)
        dq_m = j @ np.array([dq_pitch, dq_roll], dtype=np.float64)
        lim = _motor_limit(
            dq_m,
            np.asarray(self.motor_peak_torque, float),
            np.asarray(self.motor_rated_torque, float),
            np.asarray(self.motor_saturation_effort, float),
            np.asarray(self.motor_no_load_speed, float),
            mode,
        )
        corners_m = np.array([
            [+lim[0], +lim[1]],
            [-lim[0], +lim[1]],
            [-lim[0], -lim[1]],
            [+lim[0], -lim[1]],
        ], dtype=np.float64)
        verts = (j.T @ corners_m.T).T
        ang = np.arctan2(verts[:, 1], verts[:, 0])
        verts = verts[np.argsort(ang)]
        box_p = float(np.sum(np.abs(j[:, 0]) * lim))
        box_r = float(np.sum(np.abs(j[:, 1]) * lim))
        poly_area = float(4.0 * abs(np.linalg.det(j)) * lim[0] * lim[1])
        box_area = float(4.0 * box_p * box_r)
        return {
            "vertices": verts,
            "box_pitch_nm": box_p,
            "box_roll_nm": box_r,
            "parallelogram_area": poly_area,
            "box_area": box_area,
            "box_to_parallelogram_area_ratio": (box_area / poly_area) if poly_area > 0.0 else float("inf"),
            "det_j": float(np.linalg.det(j)),
            "motor_limits_nm": lim,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "side": self.side,
            "pitch_joint": self.pitch_joint,
            "roll_joint": self.roll_joint,
            "motors": list(self.motors),
            "motor_models": list(self.motor_models),
            "pitch_grid": self.pitch_grid.tolist(),
            "roll_grid": self.roll_grid.tolist(),
            "valid": self.valid.tolist(),
            "j_mat": self.j_mat.tolist(),
            "motor_peak_torque": list(self.motor_peak_torque),
            "motor_rated_torque": list(self.motor_rated_torque),
            "motor_saturation_effort": list(self.motor_saturation_effort),
            "motor_no_load_speed": list(self.motor_no_load_speed),
            "motor_armature": list(self.motor_armature),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Ankle2DLut":
        return cls(
            side=str(d["side"]),
            pitch_joint=str(d["pitch_joint"]),
            roll_joint=str(d["roll_joint"]),
            motors=(str(d["motors"][0]), str(d["motors"][1])),
            motor_models=(str(d["motor_models"][0]), str(d["motor_models"][1])),
            pitch_grid=np.asarray(d["pitch_grid"], dtype=np.float64),
            roll_grid=np.asarray(d["roll_grid"], dtype=np.float64),
            valid=np.asarray(d["valid"], dtype=bool),
            j_mat=np.asarray(d["j_mat"], dtype=np.float64),
            motor_peak_torque=(float(d["motor_peak_torque"][0]), float(d["motor_peak_torque"][1])),
            motor_rated_torque=(float(d["motor_rated_torque"][0]), float(d["motor_rated_torque"][1])),
            motor_saturation_effort=(float(d["motor_saturation_effort"][0]), float(d["motor_saturation_effort"][1])),
            motor_no_load_speed=(float(d["motor_no_load_speed"][0]), float(d["motor_no_load_speed"][1])),
            motor_armature=(float(d["motor_armature"][0]), float(d["motor_armature"][1])),
        )


@dataclass(frozen=True)
class EnforceResult:
    """Output of SerialMotorLimitEnforcer.enforce."""

    tau_sem: np.ndarray
    motor_tau_req: np.ndarray
    motor_tau_clipped: np.ndarray
    clipped_joints: np.ndarray
    clipped_motors: np.ndarray


def _direct_motor_for_semantic(cal: dict[str, Any]) -> dict[str, str]:
    """Map each non-closed-loop semantic joint (serial3 / linear) to its 1:1 motor name."""
    out: dict[str, str] = {}
    for jn, d in cal["dofs"].items():
        if d.get("type") == "linear":
            out[jn] = str(d["motors"][0])
    for g in cal["serial_groups"].values():
        for jn, mn in zip(g["semantic"], g["role_motors"]):
            out[str(jn)] = str(mn)
    return out


class SerialMotorLimitEnforcer:
    """Fast vectorized motor-space torque-speed enforcer for 22-DOF serial-model sims.

    Enforces exact pose-dependent motor limits on all 4 four-bar joints (knees, elbows), both coupled 2-DOF
    parallel ankles, and all 14 direct-drive serial joints (hips, shoulders, wrists). Works on any joint ordering
    (default SEMANTIC_NAMES; pass MuJoCo hinge names to match MjData.ctrl directly).
    """

    def __init__(
        self,
        map_name: str = "user_2026_09_25",
        calibration: str | Path = DEFAULT_CALIBRATION,
        joint_names: tuple[str, ...] | list[str] = SEMANTIC_NAMES,
    ):
        cal_path = Path(calibration)
        cal = json.loads(cal_path.read_text(encoding="utf-8"))
        self.map_name = map_name
        self.calibration_sha256 = hashlib.sha256(cal_path.read_bytes()).hexdigest()
        self.joint_names = tuple(joint_names)
        self.joint_index = {jn: i for i, jn in enumerate(self.joint_names)}
        self.motor_index = {mn: i for i, mn in enumerate(MOTOR_NAMES)}

        self.lut1d: dict[str, ClosedLoop1DLut] = {
            jn: ClosedLoop1DLut.from_calibration(jn, cal, map_name)
            for jn in CLOSED_LOOP_1D_JOINTS
        }
        self.lut2d: dict[str, Ankle2DLut] = {
            side: Ankle2DLut.from_calibration(side, cal, map_name)
            for side, _, _ in CLOSED_LOOP_2D_ANKLES
        }

        direct_map = _direct_motor_for_semantic(cal)
        mm = hw.JOINT_MOTOR_MAPS[map_name]
        direct_j_idx: list[int] = []
        direct_m_idx: list[int] = []
        d_pk, d_rt, d_sat, d_nl = [], [], [], []
        for jn, mn in direct_map.items():
            if jn not in self.joint_index:
                continue
            spec = hw.MOTOR_MODELS[mm[mn]]
            direct_j_idx.append(self.joint_index[jn])
            direct_m_idx.append(self.motor_index[mn])
            d_pk.append(spec.peak_torque)
            d_rt.append(spec.rated_torque)
            d_sat.append(spec.saturation_effort)
            d_nl.append(spec.no_load_speed)
        self._direct_j = np.asarray(direct_j_idx, dtype=np.intp)
        self._direct_m = np.asarray(direct_m_idx, dtype=np.intp)
        self._direct_pk = np.asarray(d_pk, dtype=np.float64)
        self._direct_rt = np.asarray(d_rt, dtype=np.float64)
        self._direct_sat = np.asarray(d_sat, dtype=np.float64)
        self._direct_nl = np.asarray(d_nl, dtype=np.float64)

        self._loop1d_entries = [
            (self.joint_index[jn], self.motor_index[lut.motor], lut)
            for jn, lut in self.lut1d.items()
            if jn in self.joint_index
        ]
        self._ankle_entries = [
            (
                self.joint_index[lut.pitch_joint],
                self.joint_index[lut.roll_joint],
                self.motor_index[lut.motors[0]],
                self.motor_index[lut.motors[1]],
                lut,
            )
            for lut in self.lut2d.values()
            if lut.pitch_joint in self.joint_index and lut.roll_joint in self.joint_index
        ]

    def enforce(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        tau_sem: np.ndarray,
        mode: str = "envelope",
        preserve_ankle_direction: bool = False,
    ) -> EnforceResult:
        """Enforce motor-space torque limits for q, dq, tau_sem of shape (..., N_joints)."""
        q_arr = np.asarray(q, dtype=np.float64)
        dq_arr = np.asarray(dq, dtype=np.float64)
        tau_arr = np.asarray(tau_sem, dtype=np.float64)
        n_j = len(self.joint_names)
        if q_arr.shape[-1] != n_j or dq_arr.shape[-1] != n_j or tau_arr.shape[-1] != n_j:
            raise ValueError(f"expected trailing dimension {n_j}, got {q_arr.shape}, {dq_arr.shape}, {tau_arr.shape}")

        batch_shape = np.broadcast_shapes(q_arr.shape[:-1], dq_arr.shape[:-1], tau_arr.shape[:-1])
        q_b = np.broadcast_to(q_arr, batch_shape + (n_j,))
        dq_b = np.broadcast_to(dq_arr, batch_shape + (n_j,))
        tau_b = np.broadcast_to(tau_arr, batch_shape + (n_j,))

        tau_out = tau_b.copy()
        motor_req = np.zeros(batch_shape + (len(MOTOR_NAMES),), dtype=np.float64)
        motor_clip = np.zeros_like(motor_req)
        clipped_j = np.zeros(batch_shape + (n_j,), dtype=bool)
        clipped_m = np.zeros(batch_shape + (len(MOTOR_NAMES),), dtype=bool)

        if self._direct_j.size:
            req_d = tau_b[..., self._direct_j]
            dq_d = dq_b[..., self._direct_j]
            lim_d = _motor_limit(dq_d, self._direct_pk, self._direct_rt, self._direct_sat, self._direct_nl, mode)
            clp_d = np.clip(req_d, -lim_d, lim_d)
            flg_d = np.abs(req_d) > lim_d + 1e-12
            tau_out[..., self._direct_j] = clp_d
            motor_req[..., self._direct_m] = req_d
            motor_clip[..., self._direct_m] = clp_d
            clipped_j[..., self._direct_j] = flg_d
            clipped_m[..., self._direct_m] = flg_d

        for j_idx, m_idx, lut in self._loop1d_entries:
            t_out, tm_req, tm_clp, flg = lut.clip_semantic_torque(
                q_b[..., j_idx], tau_b[..., j_idx], dq_b[..., j_idx], mode=mode
            )
            tau_out[..., j_idx] = t_out
            motor_req[..., m_idx] = tm_req
            motor_clip[..., m_idx] = tm_clp
            clipped_j[..., j_idx] = flg
            clipped_m[..., m_idx] = flg

        for jp, jr, ma, mb, lut in self._ankle_entries:
            tp_out, tr_out, tm_req, tm_clp, flg = lut.clip_semantic_torque(
                q_b[..., jp], q_b[..., jr],
                tau_b[..., jp], tau_b[..., jr],
                dq_b[..., jp], dq_b[..., jr],
                mode=mode,
                preserve_direction=preserve_ankle_direction,
            )
            tau_out[..., jp] = tp_out
            tau_out[..., jr] = tr_out
            motor_req[..., ma] = tm_req[..., 0]
            motor_req[..., mb] = tm_req[..., 1]
            motor_clip[..., ma] = tm_clp[..., 0]
            motor_clip[..., mb] = tm_clp[..., 1]
            clipped_j[..., jp] = flg
            clipped_j[..., jr] = flg
            clipped_m[..., ma] = np.abs(tm_req[..., 0] - tm_clp[..., 0]) > 1e-12
            clipped_m[..., mb] = np.abs(tm_req[..., 1] - tm_clp[..., 1]) > 1e-12

        return EnforceResult(
            tau_sem=tau_out,
            motor_tau_req=motor_req,
            motor_tau_clipped=motor_clip,
            clipped_joints=clipped_j,
            clipped_motors=clipped_m,
        )


def export_pose_limits(
    map_name: str = "user_2026_09_25",
    calibration: str | Path = DEFAULT_CALIBRATION,
) -> dict[str, Any]:
    """Build a JSON-serializable pose-dependent limit LUT bundle for all closed-loop joints."""
    cal_path = Path(calibration)
    cal = json.loads(cal_path.read_text(encoding="utf-8"))
    cal_sha = hashlib.sha256(cal_path.read_bytes()).hexdigest()
    stand = np.asarray(cal["standing_semantic_pos"], dtype=np.float64)
    sem_idx = {jn: i for i, jn in enumerate(cal["semantic_names"])}

    lut1d = {jn: ClosedLoop1DLut.from_calibration(jn, cal, map_name) for jn in CLOSED_LOOP_1D_JOINTS}
    lut2d = {side: Ankle2DLut.from_calibration(side, cal, map_name) for side, _, _ in CLOSED_LOOP_2D_ANKLES}

    summary_1d = {jn: lut.stand_comparison(float(stand[sem_idx[jn]])) for jn, lut in lut1d.items()}
    summary_2d = {}
    for side, p_jn, r_jn in CLOSED_LOOP_2D_ANKLES:
        lut = lut2d[side]
        qp0, qr0 = float(stand[sem_idx[p_jn]]), float(stand[sem_idx[r_jn]])
        poly0 = lut.feasible_polygon(qp0, qr0, mode="peak")
        v = lut.valid
        sp = np.abs(lut.j_mat[..., 0, 0]) + np.abs(lut.j_mat[..., 1, 0])
        sr = np.abs(lut.j_mat[..., 0, 1]) + np.abs(lut.j_mat[..., 1, 1])
        summary_2d[side] = {
            "q_stand_pitch_rad": qp0,
            "q_stand_roll_rad": qr0,
            "stand_box_to_parallelogram_area_ratio": poly0["box_to_parallelogram_area_ratio"],
            "valid_cells": int(v.sum()),
            "total_cells": int(v.size),
            "sum_abs_j_pitch_min": float(sp[v].min()),
            "sum_abs_j_pitch_max": float(sp[v].max()),
            "sum_abs_j_roll_min": float(sr[v].min()),
            "sum_abs_j_roll_max": float(sr[v].max()),
        }

    return {
        "schema": SCHEMA,
        "map": map_name,
        "calibration_sha256": cal_sha,
        "lut1d": {jn: lut.to_dict() for jn, lut in lut1d.items()},
        "lut2d": {side: lut.to_dict() for side, lut in lut2d.items()},
        "summary": {"lut1d": summary_1d, "lut2d": summary_2d},
    }
