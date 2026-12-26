"""Pose-dependent semantic limits & motor-space torque enforcement for serial models (item 206)."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

import sdk_test_paths  # noqa: F401
from dropbear_wbc.kinematics import pose_limits as pl
from dropbear_wbc.kinematics import serial_hw_actuators as sh
from dropbear_wbc.kinematics.semantic import DEFAULT_CALIBRATION, MOTOR_NAMES, SEMANTIC_NAMES, SemanticMap
from dropbear_wbc.robots import hw_motor_specs as hw

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def cal_and_smap():
    cal = json.loads(DEFAULT_CALIBRATION.read_text(encoding="utf-8"))
    return cal, SemanticMap(cal)


@pytest.mark.parametrize("joint", pl.CLOSED_LOOP_1D_JOINTS)
def test_1d_lut_matches_semantic_map_and_stand_surrogates(cal_and_smap, joint):
    cal, smap = cal_and_smap
    lut = pl.ClosedLoop1DLut.from_calibration(joint, cal, "user_2026_09_25")
    stand = np.asarray(cal["standing_semantic_pos"], dtype=float)
    si = sh.semantic_index()
    idx = si[joint]
    m_idx = MOTOR_NAMES.index(lut.motor)

    # Match SemanticMap central differences across interior ROM
    h = 1e-4
    qs = np.linspace(lut.q_grid[2], lut.q_grid[-3], 25)
    j_smap = []
    for q in qs:
        s = stand.copy()
        s[idx] = q
        dq = np.zeros_like(s)
        dq[idx] = h
        dm = (smap.semantic_to_motor(s + dq, clip=False) - smap.semantic_to_motor(s - dq, clip=False)) / (2 * h)
        j_smap.append(dm[m_idx])
    np.testing.assert_allclose(lut.jacobian_at(qs), np.asarray(j_smap), atol=4e-3)

    # Match serial_hw_actuators.hw_surrogates at standing_semantic_pos
    sur = sh.hw_surrogates(sh.standing_jacobian(), si, "user_2026_09_25")[joint]
    lim = lut.limits_at(float(stand[idx]))
    assert float(lim["effort_peak"]) == pytest.approx(sur["effort_peak"], rel=1e-2)
    assert float(lim["effort_rated"]) == pytest.approx(sur["effort_rated"], rel=1e-2)
    assert float(lim["velocity"]) == pytest.approx(sur["velocity"], rel=1e-2)
    assert float(lim["armature"]) == pytest.approx(sur["armature"], rel=2e-2)


def test_1d_stand_j_errors_and_virtual_work(cal_and_smap):
    cal, _ = cal_and_smap
    stand = np.asarray(cal["standing_semantic_pos"], dtype=float)
    si = sh.semantic_index()

    knee = pl.ClosedLoop1DLut.from_calibration("left_knee", cal, "final_2026_11_27")
    cmp_k = knee.stand_comparison(float(stand[si["left_knee"]]))
    assert cmp_k["j_ratio_max_min"] > 1.55
    assert cmp_k["stand_over_allows_pct"] > 18.0
    assert cmp_k["stand_under_allows_pct"] > 20.0

    elbow = pl.ClosedLoop1DLut.from_calibration("left_elbow", cal, "final_2026_11_27")
    cmp_e = elbow.stand_comparison(float(stand[si["left_elbow"]]))
    assert cmp_e["j_ratio_max_min"] > 1.40

    # Virtual work conservation: tau_sem_out * dq == tau_m_clipped * (J * dq)
    qs = np.linspace(knee.q_grid[0], knee.q_grid[-1], 31)
    dqs = np.linspace(-3.0, 3.0, 31)
    taus = np.linspace(-150.0, 150.0, 31)
    t_out, tm_req, tm_clp, clipped = knee.clip_semantic_torque(qs, taus, dqs, mode="envelope")
    j = knee.jacobian_at(qs)
    np.testing.assert_allclose(t_out * dqs, tm_clp * (j * dqs), atol=1e-10)
    assert np.any(clipped)

    # Envelope drops to 0 at >= no-load speed
    v_lim = knee.limits_at(0.35)["velocity"]
    assert float(knee.envelope_effort(0.35, v_lim * 1.01, mode="envelope")) == 0.0

    # JSON roundtrip
    rt = pl.ClosedLoop1DLut.from_dict(json.loads(json.dumps(knee.to_dict())))
    np.testing.assert_allclose(rt.jacobian, knee.jacobian)
    np.testing.assert_allclose(rt.effort_peak, knee.effort_peak)


@pytest.mark.parametrize("side", ("left", "right"))
def test_ankle_2d_lut_jacobian_parallelogram_and_virtual_work(cal_and_smap, side):
    cal, smap = cal_and_smap
    lut = pl.Ankle2DLut.from_calibration(side, cal, "final_2026_11_27")
    stand = np.asarray(cal["standing_semantic_pos"], dtype=float)
    si = sh.semantic_index()
    p_idx, r_idx = si[f"{side}_ankle_pitch"], si[f"{side}_ankle_roll"]
    ma_idx, mb_idx = MOTOR_NAMES.index(lut.motors[0]), MOTOR_NAMES.index(lut.motors[1])

    qp0, qr0 = float(stand[p_idx]), float(stand[r_idx])
    assert bool(lut.is_valid(qp0, qr0))
    assert not bool(lut.is_valid(-0.7, -0.7))
    # Outside valid domain still returns finite Jacobian (nearest-valid fallback)
    assert np.all(np.isfinite(lut.jacobian_at(-0.7, -0.7)))

    # Compare 2x2 J at stand pose against SemanticMap central differences
    h = 1e-3
    j_smap = np.zeros((2, 2))
    for col, idx in enumerate((p_idx, r_idx)):
        dq = np.zeros_like(stand)
        dq[idx] = h
        dm = (smap.semantic_to_motor(stand + dq, clip=False) - smap.semantic_to_motor(stand - dq, clip=False)) / (2 * h)
        j_smap[:, col] = [dm[ma_idx], dm[mb_idx]]
    np.testing.assert_allclose(lut.jacobian_at(qp0, qr0), j_smap, atol=0.05)

    # Independent box over-claims ~2x the physically feasible torque area
    poly = lut.feasible_polygon(qp0, qr0, mode="peak")
    assert poly["box_to_parallelogram_area_ratio"] > 1.85

    # A box corner (0.85 * box_p, 0.85 * box_r) is physically infeasible and MUST be clipped
    tp_in = 0.85 * poly["box_pitch_nm"]
    tr_in = 0.85 * poly["box_roll_nm"]
    tp_out, tr_out, tm_req, tm_clp, clipped = lut.clip_semantic_torque(qp0, qr0, tp_in, tr_in, mode="peak")
    assert bool(clipped)
    assert np.max(np.abs(tm_req)) > max(lut.motor_peak_torque) * 1.3
    assert np.all(np.abs(tm_clp) <= np.asarray(lut.motor_peak_torque) + 1e-12)

    # preserve_direction=True keeps the semantic torque direction intact
    tp_dir, tr_dir, _, tm_dir, clp_dir = lut.clip_semantic_torque(
        qp0, qr0, tp_in, tr_in, mode="peak", preserve_direction=True
    )
    assert bool(clp_dir)
    assert float(np.arctan2(tr_dir, tp_dir)) == pytest.approx(float(np.arctan2(tr_in, tp_in)), abs=1e-9)
    assert np.all(np.abs(tm_dir) <= np.asarray(lut.motor_peak_torque) + 1e-12)

    # Virtual work conservation on batched random inputs
    rng = np.random.default_rng(123)
    n = 64
    qp = rng.uniform(-0.3, 0.3, n)
    qr = rng.uniform(-0.14, 0.14, n)
    dqp = rng.uniform(-2.0, 2.0, n)
    dqr = rng.uniform(-2.0, 2.0, n)
    tp = rng.uniform(-200.0, 200.0, n)
    tr = rng.uniform(-200.0, 200.0, n)
    tp_o, tr_o, _, tm_c, _ = lut.clip_semantic_torque(qp, qr, tp, tr, dqp, dqr, mode="envelope")
    dq_m = lut.motor_velocity(qp, qr, dqp, dqr)
    p_sem = tp_o * dqp + tr_o * dqr
    p_mot = tm_c[:, 0] * dq_m[:, 0] + tm_c[:, 1] * dq_m[:, 1]
    np.testing.assert_allclose(p_sem, p_mot, atol=1e-10)

    # JSON roundtrip
    rt = pl.Ankle2DLut.from_dict(json.loads(json.dumps(lut.to_dict())))
    np.testing.assert_allclose(rt.j_mat, lut.j_mat)
    np.testing.assert_array_equal(rt.valid, lut.valid)


@pytest.mark.parametrize("map_name", ("user_2026_09_25", "cem6_2026_10_16", "cem6_p330_2026_10_20", "v4_2026_10_16", "final_2026_11_27"))
def test_enforcer_bounds_all_22_motors_in_batch(map_name):
    enf = pl.SerialMotorLimitEnforcer(map_name=map_name)
    mm = hw.JOINT_MOTOR_MAPS[map_name]
    peaks = np.array([hw.MOTOR_MODELS[mm[m]].peak_torque for m in MOTOR_NAMES], dtype=float)
    rated = np.array([hw.MOTOR_MODELS[mm[m]].rated_torque for m in MOTOR_NAMES], dtype=float)

    rng = np.random.default_rng(7)
    q = rng.uniform(-0.3, 0.5, size=(32, 22))
    dq = rng.uniform(-2.0, 2.0, size=(32, 22))
    tau = rng.uniform(-400.0, 400.0, size=(32, 22))

    res_env = enf.enforce(q, dq, tau, mode="envelope")
    assert res_env.tau_sem.shape == (32, 22)
    assert res_env.motor_tau_clipped.shape == (32, 22)
    assert np.all(np.abs(res_env.motor_tau_clipped) <= peaks[None, :] + 1e-9)
    assert np.any(res_env.clipped_motors)

    res_rat = enf.enforce(q, dq, tau, mode="rated")
    assert np.all(np.abs(res_rat.motor_tau_clipped) <= rated[None, :] + 1e-9)

    # Single 1D vector also works
    res1 = enf.enforce(q[0], dq[0], tau[0], mode="envelope")
    np.testing.assert_allclose(res1.tau_sem, res_env.tau_sem[0], atol=1e-12)


def test_enforcer_mujoco_serial_loop_and_latency():
    mujoco = pytest.importorskip("mujoco")
    xml = REPO / "data/robot/dropbear_serial_hw_v4.xml"
    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)
    hinges = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    enf = pl.SerialMotorLimitEnforcer(map_name="v4_2026_10_16", joint_names=hinges)
    qpos_adr = np.array([m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)] for jn in hinges])
    dof_adr = np.array([m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)] for jn in hinges])

    # Measure 200 calls (simulate 1 s at 200 Hz) with arbitrary torque commands
    tau_cmd = np.full(len(hinges), 120.0)
    t0 = time.perf_counter()
    for _ in range(200):
        res = enf.enforce(d.qpos[qpos_adr], d.qvel[dof_adr], tau_cmd, mode="envelope")
    dt_us = (time.perf_counter() - t0) / 200.0 * 1e6
    assert np.all(np.isfinite(res.tau_sem))
    assert dt_us < 2000.0, f"enforce() too slow for sim loop: {dt_us:.1f} us/step"


def test_export_pose_limits_and_cli(tmp_path):
    bundle = pl.export_pose_limits("final_2026_11_27")
    assert bundle["schema"] == pl.SCHEMA
    assert set(bundle["lut1d"]) == set(pl.CLOSED_LOOP_1D_JOINTS)
    assert set(bundle["lut2d"]) == {"left", "right"}
    assert len(bundle["calibration_sha256"]) == 64

    r = subprocess.run(
        [sys.executable, str(REPO / "tools/export_serial_hw.py"),
         "--map", "user_2026_09_25", "--out", str(tmp_path), "--no-urdf", "--pose-limits"],
        capture_output=True, text=True, check=False,
    )
    assert r.returncode == 0, r.stderr
    out_json = tmp_path / "dropbear_serial_hw_v1_pose_limits.json"
    assert out_json.is_file()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["schema"] == pl.SCHEMA
    assert loaded["map"] == "user_2026_09_25"
