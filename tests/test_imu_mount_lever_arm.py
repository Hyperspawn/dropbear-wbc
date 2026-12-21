"""CPU-only tests for Item 150: SO(3) mount rotation and rigid-body IMU lever-arm model & compensation."""
from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

import sdk_test_paths  # noqa: F401
from dropbear_wbc.newton_sim.sensor_model import (
    CAD_TORSO_LEVER_ARM_M,
    PROFILES,
    SensorErrorCfg,
    SensorErrorModel,
    lever_arm_accel as sim_lever_arm_accel,
)
from dropbear_wbc.sdk.dbi_imu import (
    STANDARD_GRAVITY,
    DbiFlag,
    DbiFrame,
    DbiSample,
    HalImuDecoder,
    LeverArmCompensator,
    MahonyImuFusion,
    TorsoImuConfig,
    lever_arm_accel as sdk_lever_arm_accel,
    mount_rotation_from_axes,
    validate_lever_arm,
)


def _rpy_to_rot(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def _walking_torso_trajectory(n_steps: int = 1000, dt: float = 0.005):
    """Multi-axis walking-like torso oscillation: w rms ~0.7 rad/s, alpha p95 ~25-32 rad/s^2 (200 Hz)."""
    t = np.arange(n_steps, dtype=np.float64) * dt
    f_step = 2.26
    f_stride = 1.13
    # Body-frame angular velocity composed of stride (1.13 Hz), step (2.26 Hz), and 2x step (4.52 Hz)
    wx = 0.42 * np.sin(2 * math.pi * f_stride * t) + 0.55 * np.sin(2 * math.pi * 2 * f_step * t + 0.4)
    wy = 0.50 * np.cos(2 * math.pi * f_step * t) + 0.52 * np.sin(2 * math.pi * 2 * f_step * t + 1.1)
    wz = 0.40 * np.sin(2 * math.pi * f_stride * t + 0.7) + 0.45 * np.cos(2 * math.pi * 2 * f_step * t)
    w = np.stack([wx, wy, wz], axis=1)

    # Exact analytical derivative alpha = dw/dt
    ax = (
        0.42 * (2 * math.pi * f_stride) * np.cos(2 * math.pi * f_stride * t)
        + 0.55 * (2 * math.pi * 2 * f_step) * np.cos(2 * math.pi * 2 * f_step * t + 0.4)
    )
    ay = (
        -0.50 * (2 * math.pi * f_step) * np.sin(2 * math.pi * f_step * t)
        + 0.52 * (2 * math.pi * 2 * f_step) * np.cos(2 * math.pi * 2 * f_step * t + 1.1)
    )
    az = (
        0.40 * (2 * math.pi * f_stride) * np.cos(2 * math.pi * f_stride * t + 0.7)
        - 0.45 * (2 * math.pi * 2 * f_step) * np.sin(2 * math.pi * 2 * f_step * t)
    )
    alpha = np.stack([ax, ay, az], axis=1)

    # Mild walking CoM specific force (gravity + ~0.12 g vertical bounce)
    a_com = np.zeros_like(w)
    a_com[:, 2] = STANDARD_GRAVITY + 0.12 * STANDARD_GRAVITY * np.sin(2 * math.pi * f_step * t)
    return t, w, alpha, a_com


def test_lever_arm_accel_analytical():
    r = np.array([0.1, 0.0, 0.0])
    # Pure tangential: alpha = [0, 0, 10] => alpha x r = [0, 1.0, 0]
    for fn in (sim_lever_arm_accel, sdk_lever_arm_accel):
        a_tan = fn([0.0, 0.0, 0.0], [0.0, 0.0, 10.0], r)
        assert np.allclose(a_tan, [0.0, 1.0, 0.0], atol=1e-12)

        # Pure centripetal: w = [0, 0, 5] => w x (w x r) = [-2.5, 0, 0]
        a_cen = fn([0.0, 0.0, 5.0], [0.0, 0.0, 0.0], r)
        assert np.allclose(a_cen, [-2.5, 0.0, 0.0], atol=1e-12)

        # Combined
        a_comb = fn([0.0, 0.0, 5.0], [0.0, 0.0, 10.0], r)
        assert np.allclose(a_comb, [-2.5, 1.0, 0.0], atol=1e-12)

        # Zero lever arm
        assert np.allclose(fn([1.0, -2.0, 3.0], [10.0, 20.0, -30.0], [0.0, 0.0, 0.0]), [0.0, 0.0, 0.0])


def test_validate_lever_arm_bounds():
    v = validate_lever_arm(CAD_TORSO_LEVER_ARM_M)
    assert np.allclose(v, CAD_TORSO_LEVER_ARM_M)
    with pytest.raises(ValueError):
        validate_lever_arm([0.1, 0.2])
    with pytest.raises(ValueError):
        validate_lever_arm([0.1, math.nan, 0.0])
    with pytest.raises(ValueError):
        validate_lever_arm([1.5, 0.0, 0.0], max_norm_m=1.0)
    with pytest.raises(ValueError):
        validate_lever_arm([0.0, 0.0, 0.0], max_norm_m=-0.1)


def test_sensor_model_backward_compat_and_rng_stream():
    # Ideal profile stays identity
    m_ideal = SensorErrorModel(PROFILES["ideal"], seed=42)
    q, g, a = m_ideal.imu([1.0, 0.0, 0.0, 0.0], [0.2, -0.3, 0.4], [0.0, 0.0, 9.81])
    assert np.allclose(q, [1.0, 0.0, 0.0, 0.0])
    assert np.allclose(g, [0.2, -0.3, 0.4])
    assert np.allclose(a, [0.0, 0.0, 9.81])

    # Default motion_mode has zero lever arm and bit-identical RNG stream across identical seeds
    assert PROFILES["motion_mode"].lever_arm_m == (0.0, 0.0, 0.0)
    assert PROFILES["motion_mode"].lever_arm_radius_m == 0.0
    assert PROFILES["center_0010"].lever_arm_m == (0.0, 0.0, 0.0)
    assert PROFILES["center_0010"].lever_arm_radius_m == 0.0

    m1 = SensorErrorModel(PROFILES["motion_mode"], seed=7)
    m2 = SensorErrorModel(PROFILES["motion_mode"], seed=7)
    assert np.array_equal(m1.ep.q_mis, m2.ep.q_mis)
    assert np.array_equal(m1.ep.gyro_b, m2.ep.gyro_b)
    assert np.array_equal(m1.ep.accel_b, m2.ep.accel_b)
    assert m1.ep.imu_lag == m2.ep.imu_lag
    assert np.allclose(m1.ep.lever_arm_b, [0.0, 0.0, 0.0])


def test_sensor_model_lever_arm_dr_ball_and_profile():
    cfg_prof = PROFILES["center_0010_lever"]
    assert cfg_prof.lever_arm_m == CAD_TORSO_LEVER_ARM_M
    assert cfg_prof.lever_arm_radius_m == pytest.approx(0.08)

    m = SensorErrorModel(cfg_prof, seed=123)
    base = np.asarray(CAD_TORSO_LEVER_ARM_M, float)
    deltas = []
    for _ in range(500):
        ep = m.reset()
        deltas.append(ep.lever_arm_b - base)
    deltas = np.asarray(deltas)
    radii = np.linalg.norm(deltas, axis=1)
    assert np.all(radii <= 0.08 + 1e-12)
    assert np.max(radii) > 0.072
    assert np.all(np.abs(np.mean(deltas, axis=0)) < 0.012)
    assert np.all(np.min(deltas, axis=0) < -0.05)
    assert np.all(np.max(deltas, axis=0) > 0.05)


def test_sensor_model_imu_lever_arm_explicit_and_finite_diff():
    r_vec = (0.08, 0.0, 0.0)
    cfg = replace(PROFILES["ideal"], lever_arm_m=r_vec)
    m = SensorErrorModel(cfg, tick_dt=0.02, seed=0)

    # Explicit ang_accel_b
    w = np.array([0.0, 0.0, 2.0])
    alpha = np.array([0.0, 0.0, 25.0])
    a_com = np.array([0.0, 0.0, 9.81])
    _, _, a_meas = m.imu([1.0, 0.0, 0.0, 0.0], w, a_com, ang_accel_b=alpha)
    expected = a_com + sim_lever_arm_accel(w, alpha, r_vec)
    assert np.allclose(a_meas, expected, atol=1e-12)
    # Sign check: +alpha_z x +r_x = +y, +w_z x (w_z x +r_x) = -x
    assert a_meas[1] > 1.5
    assert a_meas[0] < -0.2

    # Finite-diff ang_accel_b when ang_accel_b=None
    m.reset()
    w0 = np.array([0.0, 0.0, 1.0])
    w1 = np.array([0.0, 0.0, 1.5])  # alpha_z = 0.5 / 0.02 = 25 rad/s^2
    _, _, a0 = m.imu([1.0, 0.0, 0.0, 0.0], w0, a_com)
    assert np.allclose(a0, a_com + sim_lever_arm_accel(w0, [0.0, 0.0, 0.0], r_vec), atol=1e-12)
    _, _, a1 = m.imu([1.0, 0.0, 0.0, 0.0], w1, a_com)
    assert np.allclose(a1, a_com + sim_lever_arm_accel(w1, [0.0, 0.0, 25.0], r_vec), atol=1e-12)


@pytest.mark.parametrize(
    "axes",
    [
        ("+z", "+y", "-x"),  # vertical board: sensor +z -> body +x, sensor -x -> body +z
        ("-z", "-x", "+y"),  # another 90-deg vertical mount
    ],
)
def test_mahony_90deg_vertical_mount_rotation(axes):
    R_bs = mount_rotation_from_axes(*axes)
    true_roll = math.radians(15.0)
    true_pitch = math.radians(-10.0)
    R_wb = _rpy_to_rot(true_roll, true_pitch, 0.0)
    # Static body-frame gravity specific force and sensor-frame equivalent
    a_body = R_wb.T @ np.array([0.0, 0.0, STANDARD_GRAVITY])
    a_sensor = R_bs.T @ a_body
    w_sensor = np.zeros(3)

    # With R_bs: converges to true roll/pitch within < 0.5 deg
    filt_rot = MahonyImuFusion(kp=2.0, ki=0.0, accel_gate_g=0.30, mount_rotation=R_bs)
    for _ in range(400):
        filt_rot.update(a_sensor, w_sensor, dt_s=0.01)
    rpy_rot = filt_rot.rpy
    err_roll_deg = abs(math.degrees(rpy_rot[0] - true_roll))
    err_pitch_deg = abs(math.degrees(rpy_rot[1] - true_pitch))
    assert err_roll_deg < 0.5, f"roll error {err_roll_deg:.3f} deg"
    assert err_pitch_deg < 0.5, f"pitch error {err_pitch_deg:.3f} deg"

    # Without R_bs (identity): fails by ~90 deg
    filt_unrot = MahonyImuFusion(kp=2.0, ki=0.0, accel_gate_g=0.30, mount_rotation=None)
    for _ in range(400):
        filt_unrot.update(a_sensor, w_sensor, dt_s=0.01)
    rpy_unrot = filt_unrot.rpy
    tilt_err_unrot = math.hypot(
        math.degrees(rpy_unrot[0] - true_roll),
        math.degrees(rpy_unrot[1] - true_pitch),
    )
    assert tilt_err_unrot > 60.0, f"expected ~90 deg failure without R_bs, got {tilt_err_unrot:.2f} deg"

    # already_body_frame=True skips R_bs
    filt_body = MahonyImuFusion(kp=2.0, ki=0.0, accel_gate_g=0.30, mount_rotation=R_bs)
    for _ in range(400):
        filt_body.update(a_body, np.zeros(3), dt_s=0.01, already_body_frame=True)
    assert abs(math.degrees(filt_body.rpy[0] - true_roll)) < 0.5
    assert abs(math.degrees(filt_body.rpy[1] - true_pitch)) < 0.5


def test_walking_lever_arm_full_vs_centripetal_and_gate():
    dt = 0.005
    _, w, alpha, a_com = _walking_torso_trajectory(n_steps=1200, dt=dt)
    # Verify trajectory is in the notes/41 walking regime
    w_rms = float(np.sqrt(np.mean(np.sum(w * w, axis=1))))
    alpha_p95 = float(np.percentile(np.linalg.norm(alpha, axis=1), 95))
    assert 0.5 < w_rms < 1.2
    assert 20.0 < alpha_p95 < 45.0

    for r_vec in (np.asarray(CAD_TORSO_LEVER_ARM_M, float), np.array([0.08, 0.0, 0.0])):
        lever_true = np.array([sdk_lever_arm_accel(w[k], alpha[k], r_vec) for k in range(len(w))])
        a_meas = a_com + lever_true

        # Uncompensated
        err_uncomp = np.linalg.norm(a_meas - a_com, axis=1)

        # Centripetal-only compensation
        a_cen = np.array([a_meas[k] - np.cross(w[k], np.cross(w[k], r_vec)) for k in range(len(w))])
        err_cen = np.linalg.norm(a_cen - a_com, axis=1)

        # Full compensation via LeverArmCompensator
        comp = LeverArmCompensator(r_vec, alpha_lpf_hz=15.0)
        a_full = np.zeros_like(a_meas)
        for k in range(len(w)):
            a_full[k], _, _ = comp.compensate(a_meas[k], w[k], dt)
        err_full = np.linalg.norm(a_full[20:] - a_com[20:], axis=1)

        p95_uncomp = float(np.percentile(err_uncomp[20:], 95))
        p95_cen = float(np.percentile(err_cen[20:], 95))
        p95_full = float(np.percentile(err_full, 95))

        full_reduction = 1.0 - p95_full / p95_uncomp
        cen_reduction = 1.0 - p95_cen / p95_uncomp
        assert full_reduction > 0.65, f"full reduction {full_reduction:.3f} <= 0.65"
        assert cen_reduction < 0.10, f"centripetal-only reduction {cen_reduction:.3f} >= 0.10"

    # Verify MahonyImuFusion 0.3 g accel-gate pass rate improves significantly with full compensation
    r_8cm = np.array([0.08, 0.0, 0.0])
    # Add realistic walking bounce near the 0.3 g gate boundary so lever arm pushes uncompensated outside gate
    a_com_hi = a_com.copy()
    a_com_hi[:, 2] = STANDARD_GRAVITY + 0.24 * STANDARD_GRAVITY * np.sin(2 * math.pi * 2.26 * np.arange(len(w)) * dt)
    a_meas_8 = a_com_hi + np.array([sdk_lever_arm_accel(w[k], alpha[k], r_8cm) for k in range(len(w))])

    f_uncomp = MahonyImuFusion(accel_gate_g=0.30, lever_arm_m=(0.0, 0.0, 0.0))
    f_comp = MahonyImuFusion(accel_gate_g=0.30, lever_arm_m=r_8cm, alpha_lpf_hz=15.0)
    for k in range(len(w)):
        f_uncomp.update(a_meas_8[k], w[k], dt)
        f_comp.update(a_meas_8[k], w[k], dt)
    assert f_comp.gate_pass_rate > f_uncomp.gate_pass_rate + 0.05


def test_mahony_accel_gate_rejects_impact():
    filt = MahonyImuFusion(kp=2.0, ki=0.0, accel_gate_g=0.30)
    # 1.5 g lateral impact far outside 0.3 g gate: weight must be 0 and upright quat must not tilt
    for _ in range(20):
        filt.update([1.5 * STANDARD_GRAVITY, 0.0, STANDARD_GRAVITY], [0.0, 0.0, 0.0], dt_s=0.01)
    assert filt.gate_weight == 0.0
    assert filt.gate_pass_rate == 0.0
    assert abs(math.degrees(filt.rpy[0])) < 1e-6
    assert abs(math.degrees(filt.rpy[1])) < 1e-6


def test_lever_arm_compensator_gap_reset():
    comp = LeverArmCompensator(CAD_TORSO_LEVER_ARM_M, alpha_lpf_hz=15.0, max_dt_s=0.1)
    a_static = np.array([0.0, 0.0, STANDARD_GRAVITY])
    comp.compensate(a_static, [0.0, 0.0, 0.0], dt_s=0.01)
    comp.compensate(a_static, [0.0, 0.0, 0.5], dt_s=0.01)

    # 0.5 s UART gap with a large gyro jump: alpha must reset cleanly to zero (no spike)
    _, _, alpha_gap = comp.compensate(a_static, [0.0, 0.0, 5.0], dt_s=0.5)
    assert np.allclose(alpha_gap, [0.0, 0.0, 0.0], atol=1e-12)

    # Subsequent valid tick differentiates from the post-gap sample cleanly
    _, _, alpha_next = comp.compensate(a_static, [0.0, 0.0, 5.2], dt_s=0.01)
    assert 0.0 < alpha_next[2] < 25.0


def _make_torso_frame(seq: int, t_us: int, accel_s: np.ndarray, gyro_s: np.ndarray, ch: int = 2) -> DbiFrame:
    # AFS_SEL=2 (+-8g -> 4096 LSB/g), FS_SEL=2 (+-1000 dps -> 32.8 LSB/dps)
    ax, ay, az = [int(round(v / STANDARD_GRAVITY * 4096.0)) for v in accel_s]
    gx, gy, gz = [int(round(math.degrees(v) * 32.8)) for v in gyro_s]
    sample = DbiSample(
        channel=ch,
        flags=DbiFlag.PRESENT | DbiFlag.CONFIGURED | DbiFlag.FRESH,
        dt_us=40,
        accel_raw=(ax, ay, az),
        gyro_raw=(gx, gy, gz),
    )
    return DbiFrame(
        seq=seq,
        t_us=t_us,
        gyro_fs_sel=2,
        accel_afs_sel=2,
        dlpf_cfg=3,
        mask=1 << ch,
        dropped=0,
        samples=[sample],
    )


def test_hal_imu_decoder_90deg_mount_and_lever_arm_end_to_end():
    R_bs = mount_rotation_from_axes("+z", "+y", "-x")
    r_vec = np.asarray(CAD_TORSO_LEVER_ARM_M, float)
    dt = 0.005
    _, w, alpha, a_com = _walking_torso_trajectory(n_steps=300, dt=dt)

    cfg_comp = TorsoImuConfig(
        torso_channel=2,
        mount_rotation=R_bs,
        mount_calibrated=True,
        require_orientation=False,
        allow_arrival_lower_bound_valid=True,
        lever_arm_m=r_vec,
        compensate_lever_arm=True,
        alpha_lpf_hz=15.0,
    )
    cfg_raw = replace(cfg_comp, compensate_lever_arm=False)

    dec_comp = HalImuDecoder(cfg_comp)
    dec_raw = HalImuDecoder(cfg_raw)

    err_comp = []
    err_raw = []
    for k in range(len(w)):
        a_b = a_com[k] + sdk_lever_arm_accel(w[k], alpha[k], r_vec)
        a_s = R_bs.T @ a_b
        w_s = R_bs.T @ w[k]
        t_us = 1_000_000 + k * 5_000
        rx_ns = t_us * 1000 + 2_000_000
        fr = _make_torso_frame(seq=k, t_us=t_us, accel_s=a_s, gyro_s=w_s, ch=2)
        dec_comp.ingest_frame(fr, host_rx_ns=rx_ns)
        dec_raw.ingest_frame(fr, host_rx_ns=rx_ns)

        # Sample twice at 200 Hz (at +1 ms and +6 ms) and verify repeated sample_at is consistent
        r1 = dec_comp.sample_at(rx_ns + 1_000_000)
        r2 = dec_comp.sample_at(rx_ns + 6_000_000)
        assert r1.state.valid == 1
        assert np.allclose(r1.state.accel, r2.state.accel, atol=1e-6)
        r_raw = dec_raw.sample_at(rx_ns + 1_000_000)
        assert r_raw.state.valid == 1
        if k >= 20:
            err_comp.append(float(np.linalg.norm(r1.state.accel - a_com[k])))
            err_raw.append(float(np.linalg.norm(r_raw.state.accel - a_com[k])))

    p95_comp = float(np.percentile(err_comp, 95))
    p95_raw = float(np.percentile(err_raw, 95))
    assert p95_comp < 0.35 * p95_raw, f"p95_comp={p95_comp:.3f}, p95_raw={p95_raw:.3f}"
