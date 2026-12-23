"""Tests for deploy IMU calibration, level trim, HOLD ZARU, gyro forward prediction, and age budget (items 140, 143)."""
from __future__ import annotations

import math

import numpy as np
import pytest

import sdk_test_paths  # noqa: F401

from dropbear_wbc.sdk.dbi_imu import (
    STANDARD_GRAVITY,
    CalibratedImuPipeline,
    DbiFlag,
    DbiFrame,
    DbiSample,
    HalImuDecoder,
    ImuAgeSource,
    ImuCalibState,
    ImuCalibrationConfig,
    MahonyImuFusion,
    McuClockSync,
    TorsoImuConfig,
    compute_imu_age_budget,
    evaluate_still_window,
    forward_predict_quat,
    level_trim_from_stand,
    quat_from_accel,
)


def _quat_angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    d = abs(float(np.dot(a / np.linalg.norm(a), b / np.linalg.norm(b))))
    return math.degrees(2.0 * math.acos(min(1.0, d)))


def _tilt_err_deg(a: np.ndarray, b: np.ndarray) -> float:
    def _body_up(q: np.ndarray) -> np.ndarray:
        w, x, y, z = q / np.linalg.norm(q)
        return np.array([2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)])
    za, zb = _body_up(np.asarray(a, dtype=np.float64)), _body_up(np.asarray(b, dtype=np.float64))
    return math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(za, zb))))))


def _make_torso_frame(
    seq: int,
    t_us: int,
    accel_mps2: np.ndarray,
    gyro_rads: np.ndarray,
    *,
    ch: int = 2,
    flags: int = int(DbiFlag.PRESENT | DbiFlag.CONFIGURED | DbiFlag.FRESH),
) -> DbiFrame:
    acc_lsb = 4096.0
    gyro_lsb = 32.8
    ax, ay, az = [int(round(v / STANDARD_GRAVITY * acc_lsb)) for v in accel_mps2]
    gx, gy, gz = [int(round(math.degrees(v) * gyro_lsb)) for v in gyro_rads]
    sample = DbiSample(
        channel=ch,
        flags=flags,
        dt_us=0,
        accel_raw=(ax, ay, az),
        gyro_raw=(gx, gy, gz),
    )
    return DbiFrame(seq=seq, t_us=t_us & 0xFFFFFFFF, gyro_fs_sel=2, accel_afs_sel=2, dlpf_cfg=3, mask=1 << ch, dropped=0, samples=[sample])


def test_evaluate_still_window_accepts_and_rejects_all_fault_modes() -> None:
    rng = np.random.default_rng(7)
    cfg = ImuCalibrationConfig()
    bias = np.radians([12.0, -18.0, 9.5])
    g_still = bias + rng.normal(0.0, math.radians(0.04), size=(200, 3))
    a_still = np.array([0.0, 0.0, STANDARD_GRAVITY]) + rng.normal(0.0, 0.015, size=(200, 3))
    ok = evaluate_still_window(g_still, a_still, cfg)
    assert ok.ok and ok.reason == 'ok'
    assert np.allclose(ok.gyro_bias, bias, atol=math.radians(0.05))

    # Standing under balance sway (~1.8 deg/s std) must fail gyro_moving
    t = np.arange(200) * 0.01
    g_sway = g_still.copy()
    g_sway[:, 0] += math.radians(2.5) * np.sin(2.0 * math.pi * 1.2 * t)
    assert evaluate_still_window(g_sway, a_still, cfg).reason == 'gyro_moving'

    a_move = a_still.copy()
    a_move[:, 2] += 0.25 * np.sin(2.0 * math.pi * 2.0 * t)
    assert evaluate_still_window(g_still, a_move, cfg).reason == 'accel_moving'

    a_bad_g = np.tile([0.0, 0.0, 0.7 * STANDARD_GRAVITY], (200, 1))
    assert evaluate_still_window(g_still, a_bad_g, cfg).reason == 'accel_norm'

    g_huge = np.tile(np.radians([30.0, 0.0, 0.0]), (200, 1))
    assert evaluate_still_window(g_huge, a_still, cfg).reason == 'bias_out_of_spec'

    assert evaluate_still_window(g_still[:5], a_still[:5], cfg).reason == 'too_few_samples'
    g_nan = g_still.copy()
    g_nan[10, 1] = np.nan
    assert evaluate_still_window(g_nan, a_still, cfg).reason == 'nonfinite_samples'


def test_pipeline_calibrates_18dps_zro_and_rejects_sway_until_supported() -> None:
    rng = np.random.default_rng(11)
    pipe = CalibratedImuPipeline()
    true_bias = np.radians([14.0, -18.0, 11.0])
    dt = 0.01

    # 4 s of standing balance sway (~2.0 deg/s) -> must stay CALIBRATING and reject windows
    for k in range(400):
        sway = np.array([math.radians(2.8) * math.sin(2.0 * math.pi * 1.1 * k * dt), 0.0, 0.0])
        acc = np.array([0.0, 0.0, STANDARD_GRAVITY]) + rng.normal(0.0, 0.01, 3)
        st = pipe.update(acc, true_bias + sway + rng.normal(0.0, math.radians(0.03), 3), dt)
        assert st == ImuCalibState.CALIBRATING
    assert pipe.cal_rejects >= 1

    # Now robot is supported (still) for 2.1 s -> transitions to RUNNING with <0.05 dps bias error
    for _ in range(210):
        acc = np.array([0.0, 0.0, STANDARD_GRAVITY]) + rng.normal(0.0, 0.01, 3)
        gyro = true_bias + rng.normal(0.0, math.radians(0.03), 3)
        st = pipe.update(acc, gyro, dt)
    assert st == ImuCalibState.RUNNING
    assert pipe.reason == 'ok'
    assert np.max(np.abs(np.degrees(pipe.gyro_bias - true_bias))) < 0.05


def test_pipeline_latches_fault_on_calibration_timeout_until_reset() -> None:
    cfg = ImuCalibrationConfig(window_s=1.0, timeout_s=4.0)
    pipe = CalibratedImuPipeline(config=cfg)
    dt = 0.01
    for k in range(450):
        sway = np.array([math.radians(3.0) * math.sin(2.0 * math.pi * 1.5 * k * dt), 0.0, 0.0])
        st = pipe.update([0.0, 0.0, STANDARD_GRAVITY], sway, dt)
    assert st == ImuCalibState.FAULT
    assert pipe.reason.startswith('cal_timeout:gyro_moving')
    # Latched even when robot becomes still
    for _ in range(150):
        assert pipe.update([0.0, 0.0, STANDARD_GRAVITY], [0.0, 0.0, 0.0], dt) == ImuCalibState.FAULT
    pipe.reset()
    assert pipe.state == ImuCalibState.CALIBRATING


def test_level_trim_from_stand_removes_residual_mount_tilt_and_zero_g() -> None:
    pipe = CalibratedImuPipeline(config=ImuCalibrationConfig(window_s=0.5, timeout_s=5.0))
    with pytest.raises(RuntimeError):
        pipe.apply_level_trim_from_stand()

    # Residual 3.5 deg roll + -2.2 deg pitch + 50 mg zero-g offset
    r_err, p_err = math.radians(3.5), math.radians(-2.2)
    acc_tilted = STANDARD_GRAVITY * np.array([-math.sin(p_err), math.sin(r_err) * math.cos(p_err), math.cos(r_err) * math.cos(p_err)])
    acc_tilted += np.array([0.0, 0.05 * STANDARD_GRAVITY, 0.0])
    for _ in range(60):
        pipe.update(acc_tilted, [0.0, 0.0, 0.0], 0.01)
    assert pipe.state == ImuCalibState.RUNNING
    err_before = _tilt_err_deg(pipe.quat_wxyz, [1.0, 0.0, 0.0, 0.0])
    assert err_before > 3.5

    q_trim = pipe.apply_level_trim_from_stand((1.0, 0.0, 0.0, 0.0))
    assert abs(float(np.linalg.norm(q_trim)) - 1.0) < 1e-12
    err_after = _tilt_err_deg(pipe.quat_wxyz, [1.0, 0.0, 0.0, 0.0])
    assert err_after < 1e-3


def test_zaru_tracks_yaw_drift_in_hold_and_rejects_slow_turns_and_walking() -> None:
    rng = np.random.default_rng(23)
    cfg = ImuCalibrationConfig(window_s=0.5, timeout_s=5.0, zaru_window_s=1.0, zaru_alpha=0.5)
    pipe = CalibratedImuPipeline(config=cfg)
    dt = 0.01
    init_bias = np.radians([1.0, -0.5, 2.0])
    for _ in range(60):
        pipe.update([0.0, 0.0, STANDARD_GRAVITY], init_bias + rng.normal(0.0, math.radians(0.02), 3), dt)
    assert pipe.state == ImuCalibState.RUNNING

    # Introduce +0.35 deg/s thermal yaw-bias drift (unobservable to accel)
    drifted_bias = init_bias + np.radians([0.0, 0.0, 0.35])

    # While walking (in_hold=False), ZARU must NOT run
    for _ in range(250):
        pipe.update([0.0, 0.0, STANDARD_GRAVITY], drifted_bias, dt, in_hold=False)
    assert pipe.zaru_updates == 0

    # In HOLD (in_hold=True) for 5.5 s -> ZARU converges yaw bias within < 0.03 deg/s
    for _ in range(550):
        pipe.update([0.0, 0.0, STANDARD_GRAVITY], drifted_bias + rng.normal(0.0, math.radians(0.02), 3), dt, in_hold=True)
    assert pipe.zaru_updates >= 5
    assert abs(math.degrees(pipe.gyro_bias[2] - drifted_bias[2])) < 0.03

    # Slow 1.2 deg/s turn (> 0.5 deg/s step max) in HOLD must be REJECTED, not absorbed
    bias_before_turn = pipe.gyro_bias.copy()
    zaru_before = pipe.zaru_updates
    for _ in range(220):
        pipe.update([0.0, 0.0, STANDARD_GRAVITY], drifted_bias + np.radians([0.0, 0.0, 1.2]), dt, in_hold=True)
    assert pipe.zaru_rejects >= 1
    assert pipe.zaru_updates == zaru_before
    assert pipe.gyro_bias[2] == pytest.approx(bias_before_turn[2], abs=1e-12)


def test_forward_predict_quat_cuts_lag_error_and_clamps_age() -> None:
    # Dynamic pitch oscillation at 1.2 rad/s peak with 16 ms IMU age
    age_s = 0.016
    dt = 0.002
    q_true = np.array([1.0, 0.0, 0.0, 0.0])
    hist_q, hist_w = [], []
    for k in range(500):
        t = k * dt
        w = np.array([0.8 * math.cos(2.0 * math.pi * 1.2 * t), 1.4 * math.sin(2.0 * math.pi * 1.0 * t), 0.5 * math.cos(2.0 * math.pi * 0.7 * t)])
        q_true = forward_predict_quat(q_true, w, dt)
        hist_q.append(q_true.copy())
        hist_w.append(w.copy())
    lag_steps = int(round(age_s / dt))
    raw_errs, pred_errs = [], []
    for k in range(lag_steps, len(hist_q)):
        q_now = hist_q[k]
        q_old = hist_q[k - lag_steps]
        w_old = hist_w[k - lag_steps]
        q_pred = forward_predict_quat(q_old, w_old, age_s, max_age_s=0.025)
        raw_errs.append(_quat_angle_deg(q_old, q_now))
        pred_errs.append(_quat_angle_deg(q_pred, q_now))
    assert np.mean(raw_errs) > 0.9
    assert np.mean(pred_errs) < 0.12

    # Clamp check: age_s=1.0 s clamped to max_age_s=0.025 s
    q_clamped = forward_predict_quat([1, 0, 0, 0], [0, 0, 2.0], 1.0, max_age_s=0.025)
    q_at_cap = forward_predict_quat([1, 0, 0, 0], [0, 0, 2.0], 0.025, max_age_s=0.025)
    assert np.allclose(q_clamped, q_at_cap, atol=1e-12)


def test_hal_imu_decoder_with_pipeline_gates_calibration_and_forward_predicts() -> None:
    cfg_cal = ImuCalibrationConfig(window_s=0.5, timeout_s=5.0)
    pipe = CalibratedImuPipeline(config=cfg_cal)
    hal_cfg = TorsoImuConfig(
        torso_channel=2,
        mount_rotation=np.eye(3),
        mount_calibrated=True,
        forward_predict_orientation=True,
        max_predict_age_us=25_000,
    )
    dec = HalImuDecoder(hal_cfg, pipeline=pipe)
    bias = np.radians([5.0, -4.0, 3.0])
    t0_ns = 1_000_000_000

    # During still window -> valid=0 (imu_calibrating)
    for k in range(45):
        fr = _make_torso_frame(k, k * 10_000, np.array([0.0, 0.0, STANDARD_GRAVITY]), bias)
        dec.ingest_frame(fr, t0_ns + k * 10_000_000)
    r_cal = dec.sample_at(t0_ns + 44 * 10_000_000 + 2_000_000)
    assert r_cal.state.valid == 0
    assert r_cal.valid_reason == 'imu_calibrating'

    # Finish 0.5 s calibration window -> valid=1, bias removed from gyro
    for k in range(45, 70):
        fr = _make_torso_frame(k, k * 10_000, np.array([0.0, 0.0, STANDARD_GRAVITY]), bias)
        dec.ingest_frame(fr, t0_ns + k * 10_000_000)
    assert pipe.state == ImuCalibState.RUNNING
    r_run = dec.sample_at(t0_ns + 69 * 10_000_000 + 2_000_000)
    assert r_run.state.valid == 1
    assert r_run.age_source == ImuAgeSource.CLOCK_MAP
    assert np.max(np.abs(r_run.state.gyro)) < math.radians(0.1)

    # Dynamic yaw rate 2.0 rad/s with 15 ms publish delay -> forward prediction advances yaw ~1.72 deg
    fr_dyn = _make_torso_frame(70, 70 * 10_000, np.array([0.0, 0.0, STANDARD_GRAVITY]), bias + np.array([0.0, 0.0, 2.0]))
    dec.ingest_frame(fr_dyn, t0_ns + 70 * 10_000_000)
    r_0 = dec.sample_at(t0_ns + 70 * 10_000_000)
    r_15 = dec.sample_at(t0_ns + 70 * 10_000_000 + 15_000_000)
    assert r_0.state.valid == 1 and r_15.state.valid == 1
    dyaw_deg = math.degrees(float(r_15.state.rpy[2] - r_0.state.rpy[2]))
    assert 1.5 < dyaw_deg < 1.9


def test_imu_age_budget_compares_legacy_vs_torso_only_921600() -> None:
    legacy = compute_imu_age_budget(channels=5, imu_hz=100.0, baud=115200, event_driven_hal=False, hal_hz=200.0)
    assert legacy.frame_bytes == 85
    assert legacy.wire_ms == pytest.approx(7.378, abs=0.02)
    assert legacy.uart_utilization_pct > 70.0
    assert legacy.p99_ms > 20.0
    assert not legacy.meets_target_p99

    torso_ev = compute_imu_age_budget(channels=1, imu_hz=200.0, baud=921600, event_driven_hal=True)
    assert torso_ev.frame_bytes == 29
    assert torso_ev.wire_ms == pytest.approx(0.315, abs=0.01)
    assert torso_ev.uart_utilization_pct == pytest.approx(6.29, abs=0.05)
    assert torso_ev.p99_ms < 10.0
    assert torso_ev.meets_target_p99

    torso_polled = compute_imu_age_budget(channels=1, imu_hz=200.0, baud=921600, event_driven_hal=False, hal_hz=200.0)
    assert torso_polled.p99_ms < 15.0
    assert torso_polled.meets_target_p99
