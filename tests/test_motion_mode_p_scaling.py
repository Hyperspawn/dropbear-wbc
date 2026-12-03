"""Item 437: per-protocol motion-mode p range (RMD V3.9 +-12.5 rad vs V4.4 rev. k +-12.566 rad) and q quantum."""
from __future__ import annotations

import math

import numpy as np
import pytest

import sdk_test_paths  # noqa: F401
from dropbear_wbc.newton_sim import sensor_model as sm
from dropbear_wbc.robots import hw_motor_specs as hw
from dropbear_wbc.robots.dropbear_names import MOTOR_NAMES

V4_MODELS = ("RMD-X8-P20-120-V4", "RMD-X10-P20-200-V4.1", "RMD-X6-P20-60-V4")
V39_MODELS = ("RMD-X10-S2-V3-1:35", "RMD-X10-V3-1:7", "RMD-X8-Pro-V2-1:9")


def test_every_protocol_has_a_p_range_entry():
    assert set(hw.MOTION_MODE_PROTOCOL.values()) <= set(hw.MOTION_MODE_P_RANGE_RAD_BY_PROTOCOL)


def test_p_range_per_model():
    for m in V39_MODELS:
        assert hw.motion_mode_p_range_rad(m) == 12.5
        assert hw.motion_mode_q_lsb(m) == 0.38e-3 == sm.SensorErrorCfg().joint_q_lsb
    for m in V4_MODELS:
        assert hw.motion_mode_p_range_rad(m) == 12.566
        assert hw.motion_mode_q_lsb(m) == pytest.approx(3.835e-4, rel=1e-4)
        assert hw.motion_mode_q_lsb(m) == 2 * 12.566 / 65535
    for m in hw.MOTOR_MODELS:
        if m.startswith("EPS-CEM-60"):
            assert hw.motion_mode_p_range_rad(m) is None and hw.motion_mode_q_lsb(m) is None
    with pytest.raises(KeyError):
        hw.motion_mode_p_range_rad("RMD-X99")


def test_v39_decode_of_v44_reply_error():
    # V3.9 codec on a V4.4 motor: decoded = q * 12.5/12.566 -> 5.25 mrad short at 1 rad, 0 on V3.9
    assert hw.motion_mode_p_decode_error_rad("RMD-X6-P20-60-V4", 1.0) == pytest.approx(-5.2523e-3, rel=1e-3)
    assert hw.motion_mode_p_decode_error_rad("RMD-X6-P20-60-V4", 1.0, assumed_range_rad=12.566) == 0.0
    assert hw.motion_mode_p_decode_error_rad("RMD-X8-Pro-V2-1:9", 2.0) == 0.0
    with pytest.raises(ValueError):
        hw.motion_mode_p_decode_error_rad("EPS-CEM-60", 1.0)


def test_q_lsbs_hw_final_per_slot():
    m = hw.HW_PROFILE_MAPS["hw_final"]
    lsbs = hw.motion_mode_q_lsbs(m)
    jm = hw.JOINT_MOTOR_MAPS[m]
    assert len(lsbs) == len(MOTOR_NAMES)
    for j, v in zip(MOTOR_NAMES, lsbs):
        assert v == (0.38e-3 if hw.MOTION_MODE_PROTOCOL[jm[j]] == "RMD-V3.9" else 2 * 12.566 / 65535)
    assert sum(v != 0.38e-3 for v in lsbs) == sum(hw.MOTION_MODE_PROTOCOL[jm[j]] == "RMD-V4.4" for j in MOTOR_NAMES) > 0


def test_q_lsbs_cem_needs_explicit_unknown():
    m = next(k for k, jm in hw.JOINT_MOTOR_MAPS.items() if any(v.startswith("EPS-CEM") for v in jm.values()))
    with pytest.raises(ValueError, match="unpublished"):
        hw.motion_mode_q_lsbs(m)
    assert all(math.isfinite(v) for v in hw.motion_mode_q_lsbs(m, unknown=0.38e-3))


def test_kd_range_kept_at_5_item_435():
    assert hw.MOTION_MODE_LIMITS["kd_max"] == 5.0


def test_default_profiles_unchanged():
    assert sm.PROFILES["motion_mode"].joint_q_lsb == 0.38e-3
    assert sm.PROFILES["a1_reply"].joint_q_lsb == math.radians(1.0)
    v39_map = next(k for k, jm in hw.JOINT_MOTOR_MAPS.items()
                   if all(hw.MOTION_MODE_PROTOCOL[v] == "RMD-V3.9" for v in jm.values()))
    assert sm.motion_mode_profile_for_map(v39_map) is sm.PROFILES["motion_mode"]


def test_profile_for_hw_final_quantizes_per_motor():
    cfg = sm.motion_mode_profile_for_map("final_2026_11_27")
    lsb = np.asarray(cfg.joint_q_lsb)
    assert lsb.shape == (len(MOTOR_NAMES),)
    model = sm.SensorErrorModel(cfg, seed=0)
    q = np.full(len(MOTOR_NAMES), 1.0)
    qm, _ = model.joints(q, np.zeros_like(q))
    np.testing.assert_allclose(qm, np.round(1.0 / lsb) * lsb, rtol=0, atol=1e-15)
    v4 = lsb != 0.38e-3
    assert v4.any() and (~v4).any()
    assert not np.allclose(qm[v4], np.round(1.0 / 0.38e-3) * 0.38e-3)
    with pytest.raises(ValueError):
        sm.motion_mode_profile_for_map("final_2026_11_27", base="a1_reply")


def test_quantize_scalar_path_identical_and_vector_checks_shape():
    x = np.linspace(-3, 3, 101)
    np.testing.assert_array_equal(sm.quantize(x, 0.38e-3), np.round(x / 0.38e-3) * 0.38e-3)
    np.testing.assert_array_equal(sm.quantize(x, 0.0), x)
    vec = np.where(np.arange(101) % 2 == 0, 0.0, 0.1)
    out = sm.quantize(x, vec)
    np.testing.assert_array_equal(out[::2], x[::2])
    np.testing.assert_allclose(out[1::2], np.round(x[1::2] / 0.1) * 0.1)
    with pytest.raises(ValueError, match="shape"):
        sm.quantize(x, (0.1,))  # broadcastable but not per-element: must not silently apply to all
