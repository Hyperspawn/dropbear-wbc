"""Item 436: per-model motion-mode torque rail (RMD V3.9 +-24 N*m vs V4.4 +-'Motor Max Torque')."""
from __future__ import annotations

import math

import numpy as np
import pytest

import sdk_test_paths  # noqa: F401
from dropbear_wbc.robots import hw_motor_specs as hw
from dropbear_wbc.robots.dropbear_names import MOTOR_NAMES
from dropbear_wbc.sdk.types import MOTION_MODE_TAU_RAIL_NM, motion_mode_tau_valid

V4_MODELS = ("RMD-X8-P20-120-V4", "RMD-X10-P20-200-V4.1", "RMD-X6-P20-60-V4")
V39_MODELS = ("RMD-X10-S2-V3-1:35", "RMD-X10-V3-1:7", "RMD-X8-Pro-V2-1:9")


def test_every_motor_model_has_a_protocol():
    assert set(hw.MOTION_MODE_PROTOCOL) == set(hw.MOTOR_MODELS)
    assert set(hw.MOTION_MODE_PROTOCOL.values()) <= set(hw.MOTION_MODE_TAU_RAIL_NM_BY_PROTOCOL)


def test_v39_rail_is_the_sdk_constant_and_v44_is_unknown():
    for m in V39_MODELS:
        assert hw.motion_mode_tau_rail_nm(m) == MOTION_MODE_TAU_RAIL_NM == 24.0
    for m in V4_MODELS:
        assert hw.MOTION_MODE_PROTOCOL[m] == "RMD-V4.4"
        assert hw.motion_mode_tau_rail_nm(m) is None
    for m in hw.MOTOR_MODELS:
        if m.startswith("EPS-CEM-60"):
            assert hw.motion_mode_tau_rail_nm(m) is None


def test_override_wins_and_is_validated():
    assert hw.motion_mode_tau_rail_nm("RMD-X6-P20-60-V4", {"RMD-X6-P20-60-V4": 60.0}) == 60.0
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="override"):
            hw.motion_mode_tau_rail_nm("RMD-X6-P20-60-V4", {"RMD-X6-P20-60-V4": bad})
    with pytest.raises(KeyError):
        hw.motion_mode_tau_rail_nm("RMD-X99")


def test_hw_final_rails_per_joint():
    m = hw.HW_PROFILE_MAPS["hw_final"]
    rails = hw.motion_mode_tau_rails(m)
    jm = hw.JOINT_MOTOR_MAPS[m]
    assert len(rails) == len(MOTOR_NAMES) == 22
    for j, r in zip(MOTOR_NAMES, rails):
        if hw.MOTION_MODE_PROTOCOL[jm[j]] == "RMD-V3.9":
            assert r == 24.0, j
        else:
            assert math.isnan(r), j
    st = hw.motion_mode_tau_rail_status(m)
    assert sorted(st["known"] + st["unknown"]) == sorted(MOTOR_NAMES)
    assert st["unknown"] and st["known"]
    ov = {k: 100.0 for k in V4_MODELS}
    assert hw.motion_mode_tau_rail_status(m, ov)["unknown"] == []


def test_user_map_is_all_known_except_cem_knee():
    st = hw.motion_mode_tau_rail_status("user_2026_09_25")
    assert sorted(st["unknown"]) == ["LL_knee_actuator_joint", "RL_knee_actuator_joint"]


def test_tau_valid_per_slot_rail_and_fail_closed_on_unknown():
    tau = np.array([10.0, 23.9, 24.0, 30.0, 0.0, 30.0, 1.0], np.float32)
    rail = np.array([24.0, 24.0, 24.0, 60.0, np.nan, 0.0, np.inf])
    np.testing.assert_array_equal(motion_mode_tau_valid(tau, rail), [1, 1, 0, 1, 0, 0, 0])
    assert motion_mode_tau_valid(tau, rail).dtype == np.uint8


def test_scalar_default_unchanged():
    tau = np.array([-23.99, 24.0, -24.0, 5.0])
    np.testing.assert_array_equal(motion_mode_tau_valid(tau), [1, 0, 0, 1])
    np.testing.assert_array_equal(motion_mode_tau_valid(tau, 24.0), motion_mode_tau_valid(tau))


def test_hw_final_end_to_end_mask():
    m = hw.HW_PROFILE_MAPS["hw_final"]
    rails = np.asarray(hw.motion_mode_tau_rails(m))
    tau = np.full(22, 5.0)
    valid = motion_mode_tau_valid(tau, rails)
    np.testing.assert_array_equal(valid, np.isfinite(rails).astype(np.uint8))
