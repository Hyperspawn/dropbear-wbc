"""Item 440: per-model output Kt for the iq*Kt torque fallback."""
from __future__ import annotations

import math

import numpy as np
import pytest

import sdk_test_paths  # noqa: F401
from dropbear_wbc.robots import hw_motor_specs as hw
from dropbear_wbc.robots.dropbear_names import MOTOR_NAMES
from dropbear_wbc.sdk.types import tau_est_with_iq_fallback


def test_every_motor_model_has_a_kt_entry_and_known_ones_a_source():
    assert set(hw.MOTOR_KT_NM_PER_A) == set(hw.MOTOR_MODELS)
    known = {m for m, k in hw.MOTOR_KT_NM_PER_A.items() if k is not None}
    assert known == set(hw.MOTOR_KT_SOURCE)


def test_catalog_values():
    assert hw.motor_kt_nm_per_a("RMD-X6-P20-60-V4") == 2.1
    assert hw.motor_kt_nm_per_a("RMD-X8-P20-120-V4") == 2.4
    assert hw.motor_kt_nm_per_a("RMD-X10-S2-V3-1:35") == 7.46
    assert hw.motor_kt_nm_per_a("RMD-X10-V3-1:7") == 2.31
    assert hw.motor_kt_nm_per_a("RMD-X8-Pro-V2-1:9") == 2.6
    assert hw.motor_kt_nm_per_a("RMD-X10-P20-200-V4.1") is None
    for m in hw.MOTOR_MODELS:
        if m.startswith("EPS-CEM-60"):
            assert hw.motor_kt_nm_per_a(m) is None


def test_catalog_kt_matches_rated_torque_over_rated_current_within_5pct():
    # rated torque (MotorModel) / rated current (vendor sheets) for the models whose rated torque matches the sheet
    rated_current = {"RMD-X6-P20-60-V4": 9.5, "RMD-X8-P20-120-V4": 17.6, "RMD-X10-S2-V3-1:35": 6.7,
                     "RMD-X10-V3-1:7": 6.5}
    for m, i in rated_current.items():
        ratio = hw.MOTOR_MODELS[m].rated_torque / i
        assert abs(hw.motor_kt_nm_per_a(m) / ratio - 1.0) < 0.05, m


def test_override_wins_and_is_validated():
    assert hw.motor_kt_nm_per_a("RMD-X10-P20-200-V4.1", {"RMD-X10-P20-200-V4.1": 3.0}) == 3.0
    assert hw.motor_kt_nm_per_a("RMD-X6-P20-60-V4", {"RMD-X6-P20-60-V4": 1.48}) == 1.48
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="override"):
            hw.motor_kt_nm_per_a("RMD-X6-P20-60-V4", {"RMD-X6-P20-60-V4": bad})
    with pytest.raises(KeyError):
        hw.motor_kt_nm_per_a("RMD-X99")


def test_per_slot_kts_follow_the_map_and_never_borrow():
    m = hw.JOINT_MOTOR_MAPS["final_2026_11_27"]
    kts = hw.motor_kts("final_2026_11_27")
    assert len(kts) == len(MOTOR_NAMES) == 22
    for j, k in zip(MOTOR_NAMES, kts):
        cat = hw.MOTOR_KT_NM_PER_A[m[j]]
        if cat is None:
            assert math.isnan(k), j
        else:
            assert k == cat, j
    st = hw.motor_kt_status("final_2026_11_27")
    assert sorted(st["known"] + st["unknown"]) == sorted(MOTOR_NAMES)
    unknown_models = {m[j] for j in st["unknown"]}
    assert unknown_models <= {"RMD-X10-P20-200-V4.1"} | {x for x in hw.MOTOR_MODELS if x.startswith("EPS-CEM")}


def test_override_closes_unknown_slots():
    ov = {"RMD-X10-P20-200-V4.1": 3.0}
    st = hw.motor_kt_status("final_2026_11_27", ov)
    base = hw.motor_kt_status("final_2026_11_27")
    m = hw.JOINT_MOTOR_MAPS["final_2026_11_27"]
    moved = [j for j in base["unknown"] if m[j] == "RMD-X10-P20-200-V4.1"]
    assert set(moved) <= set(st["known"])
    assert not (set(moved) & set(st["unknown"]))


def test_fallback_uses_per_slot_kt_and_fails_closed_on_unknown():
    kts = np.array(hw.motor_kts("final_2026_11_27"))
    n = kts.size
    tau = np.full(n, 5.0)
    iq = np.full(n, 2.0)
    out_valid = tau_est_with_iq_fallback(tau, np.ones(n, np.uint8), iq, kts)
    assert np.all(out_valid == 5.0)
    out = tau_est_with_iq_fallback(tau, np.zeros(n, np.uint8), iq, kts)
    known = np.isfinite(kts)
    np.testing.assert_allclose(out[known], (2.0 * kts[known]).astype(np.float32))
    assert np.all(np.isnan(out[~known]))
