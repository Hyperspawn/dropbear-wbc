"""Item 447: deploy-map derived iq Kt for the HAL iq*Kt fallback, with basis and provenance."""
from __future__ import annotations

import json
import math

import pytest

import sdk_test_paths  # noqa: F401

from dropbear_wbc.robots import hw_motor_specs as h

MAP = "final_2026_11_27"


def test_by_slot_matches_motor_kts_and_omits_unknown():
    kts = h.motor_kts(MAP)
    by_slot = h.iq_kt_by_slot(MAP)
    assert by_slot == {i: k for i, k in enumerate(kts) if math.isfinite(k)}
    knees = {h.MOTOR_NAMES.index("LL_knee_actuator_joint"), h.MOTOR_NAMES.index("RL_knee_actuator_joint")}
    assert knees.isdisjoint(by_slot) and len(by_slot) == len(h.MOTOR_NAMES) - 2


def test_peak_basis_scales_table_by_inv_sqrt2():
    rms, peak = h.iq_kt_by_slot(MAP, iq_basis="rms"), h.iq_kt_by_slot(MAP, iq_basis="peak")
    assert rms.keys() == peak.keys()
    for s in rms:
        assert peak[s] == pytest.approx(rms[s] / math.sqrt(2.0), rel=1e-12)


def test_overrides_win_and_are_not_rescaled():
    ov = {"RMD-X6-P20-60-V4": 1.55, "RMD-X10-P20-200-V4.1": 6.0}
    by_slot = h.iq_kt_by_slot(MAP, ov, iq_basis="peak")
    jm = h.JOINT_MOTOR_MAPS[MAP]
    for s, j in enumerate(h.MOTOR_NAMES):
        if jm[j] in ov:
            assert by_slot[s] == ov[jm[j]]
    assert len(by_slot) == len(h.MOTOR_NAMES)


def test_bad_basis_and_bad_override_raise():
    with pytest.raises(ValueError):
        h.iq_kt_by_slot(MAP, iq_basis="amplitude")
    with pytest.raises(ValueError):
        h.iq_kt_by_slot(MAP, {"RMD-X6-P20-60-V4": -1.0})


def test_run_info_is_json_safe_and_records_provenance():
    info = h.iq_kt_run_info(MAP, {"RMD-X6-P20-60-V4": 1.5}, iq_basis="peak")
    json.dumps(info, allow_nan=False)
    assert info["iq_basis"] == "peak" and info["bench_confirmed"] is False
    assert info["unknown"] == ["LL_knee_actuator_joint", "RL_knee_actuator_joint"]
    src = {e["model"]: e["source"] for e in info["slots"]}
    assert src["RMD-X6-P20-60-V4"] == "override" and src["RMD-X8-P20-120-V4"] == "table"
    assert src["RMD-X10-P20-200-V4.1"] == "unknown"
    assert [e["slot"] for e in info["slots"]] == list(range(len(h.MOTOR_NAMES)))


def test_bench_confirmed_only_when_every_used_slot_is_overridden():
    models = {h.JOINT_MOTOR_MAPS[MAP][j] for j in h.MOTOR_NAMES}
    ov = {m: 2.0 for m in models if h.MOTOR_KT_NM_PER_A[m] is not None}
    assert h.iq_kt_run_info(MAP, ov)["bench_confirmed"] is True
    ov.pop(next(iter(ov)))
    assert h.iq_kt_run_info(MAP, ov)["bench_confirmed"] is False
