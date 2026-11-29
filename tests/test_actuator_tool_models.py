"""The actuator viewer and dashboard know every motor model the actuator profiles can put on the robot."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "source"))

from dropbear_wbc.robots import hw_motor_specs as hw  # noqa: E402


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def viewer():
    return _load("build_actuator_viewer")


def test_viewer_has_the_final_build(viewer):
    ids = [b[0] for b in viewer.BUILDS]
    assert "hw_final" in ids
    for _, _, profile, _ in viewer.BUILDS:
        assert profile in hw.HW_PROFILE_MAPS


def test_viewer_models_cover_every_build_profile(viewer):
    for bid, _, profile, _ in viewer.BUILDS:
        used = set(hw.JOINT_MOTOR_MAPS[hw.HW_PROFILE_MAPS[profile]].values())
        missing = used - set(viewer.MODEL)
        assert not missing, (bid, sorted(missing))


def test_viewer_model_rows_match_the_motor_twin(viewer):
    for name, (short, rated_rpm, _) in viewer.MODEL.items():
        m = hw.MOTOR_MODELS[name]
        no_load_rpm = m.no_load_speed * 60 / (2 * 3.141592653589793)
        assert short and 0 < rated_rpm <= no_load_rpm + 1e-6, name


def test_viewer_final_build_puts_x6_60_on_ankles_shoulder_roll_elbows(viewer):
    for jn in hw.X6_60_FINAL_JOINTS:
        e = viewer.motor_entry(hw.JOINT_MOTOR_MAPS[hw.HW_PROFILE_MAPS["hw_final"]][jn], hw.JOINT_ROLES[jn], jn,
                               "hw_final", {})
        assert e["short"] == "X6-60" and e["no_load_rpm"] == 176.0 and e["rated_rpm"] == 153
        assert e["market_usd"] is None  # unknown price stays unknown, never 0
    hip = hw.JOINT_MOTOR_MAPS[hw.HW_PROFILE_MAPS["hw_final"]]["LL_hip_joint"]
    assert hip == hw.JOINT_MOTOR_MAPS[hw.HW_PROFILE_MAPS["hw_v4"]]["LL_hip_joint"]


def test_dashboard_short_names_cover_every_motor_model():
    pytest.importorskip("PIL")
    dash = _load("render_actuator_dashboard")
    missing = set(hw.MOTOR_MODELS) - set(dash.MODEL_SHORT)
    assert not missing, sorted(missing)
    assert dash.MODEL_SHORT["RMD-X6-P20-60-V4"] == "X6-60"
    assert len(set(dash.MODEL_SHORT.values())) == len(dash.MODEL_SHORT)
