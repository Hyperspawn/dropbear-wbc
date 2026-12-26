"""Item 207: the arm duty screen's rotor inertia is per motor in motor space, not the serial MJCF's legacy armature.

``data/robot/dropbear_serial.xml`` carries the legacy ``surrogate_actuators`` (DROPBEAR_CFG) joint armature (0.36x the
hw value on every arm joint); ``tools/motion_duty_screen.py`` used it inside ``mj_inverse`` for the dynamic basis.
The plant is now rigid body only and the dynamic basis adds ``MotorModel.armature * qdd_motor`` for the screened map.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pytest

import sdk_test_paths  # noqa: F401  (adds source/)

sys.path.insert(0, str(sdk_test_paths.ROOT / "tools"))
import motion_duty_screen as mds  # noqa: E402

mujoco = pytest.importorskip("mujoco")

from dropbear_wbc.robots.hw_motor_specs import JOINT_MOTOR_MAPS, MOTOR_MODELS  # noqa: E402

ROOT = sdk_test_paths.ROOT
STAND = ROOT / "data/motions/synthetic/stand.npz"
LEGACY_XML = ROOT / "data/robot/dropbear_serial.xml"
HW_V1_XML = ROOT / "data/robot/dropbear_serial_hw_v1.xml"


@pytest.fixture(scope="module")
def plant():
    return mds.ArmDutyPlant()


def _arm_armature(plant, map_name):
    mm = JOINT_MOTOR_MAPS[map_name]
    return np.array([MOTOR_MODELS[mm[plant.motor_names[j]]].armature for j in plant.arm_motors])


def _sine_clip(tmp_path, motor, amp=0.3, f_hz=0.5, frames=501):
    """Stand clip with one arm motor swinging amp*sin(2 pi f t) about its stand value; root still."""
    z = dict(np.load(STAND, allow_pickle=True))
    fps = float(z["fps"])
    t = np.arange(frames) / fps
    q = np.repeat(z["motor_target"][:1], frames, axis=0)
    mn = [str(n) for n in z["motor_names"]]
    q[:, mn.index(motor)] += amp * np.sin(2 * np.pi * f_hz * t)
    z["motor_target"] = q
    for k in ("body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"):
        z[k] = np.repeat(z[k][:1], frames, axis=0)
        if k in ("body_lin_vel_w", "body_ang_vel_w"):
            z[k][:] = 0.0
    p = tmp_path / f"sine_{motor}.npz"
    np.savez(p, **z)
    return p, t


def test_plant_carries_no_armature_and_keeps_the_legacy_values_for_audit(plant):
    leg = mujoco.MjModel.from_xml_path(str(LEGACY_XML))
    hw = mujoco.MjModel.from_xml_path(str(HW_V1_XML))
    assert np.all(plant.m.dof_armature == 0.0)
    assert np.array_equal(plant.plant_armature, leg.dof_armature)
    # the reason: the legacy arm armature is ~0.36x hw_v1 on every arm semantic joint
    for n in ("left_shoulder_pitch", "right_shoulder_roll", "left_elbow", "right_wrist_roll"):
        a = leg.dof_armature[leg.jnt_dofadr[leg.joint(n).id]]
        b = hw.dof_armature[hw.jnt_dofadr[hw.joint(n).id]]
        assert 0.33 < a / b < 0.39, (n, a, b)
    # same rigid body either way: masses and inertias of the hw export equal the legacy model
    assert np.allclose(leg.body_mass, hw.body_mass) and np.allclose(leg.body_inertia, hw.body_inertia)
    assert plant.xml_path.endswith("dropbear_serial.xml")


def test_rotor_term_is_armature_times_motor_acceleration(plant, tmp_path):
    p, t = _sine_clip(tmp_path, "LH_pitch")
    c = mds.load_clip(p)
    ra = _arm_armature(plant, "user_2026_09_25")
    t0 = plant.screen_torques(c)
    t1 = plant.screen_torques(c, rotor_armature=ra)
    assert "dynamic_rotor" not in t0 and t1["dynamic_rotor"].shape == t1["dynamic"].shape
    assert np.array_equal(t1["static"], t0["static"])  # gravity basis never sees rotor inertia
    assert np.allclose(t1["dynamic"] - t0["dynamic"], t1["dynamic_rotor"], atol=1e-12)
    k = [plant.motor_names[j] for j in plant.arm_motors].index("LH_pitch")
    w = 2 * np.pi * 0.5
    want = -ra[k] * 0.3 * w * w * np.sin(w * t)
    mid = slice(50, -50)  # away from the gradient / low-pass edges
    got = t1["dynamic_rotor"][mid, k]
    # 6 Hz Gaussian low-pass at 0.5 Hz: |H| = exp(-(w sigma)^2 / 2) twice (position and velocity) -> > 0.99
    assert np.max(np.abs(got - want[mid])) < 0.02 * ra[k] * 0.3 * w * w
    others = np.delete(t1["dynamic_rotor"], k, axis=1)
    assert np.max(np.abs(others)) < 1e-9  # only the moving motor's rotor


def test_rotor_armature_is_validated(plant, tmp_path):
    p, _ = _sine_clip(tmp_path, "LH_pitch", frames=60)
    c = mds.load_clip(p)
    n = len(plant.arm_motors)
    for bad in (np.ones(n - 1), np.full(n, np.nan), -np.ones(n)):
        with pytest.raises(ValueError):
            plant.screen_torques(c, rotor_armature=bad)
    assert "dynamic_rotor" not in plant.screen_torques(c, dynamic=False, rotor_armature=np.ones(n))


@pytest.mark.parametrize("map_name", ["user_2026_09_25", "final_2026_11_27"])
def test_screen_uses_the_screened_maps_rotor_and_records_it(plant, tmp_path, map_name):
    p, _ = _sine_clip(tmp_path, "RH_pitch", amp=0.4, f_hz=1.0)
    res = mds.screen([p], map_name, plant=plant)
    ra = _arm_armature(plant, map_name)
    arm = [plant.motor_names[j] for j in plant.arm_motors]
    ri = res["rotor_inertia"]
    assert ri["basis"] == "motor_space"
    assert ri["armature_kgm2"] == {n: pytest.approx(a) for n, a in zip(arm, ra)}
    json.dumps(res)  # serialisable
    # the dynamic numbers equal a manual run with that map's rotor
    c = mds.load_clip(p)
    tt = plant.screen_torques(c, rotor_armature=ra)
    mm = JOINT_MOTOR_MAPS[map_name]
    k = arm.index("RH_pitch")
    peak = MOTOR_MODELS[mm["RH_pitch"]].peak_torque
    assert res["clips"][0]["motors"]["RH_pitch"]["dynamic"]["peak"] == pytest.approx(
        float(np.max(np.abs(tt["dynamic"][:, k]))) / peak)
    st = mds.screen([p], map_name, plant=plant, dynamic=False)
    assert "rotor_inertia" not in st


def test_hw_xml_plant_now_screens_identically_to_the_legacy_plant(tmp_path):
    """With the plant's armature zeroed the MJCF variant no longer matters (same kinematics and masses)."""
    p, _ = _sine_clip(tmp_path, "LH_elbow_joint", amp=0.2, f_hz=1.0, frames=200)
    a = mds.screen([p], plant=mds.ArmDutyPlant())
    b = mds.screen([p], plant=mds.ArmDutyPlant(xml=HW_V1_XML))
    for n, r in a["clips"][0]["motors"].items():
        for kind in ("static", "dynamic"):
            assert r[kind]["peak"] == pytest.approx(b["clips"][0]["motors"][n][kind]["peak"], rel=1e-9, abs=1e-12), (n, kind)
