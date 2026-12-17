"""hw-map surrogates for the DERIVED serial model + URDF export (item 62, dropbear-backlog notes/62)."""
from __future__ import annotations

import json
import shutil

import numpy as np
import pytest

import sdk_test_paths  # noqa: F401  (adds source/ to sys.path)
from dropbear_wbc.kinematics import serial_hw_actuators as sh
from dropbear_wbc.robots import hw_motor_specs as hw


@pytest.fixture(scope="module")
def jac_si():
    return sh.standing_jacobian(), sh.semantic_index()


def test_legacy_reproduces_shipped_json(jac_si):
    jac, si = jac_si
    shipped = json.loads(sh.SERIAL_META.read_text())["surrogate_actuators"]["joints"]
    leg = sh.legacy_surrogates(jac, si)
    for jn, s in shipped.items():
        for k in ("effort", "kp", "kd", "armature"):
            assert leg[jn][k] == pytest.approx(s[k], rel=1e-6), (jn, k)


# v4_arms_2026_10_20 (sim study) and final_2026_11_29 (the final build) have X8-120 at shoulder pitch and roll (120 N*m
# peak); the final build moves shoulder pitch to X10-200 and has X8-120 at the elbow: deliberately stronger arms than the
# legacy 40 N*m surrogate
STRONG_ARM_MAPS = ("v4_arms_2026_10_20", "final_2026_11_29")


@pytest.mark.parametrize("map_name", sorted(m for m in hw.JOINT_MOTOR_MAPS if m not in STRONG_ARM_MAPS))
def test_hw_surrogate_never_stronger_than_legacy_and_heavier_geared(jac_si, map_name):
    jac, si = jac_si
    leg, sur = sh.legacy_surrogates(jac, si), sh.hw_surrogates(jac, si, map_name)
    for jn in si:
        assert 0 < sur[jn]["effort_rated"] < sur[jn]["effort_peak"] <= leg[jn]["effort"] + 1e-6, jn
        assert sur[jn]["armature"] > leg[jn]["armature"], jn
        assert sur[jn]["velocity"] > 0 and sur[jn]["motors"], jn


@pytest.mark.parametrize("map_name", STRONG_ARM_MAPS)
def test_strong_arm_maps_exceed_legacy_only_in_the_arms(jac_si, map_name):
    jac, si = jac_si
    leg, sur = sh.legacy_surrogates(jac, si), sh.hw_surrogates(jac, si, map_name)
    stronger = {jn for jn in si if sur[jn]["effort_peak"] > leg[jn]["effort"] + 1e-6}
    assert stronger and all(jn.split("_", 1)[1].startswith(("shoulder", "elbow")) for jn in stronger), stronger
    for jn in si:
        assert 0 < sur[jn]["effort_rated"] < sur[jn]["effort_peak"], jn
        assert sur[jn]["armature"] > leg[jn]["armature"], jn
        assert sur[jn]["velocity"] > 0 and sur[jn]["motors"], jn


def test_hw_v1_legs_are_much_weaker_than_shipped(jac_si):
    """Pins the notes/62 finding: shipped serial legs are 2-5x the user's motor map at the stand."""
    jac, si = jac_si
    leg, sur = sh.legacy_surrogates(jac, si), sh.hw_surrogates(jac, si, "user_2026_09_25")
    ratio = {jn: leg[jn]["effort"] / sur[jn]["effort_peak"] for jn in si}
    for s in ("left", "right"):
        assert ratio[f"{s}_knee"] > 4.5 and ratio[f"{s}_hip_roll"] > 4.5 and ratio[f"{s}_hip_pitch"] > 2.0
        assert sur[f"{s}_hip_pitch"]["armature"] / leg[f"{s}_hip_pitch"]["armature"] > 50


def test_single_motor_joint_matches_motor_model(jac_si):
    jac, si = jac_si
    sur = sh.hw_surrogates(jac, si, "user_2026_09_25")
    s = sur["left_shoulder_pitch"]  # one X10 1:7 (LH_yaw), |J| ~ 1
    assert list(s["motors"].values()) == ["RMD-X10-V3-1:7"]
    assert s["effort_peak"] == pytest.approx(40.0, rel=1e-3)
    assert s["armature"] == pytest.approx(hw.MOTOR_MODELS["RMD-X10-V3-1:7"].armature, rel=1e-3)


def test_hw_mjcf_and_urdf_roundtrip(tmp_path, jac_si):
    mujoco = pytest.importorskip("mujoco")
    jac, si = jac_si
    sur = sh.hw_surrogates(jac, si, "user_2026_09_25")
    src = mujoco.MjModel.from_xml_path(str(sh.SERIAL_XML))
    shutil.copytree(sh.SERIAL_XML.parent / "meshes", tmp_path / "meshes")
    (tmp_path / "hw.xml").write_text(sh.hw_mjcf_text(sh.SERIAL_XML.read_text(), sur, "user_2026_09_25"))
    mh = mujoco.MjModel.from_xml_path(str(tmp_path / "hw.xml"))
    assert mh.body_mass.sum() == pytest.approx(src.body_mass.sum())
    for jn, s in sur.items():
        j = mujoco.mj_name2id(mh, mujoco.mjtObj.mjOBJ_JOINT, jn)
        a = mujoco.mj_name2id(mh, mujoco.mjtObj.mjOBJ_ACTUATOR, jn)
        assert mh.dof_armature[mh.jnt_dofadr[j]] == pytest.approx(s["armature"], abs=1e-5)
        assert mh.actuator_forcerange[a, 1] == pytest.approx(s["effort_peak"], abs=0.01)
        assert mh.actuator_gainprm[a, 0] == pytest.approx(s["kp"], abs=1e-3)
    txt = sh.urdf_text(src, sur, "user_2026_09_25").replace(
        '<robot name="dropbear_serial_user_2026_09_25">',
        '<robot name="rt"><mujoco><compiler meshdir="meshes" discardvisual="false" fusestatic="false" strippath="true"/></mujoco>')
    (tmp_path / "rt.urdf").write_text(txt)
    mu = mujoco.MjModel.from_xml_path(str(tmp_path / "rt.urdf"))
    assert mu.body_mass.sum() == pytest.approx(src.body_mass.sum(), rel=1e-9)
    ds, du = mujoco.MjData(src), mujoco.MjData(mu)
    rng = np.random.default_rng(0)
    hinges = [j for j in range(src.njnt) if src.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    for _ in range(50):
        for j in hinges:
            v = rng.uniform(*src.jnt_range[j])
            jn = mujoco.mj_id2name(src, mujoco.mjtObj.mjOBJ_JOINT, j)
            ds.qpos[src.jnt_qposadr[j]] = v
            du.qpos[mu.jnt_qposadr[mujoco.mj_name2id(mu, mujoco.mjtObj.mjOBJ_JOINT, jn)]] = v
        mujoco.mj_kinematics(src, ds)
        mujoco.mj_kinematics(mu, du)
        ps, pu = (mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis") for m in (src, mu))
        rs, ru = ds.xmat[ps].reshape(3, 3), du.xmat[pu].reshape(3, 3)
        for b in range(1, src.nbody):
            bu = mujoco.mj_name2id(mu, mujoco.mjtObj.mjOBJ_BODY, mujoco.mj_id2name(src, mujoco.mjtObj.mjOBJ_BODY, b))
            assert bu >= 0
            np.testing.assert_allclose(rs.T @ (ds.xpos[b] - ds.xpos[ps]), ru.T @ (du.xpos[bu] - du.xpos[pu]), atol=1e-7)
            np.testing.assert_allclose(rs.T @ (ds.xipos[b] - ds.xpos[ps]), ru.T @ (du.xipos[bu] - du.xpos[pu]), atol=1e-7)


@pytest.mark.parametrize("profile,map_name", [("hw_cem6", "cem6_2026_10_16"), ("hw_v4", "v4_2026_10_16"),
                                              ("hw_final", "final_2026_11_29"), ("hw_v1", "user_2026_09_25"),
                                              ("hw_v1_cad", "cad_usd")])
def test_current_build_surrogates_are_up_to_date(jac_si, profile, map_name):
    """The committed surrogate JSON matches what the exporter computes from hw_motor_specs today."""
    jac, si = jac_si
    path = sh.SERIAL_XML.parent / f"dropbear_serial_{profile}.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    assert meta["map"] == map_name and meta["profile"] == profile
    fresh = sh.profile_surrogates(profile, jac)
    for j, rec in fresh.items():
        for k in ("effort_peak", "effort_rated", "velocity", "armature", "kp", "kd"):
            assert meta["joints"][j][k] == pytest.approx(rec[k], rel=1e-6, abs=1e-9), (j, k)


def test_linkage_joints_use_the_weakest_ratio(jac_si):
    """Knee and elbow go through a linkage whose ratio changes over the range: the exported effort is the smallest
    torque over the range, never more than the stand value, and the coupled joints keep the stand J."""
    jac, si = jac_si
    stand = sh.hw_surrogates(jac, si, "final_2026_11_29")
    sur = sh.profile_surrogates("hw_final", jac)
    lut = {jn for jn, s in sur.items() if "effort_peak_stand" in s}
    assert lut == {f"{s}_{j}" for s in ("left", "right") for j in ("knee", "elbow")}
    for jn in lut:
        assert sur[jn]["effort_peak_stand"] == pytest.approx(stand[jn]["effort_peak"])
        assert sur[jn]["effort_peak"] < sur[jn]["effort_peak_stand"]
        assert sur[jn]["velocity"] <= stand[jn]["velocity"] + 1e-9
    assert sur["left_knee"]["effort_peak"] == pytest.approx(78.8, abs=0.1)
    assert sur["left_elbow"]["effort_peak"] == pytest.approx(22.7, abs=0.1)
    for jn in set(si) - lut:
        assert sur[jn]["effort_peak"] == pytest.approx(stand[jn]["effort_peak"]), jn


def test_profile_gain_overrides_reach_the_export(jac_si):
    """hw_final runs the elbows at (200, 4) instead of the arm role's (50, 2); the serial servos follow."""
    jac, si = jac_si
    base = sh.hw_surrogates(jac, si, "final_2026_11_29")
    sur = sh.profile_surrogates("hw_final", jac)
    assert hw.HW_PROFILE_OPTIONS["hw_final"]["gain_overrides"]["LH_elbow_joint"] == (200.0, 4.0)
    for s in ("left", "right"):
        assert sur[f"{s}_elbow"]["kp"] == pytest.approx(4.0 * base[f"{s}_elbow"]["kp"])
        assert sur[f"{s}_elbow"]["kd"] == pytest.approx(2.0 * base[f"{s}_elbow"]["kd"])
        assert sur[f"{s}_knee"]["kp"] == pytest.approx(base[f"{s}_knee"]["kp"])


def test_serial_mass_offsets_match_plant():
    """The serial export carries the same motor-swap mass as the plant (hw_motor_specs.motor_mass_offsets)."""
    import re

    from dropbear_wbc.kinematics import serial_hw_actuators as sh
    from dropbear_wbc.robots.hw_motor_specs import motor_mass_offsets

    xml = sh.SERIAL_XML.read_text()
    total = lambda t: sum(float(m) for m in re.findall(r'<inertial [^>]*?mass="([^"]+)"', t))  # noqa: E731
    for prof in ("hw_final", "hw_cem6", "hw_v1"):
        offs = sh.serial_mass_offsets(prof)
        want = sum(motor_mass_offsets(prof).values())
        assert abs(sum(offs.values()) - want) < 1e-3
        assert abs(total(sh.apply_mass_offsets_xml(xml, offs)) - (total(xml) + want)) < 1e-3
