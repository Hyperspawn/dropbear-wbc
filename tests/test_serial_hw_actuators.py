"""hw-map surrogates for the DERIVED serial model + URDF export (item 62, dropbear-backlog notes/62)."""
from __future__ import annotations

import hashlib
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


# v4_arms_2026_10_20 is a sim study with X8-120 shoulders (120 N*m peak), deliberately stronger than the legacy 40 N*m arms;
# final_2026_11_27 (item 405) has X6-60 shoulder rolls (60 N*m) and elbows, also stronger (tests/test_hw_final_profile.py)
@pytest.mark.parametrize("map_name", sorted(m for m in hw.JOINT_MOTOR_MAPS
                                            if m not in ("v4_arms_2026_10_20", "final_2026_11_27")))
def test_hw_surrogate_never_stronger_than_legacy_and_heavier_geared(jac_si, map_name):
    jac, si = jac_si
    leg, sur = sh.legacy_surrogates(jac, si), sh.hw_surrogates(jac, si, map_name)
    for jn in si:
        assert 0 < sur[jn]["effort_rated"] < sur[jn]["effort_peak"] <= leg[jn]["effort"] + 1e-6, jn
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
        for s in range(src.nsite):  # item 209: site frames survive a MuJoCo URDF import as fixed child bodies
            bu = mujoco.mj_name2id(mu, mujoco.mjtObj.mjOBJ_BODY, mujoco.mj_id2name(src, mujoco.mjtObj.mjOBJ_SITE, s))
            assert bu >= 0
            np.testing.assert_allclose(rs.T @ (ds.site_xpos[s] - ds.xpos[ps]), ru.T @ (du.xpos[bu] - du.xpos[pu]), atol=1e-7)
            np.testing.assert_allclose(rs.T @ ds.site_xmat[s].reshape(3, 3), ru.T @ du.xmat[bu].reshape(3, 3), atol=1e-7)


COMMITTED_HW_JSON = sorted(sh.SERIAL_XML.parent.glob("dropbear_serial_hw_*.json"))


@pytest.mark.parametrize("path", COMMITTED_HW_JSON, ids=lambda p: p.stem)
def test_committed_surrogates_are_up_to_date(jac_si, path):
    """Every committed hw surrogate (JSON + MJCF) matches what tools/export_serial_hw.py computes from hw_motor_specs
    today, field by field; a motor-map or motor-model edit without a re-export fails here."""
    jac, si = jac_si
    meta = json.loads(path.read_text(encoding="utf-8"))
    profile, map_name = path.stem.removeprefix("dropbear_serial_"), meta["map"]
    assert meta["profile"] == profile
    assert hw.HW_PROFILE_MAPS.get(profile, map_name) == map_name, (profile, map_name)
    assert meta["sha256_newlines"] == "lf"  # newline-insensitive pin (item 374)
    assert meta["source_xml_sha256"] == hashlib.sha256(sh.SERIAL_XML.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    fresh = sh.hw_surrogates(jac, si, map_name)
    assert set(meta["joints"]) == set(fresh)
    for j, rec in fresh.items():
        assert set(meta["joints"][j]) == set(rec), j
        for k, v in rec.items():
            if isinstance(v, float):
                assert meta["joints"][j][k] == pytest.approx(v, rel=1e-9, abs=1e-12), (j, k)
            else:
                assert meta["joints"][j][k] == v, (j, k)
    xml = path.with_suffix(".xml")
    assert xml.read_text(encoding="utf-8") == sh.hw_mjcf_text(sh.SERIAL_XML.read_text(), fresh, map_name)


def test_current_builds_have_committed_surrogates():
    """Build A / Build B and their power-consistent CEM-60 replays (notes/213) all ship a surrogate."""
    have = {p.stem.removeprefix("dropbear_serial_") for p in COMMITTED_HW_JSON}
    assert {"hw_cem6", "hw_v4", "hw_cem6_p330", "hw_v2ie_p330"} <= have


def test_p330_differs_only_in_the_torque_speed_line(jac_si):
    """P330 halves the CEM-60 saturation (240 -> 120 N*m): same peak/velocity/armature, so identical MJCF, but the
    full 75 N*m knee torque ends at 30 rpm motor-equivalent instead of 55 rpm."""
    jac, si = jac_si
    a, b = sh.hw_surrogates(jac, si, "cem6_2026_10_16"), sh.hw_surrogates(jac, si, "cem6_p330_2026_10_20")
    for j in a:
        for k in ("effort_peak", "effort_rated", "velocity", "armature", "kp", "kd"):
            assert a[j][k] == b[j][k], (j, k)
    knee = "left_knee"
    assert b[knee]["effort_saturation"] == pytest.approx(0.5 * a[knee]["effort_saturation"], rel=1e-9)
    w = 0.5 * b[knee]["velocity"]  # half no-load speed: the P330 line is below peak, the old one is not
    assert sh.envelope_effort(a[knee], w) == pytest.approx(a[knee]["effort_peak"])
    assert sh.envelope_effort(b[knee], w) < 0.85 * a[knee]["effort_peak"]
    xml = sh.SERIAL_XML.read_text()
    assert sh.hw_mjcf_text(xml, a, "m") == sh.hw_mjcf_text(xml, b, "m")


def test_envelope_effort_single_motor_matches_motor_model(jac_si):
    jac, si = jac_si
    rec = sh.hw_surrogates(jac, si, "cem6_p330_2026_10_20")["left_knee"]
    m = hw.MOTOR_MODELS["EPS-CEM-60-V2-P330"]
    g = m.no_load_speed / rec["velocity"]  # |J| of the single knee motor (velocity = no-load / |J|)
    for frac in (0.0, 0.3, 0.6, 0.9, 1.0, 1.2):
        w = frac * rec["velocity"]
        assert sh.envelope_effort(rec, w) == pytest.approx(g * hw.envelope_torque(m, g * w), rel=1e-9, abs=1e-9)

def _load_export_tool():
    import importlib.util

    spec = importlib.util.spec_from_file_location("export_serial_hw", sh.SERIAL_XML.parents[2] / "tools" / "export_serial_hw.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _lf_bytes(data: bytes) -> bytes:
    """Normalize CRLF/CR to LF so a Windows autocrlf (or editor) working tree still matches a fresh LF export."""
    return data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")


@pytest.mark.parametrize("path", COMMITTED_HW_JSON, ids=lambda p: p.stem)
def test_committed_surrogate_files_equal_a_fresh_export(tmp_path, path):
    """Byte-for-byte staleness gate over all three committed artefacts (JSON incl. legacy/method/sha, MJCF, URDF):
    re-run tools/export_serial_hw.py for the file's map into tmp and compare. Catches edits the field-level test
    above does not see (URDF inertials/limits, legacy block, schema/method text, hand edits).

    Newlines are normalized (CRLF/CR -> LF) on both sides before equality so a core.autocrlf=true checkout does
    not fail spuriously; a real content change still fails. data/robot/*.{json,xml,urdf} are also eol=lf in
    .gitattributes so clean checkouts stay LF."""
    tool = _load_export_tool()
    meta = json.loads(path.read_text(encoding="utf-8"))
    profile = path.stem.removeprefix("dropbear_serial_")
    assert tool.PROFILE_FOR_MAP[meta["map"]] == profile, (profile, meta["map"])
    assert tool.main(["--map", meta["map"], "--out", str(tmp_path)]) == 0
    for suffix in (".json", ".xml", ".urdf"):
        committed, fresh = path.with_suffix(suffix), tmp_path / f"{path.stem}{suffix}"
        assert committed.exists(), f"{committed.name} missing: run tools/export_serial_hw.py --map {meta['map']}"
        assert _lf_bytes(committed.read_bytes()) == _lf_bytes(fresh.read_bytes()), (
            f"{committed.name} is stale: run tools/export_serial_hw.py --map {meta['map']}")


# ---- item 209: MJCF collision boxes and sites in the URDF export ------------------------------------------------------
EXPECTED_COLLISIONS = {"torso": "pelvis", "left_foot_sole": "left_ankle_roll_link", "right_foot_sole": "right_ankle_roll_link",
                       "left_hand": "left_wrist_roll_link", "right_hand": "right_wrist_roll_link"}
EXPECTED_SITES = {
    "usd_world": "pelvis",
    "usd_LL_RMD_X10_S2_MIR4__3_Stator_1": "left_hip_yaw_link",
    "usd_LL_double_bracket_10deg_MIR_MIR_MIR_1": "left_knee_link",
    "usd_LL_skateboard_bearing_left_2": "left_ankle_roll_link",
    "left_sole": "left_ankle_roll_link",
    "usd_RL_RMD_X10_S2_MIR4__3_Stator_1": "right_hip_yaw_link",
    "usd_RL_double_bracket_10deg_MIR_MIR_MIR_1": "right_knee_link",
    "usd_RL_skateboard_bearing_left_2": "right_ankle_roll_link",
    "right_sole": "right_ankle_roll_link",
    "usd_LH_RMD_X8_Pro_MIR8_MIR1__3__1": "left_shoulder_yaw_link",
    "usd_LH_6mm_bearing__4__1": "left_elbow_link",
    "usd_LH_shoulder_ex_al_interface_1": "left_wrist_roll_link",
    "usd_RH_RMD_X8_Pro_MIR8_MIR1__3__1": "right_shoulder_yaw_link",
    "usd_RH_6mm_bearing__4__1": "right_elbow_link",
    "usd_RH_shoulder_ex_al_interface_1": "right_wrist_roll_link",
    "usd_head_5mm_ujoint_base__5__1": "torso_link",
    "usd_head_u_joint_center__8__1": "head_link",
}


def _rpy_mat(rpy):
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return (np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
            @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]))


def _axis_angle(axis, a):
    k = np.asarray(axis, float) / np.linalg.norm(axis)
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * kx + (1 - np.cos(a)) * kx @ kx


def _origin(el):
    o = el.find("origin")
    assert o is not None, el.get("name")
    return (np.array([float(v) for v in o.get("xyz").split()]),
            _rpy_mat([float(v) for v in o.get("rpy").split()]))


def urdf_fk(text, q, root_pos=np.zeros(3), root_rot=np.eye(3)):
    """Independent pure-numpy URDF FK (fixed-axis rpy, revolute axis in the child frame): link world poses
    {link: (p, R)} and collision boxes {name: (p, R, size)}; the single root link is placed at (root_pos, root_rot)."""
    import xml.etree.ElementTree as ET

    robot = ET.fromstring(text)
    joints = robot.findall("joint")
    children = {j.find("child").get("link") for j in joints}
    roots = [ln.get("name") for ln in robot.findall("link") if ln.get("name") not in children]
    assert len(roots) == 1, roots
    pose = {roots[0]: (np.asarray(root_pos, float), np.asarray(root_rot, float))}
    pending = list(joints)
    while pending:
        rest = []
        for j in pending:
            par = j.find("parent").get("link")
            if par not in pose:
                rest.append(j)
                continue
            pp, pr = pose[par]
            xyz, ro = _origin(j)
            rot = pr @ ro
            if j.get("type") == "revolute":
                rot = rot @ _axis_angle([float(v) for v in j.find("axis").get("xyz").split()], q[j.get("name")])
            pose[j.find("child").get("link")] = (pp + pr @ xyz, rot)
        assert len(rest) < len(pending), "URDF joint tree is disconnected"
        pending = rest
    coll = {}
    for link in robot.findall("link"):
        lp, lr = pose[link.get("name")]
        for c in link.findall("collision"):
            xyz, ro = _origin(c)
            coll[c.get("name")] = (lp + lr @ xyz, lr @ ro, np.array([float(v) for v in c.find("geometry/box").get("size").split()]))
    return pose, coll


@pytest.fixture(scope="module")
def serial_model_and_urdf(jac_si):
    mujoco = pytest.importorskip("mujoco")
    jac, si = jac_si
    model = mujoco.MjModel.from_xml_path(str(sh.SERIAL_XML))
    return model, sh.urdf_text(model, sh.hw_surrogates(jac, si, "user_2026_09_25"), "user_2026_09_25")


def test_urdf_has_the_five_collision_boxes_and_seventeen_site_frames(serial_model_and_urdf):
    import xml.etree.ElementTree as ET

    mujoco = pytest.importorskip("mujoco")

    model, txt = serial_model_and_urdf
    robot = ET.fromstring(txt)
    coll = {c.get("name"): ln.get("name") for ln in robot.findall("link") for c in ln.findall("collision")}
    assert coll == EXPECTED_COLLISIONS
    for ln in robot.findall("link"):
        for c in ln.findall("collision"):
            g = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, c.get("name"))
            assert model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX and (model.geom_contype[g] or model.geom_conaffinity[g])
            size = np.array([float(v) for v in c.find("geometry/box").get("size").split()])
            np.testing.assert_allclose(size, 2 * model.geom_size[g], rtol=1e-8)
    collidable = [g for g in range(model.ngeom) if model.geom_contype[g] or model.geom_conaffinity[g]]
    assert len(collidable) == 5 and model.nsite == 17
    fixed = {j.get("name"): j for j in robot.findall("joint") if j.get("type") == "fixed"}
    links = {ln.get("name"): ln for ln in robot.findall("link")}
    for site, parent in EXPECTED_SITES.items():
        assert len(links[site]) == 0, f"{site} frame link must be massless/geometry-free"
        j = fixed[f"{site}_fixed"]
        assert (j.find("parent").get("link"), j.find("child").get("link")) == (parent, site)
    assert sorted(EXPECTED_SITES) == sorted(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, s) for s in range(model.nsite))
    assert "5 MJCF collision boxes" in txt and "17 MJCF sites" in txt


def test_urdf_tree_is_valid_with_unique_names(serial_model_and_urdf):
    import xml.etree.ElementTree as ET

    model, txt = serial_model_and_urdf
    robot = ET.fromstring(txt)
    links = [ln.get("name") for ln in robot.findall("link")]
    joints = robot.findall("joint")
    jnames = [j.get("name") for j in joints]
    assert len(links) == len(set(links)) == (model.nbody - 1) + model.nsite == 42
    assert len(jnames) == len(set(jnames)) == len(links) - 1
    assert sum(j.get("type") == "revolute" for j in joints) == 22
    assert sum(j.get("type") == "fixed" for j in joints) == len(links) - 1 - 22
    child = [j.find("child").get("link") for j in joints]
    assert len(child) == len(set(child)), "a link has two parent joints"
    assert set(child) | {"pelvis"} == set(links)
    assert all(j.find("parent").get("link") in links for j in joints)
    pose, _ = urdf_fk(txt, {j.get("name"): 0.0 for j in joints if j.get("type") == "revolute"})
    assert set(pose) == set(links)  # every link reachable from the single root


def _poses(model):
    mujoco = pytest.importorskip("mujoco")

    cal = json.loads(sh.DEFAULT_CALIBRATION.read_text())
    si = sh.semantic_index()
    stand = np.asarray(cal["standing_semantic_pos"], float)
    hinges = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in hinges]
    out = {"zero": {n: 0.0 for n in names}, "stand": {n: float(stand[si[n]]) for n in names}}
    rng = np.random.default_rng(209)
    for k in range(6):
        out[f"random{k}"] = {n: float(rng.uniform(*model.jnt_range[j])) for n, j in zip(names, hinges)}
    return out


def test_urdf_collision_and_site_frames_match_mujoco_fk(serial_model_and_urdf):
    """World-frame parity of all 22 exported frames (5 collision boxes, 17 sites) between MuJoCo (geom_xpos/xmat,
    site_xpos/xmat) and an independent URDF FK, at zero, the stand and 6 random in-range poses with a non-identity
    floating base: |dp| < 1e-6 m, |dR| < 1e-6."""
    mujoco = pytest.importorskip("mujoco")

    model, txt = serial_model_and_urdf
    data = mujoco.MjData(model)
    rng = np.random.default_rng(2090)
    poses = _poses(model)
    assert set(poses) >= {"zero", "stand"} and len(poses) == 8
    assert any(abs(v) > 0.05 for v in poses["stand"].values())
    worst_p = worst_r = 0.0
    for q in poses.values():
        mujoco.mj_resetData(model, data)
        data.qpos[:3] = rng.normal(size=3)
        quat = rng.normal(size=4)
        data.qpos[3:7] = quat / np.linalg.norm(quat)
        for jn, v in q.items():
            data.qpos[model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]] = v
        mujoco.mj_kinematics(model, data)
        pb = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        pose, coll = urdf_fk(txt, q, data.xpos[pb], data.xmat[pb].reshape(3, 3))
        assert set(coll) == set(EXPECTED_COLLISIONS) and set(EXPECTED_SITES) <= set(pose)
        for name in EXPECTED_COLLISIONS:
            g = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            p, r, _ = coll[name]
            worst_p = max(worst_p, np.abs(p - data.geom_xpos[g]).max())
            worst_r = max(worst_r, np.abs(r - data.geom_xmat[g].reshape(3, 3)).max())
        for name in EXPECTED_SITES:
            s = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name)
            p, r = pose[name]
            worst_p = max(worst_p, np.abs(p - data.site_xpos[s]).max())
            worst_r = max(worst_r, np.abs(r - data.site_xmat[s].reshape(3, 3)).max())
        for b in range(1, model.nbody):  # body links too (the FK itself is checked, not only the new frames)
            p, r = pose[mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b)]
            assert np.abs(p - data.xpos[b]).max() < 1e-6 and np.abs(r - data.xmat[b].reshape(3, 3)).max() < 1e-6
    assert worst_p < 1e-6 and worst_r < 1e-6, (worst_p, worst_r)


def test_rpy_is_exact_near_gimbal_lock():
    """The usd_*_6mm_bearing sites sit ~1.8e-5 rad from pitch = -pi/2; asin-based rpy lost 3e-5 rad there."""
    mujoco = pytest.importorskip("mujoco")

    rng = np.random.default_rng(7)
    for p0 in (np.pi / 2, -np.pi / 2):
        for dp in (0.0, 1e-9, 1e-7, 1.8e-5, 1e-3):
            for _ in range(20):
                rpy = (rng.uniform(-np.pi, np.pi), p0 - np.sign(p0) * dp, rng.uniform(-np.pi, np.pi))
                r = _rpy_mat(rpy)
                assert np.abs(_rpy_mat(sh._rpy(r)) - r).max() < 1e-12
    q = np.array([0.4999956868, 0.4999959355, -0.5000042282, 0.5000041494])
    r = np.zeros(9)
    mujoco.mju_quat2Mat(r, q / np.linalg.norm(q))
    assert np.abs(_rpy_mat(sh._rpy(r.reshape(3, 3))) - r.reshape(3, 3)).max() < 1e-10  # asin-based: 3.4e-5


def test_urdf_export_rejects_unsupported_collision_geoms_and_name_clashes(jac_si):
    mujoco = pytest.importorskip("mujoco")
    jac, si = jac_si
    sur = sh.hw_surrogates(jac, si, "user_2026_09_25")
    base = ('<mujoco><worldbody><body name="pelvis"><freejoint/><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>'
            '{extra}</body></worldbody></mujoco>')
    ok = mujoco.MjModel.from_xml_string(base.format(extra='<geom type="box" size="0.1 0.2 0.3"/><site name="imu"/>'))
    txt = sh.urdf_text(ok, sur, "user_2026_09_25")
    assert '<box size="0.2 0.4 0.6"/>' in txt and '<joint name="imu_fixed" type="fixed">' in txt
    with pytest.raises(ValueError, match="box"):
        sh.urdf_text(mujoco.MjModel.from_xml_string(base.format(extra='<geom type="sphere" size="0.1"/>')), sur, "x")
    with pytest.raises(ValueError, match="clashes"):
        sh.urdf_text(mujoco.MjModel.from_xml_string(base.format(extra='<site name="pelvis"/>')), sur, "x")


COMMITTED_HW_URDF = sorted(sh.SERIAL_XML.parent.glob("dropbear_serial_hw_*.urdf"))


@pytest.mark.parametrize("path", COMMITTED_HW_URDF, ids=lambda p: p.stem)
def test_committed_urdf_equals_fresh_urdf_text_with_frames(jac_si, path):
    mujoco = pytest.importorskip("mujoco")
    from dropbear_wbc.kinematics import serial_provenance as sp

    jac, si = jac_si
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    model = mujoco.MjModel.from_xml_path(str(sh.SERIAL_XML))
    fresh = sh.urdf_text(model, sh.hw_surrogates(jac, si, meta["map"]), meta["map"], sp.text_sha256(sh.SERIAL_XML))
    committed = _lf_bytes(path.read_bytes()).decode("utf-8")
    assert committed == fresh, f"{path.name} is stale: run tools/export_serial_hw.py --map {meta['map']}"
    assert committed.count("<collision ") == 5 and committed.count('_fixed" type="fixed">') == 17 + (model.nbody - 1 - 22 - 1)
