"""``tools/motion_duty_screen.py``: pure helpers always; the MJCF screen when mujoco is installed (tests-cpu)."""
from __future__ import annotations

import sys

import numpy as np
import pytest

import sdk_test_paths  # noqa: F401  (adds source/)

sys.path.insert(0, str(sdk_test_paths.ROOT / "tools"))
import motion_duty_screen as mds  # noqa: E402

STAND = sdk_test_paths.ROOT / "data/motions/synthetic/stand.npz"


def test_window_rms_finds_the_held_segment():
    x = np.zeros((500, 2))
    x[200:300, 0] = 3.0  # 2 s hold at 50 Hz
    w = mds.window_rms_max(x, 100)
    assert w[0] == pytest.approx(3.0) and w[1] == 0.0
    assert mds.window_rms_max(x, 1000)[0] == pytest.approx(np.sqrt(0.2) * 3.0)  # shorter than window: whole RMS


def test_longest_run_and_duty_metrics():
    tau = np.zeros((100, 1))
    tau[10:40, 0] = 12.0
    tau[60:65, 0] = -30.0
    m = mds.duty_metrics(tau, 0.02, np.array([10.0]), np.array([25.0]), 0.2)
    assert m["over_s"][0] == pytest.approx(30 * 0.02)
    assert m["over_frac"][0] == pytest.approx(0.35)
    assert m["peak"][0] == pytest.approx(1.2)
    assert mds.severity("peak", m["peak"][0]) == "HIGH"
    assert mds.severity("sus", 1.1) == "warn" and mds.severity("sus", 0.9) == ""


def test_sus_thresholds_follow_the_thermal_model():
    """Item 363: warn = max continuous ratio at ambient, HIGH = same trip time as 1.3x from a 25 C soak."""
    from dropbear_wbc.robots.thermal import DESIGN_AMBIENT_C, ThermalModel
    assert mds.thresholds(25.0)["sus"] == (1.0905, 1.3)  # HIGH parity with the old fixed 1.3x at 25 C
    assert mds.thresholds(35.0)["sus"] == (1.0152, 1.2064)
    assert mds.thresholds(45.0)["sus"] == (0.9339, 1.1064)
    assert DESIGN_AMBIENT_C == 45.0 and mds.thresholds()["sus"] == mds.thresholds(45.0)["sus"]
    for amb in (25.0, 45.0):  # peak / static unchanged at any ambient
        assert mds.thresholds(amb)["peak"] == (1.0, 1.0) and mds.thresholds(amb)["static_sus"] == (0.8, 1.0)
    assert mds.sus_high_trip_s() == pytest.approx(1041.0, abs=0.5)  # 17.35 min (notes/129, notes/362)
    m45 = ThermalModel(45.0)
    assert m45.time_to_trip(mds.thresholds(45.0)["sus"][1], interpolate=True) == pytest.approx(1041.0, abs=1.0)
    assert m45.time_to_trip(0.93, t_max=7200) == float("inf") and m45.time_to_trip(0.94, t_max=7200) < 7200


def test_sus_severity_at_25C_matches_old_high_and_flips_at_45C():
    old = {"sus": (1.0, 1.3)}
    t25, t45 = mds.thresholds(25.0), mds.thresholds(45.0)
    for v in np.linspace(0.5, 2.0, 301):  # 25 C: HIGH exactly where the old fixed 1.3 put it
        assert (mds.severity("sus", v, t25) == "HIGH") == (mds.severity("sus", v, old) == "HIGH"), v
    # warn moves 1.0 -> 1.09 at 25 C (rated is continuous below 36.9 C ambient)
    assert mds.severity("sus", 1.05, old) == "warn" and mds.severity("sus", 1.05, t25) == ""
    # 45 C default: 0.95 and 1.15 get worse
    assert mds.severity("sus", 0.95, old) == "" and mds.severity("sus", 0.95) == "warn"
    assert mds.severity("sus", 1.15, t25) == "warn" and mds.severity("sus", 1.15) == "HIGH"
    assert mds.severity("sus", 0.93) == "" and mds.severity("sus", 1.10) == "warn"


def test_gaussian_lp_is_zero_phase_and_minus_3db_at_fc():
    dt, fc = 0.02, 6.0
    t = np.arange(2000) * dt
    y = mds.gaussian_lp(np.sin(2 * np.pi * fc * t), dt, fc)
    mid = slice(200, 1800)
    amp = np.sqrt(2 * (y[mid] ** 2).mean())
    assert amp == pytest.approx(1 / np.sqrt(2), abs=0.02)
    lag = np.argmax(np.correlate(y[mid], np.sin(2 * np.pi * fc * t[mid]), "full")) - (len(t[mid]) - 1)
    assert lag == 0
    assert np.array_equal(mds.gaussian_lp(t, dt, None), t)


mujoco = pytest.importorskip("mujoco")


@pytest.fixture(scope="module")
def plant():
    return mds.ArmDutyPlant()


def test_stand_clip_is_clean_and_fk_matches(plant):
    c = mds.load_clip(STAND)
    err = plant.fk_check(c, STAND)
    arm = {b: e for b, e in err.items() if b.startswith(("LH_", "RH_", "world"))}
    assert max(arm.values()) < 0.01, arm  # root convention + semantic map: arm bodies within 1 cm
    res = mds.screen([STAND], plant=plant)
    rec = res["clips"][0]
    assert rec["worst"] == "ok", rec["findings"]
    el = rec["motors"]["RH_elbow_joint"]
    assert el["dynamic"]["sus"] == pytest.approx(el["static"]["sus"], abs=0.02)  # still clip: dynamics ~ gravity


def _held_pose_clip(plant, tmp_path, yaw):
    """Stand clip with the right shoulder motor moved to ``yaw`` and held: the arm raised, elbow at its LUT end."""
    z = dict(np.load(STAND, allow_pickle=True))
    q = z["motor_target"].copy()
    mn = [str(n) for n in z["motor_names"]]
    q[:, mn.index("RH_yaw")] = yaw
    q[:, mn.index("RH_elbow_joint")] = 0.069
    z["motor_target"] = q
    p = tmp_path / "held.npz"
    np.savez(p, **z)
    return p


def test_raised_straight_arm_hold_is_flagged_static(plant, tmp_path):
    """Forearm horizontal near the straight-arm end of the LUT: ~1.9 N*m at the joint (notes/09), ~0.9x X8 Pro rated
    at the motor with zero payload -> static_sus warn on the right elbow only."""
    res = mds.screen([_held_pose_clip(plant, tmp_path, -1.4)], plant=plant)
    rec = res["clips"][0]
    el = rec["motors"]["RH_elbow_joint"]["static"]
    assert 0.85 < el["sus"] < 1.0, el
    assert {(f["motor"], f["metric"], f["severity"]) for f in rec["findings"]} >= {("RH_elbow_joint", "static_sus", "warn")}
    assert rec["motors"]["LH_elbow_joint"]["static"]["sus"] < 0.5


def test_cli_fail_on(tmp_path, plant):
    p = _held_pose_clip(plant, tmp_path, -1.4)
    assert mds.main([str(p), "--json", str(tmp_path / "o.json")]) == 0
    assert mds.main([str(p), "--fail-on", "warn"]) == 1
    assert mds.main([str(STAND), "--fail-on", "warn"]) == 0


def test_held_arm_sus_flips_with_ambient(plant, tmp_path):
    """The raised straight-arm hold (RH elbow dynamic sus ~0.93x rated): no sus finding at 25 or 45 C (just under
    the 0.934 continuous limit), sus warn at 47 C (0.917) and 50 C (0.890, trips within the hour); ambient and schema
    recorded."""
    p = _held_pose_clip(plant, tmp_path, -1.4)
    out = {}
    for amb in (25.0, 45.0, 47.0, 50.0):
        res = mds.screen([p], plant=plant, ambient_C=amb)
        assert res["ambient_C"] == amb and res["schema"] == "dropbear-motion-duty-screen-v2"
        assert res["thresh"]["sus"] == mds.thresholds(amb)["sus"]
        rec = res["clips"][0]
        out[amb] = rec
    sus = out[25.0]["motors"]["RH_elbow_joint"]["dynamic"]["sus"]
    assert 0.9167 < sus < 0.9339, sus
    f = {a: {(x["motor"], x["metric"], x["severity"]) for x in r["findings"]} for a, r in out.items()}
    assert ("RH_elbow_joint", "sus", "warn") not in f[25.0] | f[45.0]
    assert ("RH_elbow_joint", "sus", "warn") in f[47.0] & f[50.0]
    th = {a: r["motors"]["RH_elbow_joint"]["thermal"] for a, r in out.items()}
    assert th[45.0]["sus_trip_s"] is None and 0 < th[50.0]["sus_trip_s"] < mds.SUS_TRIP_MAX_S
    assert th[25.0]["rms_steady_winding_C"] < th[45.0]["rms_steady_winding_C"] < 100.0


def test_cli_ambient_option(tmp_path, plant):
    import json
    for amb, warn in (("25", 1.0905), (None, 0.9339)):
        o = tmp_path / f"o{amb}.json"
        assert mds.main([str(STAND), "--json", str(o)] + (["--ambient_C", amb] if amb else [])) == 0
        r = json.loads(o.read_text(encoding="utf-8"))
        assert r["ambient_C"] == (float(amb) if amb else 45.0) and r["thresh"]["sus"][0] == warn


# ---------------------------------------------------------------- item 426: --payload_kg (point mass at each wrist)
@pytest.fixture(scope="module")
def plant_1kg():
    return mds.ArmDutyPlant(payload_kg=1.0)


def _payload_points_world(plant, root_pos, root_quat, qs, dist=mds.DEFAULT_PAYLOAD_DIST_M):
    """World position and translational Jacobian (3, nv) of each hand's payload point, from the BARE plant's own
    kinematics (independent of the payload model): dist beyond the wrist-roll origin along the link's CoM."""
    m, d, mj = plant.m, plant.d, plant.mj
    plant._set(root_pos, root_quat, qs)  # noqa: SLF001
    mj.mj_kinematics(m, d)
    mj.mj_comPos(m, d)
    out = {}
    for b in mds.PAYLOAD_BODIES:
        bid = m.body(b).id
        u = m.body_ipos[bid] / np.linalg.norm(m.body_ipos[bid])
        p = d.xpos[bid] + d.xmat[bid].reshape(3, 3) @ (dist * u)
        jac = np.zeros((3, m.nv))
        mj.mj_jac(m, d, jac, None, p, bid)
        out[b] = (p.copy(), jac)
    return out


def test_payload_zero_is_the_unchanged_default(plant, tmp_path):
    """Default plant is the bare MJCF (no payload body); payload 0 gives the same result dict as before (payload_kg 0.0,
    no extra keys, header 'payload 0 kg') and explicit --payload_kg 0 writes byte-identical JSON / md."""
    m0 = mujoco.MjModel.from_xml_path(str(sdk_test_paths.ROOT / "data/robot/dropbear_serial.xml"))
    assert plant.m.nbody == m0.nbody and plant.payload_kg == 0.0 and plant.payload_points == {}
    assert np.array_equal(plant.m.body_mass, m0.body_mass)
    p = _held_pose_clip(plant, tmp_path, -1.4)
    r0 = mds.screen([p], plant=plant)
    assert r0["payload_kg"] == 0.0 and "payload" not in r0
    assert "payload 0 kg)" in mds.to_markdown(r0).splitlines()[0]
    a, b = tmp_path / "a", tmp_path / "b"
    assert mds.main([str(p), "--json", str(a) + ".json", "--md", str(a) + ".md"]) == 0
    assert mds.main([str(p), "--payload_kg", "0", "--json", str(b) + ".json", "--md", str(b) + ".md"]) == 0
    for ext in (".json", ".md"):
        assert (tmp_path / ("a" + ext)).read_bytes() == (tmp_path / ("b" + ext)).read_bytes()
    with pytest.raises(ValueError):
        mds.ArmDutyPlant(payload_kg=-0.5)
    with pytest.raises(ValueError):
        mds.screen([p], plant=plant, payload_kg=1.0)  # a given plant's payload cannot be overridden silently


def test_payload_adds_m_g_lever_to_static_and_dynamic(plant, plant_1kg, tmp_path):
    """Raised straight arm held still: the 1 kg point adds exactly J_m^T J_p^T (0, 0, m g) to every arm motor in the
    static basis (lever from the bare model's own kinematics), and the same in the dynamic basis (still clip);
    the right elbow gains ~m g * horizontal lever, i.e. the hold gets worse (sign)."""
    p = _held_pose_clip(plant, tmp_path, -1.4)
    c = mds.load_clip(p)
    t0 = plant.screen_torques(c)
    t1 = plant_1kg.screen_torques(c)
    i = len(c["qm"]) // 2
    g = -plant.m.opt.gravity[2]
    J = plant.jac_arm(c["qm"][i - i % mds.J_REFRESH])
    pts = _payload_points_world(plant, c["root_pos"][i], c["root_quat"][i], t0["qs"][i])
    tau_sem = sum(jac.T @ np.array([0.0, 0.0, 1.0 * g]) for _, jac in pts.values())[plant.sem_dadr]
    expect = J.T @ tau_sem
    for kind in ("static", "dynamic"):
        delta = t1[kind][i] - t0[kind][i]
        np.testing.assert_allclose(delta, expect, atol=0.02 * np.abs(expect).max() + 1e-3, err_msg=kind)
    arm = [plant.motor_names[j] for j in plant.arm_motors]
    k = arm.index("RH_elbow_joint")
    # joint-side check: right elbow torque from the point = m g * horizontal lever about the elbow axis
    m, d = plant.m, plant.d
    plant._set(c["root_pos"][i], c["root_quat"][i], t0["qs"][i])  # noqa: SLF001
    plant.mj.mj_kinematics(m, d)
    jid = m.joint("right_elbow").id
    r = pts["right_wrist_roll_link"][0] - d.xanchor[jid]
    tau_joint = float(d.xaxis[jid] @ np.cross(r, [0.0, 0.0, -1.0 * g]))  # gravity torque on the joint
    lever = float(np.linalg.norm(r[:2]))
    assert abs(tau_joint) == pytest.approx(g * lever * abs(np.cross(d.xaxis[jid], [0, 0, 1])[:2] @ (r[:2] / lever)),
                                           rel=1e-6)
    sem_k = plant.sem_names.index("right_elbow")
    assert pts["right_wrist_roll_link"][1][:, plant.sem_dadr[sem_k]] @ [0, 0, g] == pytest.approx(-tau_joint, rel=1e-6)
    assert 0.15 < lever < 0.30 and abs(tau_joint) > 1.0  # forearm ~horizontal: >= 0.2 m to the point
    # the hold gets harder: |static| grows at the right elbow and its sus ratio rises
    assert abs(t1["static"][i, k]) > abs(t0["static"][i, k]) + 0.5 * abs(expect[k])
    r0 = mds.screen([p], plant=plant)["clips"][0]["motors"]["RH_elbow_joint"]
    r1 = mds.screen([p], plant=plant_1kg)["clips"][0]["motors"]["RH_elbow_joint"]
    for kind in ("static", "dynamic"):
        assert r1[kind]["sus"] > r0[kind]["sus"] + 0.1, (kind, r0[kind], r1[kind])
    # linear in mass: 0.5 kg adds half
    t5 = mds.ArmDutyPlant(payload_kg=0.5).screen_torques(c)
    np.testing.assert_allclose(t5["static"][i] - t0["static"][i], 0.5 * (t1["static"][i] - t0["static"][i]), atol=1e-6)


def test_payload_dynamic_includes_point_inertia(plant, plant_1kg, tmp_path):
    """Swinging forearm + shoulder (1 Hz): the dynamic payload delta = J_m^T J_p^T m (a_p - g), with a_p the point's
    acceleration from finite differences of its bare-model position along the low-passed reference; it differs from
    the static (gravity-only) delta by the m*a term."""
    z = dict(np.load(STAND, allow_pickle=True))
    fps = float(z["fps"])
    T = int(4 * fps)
    t = np.arange(T) / fps
    for k in list(z):
        v = z[k]
        if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(z["motor_target"]) and k != "motor_names":
            z[k] = np.repeat(v[:1], T, axis=0)
    mn = [str(n) for n in z["motor_names"]]
    q = z["motor_target"].copy()
    q[:, mn.index("RH_yaw")] = -1.0 + 0.4 * np.sin(2 * np.pi * 1.0 * t)
    q[:, mn.index("RH_elbow_joint")] = 0.3 + 0.2 * np.sin(2 * np.pi * 1.0 * t + 0.7)
    z["motor_target"] = q
    for k in ("body_lin_vel_w", "body_ang_vel_w"):
        if k in z:
            z[k] = np.zeros_like(z[k])
    path = tmp_path / "swing.npz"
    np.savez(path, **z)
    c = mds.load_clip(path)
    t0 = plant.screen_torques(c)
    t1 = plant_1kg.screen_torques(c)
    dt = 1.0 / fps
    qsf = mds.gaussian_lp(t0["qs"], dt, mds.DEFAULT_LP_HZ)
    P = np.stack([_payload_points_world(plant, c["root_pos"][i], c["root_quat"][i], qsf[i])
                  ["right_wrist_roll_link"][0] for i in range(T)])
    acc = np.gradient(np.gradient(P, dt, axis=0), dt, axis=0)
    g = plant.m.opt.gravity
    arm = [plant.motor_names[j] for j in plant.arm_motors]
    ks = [arm.index(n) for n in ("RH_yaw", "RH_elbow_joint")]
    err, ma = [], []
    for i in range(int(fps), T - int(fps)):  # interior: away from the filter / gradient edges
        J = plant.jac_arm(c["qm"][i - i % mds.J_REFRESH])
        jac = _payload_points_world(plant, c["root_pos"][i], c["root_quat"][i], qsf[i])["right_wrist_roll_link"][1]
        exp = (J.T @ (jac.T @ (1.0 * (acc[i] - g)))[plant.sem_dadr])[ks]
        got = (t1["dynamic"][i] - t0["dynamic"][i])[ks]
        stat = (J.T @ (jac.T @ (1.0 * -g))[plant.sem_dadr])[ks]
        err.append(np.abs(got - exp).max())
        ma.append(np.abs(exp - stat).max())
    assert max(ma) > 0.3  # the m*a term is not negligible in this clip [N*m at the motor]
    assert max(err) < 0.1 * max(ma), (max(err), max(ma))


def test_payload_recorded_in_json_and_md(tmp_path):
    o = tmp_path / "p.json"
    md = tmp_path / "p.md"
    assert mds.main([str(STAND), "--payload_kg", "0.5", "--json", str(o), "--md", str(md)]) == 0
    import json
    r = json.loads(o.read_text(encoding="utf-8"))
    assert r["payload_kg"] == 0.5 and r["payload"]["kg_per_hand"] == 0.5
    assert r["payload"]["dist_m"] == mds.DEFAULT_PAYLOAD_DIST_M
    assert set(r["payload"]["points_body"]) == set(mds.PAYLOAD_BODIES)
    for pt in r["payload"]["points_body"].values():
        assert np.linalg.norm(pt) == pytest.approx(mds.DEFAULT_PAYLOAD_DIST_M) and pt[0] > 0.09
    head = md.read_text(encoding="utf-8").splitlines()[0]
    assert "payload 0.5 kg per hand at 0.095 m" in head
