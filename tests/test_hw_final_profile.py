"""hw_final (item 405, notes/404): the final build = hw_v4 + RMD-X6-P20-60 (V4) at the 4 ankle motors, both shoulder
rolls (``*H_pitch``) and both elbows, with the X6-60's mass on the swapped motors' bodies."""
import math

import pytest

import sdk_test_paths  # noqa: F401

from dropbear_wbc.robots.hw_motor_specs import (
    HW_PROFILE_MAPS, HW_PROFILE_OPTIONS, JOINT_MOTOR_MAPS, MASS_OFFSET_PROFILES, MOTOR_MODELS, X6_60_FINAL_JOINTS,
    check_explicit_pd_stability, envelope_torque, joint_hw_params, motor_mass_offsets, rated_point_speed,
)

X6 = "RMD-X6-P20-60-V4"
SWAPPED = {
    "LL_Revolute67", "LL_Revolute81", "RL_Revolute67", "RL_Revolute81",
    "LH_pitch", "RH_pitch", "LH_elbow_joint", "RH_elbow_joint",
}


def test_x6_60_datasheet_values():
    m = MOTOR_MODELS[X6]
    assert (m.gear_ratio, m.peak_torque, m.rated_torque) == (19.612, 60.0, 20.0)
    assert m.no_load_speed == pytest.approx(176.0 * 2.0 * math.pi / 60.0) == pytest.approx(18.431, abs=1e-3)
    assert m.saturation_effort == 153.0
    assert (m.rotor_inertia, m.coulomb_friction, m.viscous_friction, m.mass_kg) == (0.66e-4, 1.6, 0.05, 0.82)
    assert m.status == "datasheet"
    # 0.66 kg*cm^2 read as the rotor: armature rotor x N^2 = 0.0254, alt rotor x N = 0.0013 (notes/404)
    assert m.armature == pytest.approx(0.66e-4 * 19.612**2) == pytest.approx(0.0254, abs=1e-4)
    assert m.armature_alt == pytest.approx(0.66e-4 * 19.612)


def test_x6_60_envelope_passes_the_datasheet_points():
    m = MOTOR_MODELS[X6]
    rpm = 2.0 * math.pi / 60.0
    assert rated_point_speed(m) / rpm == pytest.approx(153.0, abs=0.05)  # 20 N*m at 153 rpm
    assert envelope_torque(m, 0.0) == 60.0
    assert envelope_torque(m, 107.0 * rpm) == pytest.approx(60.0, abs=0.2)  # peak held to ~107 rpm
    assert envelope_torque(m, 176.0 * rpm) == pytest.approx(0.0, abs=1e-9)
    # ankle max speed of the walkers (notes/404, 148 rpm): ~24 N*m left (X8 Pro: ~4)
    assert envelope_torque(m, 15.5) == pytest.approx(24.3, abs=0.2)


def test_hw_final_map_is_hw_v4_plus_x6_60_at_ankles_shoulder_roll_elbows():
    assert HW_PROFILE_MAPS["hw_final"] == "final_2026_11_27"
    v4, fin = JOINT_MOTOR_MAPS[HW_PROFILE_MAPS["hw_v4"]], JOINT_MOTOR_MAPS[HW_PROFILE_MAPS["hw_final"]]
    assert set(X6_60_FINAL_JOINTS) == SWAPPED
    assert set(fin) == set(v4)
    assert {j for j in v4 if v4[j] != fin[j]} == SWAPPED
    assert all(v4[j] == "RMD-X8-Pro-V2-1:9" and fin[j] == X6 for j in SWAPPED)
    # shoulder roll is *H_pitch; the upper-arm twist (*H_roll), wrist roll and shoulder pitch (*H_yaw) are unchanged
    for p in ("LH", "RH"):
        assert fin[f"{p}_roll"] == fin[f"{p}_wrist_roll"] == "RMD-X8-Pro-V2-1:9"
        assert fin[f"{p}_yaw"] == "RMD-X10-V3-1:7"
    assert HW_PROFILE_OPTIONS["hw_final"] == HW_PROFILE_OPTIONS["hw_v4"]


def test_hw_final_joint_params_carry_the_x6_60():
    params = joint_hw_params(HW_PROFILE_MAPS["hw_final"])
    base = joint_hw_params(HW_PROFILE_MAPS["hw_v4"])
    for j in SWAPPED:
        p = params[j]
        assert p["model"] == X6
        assert p["gear_ratio"] == 19.612 and p["peak_torque"] == 60.0 and p["saturation_effort"] == 153.0
        assert p["armature"] == pytest.approx(0.0254, abs=1e-4)
        assert (p["kp"], p["kd"]) == (base[j]["kp"], base[j]["kd"])  # same role gains as hw_v4
    for j in set(params) - SWAPPED:
        assert params[j] == base[j]
    check_explicit_pd_stability(HW_PROFILE_MAPS["hw_final"],
                                gain_overrides=HW_PROFILE_OPTIONS["hw_final"]["gain_overrides"])


def test_hw_final_mass_offsets_add_0p11_kg_per_swapped_site():
    assert "hw_final" in MASS_OFFSET_PROFILES
    fin, v4 = motor_mass_offsets("hw_final"), motor_mass_offsets("hw_v4")
    d = 0.82 - 0.71
    assert sum(fin.values()) - sum(v4.values()) == pytest.approx(8 * d)
    for p in ("LL", "RL"):  # both calf motors on the shank's double bracket
        assert fin[f"{p}_double_bracket_10deg_MIR_MIR_MIR_1"] == pytest.approx(2 * d)
    for p in ("LH", "RH"):
        assert fin[f"{p}_RMD_X8_Pro_MIR8_MIR1__1__1"] == pytest.approx(d)  # shoulder roll motor body
        assert fin[f"{p}_RMD_X8_Pro_MIR8_MIR1__3__1"] == pytest.approx(d)  # elbow motor in the upper arm
    for b, v in v4.items():  # legs unchanged vs hw_v4
        assert fin[b] == pytest.approx(v)
    assert set(fin) - set(v4) == {
        "LL_double_bracket_10deg_MIR_MIR_MIR_1", "RL_double_bracket_10deg_MIR_MIR_MIR_1",
        "LH_RMD_X8_Pro_MIR8_MIR1__1__1", "RH_RMD_X8_Pro_MIR8_MIR1__1__1",
        "LH_RMD_X8_Pro_MIR8_MIR1__3__1", "RH_RMD_X8_Pro_MIR8_MIR1__3__1",
    }


def test_mass_offset_bodies_exist_in_the_plant_usd():
    import json

    from dropbear_wbc.robots.dropbear_names import REPO_ROOT

    frames = json.loads((REPO_ROOT / "logs/calibrate_settle/usd_joint_frames.json").read_text(encoding="utf-8"))
    for b in motor_mass_offsets("hw_final"):
        assert b == "world" or b in frames["bodies"], b
    # each swapped motor's body is the stator side (body0) of its joint, except shoulder roll (motor body after the
    # shoulder-pitch rotor, as hw_v4_arms)
    for p in ("LL", "RL"):
        for n in (67, 81):
            assert frames["joints"][f"{p}_Revolute{n}"]["body0"] == f"{p}_double_bracket_10deg_MIR_MIR_MIR_1"
    for p in ("LH", "RH"):
        assert frames["joints"][f"{p}_elbow_joint"]["body0"] == f"{p}_RMD_X8_Pro_MIR8_MIR1__3__1"
        assert frames["joints"][f"{p}_pitch"]["body1"] == f"{p}_RMD_X8_Pro_MIR8_MIR1__1__1"


def test_older_profiles_keep_their_plant_mass():
    """The new X8 Pro site bodies change nothing for profiles that keep the X8 Pro there."""
    assert motor_mass_offsets("hw_v4") == {"world": -0.6, "LL_RMD_X10_S2_MIR4__3_Stator_1": -0.36,
                                           "RL_RMD_X10_S2_MIR4__3_Stator_1": -0.36}
    assert motor_mass_offsets("hw_v4_arms")["LH_RMD_X8_Pro_MIR8_MIR1__1__1"] == pytest.approx(1.40 - 0.71)
    for old in ("hw_v1ie", "hw_v2ie", "hw_v2ie_r50"):
        assert motor_mass_offsets(old) == {}


def test_hw_final_calf_stop_uses_the_x6_60_override():
    """Item 405: the generic calf stop (omega 210 / zeta 0.3) is unstable on the X6-60 armature alone (rho 1.01);
    the (calf, X6-60) override zeta 0.2 keeps k and is stable over 1-5x the armature. X8 Pro calves are unchanged."""
    from dropbear_wbc.robots.hw_motor_specs import stop_param_table, stop_params_run_info, stop_spectral_radius

    fin, v4 = joint_hw_params(HW_PROFILE_MAPS["hw_final"]), joint_hw_params(HW_PROFILE_MAPS["hw_v4"])
    t_fin, t_v4 = stop_param_table(HW_PROFILE_MAPS["hw_final"]), stop_param_table(HW_PROFILE_MAPS["hw_v4"])
    for j in ("LL_Revolute67", "LL_Revolute81", "RL_Revolute67", "RL_Revolute81"):
        arm = fin[j]["armature"]
        sp = t_fin[j]
        assert (sp["omega"], sp["zeta"], sp["source"]) == (210.0, 0.2, "calf")
        assert sp["k"] == pytest.approx(210.0**2 * arm) and sp["d"] == pytest.approx(2 * 0.2 * 210.0 * arm)
        worst = max(stop_spectral_radius(sp["k"], sp["d"], 80.0, 4.0, r * arm) for r in (1.0, 1.06, 1.2, 1.5, 2, 3, 5))
        assert worst < 0.9
        k3, d3 = 210.0**2 * arm, 2 * 0.3 * 210.0 * arm  # the X8 Pro's calf stop on the X6-60 armature
        assert stop_spectral_radius(k3, d3, 80.0, 4.0, arm) > 1.0
        assert (t_v4[j]["omega"], t_v4[j]["zeta"]) == (210.0, 0.3)
        assert v4[j]["model"] == "RMD-X8-Pro-V2-1:9"
    info = stop_params_run_info("hw_final", True)
    assert info["role_model_params"] == {"calf/RMD-X6-P20-60-V4": {"omega": 210.0, "zeta": 0.2}}
    assert "role_model_params" not in stop_params_run_info("hw_v4", True)


def test_hw_final_serial_surrogates_scale_only_the_x6_60_joints():
    """Serial-model surrogates (item 62): only the semantic joints driven by an X6-60 change vs hw_v4, by 60/25 at peak
    and 20/10 rated; shoulder roll and elbow become stronger than the legacy arms (shoulder roll 60 vs 40 N*m)."""
    from dropbear_wbc.kinematics import serial_hw_actuators as sh

    jac, si = sh.standing_jacobian(), sh.semantic_index()
    leg = sh.legacy_surrogates(jac, si)
    v4, fin = sh.hw_surrogates(jac, si, "v4_2026_10_16"), sh.hw_surrogates(jac, si, "final_2026_11_27")
    x6_joints = {jn for jn in si if set(fin[jn]["motors"]) & SWAPPED}
    assert x6_joints == {f"{s}_{j}" for s in ("left", "right") for j in ("ankle_pitch", "ankle_roll", "shoulder_roll", "elbow")}
    for jn in si:
        if jn in x6_joints:
            assert fin[jn]["effort_peak"] == pytest.approx(v4[jn]["effort_peak"] * 60.0 / 25.0, rel=1e-3), jn
            assert fin[jn]["effort_rated"] == pytest.approx(v4[jn]["effort_rated"] * 2.0, rel=1e-3), jn
        else:
            assert fin[jn]["effort_peak"] == pytest.approx(v4[jn]["effort_peak"], abs=0.01), jn
        assert fin[jn]["armature"] > leg[jn]["armature"], jn
    for s in ("left", "right"):
        assert fin[f"{s}_shoulder_roll"]["effort_peak"] == pytest.approx(60.0, abs=1e-3)
        assert fin[f"{s}_shoulder_roll"]["effort_peak"] > leg[f"{s}_shoulder_roll"]["effort"]
        assert fin[f"{s}_ankle_pitch"]["effort_peak"] < leg[f"{s}_ankle_pitch"]["effort"]
