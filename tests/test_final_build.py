"""The final build (``hw_final``, docs/ACTUATORS.md section 1): Build B legs with X8-120 hip yaw and X6-60 ankles; X10-200
shoulder pitch, X8-120 shoulder roll and elbows (CAD revision: an X10-200 does not fit the upper arm), X8 Pro twist and
wrist; its motor masses, and the hand mass on the wrist bodies."""
from __future__ import annotations

import math

import pytest

import sdk_test_paths  # noqa: F401

from dropbear_wbc.robots import hw_motor_specs as H
from dropbear_wbc.robots import mass_dr as M

X6 = "RMD-X6-P20-60-V4"
X8 = "RMD-X8-P20-120-V4"
X10 = "RMD-X10-P20-200-V4.1"
SWAPPED = {**{f"PG_{s}_leg_roll": X8 for s in ("left", "right")},  # hip yaw
           **{f"{p}_Revolute{n}": X6 for p in ("LL", "RL") for n in (67, 81)},
           **{f"{p}_yaw": X10 for p in ("LH", "RH")},  # shoulder pitch
           **{f"{p}_pitch": X8 for p in ("LH", "RH")},  # shoulder roll
           **{f"{p}_elbow_joint": X8 for p in ("LH", "RH")}}


def test_x6_60_matches_its_datasheet():
    m = H.MOTOR_MODELS[X6]
    assert (m.peak_torque, m.rated_torque, m.mass_kg, m.coulomb_friction) == (60.0, 20.0, 0.82, 1.6)
    assert m.no_load_speed == pytest.approx(176.0 * 2.0 * math.pi / 60.0)
    # the torque-speed line passes the rated point: 20 N*m at 153 rpm
    assert H.envelope_torque(m, 153.0 * 2.0 * math.pi / 60.0) == pytest.approx(20.0, abs=0.05)
    assert H.envelope_torque(m, 0.0) == 60.0


def test_final_map_is_build_b_with_the_x6_swaps():
    final = H.JOINT_MOTOR_MAPS[H.HW_PROFILE_MAPS["hw_final"]]
    v4 = H.JOINT_MOTOR_MAPS[H.HW_PROFILE_MAPS["hw_v4"]]
    assert set(final) == set(v4)
    assert {j for j in final if final[j] != v4[j]} == set(SWAPPED)
    assert all(final[j] == m for j, m in SWAPPED.items())


def test_final_motor_masses_are_new_minus_old_motor_per_body():
    final, v4 = H.motor_mass_offsets("hw_final"), H.motor_mass_offsets("hw_v4")
    mm = {k: H.MOTOR_MODELS[k].mass_kg for k in (X6, X8, X10, "RMD-X8-Pro-V2-1:9", "RMD-X10-V3-1:7")}
    x8p = mm["RMD-X8-Pro-V2-1:9"]
    expect = {f"{p}_double_bracket_10deg_MIR_MIR_MIR_1": 2 * (mm[X6] - x8p) for p in ("LL", "RL")}
    expect.update({"world": 2 * (mm[X10] - mm["RMD-X10-V3-1:7"])})  # both shoulder pitch stators in the torso
    expect.update({b: mm[X8] - mm["RMD-X10-V3-1:7"] for b in ("PG_RMD_X10_S2_MIR4__2_Rotor_1",
                                                             "PG_RMD_X10_S2_MIR4__1_Rotor_1")})  # hip yaw
    expect.update({f"{p}_RMD_X8_Pro_MIR8_MIR1__1__1": mm[X8] - x8p for p in ("LH", "RH")})  # shoulder roll
    expect.update({f"{p}_RMD_X8_Pro_MIR8_MIR1__3__1": mm[X8] - x8p for p in ("LH", "RH")})  # elbow (twist stays)
    diff = {b: final.get(b, 0.0) - v4.get(b, 0.0) for b in set(final) | set(v4)}
    diff = {b: v for b, v in diff.items() if abs(v) > 1e-9}
    assert diff.keys() == expect.keys()
    for b, v in expect.items():
        assert diff[b] == pytest.approx(v, abs=1e-4)


def test_older_profiles_keep_their_plant():
    # the calf / elbow swap bodies must not move any profile whose calves and elbows are X8 Pros
    for prof in ("hw_v4", "hw_v4_arms", "hw_cem6", "hw_cem6_p330"):
        off = H.motor_mass_offsets(prof)
        assert not set(off) & set(H.SMALL_MOTOR_BODY.values()) - {"LH_RMD_X8_Pro_MIR8_MIR1__3__1",
                                                                  "RH_RMD_X8_Pro_MIR8_MIR1__3__1"}
        assert all(abs(off.get(b, 0.0)) < 1e-9 for b in ("LL_double_bracket_10deg_MIR_MIR_MIR_1",
                                                          "RL_double_bracket_10deg_MIR_MIR_MIR_1"))
    assert H.motor_mass_offsets("hw_v2ie") == {}


def test_hand_mass_goes_on_both_wrist_bodies_and_is_checked():
    base = M.plant_mass_offsets("hw_final")
    with_hand = M.plant_mass_offsets("hw_final", hand_mass_kg=1.2)
    for b in M.WRIST_BODIES:
        assert with_hand[b] == pytest.approx(base.get(b, 0.0) + 1.2)
    assert {b for b in with_hand if with_hand[b] != base.get(b)} == set(M.WRIST_BODIES)
    assert M.plant_mass_offsets("hw_final", hand_mass_kg=None) == base
    assert M.plant_mass_offsets("hw_final", hand_mass_kg=0.0) == base
    for bad in (-0.1, float("nan"), 9.0):
        with pytest.raises(ValueError):
            M.check_hand_mass_kg(bad)


def test_wrist_bodies_exist_in_the_plant():
    bodies = M.body_masses_from_json()
    for b in M.WRIST_BODIES + tuple(H.SMALL_MOTOR_BODY.values()):
        assert b in bodies, b
