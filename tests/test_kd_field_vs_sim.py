"""Items 196 / 199 (CONTRACTS 6.9): motion-mode field kd (wire) vs IdealPD plant kd (kd_sim), kd_side, sidecar kd block.

The wire (LowCmd, HAL, motor firmware) must always carry kd_field <= 5; the training / Newton plant applies kd_sim =
kd_field (kd_side="output") or kd_field * gear_ratio (kd_side="motor"). motors.DEFAULT_KD is plant damping (knees 12).
"""
from __future__ import annotations

import json

import numpy as np
import pytest

import sdk_test_paths  # noqa: F401
import dropbear_wbc.sdk as sdk
import yaml
from dropbear_wbc.deploy.config import DeployConfig, hold_config, load_deploy_yaml, load_sidecar, motion_mode_field_kd
from dropbear_wbc.deploy.fsm import DeployController
from dropbear_wbc.robots.hw_motor_specs import (HW_GAINS, HW_PROFILE_MAPS, JOINT_MOTOR_MAPS, JOINT_ROLES,
                                                MOTION_MODE_LIMITS, joint_hw_params, kd_sim_from_field)
from dropbear_wbc.sdk import hal_guard, kd_field as K, motors

import deploy_fixtures as fx

NAMES = motors.MOTOR_NAMES
MAPS = sorted(JOINT_MOTOR_MAPS)


def _sidecar(tmp_path, **kd_keys):
    side = {"schema": "dropbear-policy-sidecar-v1", "joint_names": list(NAMES), "joint_stiffness": list(motors.DEFAULT_KP),
            "default_joint_pos": list(motors.DEFAULT_POS), "action_scale": 0.25, "observations": [], **kd_keys}
    p = tmp_path / "side.json"
    p.write_text(json.dumps(side), encoding="utf-8")
    return p


# ------------------------------------------------------------------ constants / item 199

def test_kd_ceiling_is_one_number_everywhere():
    assert K.KD_FIELD_MAX == motors.MOTION_MODE_KD_MAX == MOTION_MODE_LIMITS["kd_max"] == hal_guard.MIT_MAX_FIELD_KD == 5.0
    assert sdk.KD_FIELD_MAX == 5.0 and sdk.DEFAULT_KD_MOTION_MODE == motors.DEFAULT_KD_MOTION_MODE


def test_default_kd_motion_mode_invariants():
    """DEFAULT_KD is plant damping (knees 12); DEFAULT_KD_MOTION_MODE is the wire-legal default."""
    kd, kdm = np.asarray(motors.DEFAULT_KD), np.asarray(motors.DEFAULT_KD_MOTION_MODE)
    assert len(kdm) == motors.NUM_MOTORS == 22
    assert kd.max() == 12.0 and kd[[3, 9]].tolist() == [12.0, 12.0]
    assert kdm.max() <= 5.0 and kdm.min() >= 0.0
    np.testing.assert_array_equal(kdm, motion_mode_field_kd())
    np.testing.assert_array_equal(kdm, np.minimum(kd, 5.0))
    assert [NAMES[i] for i in np.flatnonzero(kd != kdm)] == ["LL_knee_actuator_joint", "RL_knee_actuator_joint"]
    for name in NAMES:  # never above the joint's field gain of the hardware table
        assert kdm[NAMES.index(name)] <= HW_GAINS[JOINT_ROLES[name]][1]
    for m in MAPS:
        p = joint_hw_params(m)
        assert all(kdm[i] <= p[n]["kd"] for i, n in enumerate(NAMES)), m
    src = open(motors.__file__, encoding="utf-8").read()
    assert "IdealPD / legacy plant damping" in src and "DEFAULT_KD_MOTION_MODE" in src


def test_hold_and_fsm_defaults_use_motion_mode_alias():
    cfg = hold_config()
    np.testing.assert_array_equal(cfg.kd, motors.DEFAULT_KD_MOTION_MODE)
    np.testing.assert_array_equal(cfg.fsm.hold_kd, motors.DEFAULT_KD_MOTION_MODE)
    np.testing.assert_array_equal(cfg.fsm.passive_kd, motors.DEFAULT_KD_MOTION_MODE)


# ------------------------------------------------------------------ conversion, all 22 joints x every map

@pytest.mark.parametrize("map_name", MAPS)
def test_per_joint_conversion_all_maps(map_name):
    p = joint_hw_params(map_name)
    n = K.gear_ratios(NAMES, map_name)
    kf = np.asarray([p[j]["kd"] for j in NAMES])
    assert n.shape == (22,) and np.all(n > 1.0) and kf.max() <= 5.0
    out = K.kd_sim_from_kd_field(kf, n, "output")
    mot = K.kd_sim_from_kd_field(kf, n, "motor")
    np.testing.assert_array_equal(out, kf)
    np.testing.assert_allclose(mot, kf * n)
    for i, j in enumerate(NAMES):  # bit-match the scalar helper item 60 uses for Isaac damping
        assert mot[i] == pytest.approx(kd_sim_from_field(kf[i], n[i], "motor"))
        assert mot[i] == pytest.approx(joint_hw_params(map_name, kd_side="motor")[j]["kd_sim"])
    np.testing.assert_allclose(K.kd_field_from_kd_sim(mot, n, "motor"), kf)
    np.testing.assert_allclose(K.kd_field_from_kd_sim(out, n, "output"), kf)
    g = K.kd_gains_from_field(NAMES, kf, "motor", map_name=map_name)
    np.testing.assert_allclose(g.plant_kd, mot)
    np.testing.assert_array_equal(g.wire_kd, kf)


def test_motor_models_and_gear_ratios_covered():
    seen = {}
    for m in MAPS:
        p = joint_hw_params(m)
        for j in NAMES:
            seen[p[j]["model"]] = p[j]["gear_ratio"]
    expect = {"RMD-X8-Pro-V2-1:9": 9, "RMD-X10-V3-1:7": 7, "RMD-X10-S2-V3-1:35": 35, "RMD-X10-P20-200-V4.1": 20,
              "RMD-X8-P20-120-V4": 19.61, "RMD-X6-P20-60-V4": 19.612, "EPS-CEM-60": 30, "EPS-CEM-60-V2-50to1": 50}
    for model, ratio in expect.items():
        assert seen[model] == pytest.approx(ratio), model
    # motor side: knee field 5 -> 150 (CEM-60 1:30), hip pitch X10-S2 1:35 -> 175, arm X8 Pro 2 -> 18
    g = K.kd_gains_from_field(NAMES, [joint_hw_params()[j]["kd"] for j in NAMES], "motor")
    d = dict(zip(NAMES, g.kd_sim))
    assert (d["LL_knee_actuator_joint"], d["LL_hip_joint"], d["LH_elbow_joint"]) == (150.0, 175.0, 18.0)


def test_unknown_kd_side_rejected():
    with pytest.raises(ValueError, match="kd_side"):
        K.kd_sim_from_kd_field([1.0], [9.0], "joint")


# ------------------------------------------------------------------ wire check (fail closed)

def test_check_wire_kd_rejects_idealpd_and_unconverted_motor_side():
    assert K.check_wire_kd(motors.DEFAULT_KD_MOTION_MODE, NAMES).max() == 5.0
    with pytest.raises(K.WireKdError, match=r"LL_knee_actuator_joint=12.*IdealPD"):
        K.check_wire_kd(motors.DEFAULT_KD, NAMES)
    n = K.gear_ratios(NAMES)
    sim = K.kd_sim_from_kd_field(motors.DEFAULT_KD_MOTION_MODE, n, "motor")
    with pytest.raises(K.WireKdError, match=r"looks like motor-side kd_sim; kd_field = 150/30 = 5"):
        K.check_wire_kd(sim, NAMES, gear_ratio=n)
    for bad in (np.nan, -0.1, 5.0001):
        v = np.asarray(motors.DEFAULT_KD_MOTION_MODE, float).copy()
        v[0] = bad
        with pytest.raises(K.WireKdError):
            K.check_wire_kd(v, NAMES)
    with pytest.raises(K.WireKdError):
        K.kd_gains_from_field(NAMES, motors.DEFAULT_KD)


def test_kd_gains_from_sim_fail_closed_or_clamp_with_diagnostics():
    with pytest.raises(K.WireKdError):
        K.kd_gains_from_sim(NAMES, motors.DEFAULT_KD, "output")
    g = K.kd_gains_from_sim(NAMES, motors.DEFAULT_KD, "output", clamp=True)
    assert g.clamped and [x["name"] for x in g.diagnostics] == ["LL_knee_actuator_joint", "RL_knee_actuator_joint"]
    assert g.diagnostics[0]["plant_damping_ratio_on_wire"] == pytest.approx(5 / 12)
    np.testing.assert_array_equal(g.kd_field, motors.DEFAULT_KD_MOTION_MODE)
    np.testing.assert_array_equal(g.kd_sim, motors.DEFAULT_KD)
    # motor side: the knees' 12 is 12/30 = 0.4 on the field, no clamp, exact plant damping
    gm = K.kd_gains_from_sim(NAMES, motors.DEFAULT_KD, "motor")
    assert not gm.clamped and gm.kd_field[3] == pytest.approx(0.4)
    np.testing.assert_allclose(K.kd_sim_from_kd_field(gm.kd_field, gm.gear_ratio, "motor"), motors.DEFAULT_KD)


def test_damping_ratio_error_prevented():
    n = K.gear_ratios(NAMES)
    kf = np.asarray([joint_hw_params()[j]["kd"] for j in NAMES])
    ks = K.kd_sim_from_kd_field(kf, n, "motor")
    assert np.all(K.damping_ratio_error(ks, kf, n, "motor") == 0.0)
    # sending kd_sim and a clamping HAL: arms 18 -> 5 field -> plant 45 (+150 %)
    leaked = np.minimum(ks, 5.0)
    err = K.damping_ratio_error(ks, leaked, n, "motor")
    assert err[NAMES.index("LH_elbow_joint")] == pytest.approx(1.5)
    assert K.damping_ratio_error(motors.DEFAULT_KD, motors.DEFAULT_KD_MOTION_MODE, n, "output")[3] == pytest.approx(-7 / 12)


# ------------------------------------------------------------------ sidecar export -> reload

@pytest.mark.parametrize("side", ["output", "motor"])
def test_sidecar_roundtrip_kd_block(tmp_path, side):
    kf = [joint_hw_params()[j]["kd"] for j in NAMES]
    g = K.kd_gains_from_field(NAMES, kf, side)
    block = K.export_kd_block(g)
    assert block["kd_contract"] == K.KD_CONTRACT and block["kd_side"] == side
    assert block["joint_damping"] == block["kd_field"] and max(block["kd_field"]) <= 5.0
    cfg = load_sidecar(_sidecar(tmp_path, **block))
    np.testing.assert_array_equal(cfg.kd, kf)
    np.testing.assert_allclose(cfg.kd_sim, g.kd_sim)
    assert cfg.kd_side == side and cfg.meta["kd_contract"] == {"source": "explicit", "kd_side": side, "clamped": []}
    if side == "motor":
        assert max(cfg.kd_sim) == 175.0 and max(cfg.kd) == 5.0
    ctrl = DeployController(cfg)  # FSM construction re-checks every wire kd
    assert ctrl.full_kd.max() <= 5.0


def test_exporter_helper_from_live_plant_damping(tmp_path):
    """sidecar_kd_fields: what tasks/*/export.py write. Legacy plant (knees 12) -> field clamped + declared."""
    blk = K.sidecar_kd_fields(list(NAMES), list(motors.DEFAULT_KD), profile="legacy")
    assert blk["joint_damping"] == list(motors.DEFAULT_KD_MOTION_MODE) and blk["kd_sim"] == list(motors.DEFAULT_KD)
    assert [x["name"] for x in blk["kd_field_clamped"]] == ["LL_knee_actuator_joint", "RL_knee_actuator_joint"]
    cfg = load_sidecar(_sidecar(tmp_path, **blk))
    assert cfg.kd.max() == 5.0 and cfg.kd_sim[3] == 12.0 and len(cfg.meta["kd_contract"]["clamped"]) == 2
    with pytest.raises(K.WireKdError, match="strict"):
        load_sidecar(_sidecar(tmp_path, **blk), strict_kd=True)
    # hw profile with motor side: live damping = field * N, exported field = HW_GAINS
    m = HW_PROFILE_MAPS["hw_v1"]
    live = [joint_hw_params(m, kd_side="motor")[j]["kd_sim"] for j in NAMES]
    blk = K.sidecar_kd_fields(list(NAMES), live, profile="hw_v1", kd_side="motor")
    assert blk["kd_field"] == [joint_hw_params(m)[j]["kd"] for j in NAMES] and "kd_field_clamped" not in blk


def test_legacy_sidecar_only_joint_damping(tmp_path):
    ok = load_sidecar(_sidecar(tmp_path, joint_damping=list(motors.DEFAULT_KD_MOTION_MODE)))
    assert ok.meta["kd_contract"]["source"] == "legacy_joint_damping" and not ok.meta["kd_contract"]["clamped"]
    np.testing.assert_array_equal(ok.kd, ok.kd_sim)
    cfg = load_sidecar(_sidecar(tmp_path, joint_damping=list(motors.DEFAULT_KD)))  # pre-0171 behaviour: clamp
    assert cfg.kd[3] == 5.0 and cfg.kd_sim[3] == 12.0
    assert {x["name"] for x in cfg.meta["kd_contract"]["clamped"]} == {"LL_knee_actuator_joint", "RL_knee_actuator_joint"}
    with pytest.raises(K.WireKdError, match="LL_knee_actuator_joint=12"):
        load_sidecar(_sidecar(tmp_path, joint_damping=list(motors.DEFAULT_KD)), strict_kd=True)
    # policy-order fixture sidecar still loads
    fx.write_sidecar(tmp_path / "fx.json", "policy.onnx")
    c2 = load_sidecar(tmp_path / "fx.json")
    assert c2.kd.max() <= 5.0 and c2.kd_sim.max() == 12.0


def test_explicit_kd_field_over_ceiling_or_inconsistent_is_rejected(tmp_path):
    kf = list(motors.DEFAULT_KD_MOTION_MODE)
    with pytest.raises(K.WireKdError):
        load_sidecar(_sidecar(tmp_path, kd_field=list(motors.DEFAULT_KD), kd_side="output"))
    with pytest.raises(ValueError, match="joint_damping must carry the wire value"):
        load_sidecar(_sidecar(tmp_path, kd_field=kf, joint_damping=list(motors.DEFAULT_KD), kd_side="output"))
    with pytest.raises(ValueError, match="kd_sim disagrees"):
        load_sidecar(_sidecar(tmp_path, kd_field=kf, kd_sim=kf, kd_side="motor"))  # forgot x N
    with pytest.raises(ValueError, match="kd_side"):
        load_sidecar(_sidecar(tmp_path, kd_field=kf, kd_side="rotor"))


def test_deploy_config_and_fsm_refuse_unclamped_kd():
    cfg = hold_config()
    cfg.kd = np.asarray(motors.DEFAULT_KD, float)
    with pytest.raises(ValueError):
        cfg.validate()
    with pytest.raises(K.WireKdError, match="policy kd"):
        DeployController(cfg)
    cfg2 = hold_config()
    cfg2.fsm.hold_kd = np.asarray(motors.DEFAULT_KD, float)
    with pytest.raises(K.WireKdError, match="fsm.hold_kd"):
        DeployController(cfg2)
    cfg3 = hold_config()
    cfg3.kd_side = "rotor"
    with pytest.raises(ValueError, match="kd_side"):
        cfg3.validate()


# ------------------------------------------------------------------ Newton plant side

def test_plant_kd_from_wire_policies():
    n = K.gear_ratios(NAMES)
    wire = np.asarray(motors.DEFAULT_KD_MOTION_MODE)
    kd, over = K.plant_kd_from_wire(wire, n, "output")
    np.testing.assert_array_equal(kd, wire)
    assert over == 0
    kd, over = K.plant_kd_from_wire(wire, n, "motor")
    np.testing.assert_allclose(kd, wire * n)
    leak = np.asarray(motors.DEFAULT_KD)
    kd, over = K.plant_kd_from_wire(leak, n, "output", over_field="pass")
    assert over == 2 and kd[3] == 12.0
    kd, over = K.plant_kd_from_wire(leak, n, "output", over_field="clamp")
    assert over == 2 and kd[3] == 5.0
    with pytest.raises(K.WireKdError):
        K.plant_kd_from_wire(leak, n, "output", over_field="reject")


def test_newton_bridge_applies_kd_sim_from_wire_field(tmp_path, monkeypatch):
    """Real newton_bridge.main() + policy_runner --mode hold over ZMQ (CPU fake plant): the wire carries the field kd
    (<= 5); with --kd-side motor the plant gets field x N (knee 150, hip pitch 175, arms 18)."""
    import test_bridge_arm_nonce as tb

    seen = []
    orig = tb.FakePlant.set_motor_command

    def record(self, q, dq, tau, kp, kd, mode):
        seen.append((np.asarray(kp, float).copy(), np.asarray(kd, float).copy()))
        orig(self, q, dq, tau, kp, kd, mode)

    monkeypatch.setattr(tb.FakePlant, "set_motor_command", record)
    rc, s, b, plant = tb.run_sim2sim(tmp_path, monkeypatch, ["--motor-profile", "hw_v1", "--kd-side", "motor",
                                                             "--kd-over-field", "reject"], [], runner_duration=1.2)
    assert b["status"] == "executed", b.get("error")
    assert b["lowcmd_kd"] == {"kd_side": "motor", "over_field_policy": "reject", "over_field_cmds": 0, "rejected_cmds": 0,
                                          "legacy_kd_defaults": False, "invalid_cmds": 0, "invalid_reasons": {}}
    n = K.gear_ratios(NAMES, "user_2026_09_25")
    held = [kd for kp, kd in seen if kp.max() > 0]
    assert held, "no hold command reached the plant"
    np.testing.assert_allclose(held[-1], np.asarray(motors.DEFAULT_KD_MOTION_MODE) * n)
    d = dict(zip(NAMES, held[-1]))
    assert (d["LL_knee_actuator_joint"], d["LL_hip_joint"], d["LH_elbow_joint"]) == (150.0, 175.0, 18.0)


# ------------------------------------------------------------------ deploy.yaml kd block (item 510)

def _deploy_yaml(tmp_path: Path, **extra) -> Path:
    p = tmp_path / 'deploy.yaml'
    jnames = list(extra.pop('joint_names', NAMES))
    doc = {
        'joint_names': jnames,
        'step_dt': 0.02,
        'stiffness': list(motors.DEFAULT_KP),
        'default_joint_pos': [float(motors.DEFAULT_POS[NAMES.index(j)]) for j in jnames],
        'actions': {'JointPositionAction': {'scale': 0.25}},
        'observations': {},
    }
    doc.update(extra)
    p.write_text(yaml.safe_dump(doc, sort_keys=False), encoding='utf-8')
    return p


@pytest.mark.parametrize('side', ['output', 'motor'])
def test_deploy_yaml_roundtrip_kd_block_full_and_subset(tmp_path, side):
    # Full 22 joints (explicit kd_field + kd_sim + kd_side, no legacy damping)
    kf = [joint_hw_params()[j]['kd'] for j in NAMES]
    g = K.kd_gains_from_field(NAMES, kf, side)
    blk = K.export_kd_block(g)
    blk.pop('joint_damping')
    cfg = load_deploy_yaml(_deploy_yaml(tmp_path, **blk))
    np.testing.assert_array_equal(cfg.kd, kf)
    np.testing.assert_allclose(cfg.kd_sim, g.kd_sim)
    assert cfg.kd_side == side
    assert cfg.meta['kd_contract'] == {'source': 'explicit', 'kd_side': side, 'clamped': []}
    ctrl = DeployController(cfg)
    assert ctrl.full_kd.max() <= 5.0

    # Subset / permuted policy order: kd_field/kd_sim in policy order, Unitree damping in SDK slot order
    sub = ['RL_knee_actuator_joint', 'LL_knee_actuator_joint', 'LH_elbow_joint', 'LL_hip_joint']
    kf_sub = [joint_hw_params()[j]['kd'] for j in sub]
    g_sub = K.kd_gains_from_field(sub, kf_sub, side)
    sdk_damping = [0.0] * motors.NUM_MOTORS
    for j, v in zip(sub, kf_sub):
        sdk_damping[NAMES.index(j)] = v
    blk_sub = K.export_kd_block(g_sub)
    blk_sub.pop('joint_damping')
    cfg_sub = load_deploy_yaml(_deploy_yaml(tmp_path, joint_names=sub, damping=sdk_damping, **blk_sub))
    np.testing.assert_array_equal(cfg_sub.kd, kf_sub)
    np.testing.assert_allclose(cfg_sub.kd_sim, g_sub.kd_sim)
    assert cfg_sub.kd_side == side and cfg_sub.meta['kd_contract']['source'] == 'explicit'


def test_deploy_yaml_legacy_damping_and_strict(tmp_path):
    # Legacy damping with knees=12 -> clamped to 5, kd_sim=12 preserved, diagnostics populated
    cfg = load_deploy_yaml(_deploy_yaml(tmp_path, damping=list(motors.DEFAULT_KD)))
    assert cfg.kd[3] == 5.0 and cfg.kd_sim[3] == 12.0 and cfg.kd_side == 'output'
    assert cfg.meta['kd_contract']['source'] == 'legacy_damping'
    assert {x['name'] for x in cfg.meta['kd_contract']['clamped']} == {'LL_knee_actuator_joint', 'RL_knee_actuator_joint'}
    with pytest.raises(K.WireKdError, match='LL_knee_actuator_joint=12'):
        load_deploy_yaml(_deploy_yaml(tmp_path, damping=list(motors.DEFAULT_KD)), strict_kd=True)

    # Omitted damping & omitted kd_field falls back to motors.DEFAULT_KD (same pre-0172 default)
    cfg_def = load_deploy_yaml(_deploy_yaml(tmp_path))
    assert cfg_def.kd[3] == 5.0 and cfg_def.kd_sim[3] == 12.0
    assert cfg_def.meta['kd_contract']['source'] == 'legacy_damping'

    # Legacy damping under kd_side='motor': plant damping field * N recovers wire kd_field <= 5 without clamping
    m = HW_PROFILE_MAPS['hw_v1']
    live = [joint_hw_params(m, kd_side='motor')[j]['kd_sim'] for j in NAMES]
    cfg_m = load_deploy_yaml(_deploy_yaml(tmp_path, damping=live, kd_side='motor', kd_map=m), strict_kd=True)
    np.testing.assert_allclose(cfg_m.kd, [joint_hw_params(m)[j]['kd'] for j in NAMES])
    np.testing.assert_allclose(cfg_m.kd_sim, live)
    assert cfg_m.meta['kd_contract']['clamped'] == []


def test_deploy_yaml_explicit_kd_field_errors_and_scalar(tmp_path):
    kf = list(motors.DEFAULT_KD_MOTION_MODE)
    # Explicit kd_field > 5 is always rejected (even with strict_kd=False)
    with pytest.raises(K.WireKdError, match='deploy.yaml kd_field'):
        load_deploy_yaml(_deploy_yaml(tmp_path, kd_field=list(motors.DEFAULT_KD), kd_side='output'))
    # Mismatched SDK-order damping vs kd_field is rejected
    with pytest.raises(ValueError, match='damping must carry the wire value'):
        load_deploy_yaml(_deploy_yaml(tmp_path, kd_field=kf, damping=list(motors.DEFAULT_KD), kd_side='output'))
    # kd_sim disagrees with kd_side='motor'
    with pytest.raises(ValueError, match='deploy.yaml kd_sim disagrees'):
        load_deploy_yaml(_deploy_yaml(tmp_path, kd_field=kf, kd_sim=kf, kd_side='motor'))
    # Exporter-declared kd_field_clamped passes non-strict, fails strict_kd=True
    blk = K.sidecar_kd_fields(list(NAMES), list(motors.DEFAULT_KD), profile='legacy')
    blk.pop('joint_damping')
    cfg_c = load_deploy_yaml(_deploy_yaml(tmp_path, **blk))
    assert cfg_c.kd[3] == 5.0 and cfg_c.kd_sim[3] == 12.0 and len(cfg_c.meta['kd_contract']['clamped']) == 2
    with pytest.raises(K.WireKdError, match='strict'):
        load_deploy_yaml(_deploy_yaml(tmp_path, **blk), strict_kd=True)
    # Scalar kd_field expands cleanly to policy length
    cfg_s = load_deploy_yaml(_deploy_yaml(tmp_path, kd_field=2.5, kd_side='output'), strict_kd=True)
    np.testing.assert_array_equal(cfg_s.kd, np.full(len(NAMES), 2.5))


@pytest.mark.parametrize('src', ['sidecar', 'deploy-yaml'])
def test_policy_runner_strict_kd_flag(tmp_path, monkeypatch, src):
    import tools.policy_runner as pr

    seen = {}

    class Stop(Exception):
        pass

    def fake(*a, **kw):
        seen.update(kw)
        raise Stop

    monkeypatch.setattr(pr, 'load_sidecar' if src == 'sidecar' else 'load_deploy_yaml', fake)
    with pytest.raises(Stop):
        pr.build(pr.parse_args(['--mode', 'policy', f'--{src}', str(tmp_path / 'x'), '--strict-kd']))
    assert seen == {'allow_loaded_stand_mismatch': False, 'strict_kd': True}
