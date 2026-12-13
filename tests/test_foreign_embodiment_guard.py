"""Item 469: refuse dropbear_control / dropbear-research embodiments at the motor-contract boundary.

The foreign contract (dropbear_control f48c8f0 integrations/gr00t_wbc/config/dropbear_embodiment.json, schema
dropbear-sonic-embodiment-v1; dropbear-research 56e12bf dropbear_walk/dropbear_control_contract.py MOTOR_JOINTS)
actuates LH/RH_Revolute41, lists the motors calf-first and pins plant USD ef4434e0. The embodiment dicts below are
synthetic and only reproduce those facts (the source repo has no licence; nothing is copied).
"""
from __future__ import annotations

import json
import textwrap

import pytest

import deploy_fixtures as fx
import sdk_test_paths  # noqa: F401
from dropbear_wbc.deploy.config import load_deploy_yaml, load_sidecar
from dropbear_wbc.robots import dropbear_names as N
from dropbear_wbc.sdk import embodiment_guard as G
from dropbear_wbc.sdk import motors

FOREIGN_SHA = "ef4434e0adb5a74cb0fe8e779c49aac4ebdcba48998ed519cf17ab16d822e073"


def _embodiment(names, sha=FOREIGN_SHA, **extra):
    return {"schema": "dropbear-sonic-embodiment-v1",
            "sourceAssets": [{"role": "authoritative_usd", "path": "artifacts/usd/dropbear.usd", "sha256": sha}],
            "actions": [{"index": i, "name": f"a{i}", "usdJoint": n} for i, n in enumerate(names)], **extra}


def _fixed_elbows(names):
    return tuple(G.FOREIGN_ELBOW_ACTUATORS.get(n, n) for n in names)


def test_guard_constants_match_the_contract():
    assert G.USD_SHA256 == N.USD_SHA256
    assert len(G.CONTROL_MOTOR_ORDER) == motors.NUM_MOTORS == len(set(G.CONTROL_MOTOR_ORDER))
    assert set(_fixed_elbows(G.CONTROL_MOTOR_ORDER)) == set(motors.MOTOR_NAMES)
    assert set(G.FOREIGN_ELBOW_ACTUATORS) <= set(motors.PASSIVE_JOINTS)
    assert G.FOREIGN_USD_PINS and N.USD_SHA256 not in G.FOREIGN_USD_PINS


def test_dropbear_control_embodiment_is_refused_with_every_reason():
    with pytest.raises(G.ForeignEmbodimentError) as e:
        G.check_embodiment(_embodiment(G.CONTROL_MOTOR_ORDER), "dropbear_embodiment.json")
    msg = str(e.value)
    assert "LH_Revolute41" in msg and "RH_Revolute41" in msg and "passive four-bar pin" in msg
    assert "LH_elbow_joint" in msg and "missing contract motors" in msg
    assert "ef4434e0 != 45586414" in msg and "dropbear_rl 3c37aed" in msg
    assert "CONTRACTS.md section 1.1" in msg


def test_calf_first_order_needs_name_mapping_and_maps_by_name():
    names = _fixed_elbows(G.CONTROL_MOTOR_ORDER)
    with pytest.raises(G.ForeignEmbodimentError, match="action order differs .* index 0: LL_Revolute81 vs "
                                                       "PG_left_leg_pitch"):
        G.check_embodiment(_embodiment(names, sha=N.USD_SHA256))
    slots = G.check_embodiment(_embodiment(names, sha=N.USD_SHA256), allow_name_mapping=True)
    assert [motors.MOTOR_NAMES[s] for s in slots] == list(names)
    assert slots[:4] == (5, 4, 10, 11)  # calves first, never index-mapped


def test_name_mapping_does_not_excuse_a_foreign_plant_or_joint():
    names = _fixed_elbows(G.CONTROL_MOTOR_ORDER)
    with pytest.raises(G.ForeignEmbodimentError, match="ef4434e0"):
        G.check_embodiment(_embodiment(names), allow_name_mapping=True)
    with pytest.raises(G.ForeignEmbodimentError, match="Revolute41"):
        G.check_embodiment(_embodiment(G.CONTROL_MOTOR_ORDER, sha=N.USD_SHA256), allow_name_mapping=True)


def test_wbc_embodiment_passes_identity():
    assert G.check_embodiment(_embodiment(motors.MOTOR_NAMES, sha=N.USD_SHA256)) == tuple(range(22))
    assert G.check_embodiment({"motor_names": list(motors.MOTOR_NAMES), "usd_sha256": "45586414",
                               "motor_contract": motors.CONTRACT_ID}) == tuple(range(22))
    with pytest.raises(G.ForeignEmbodimentError, match="motor contract 'dropbear-control-v1'"):
        G.check_embodiment({"motor_names": list(motors.MOTOR_NAMES), "motor_contract": "dropbear-control-v1"})


def test_sha_and_joint_checks():
    for ok in (None, "", N.USD_SHA256, N.USD_SHA256[:8], N.USD_SHA256.upper()):
        G.check_usd_sha256(ok)
    for bad in (FOREIGN_SHA, FOREIGN_SHA[:8], "0" * 64, "4558"):
        with pytest.raises(G.ForeignEmbodimentError):
            G.check_usd_sha256(bad)
    probs = G.joint_name_problems(["LH_yaw", "LH_yaw", "LL_Revolute28", "head_LeadScrew1", "foo"])
    assert len(probs) == 4 and "duplicate" in probs[0] and "passive joint" in probs[1]
    assert "neck lead screw" in probs[2] and "unknown joint 'foo'" in probs[3]


def test_cli(tmp_path, capsys):
    bad = tmp_path / "control.json"
    bad.write_text(json.dumps(_embodiment(G.CONTROL_MOTOR_ORDER)), encoding="utf-8")
    good = tmp_path / "wbc.json"
    good.write_text(json.dumps(_embodiment(_fixed_elbows(G.CONTROL_MOTOR_ORDER), sha=N.USD_SHA256)), encoding="utf-8")
    assert G.main([str(bad)]) == 1 and "REFUSED" in capsys.readouterr().out
    assert G.main([str(good)]) == 1
    assert G.main([str(good), "--by-name"]) == 0 and "action -> SDK slot [5, 4, 10, 11" in capsys.readouterr().out


# ---- deploy loaders (behaviour that was silently accepted before item 469) ----

def _sidecar(tmp_path, **patch):
    side = fx.write_sidecar(tmp_path / "policy.json", "policy.onnx")
    side.update(patch)
    (tmp_path / "policy.json").write_text(json.dumps(side), encoding="utf-8")
    return tmp_path / "policy.json"


def test_sidecar_with_foreign_plant_is_refused(tmp_path):
    with pytest.raises(G.ForeignEmbodimentError, match="ef4434e0 != 45586414"):
        load_sidecar(_sidecar(tmp_path, usd_sha256=FOREIGN_SHA))


def test_sidecar_with_foreign_motor_contract_is_refused(tmp_path):
    with pytest.raises(G.ForeignEmbodimentError, match="motor contract"):
        load_sidecar(_sidecar(tmp_path, dropbear_tracking={"motor_contract": "dropbear-control-calf-first"}))


def test_sidecar_with_revolute41_elbow_names_the_cause(tmp_path):
    names = [n.replace("LH_elbow_joint", "LH_Revolute41") for n in fx.POLICY_JOINTS]
    if names == list(fx.POLICY_JOINTS):
        names[-1] = "LH_Revolute41"
    with pytest.raises(G.ForeignEmbodimentError, match="passive four-bar pin and the elbow motor is LH_elbow_joint"):
        load_sidecar(_sidecar(tmp_path, joint_names=names))


def test_own_sidecar_still_loads(tmp_path):
    cfg = load_sidecar(_sidecar(tmp_path, usd_sha256=N.USD_SHA256,
                                dropbear_tracking={"motor_contract": motors.CONTRACT_ID}))
    assert cfg.meta["usd_sha256"] == N.USD_SHA256


def _yaml(tmp_path, body):
    (tmp_path / "deploy.yaml").write_text(textwrap.dedent(body), encoding="utf-8")
    return tmp_path / "deploy.yaml"


def test_yaml_ids_written_against_another_order_are_refused(tmp_path):
    names = list(_fixed_elbows(G.CONTROL_MOTOR_ORDER))
    ids = list(range(22))  # index-mapped calf-first ids: the silent scramble
    with pytest.raises(G.ForeignEmbodimentError, match="joint_ids_map .* disagrees with joint_names"):
        load_deploy_yaml(_yaml(tmp_path, f"joint_names: {names}\njoint_ids_map: {ids}\n"))
    by_name = [motors.MOTOR_NAMES.index(n) for n in names]
    cfg = load_deploy_yaml(_yaml(tmp_path, f"joint_names: {names}\njoint_ids_map: {by_name}\n"))
    assert list(cfg.motor_ids) == by_name


def test_yaml_with_foreign_plant_or_joint_is_refused(tmp_path):
    with pytest.raises(G.ForeignEmbodimentError, match="ef4434e0"):
        load_deploy_yaml(_yaml(tmp_path, f"usd_sha256: {FOREIGN_SHA}\n"))
    with pytest.raises(G.ForeignEmbodimentError, match="RH_Revolute41"):
        load_deploy_yaml(_yaml(tmp_path, f"joint_names: {list(G.CONTROL_MOTOR_ORDER)}\n"))
    assert load_deploy_yaml(_yaml(tmp_path, "usd_sha256: '45586414'\n")).num_actions == 22


def test_contracts_doc_records_the_drift():
    from pathlib import Path
    doc = (Path(__file__).resolve().parents[1] / "docs/CONTRACTS.md").read_text(encoding="utf-8")
    sec = doc.split("### 1.1 ", 1)[1].split("\n## ", 1)[0]
    for needle in ("LH/RH_Revolute41", "ef4434e0", "calf-first", "60 Hz", "X10-S2", "embodiment_guard"):
        assert needle in sec
