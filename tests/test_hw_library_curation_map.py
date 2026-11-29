"""Item 409: the hw-library curation gate checks the motor map the duty screen rated the arm motors with.

``curation.screen.map`` vs the run profile's ``JOINT_MOTOR_MAPS`` key on the screened arm joints: same map ``ok``, same
arm motors ``equivalent`` (no warning), other arm motors ``mismatch`` (WARNING, refused with require_curation_map /
train.py --require_curation_map). The shipped accepted_v7gen_hw.json was screened on user_2026_09_25: hw_v4 runs are
equivalent, hw_final (X6-60 shoulder rolls + elbows) and hw_v4_arms (X8-120 shoulders) are not.
"""
from __future__ import annotations

import ast
import copy
import json

import pytest

import sdk_test_paths  # noqa: F401  (adds source/)

from dropbear_wbc.robots.hw_motor_specs import HW_PROFILE_MAPS, JOINT_MOTOR_MAPS
from dropbear_wbc.tasks.tracking.library_curation import (
    CURATION_SCHEMA, CurationMapError, UncuratedLibraryError, check_hw_library, profile_motor_map, screen_map_status,
)
from test_hw_library_curation_ambient import _v2

ROOT = sdk_test_paths.ROOT
V7_HW = ROOT / "data/motions_v6ts/libraries/accepted_v7gen_hw.json"


def _manifest(screen_map="user_2026_09_25", screen=True):
    dec = [{"name": "stand", "severity": "ok", "action": "keep", "weight_in": 1.0, "weight_out": 1.0}]
    cur = {"schema": CURATION_SCHEMA, "source_manifest": "src", "policy": {"HIGH": "exclude"},
           "counts": {"HIGH": 0, "warn": 0, "ok": 1, "unscreened": 0}, "decisions": dec}
    if screen:
        scr = _v2(45.0)
        if screen_map is None:
            scr.pop("map")
        else:
            scr["map"] = screen_map
        cur["screen"] = scr
    return {"schema": "dropbear-motion-library-v1", "name": "src_hw",
            "clips": [{"name": "stand", "npz": "stand.npz", "weight": 1.0}], "curation": cur}


def _write(tmp_path, m):
    p = tmp_path / "lib_hw.json"
    p.write_text(json.dumps(m), encoding="utf-8")
    return p


ARM = {"LH_yaw", "RH_yaw", "LH_pitch", "RH_pitch", "LH_roll", "RH_roll", "LH_elbow_joint", "RH_elbow_joint",
       "LH_wrist_roll", "RH_wrist_roll"}


@pytest.mark.parametrize("profile,status,diff_joints", [
    ("hw_v1ie", "ok", set()),
    ("legacy_hwarm", "ok", set()),
    ("hw_v4", "equivalent", set()),  # legs differ (X8-120 / X10-200), arms identical
    ("hw_cem6", "equivalent", set()),
    ("hw_final", "mismatch", {"LH_pitch", "RH_pitch", "LH_elbow_joint", "RH_elbow_joint"}),
    ("hw_v4_arms", "mismatch", {"LH_yaw", "RH_yaw", "LH_pitch", "RH_pitch"}),
])
def test_screen_map_status_per_profile(profile, status, diff_joints):
    ms = screen_map_status(_manifest(), profile)
    assert ms["status"] == status, ms
    assert ms["screen_map"] == "user_2026_09_25" and ms["profile_map"] == profile_motor_map(profile)
    assert {d["joint"] for d in ms["arm_diffs"]} == diff_joints
    if profile == "hw_final":
        assert all(d["screen"] == "RMD-X8-Pro-V2-1:9" and d["profile"] == "RMD-X6-P20-60-V4" for d in ms["arm_diffs"])
        assert "LH_elbow_joint RMD-X8-Pro-V2-1:9 -> RMD-X6-P20-60-V4" in ms["detail"]


def test_screen_on_final_map_is_ok_for_hw_final_and_mismatch_for_older():
    m = _manifest("final_2026_11_27")
    assert screen_map_status(m, "hw_final")["status"] == "ok"
    assert screen_map_status(m, "hw_v4")["status"] == "mismatch"


def test_leg_only_differences_never_count():
    # every map pair whose screened arm motors are equal is ok/equivalent, never mismatch (the screen sees arms only)
    for prof, pm in HW_PROFILE_MAPS.items():
        for sm in JOINT_MOTOR_MAPS:
            st = screen_map_status(_manifest(sm), prof)["status"]
            same = all(JOINT_MOTOR_MAPS[sm].get(j) == JOINT_MOTOR_MAPS[pm].get(j) for j in ARM)
            assert (st in ("ok", "equivalent")) == same, (prof, sm, st)
            assert (st == "ok") == (sm == pm), (prof, sm, st)


@pytest.mark.parametrize("m,status", [
    (_manifest(None), "no_map"),
    (_manifest(screen=False), "no_map"),
    (_manifest("nope_map"), "unknown_map"),
])
def test_missing_or_unknown_screen_map(m, status):
    assert screen_map_status(m, "hw_v4")["status"] == status


def test_unknown_profile_map_and_uncurated():
    assert screen_map_status(_manifest(), "hw_does_not_exist")["status"] == "unknown_map"
    assert screen_map_status({"clips": []}, "hw_final") is None


def test_check_warns_on_mismatch_by_default(tmp_path):
    p = _write(tmp_path, _manifest())
    rec, notes = check_hw_library(p, "hw_final")
    assert rec["curated"] is True and rec["allowed"] is False
    assert rec["map_status"]["status"] == "mismatch" and rec["map_status"]["required"] is False
    w = [n for n in notes if n.startswith("WARNING") and "screen map mismatch" in n]
    assert len(w) == 1 and "--map final_2026_11_27" in w[0]


@pytest.mark.parametrize("profile", ["hw_v1ie", "hw_v4"])
def test_check_quiet_on_ok_and_equivalent(tmp_path, profile):
    rec, notes = check_hw_library(_write(tmp_path, _manifest()), profile, require_curation_map=True)
    assert rec["map_status"]["status"] in ("ok", "equivalent")
    assert not any(n.startswith("WARNING") for n in notes)
    assert any("same arm motors" in n for n in notes) == (profile == "hw_v4")


@pytest.mark.parametrize("m", [_manifest(), _manifest(None), _manifest("nope_map")])
def test_require_curation_map_refuses_fresh_run(tmp_path, m):
    with pytest.raises(CurationMapError) as ei:
        check_hw_library(_write(tmp_path, m), "hw_final", require_curation_map=True)
    assert isinstance(ei.value, UncuratedLibraryError) and "--require_curation_map" in str(ei.value)


@pytest.mark.parametrize("kw,needle", [({"allow_uncurated": True}, "overridden by --allow_uncurated"),
                                       ({"continue_run": True}, "--continue_run: kept")])
def test_require_curation_map_downgraded(tmp_path, kw, needle):
    rec, notes = check_hw_library(_write(tmp_path, _manifest()), "hw_final", require_curation_map=True, **kw)
    assert rec["allowed"] is True and rec["map_status"]["required"] is True
    assert any(n.startswith("WARNING") and needle in n for n in notes)


def test_map_and_ambient_warnings_both_reported(tmp_path):
    m = _manifest()
    m["curation"]["screen"] = copy.deepcopy(_v2(35.0))
    m["curation"]["screen"]["map"] = "user_2026_09_25"
    rec, notes = check_hw_library(_write(tmp_path, m), "hw_final", design_ambient_C=45.0)
    assert rec["ambient_status"]["status"] == "mismatch" and rec["map_status"]["status"] == "mismatch"
    assert sum(n.startswith("WARNING") for n in notes) == 2


def test_shipped_v7gen_hw_curation():
    rec, notes = check_hw_library(V7_HW, "hw_v4", require_curation_map=True)
    assert rec["map_status"]["status"] == "equivalent"
    rec, notes = check_hw_library(V7_HW, "hw_final")
    assert rec["map_status"]["status"] == "mismatch"
    with pytest.raises(CurationMapError):
        check_hw_library(V7_HW, "hw_final", require_curation_map=True)


def test_sim_only_profile_not_checked(tmp_path):
    rec, notes = check_hw_library(_write(tmp_path, _manifest()), "legacy", require_curation_map=True)
    assert rec["checked"] is False and rec["map_status"] is None and notes == []


def test_screen_arm_suffix_matches_duty_screen():
    from dropbear_wbc.tasks.tracking.library_curation import SCREEN_ARM_SUFFIX

    src = (ROOT / "tools/motion_duty_screen.py").read_text(encoding="utf-8")
    node = next(n for n in ast.parse(src).body if isinstance(n, ast.Assign)
                and any(getattr(t, "id", None) == "ARM_SUFFIX" for t in n.targets))
    assert tuple(ast.literal_eval(node.value)) == SCREEN_ARM_SUFFIX


def test_train_py_and_chunked_driver_wire_the_flag():
    src = (ROOT / "scripts/train.py").read_text(encoding="utf-8")
    main = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "main")
    assert "require_curation_map=args.require_curation_map" in ast.get_source_segment(src, main)
    assert '"--require_curation_map", action="store_true"' in src
    drv = (ROOT / "tools/run_chunked_training.py").read_text(encoding="utf-8")
    assert 'ap.add_argument("--require_curation_map", action="store_true"' in drv
    assert ('if args.require_curation_map:\n            cmd[cmd.index("--headless"):cmd.index("--headless")] = '
            '["--require_curation_map"]') in drv


def test_profile_pointing_at_missing_map_is_unknown(monkeypatch):
    from dropbear_wbc.robots import hw_motor_specs as hw

    monkeypatch.setitem(hw.HW_PROFILE_MAPS, "hw_typo", "no_such_map_2026")
    ms = screen_map_status(_manifest(), "hw_typo")
    assert ms["status"] == "unknown_map" and ms["profile_map"] == "no_such_map_2026"
