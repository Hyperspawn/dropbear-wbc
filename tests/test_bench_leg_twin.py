"""Self-check of the gate 5 fit tool: bench logs made by the motor twin must give back the twin's own numbers."""
import importlib.util
import math
import sys
from pathlib import Path

import pytest

import sdk_test_paths  # noqa: F401

_p = Path(__file__).resolve().parents[1] / "tools" / "bench_leg_twin.py"
_spec = importlib.util.spec_from_file_location("bench_leg_twin", _p)
blt = importlib.util.module_from_spec(_spec)
sys.modules["bench_leg_twin"] = blt
_spec.loader.exec_module(blt)


@pytest.mark.parametrize("joint", ["LL_knee_actuator_joint", "LL_Revolute67"])
def test_twin_logs_pass_and_return_the_twin(joint):
    m = blt.blf.motor_for(joint)
    cs = {c.test: c for c in blt.twin_checks(joint, delay_steps=2)}
    assert all(c.passed for c in cs.values()), {k: (c.passed, c.note) for k, c in cs.items()}
    assert math.isclose(cs["friction"].measured["coulomb_nm"], m.coulomb_friction, rel_tol=0.1)
    assert abs(cs["delay"].measured["delay_s"] - 0.010) < 0.002 and cs["delay"].measured["from"] == "tau"
    assert math.isclose(cs["inertia"].measured["armature_kgm2"], m.armature, rel_tol=0.15)
    assert cs["inertia"].measured["closer_to"] == "datasheet"
    assert cs["damping"].measured["kd_side"] == "output"


def test_a_slow_link_fails_the_delay_check():
    cs = {c.test: c for c in blt.twin_checks("LL_knee_actuator_joint", delay_steps=4)}
    assert abs(cs["delay"].measured["delay_s"] - 0.020) < 0.002
    assert not cs["delay"].passed
