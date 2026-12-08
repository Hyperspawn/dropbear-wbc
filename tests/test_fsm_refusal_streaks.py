"""Item 456: ``Controller.refused`` is run-length encoded.

Before: every refused ``request`` appended one entry, and since item 455 the runner retries the scheduled MoveToDefault
every control step while the HAL is not armed (default ``--arm-wait-s 10`` -> 501 entries, 62 kB of the summary). Now
consecutive refusals with the same requested state / reason / latch / wire arm, with no accepted transition and no latch
change in between, extend one entry (``t`` first, ``t_last``, ``count``); ``refusal_count`` counts every refusal.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

import sdk_test_paths  # noqa: F401

from dropbear_wbc.deploy.fsm import FsmState
from dropbear_wbc.sdk import ArmState

ROOT = Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


G = _load("test_arm_entry_gate_456", ROOT / "tests" / "test_arm_entry_gate.py")
DT = G.DT
OFF, ON = ArmState(0, 0), ArmState(5, 1)


def _req(r, state, arm, mode=None):
    ok = r.req(state, G.ONES if mode is None else mode, arm)
    r.step(G.ONES if mode is None else mode, arm)
    return ok


def test_retried_refusal_is_one_entry_with_first_last_count():
    r = G.Rig()
    t0 = r.k * DT
    for _ in range(500):
        assert _req(r, FsmState.MOVE_TO_DEFAULT, OFF, G.ZEROS) is False
    assert r.c.refusal_count == 500
    assert len(r.c.refused) == 1
    e = r.c.refused[0]
    assert e["reason"] == "arm_not_armed" and e["requested"] == "move_to_default" and e["latched"] is None
    assert e["count"] == 500 and e["t"] == pytest.approx(t0) and e["t_last"] == pytest.approx(t0 + 499 * DT)
    assert e["wire_nonce"] == 0 and e["wire_armed"] == 0
    assert len(json.dumps(r.c.refused)) < 250


def test_single_refusal_keeps_old_fields():
    r = G.Rig()
    assert _req(r, FsmState.MOVE_TO_DEFAULT, OFF, G.ZEROS) is False
    (e,) = r.c.refused
    assert e["t"] == e["t_last"] and e["count"] == 1 and r.c.refusal_count == 1
    assert {"t", "requested", "latched", "reason", "wire_nonce", "wire_armed"} <= set(e)


def test_different_wire_arm_or_target_starts_a_new_streak():
    r = G.Rig()
    for _ in range(3):
        _req(r, FsmState.MOVE_TO_DEFAULT, OFF, G.ZEROS)
    for _ in range(2):
        _req(r, FsmState.MOVE_TO_DEFAULT, ArmState(5, 0), G.ZEROS)   # nonce set, not armed yet
    _req(r, FsmState.HOLD, ArmState(5, 0), G.ZEROS)
    _req(r, FsmState.MOVE_TO_DEFAULT, OFF, G.ZEROS)                 # back to the first key: new streak, not merged
    assert [(e["requested"], e["wire_nonce"], e["count"]) for e in r.c.refused] == [
        ("move_to_default", 0, 3), ("move_to_default", 5, 2), ("hold", 5, 1), ("move_to_default", 0, 1)]
    assert r.c.refusal_count == 7 == sum(e["count"] for e in r.c.refused)


def test_accepted_transition_closes_the_streak():
    r = G.Rig()
    for _ in range(4):
        _req(r, FsmState.MOVE_TO_DEFAULT, OFF, G.ZEROS)
    assert _req(r, FsmState.MOVE_TO_DEFAULT, ON) is True
    assert _req(r, FsmState.PASSIVE, ON) is True
    for _ in range(2):
        assert _req(r, FsmState.MOVE_TO_DEFAULT, OFF, G.ZEROS) is False
    assert [e["count"] for e in r.c.refused] == [4, 2]
    assert r.c.refused[1]["t"] > r.c.refused[0]["t_last"]


def test_transition_report_unchanged_once_per_streak():
    r = G.Rig()
    for _ in range(6):
        _req(r, FsmState.MOVE_TO_DEFAULT, OFF, G.ZEROS)
    assert r.transitions.count("passive->move_to_default(refused:arm_not_armed)") == 1


def test_latched_refusals_merge_and_a_new_trip_splits():
    r = G.Rig()
    r.c.latched = {"t": 0.0, "tick": 0, "from": "hold", "reason": "motor_mode", "arm_nonce": 5}
    for _ in range(3):
        assert r.c.request(FsmState.MOVE_TO_DEFAULT, r.st(G.ONES, ON), r.k * DT) is False
        r.k += 1
    assert len(r.c.refused) == 1 and r.c.refused[0]["count"] == 3 and r.c.refused[0]["latched"] == "motor_mode"
    r.c.clear_latch()
    r.c.latched = {"t": 1.0, "tick": 1, "from": "hold", "reason": "motor_mode", "arm_nonce": 6}
    assert r.c.request(FsmState.HOLD, r.st(G.ONES, ON), r.k * DT) is False
    assert r.c.request(FsmState.MOVE_TO_DEFAULT, r.st(G.ONES, ON), r.k * DT) is False
    assert [(e["requested"], e["count"]) for e in r.c.refused] == [("move_to_default", 3), ("hold", 1),
                                                                  ("move_to_default", 1)]
    assert r.c.refusal_count == 5


def test_clear_latch_splits_identical_refusals():
    r = G.Rig()
    r.c.latched = {"t": 0.0, "tick": 0, "from": "hold", "reason": "motor_mode", "arm_nonce": 5}
    r.c.request(FsmState.MOVE_TO_DEFAULT, r.st(G.ONES, ON), 0.0)
    r.c.clear_latch()
    r.c.latched = {"t": 0.1, "tick": 5, "from": "hold", "reason": "motor_mode", "arm_nonce": 6}
    r.c.request(FsmState.MOVE_TO_DEFAULT, r.st(G.ONES, ON), 0.2)
    assert [e["count"] for e in r.c.refused] == [1, 1]


def _runner(tmp_path, arm_tick, duration=2.0, extra=()):
    R = _load("test_runner_scheduled_request_retry_456", ROOT / "tests" / "test_runner_scheduled_request_retry.py")
    return R.run(tmp_path, arm_tick, list(extra), duration=duration)


def test_runner_summary_late_arm_one_streak(tmp_path):
    rc, s, _ = _runner(tmp_path, 150)                      # arm at robot t = 0.30 s
    g, ent = s["motor_mode_gate"], s["schedule"]["entries"][0]
    assert rc == 0 and ent["outcome"] == "accepted"
    assert len(g["refused"]) == 1
    assert g["refused"][0]["count"] == g["refusal_count"] == ent["refusals"]["arm_not_armed"] == ent["attempts"] - 1
    assert g["refused"][0]["t"] == pytest.approx(ent["t_sched"]) and g["refused"][0]["t_last"] < ent["t_accepted"]


def test_runner_summary_never_armed_default_wait_is_small(tmp_path):
    rc, s, _ = _runner(tmp_path, None, duration=12.0)      # default --arm-wait-s 10: 501 attempts
    g, ent = s["motor_mode_gate"], s["schedule"]["entries"][0]
    assert rc == 1 and ent["outcome"] == "abandoned:arm_wait_timeout" and ent["attempts"] == 501
    assert len(g["refused"]) == 1 and g["refusal_count"] == 501 == g["refused"][0]["count"]
    assert g["refused"][0]["t_last"] - g["refused"][0]["t"] == pytest.approx(10.0, abs=1e-6)
    assert len(json.dumps(g["refused"])) < 300                # was 62 kB
