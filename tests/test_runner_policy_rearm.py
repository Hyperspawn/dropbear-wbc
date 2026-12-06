"""Item 416: runner re-arm in --mode policy (item 201: ``policy_at`` cleared on an accepted re-arm).

ONNX fixture run over ZMQ against the loopback fake robot. An L4 motor-mode trip (one knee stops reporting
mode 1) is followed by a full robot-side disarm, a fresh arm and a ``--rearm-file`` nonce. Designed behaviour
(notes/201 decision 1): an accepted re-arm goes PASSIVE -> MoveToDefault -> Hold and the run never re-enters
Policy, whether the trip came before the scheduled Policy entry (``policy_at`` still pending: the runner must
drop it) or after it (``policy_at`` already consumed by the Policy entry).
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

import deploy_fixtures as fx
import sdk_test_paths  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
N = 22
TICK_DT = 0.002  # fixture LowState tick; sim clock t = (tick - t0) * TICK_DT

# name: runner timing (s) and robot script ticks. policy_at = passive_s + move_s + hold_s.
SCENARIOS = {
    # trip while MoveToDefault ramps (policy_at = 1.45 s pending)
    "before_policy_move": {"passive_s": 0.05, "move_s": 0.40, "hold_s": 1.00, "duration": 2.4,
                           "trip": 100, "disarm": 200, "arm": 260, "rearm": 300},
    # trip in Hold, before the scheduled Policy entry (policy_at = 1.20 s pending)
    "before_policy_hold": {"passive_s": 0.05, "move_s": 0.15, "hold_s": 1.00, "duration": 2.4,
                           "trip": 250, "disarm": 330, "arm": 390, "rearm": 430},
    # trip in Policy (entered at policy_at = 0.40 s, already consumed)
    "after_policy": {"passive_s": 0.05, "move_s": 0.15, "hold_s": 0.20, "duration": 2.0,
                     "trip": 350, "disarm": 430, "arm": 490, "rearm": 530},
    # control: no trip; the 40-frame fixture motion ends ~0.8 s after the Policy entry (policy->hold(motion_end))
    "no_trip_motion_end": {"passive_s": 0.05, "move_s": 0.15, "hold_s": 0.20, "duration": 2.0, "trip": None},
}


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_policy_rearm(work: Path, sc: dict, nonce: int = 11):
    """Run tools/policy_runner.py main() in policy mode with a scripted trip/disarm/arm/re-arm.

    Returns (rc, summary, steps, robot_events) with robot_events = {name: robot tick} (lockstep: the gate tick).
    """
    lb = _load("test_runner_loopback", ROOT / "tests" / "test_runner_loopback.py")
    work.mkdir(parents=True, exist_ok=True)
    fx.write_beyondmimic_onnx(work / "policy.onnx", obs_dim=sum(t["dim"] for t in fx.OBS_TERMS_FULL))
    fx.write_sidecar(work / "policy.json", "policy.onnx", terms=fx.OBS_TERMS_FULL)
    rf = work / "rearm"
    rf.unlink(missing_ok=True)
    events: dict[str, int] = {}

    def script(robot):
        # Lockstep, gated fake robot (item 449, 0137 pattern): free-running, the robot ticked ~3.4x real time and this
        # thread raced the runner's tick-counted phases (trip before the motion end, disarm seen for a step before the
        # arm, re-arm early enough for >= 10 Hold steps); a +0.3 s late thread failed every scenario.
        robot.at(sc["trip"])
        robot.echo_mode = False
        m = np.ones(N, np.uint8); m[3] = 0
        robot.mode = m                                  # left knee stops -> L4 trip, latched PASSIVE
        events["trip"] = robot.ticks
        robot.at(sc["disarm"])
        robot.mode = np.zeros(N, np.uint8)              # HAL disarm (every gated motor off)
        events["disarm"] = robot.ticks
        robot.at(sc["arm"])
        robot.mode = np.ones(N, np.uint8)               # HAL arm(nonce)
        events["arm"] = robot.ticks
        robot.at(sc["rearm"])
        rf.write_text(f"{nonce}\n")                     # operator re-arm request
        events["rearm"] = robot.ticks

    robot = lb.FakeRobot(lockstep=True, script=None if sc["trip"] is None else script)
    ep = robot.start_bound()
    sp, lp = work / "summary.json", work / "steps.jsonl"
    try:
        runner = lb._load_runner()
        rc = runner.main(["--mode", "policy", "--sidecar", str(work / "policy.json"), "--allow-privileged",
                          "--duration", str(sc["duration"]), "--passive-s", str(sc["passive_s"]),
                          "--move-s", str(sc["move_s"]), "--hold-s", str(sc["hold_s"]),
                          "--cmd-port", str(ep.cmd_port), "--state-port", str(ep.state_port),
                          "--connect-timeout-s", "20", "--tick-stall-s", "60", "--summary", str(sp), "--log", str(lp),
                          "--rearm-file", str(rf)])
    finally:
        robot.running = False
        robot.join(timeout=5)
    want = [] if sc["trip"] is None else [sc[k] for k in ("trip", "disarm", "arm", "rearm")]
    assert robot.error is None and robot.stages == want, (robot.error, robot.stages)
    summary = json.loads(sp.read_text(encoding="utf-8"))
    steps = [json.loads(line) for line in lp.read_text(encoding="utf-8").splitlines()]
    return rc, summary, steps, events


def _check_common(rc, s, steps, nonce=11):
    g = s["motor_mode_gate"]
    assert s["status"] == "tripped" and rc == 1, s.get("error")
    assert len(g["trips"]) == 1 and g["latched"] is None
    assert [(a["nonce"], a["ok"], a["reason"]) for a in g["rearms"]] == [(nonce, True, "rearmed")], g["rearms"]
    trs = [tr["transition"] for tr in s["transitions"]]
    i = trs.index(f"passive->rearm(nonce {nonce})")
    assert trs[i + 1] == "passive->move_to_default", trs
    assert "move_to_default->hold" in trs[i + 2:], trs
    # never back to Policy after the re-arm, the run ends in Hold
    assert not any("->policy" in t for t in trs[i:]), trs
    assert s["final_fsm"] == "hold"
    t_rearm = s["transitions"][i]["t"]
    after = [r for r in steps if r["t"] > t_rearm]
    assert after and not any(r["fsm"] == "policy" for r in after)
    assert not any("action" in r for r in after)        # no policy evaluation after the re-arm
    # the re-armed run outlived the original policy_at by a margin: an un-cleared policy_at would have fired
    hold_after = [r["t"] for r in after if r["fsm"] == "hold"]
    assert len(hold_after) >= 10, len(hold_after)
    return trs, i


@pytest.mark.parametrize("name", ["before_policy_move", "before_policy_hold"])
def test_policy_mode_trip_before_policy_entry_rearm_stays_in_hold(tmp_path, name):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    sc = SCENARIOS[name]
    rc, s, steps, _ = run_policy_rearm(tmp_path, sc)
    trs, i = _check_common(rc, s, steps)
    policy_at = sc["passive_s"] + sc["move_s"] + sc["hold_s"]
    assert not any("->policy" in t for t in trs), trs   # the scheduled Policy entry never happened
    tr_trip = [tr for tr in s["transitions"] if "->passive" in tr["transition"]][0]
    assert tr_trip["t"] < policy_at
    # Hold was reached after the re-arm and the run continued past the scheduled policy_at in Hold:
    # without the item 201 clear the runner would have requested Policy there.
    t_hold = next(tr["t"] for tr in s["transitions"][i:] if tr["transition"] == "move_to_default->hold")
    last_t = steps[-1]["t"]
    assert last_t > max(policy_at, t_hold) + 0.1, (last_t, policy_at, t_hold)
    assert all(r["fsm"] == "hold" for r in steps if r["t"] > max(policy_at, t_hold))


def test_policy_mode_trip_after_policy_entry_rearm_stays_in_hold(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    sc = SCENARIOS["after_policy"]
    rc, s, steps, _ = run_policy_rearm(tmp_path, sc)
    trs, i = _check_common(rc, s, steps)
    assert trs.count("hold->policy") == 1 and trs.index("hold->policy") < i, trs
    j = trs.index("hold->policy")
    assert any(t.startswith("policy->passive") for t in trs[j:i]), trs   # tripped out of Policy
    pol = [r for r in steps if r["fsm"] == "policy"]
    assert len(pol) >= 10 and all(len(r["action"]) == 22 for r in pol)


def test_policy_mode_motion_end_does_not_reenter_policy(tmp_path):
    """Control for the policy_at lifecycle: the Policy entry consumes policy_at (policy_runner.py:657), so a
    policy->hold(motion_end) return to Hold is final too (no trip, no re-arm involved)."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    rc, s, steps, _ = run_policy_rearm(tmp_path, SCENARIOS["no_trip_motion_end"])
    assert rc == 0 and s["status"] == "executed", s.get("error")
    trs = [tr["transition"] for tr in s["transitions"]]
    assert trs == ["passive->move_to_default", "move_to_default->hold", "hold->policy", "policy->hold(motion_end)"], trs
    t_end = s["transitions"][-1]["t"]
    tail = [r for r in steps if r["t"] > t_end]
    assert len(tail) >= 10 and all(r["fsm"] == "hold" for r in tail)
    assert s["final_fsm"] == "hold"
