"""Item 455: the runner retries the scheduled MoveToDefault while the FSM refuses it with arm_not_armed, and fails the run
when a scheduled transition came due and was never accepted.

Before: tools/policy_runner.py advanced the schedule index whether or not ``ctrl.request`` accepted, so a HAL arm that landed
after ``--passive-s`` (refused arm_not_armed since item 453) left the run Passive for its whole duration with status
``executed`` and rc 0. Lockstep, gated FakeRobot (0137-0139 pattern): the arm lands at a fixed robot tick on any host.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

import deploy_fixtures as fx
import sdk_test_paths  # noqa: F401
from dropbear_wbc.deploy.fsm import FsmState
from dropbear_wbc.sdk import ArmState

ROOT = Path(__file__).resolve().parents[1]
TICK_DT = 0.002
STEP = 0.02


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run(work: Path, arm_tick: int | None, extra=(), *, initial_arm=ArmState(0, 0), mode="hold", patch_ctrl=None,
        duration=2.0, passive_s=0.1, move_s=0.2, hold_s=0.2):
    """Runner main() against a lockstep FakeRobot publishing ``initial_arm`` until robot tick ``arm_tick``, then ArmState(5, 1).

    Returns (rc, summary, steps)."""
    lb = _load("test_runner_loopback", ROOT / "tests" / "test_runner_loopback.py")
    work.mkdir(parents=True, exist_ok=True)

    def script(robot):
        if arm_tick is not None:
            robot.at(arm_tick)
            robot.arm = ArmState(5, 1)

    robot = lb.FakeRobot(lockstep=True, script=script)
    robot.arm = initial_arm
    ep = robot.start_bound()
    sp, lp = work / "summary.json", work / "steps.jsonl"
    argv = ["--mode", mode, "--duration", str(duration), "--passive-s", str(passive_s), "--move-s", str(move_s),
            "--cmd-port", str(ep.cmd_port), "--state-port", str(ep.state_port), "--connect-timeout-s", "20",
            "--tick-stall-s", "60", "--summary", str(sp), "--log", str(lp)]
    if mode == "policy":
        fx.write_beyondmimic_onnx(work / "policy.onnx", obs_dim=sum(t["dim"] for t in fx.OBS_TERMS_FULL))
        fx.write_sidecar(work / "policy.json", "policy.onnx", terms=fx.OBS_TERMS_FULL)
        argv += ["--sidecar", str(work / "policy.json"), "--allow-privileged", "--hold-s", str(hold_s)]
    try:
        runner = lb._load_runner()
        if patch_ctrl is not None:
            build = runner.build

            def patched(args):
                cfg, ctrl = build(args)
                patch_ctrl(ctrl)
                return cfg, ctrl
            runner.build = patched
        rc = runner.main([*argv, *extra])
    finally:
        robot.running = False
        robot.join(timeout=5)
    summary = json.loads(sp.read_text(encoding="utf-8"))
    assert robot.error is None, (robot.error, summary.get("error"))  # item 479: show the runner's own result too
    steps = [json.loads(line) for line in lp.read_text(encoding="utf-8").splitlines()]
    return rc, summary, steps


def _first_active(steps):
    return next((r["t"] for r in steps if r["fsm"] != "passive"), None)


@pytest.mark.parametrize("arm_tick", [150, 600])
def test_late_arm_enters_within_one_step_of_the_arm(tmp_path, arm_tick):
    rc, s, steps = run(tmp_path, arm_tick)
    t_arm = arm_tick * TICK_DT
    ent = s["schedule"]["entries"][0]
    assert s["status"] == "executed" and rc == 0, s.get("error")
    assert ent["outcome"] == "accepted" and ent["state"] == "move_to_default"
    assert t_arm - 1e-9 <= ent["t_accepted"] <= t_arm + 2 * STEP + 1e-9, (ent, t_arm)
    assert set(ent["refusals"]) == {"arm_not_armed"} and ent["attempts"] == ent["refusals"]["arm_not_armed"] + 1
    assert ent["first_refusal_t"] == pytest.approx(0.1, abs=1e-9)
    assert abs(_first_active(steps) - ent["t_accepted"]) < 1e-9
    assert not any(r["fsm"] != "passive" for r in steps if r["t"] < t_arm)     # nothing active before the arm
    trs = [tr["transition"] for tr in s["transitions"]]
    assert trs == ["passive->move_to_default(refused:arm_not_armed)", "passive->move_to_default",
                   "move_to_default->hold"], trs
    assert s["final_fsm"] == "hold" and s["schedule"]["failures"] == []


def test_never_armed_run_fails_instead_of_executed(tmp_path):
    rc, s, steps = run(tmp_path, None)
    ent = s["schedule"]["entries"][0]
    assert s["status"] == "failed" and rc == 1
    assert ent["outcome"] == "pending" and ent["t_accepted"] is None and ent["refusals"] == {"arm_not_armed": ent["attempts"]}
    assert "scheduled transition never accepted" in s["error"] and "move_to_default" in s["error"]
    assert all(r["fsm"] == "passive" for r in steps)


def test_arm_wait_deadline_stops_retrying_and_fails(tmp_path):
    # arm lands at 1.2 s, after the 0.5 s wait window: no entry at all (the operator did not arm in time), run fails
    rc, s, steps = run(tmp_path, 600, ["--arm-wait-s", "0.5"])
    ent = s["schedule"]["entries"][0]
    assert s["status"] == "failed" and rc == 1
    assert ent["outcome"] == "abandoned:arm_wait_timeout"
    assert ent["attempts"] == round(0.5 / STEP) + 1                       # t = 0.10 .. 0.60 inclusive
    assert all(r["fsm"] == "passive" for r in steps)
    g = s["motor_mode_gate"]                                             # no request after the deadline
    assert g["refusal_count"] == ent["attempts"] and sum(e["count"] for e in g["refused"]) == ent["attempts"]
    assert len(g["refused"]) == 1                                         # item 456: one streak


def test_arm_wait_zero_means_no_retry(tmp_path):
    rc, s, steps = run(tmp_path, 150, ["--arm-wait-s", "0"])
    ent = s["schedule"]["entries"][0]
    assert (s["status"], rc, ent["attempts"], ent["outcome"]) == ("failed", 1, 1, "abandoned:arm_wait_timeout")
    assert all(r["fsm"] == "passive" for r in steps)


def test_armed_from_start_is_unchanged(tmp_path):
    rc, s, steps = run(tmp_path, None, initial_arm=ArmState(5, 1))
    ent = s["schedule"]["entries"][0]
    assert (s["status"], rc, ent["attempts"], ent["refusals"], ent["outcome"]) == ("executed", 0, 1, {}, "accepted")
    assert ent["t_accepted"] == pytest.approx(0.1, abs=1e-9) and not s["motor_mode_gate"]["refused"]


def test_no_arm_block_is_unchanged(tmp_path):
    rc, s, steps = run(tmp_path, None, initial_arm=None)
    ent = s["schedule"]["entries"][0]
    assert (s["status"], rc, ent["attempts"], ent["outcome"]) == ("executed", 0, 1, "accepted")


def test_latched_refusal_is_not_retried_and_latch_is_kept(tmp_path):
    # A latch that needs an operator re-arm must not be retried away: one refused request, latch intact, Passive.
    def latch(ctrl):
        ctrl.latched = {"t": 0.0, "tick": 0, "from": "hold", "reason": "motor_mode", "arm_nonce": 5}
        ctrl.trips.append(dict(ctrl.latched))
    rc, s, steps = run(tmp_path, None, initial_arm=ArmState(5, 1), patch_ctrl=latch)
    ent = s["schedule"]["entries"][0]
    g = s["motor_mode_gate"]
    assert ent["outcome"] == "abandoned:motor_mode_latched" and ent["attempts"] == 1
    assert len(g["refused"]) == 1 and g["latched"] is not None and g["latched"]["reason"] == "motor_mode"
    assert s["status"] == "tripped" and rc == 1
    assert all(r["fsm"] == "passive" for r in steps)


def test_policy_mode_late_arm_keeps_full_hold_before_policy(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    # passive 0.05, move 0.15, hold 0.2: on time Policy at 0.40 s; the arm lands at 0.60 s
    rc, s, steps = run(tmp_path, 300, mode="policy", duration=1.4, passive_s=0.05, move_s=0.15, hold_s=0.2)
    ent = s["schedule"]["entries"][0]
    assert ent["outcome"] == "accepted" and 0.6 - 1e-9 <= ent["t_accepted"] <= 0.6 + 2 * STEP + 1e-9
    trs = [(tr["t"], tr["transition"]) for tr in s["transitions"]]
    t_pol = next(t for t, tr in trs if tr == "hold->policy")
    assert t_pol == pytest.approx(ent["t_accepted"] + 0.35, abs=STEP + 1e-9), trs
    t_hold = next(t for t, tr in trs if tr == "move_to_default->hold")
    assert t_pol - t_hold >= 0.2 - 1e-9                                  # the full --hold-s, not squeezed to 0
    assert s["status"] == "executed" and rc == 0 and s["schedule"]["policy_at"] is None


def test_policy_entry_never_accepted_fails(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")

    def refuse_policy(ctrl):  # stands in for a persistent IMU / state / tilt refusal
        orig = ctrl.request
        ctrl.request = lambda new, *a, **k: False if new == FsmState.POLICY else orig(new, *a, **k)
    rc, s, steps = run(tmp_path, None, initial_arm=ArmState(5, 1), mode="policy", duration=1.0, passive_s=0.05,
                       move_s=0.15, hold_s=0.2, patch_ctrl=refuse_policy)
    sc = s["schedule"]
    assert s["status"] == "failed" and rc == 1
    assert sc["policy_at"] == pytest.approx(0.4) and sc["policy_attempts"] == sc["policy_refusals"] > 0
    assert any(f.startswith("policy at") for f in sc["failures"]) and "policy" in s["error"]
    assert s["final_fsm"] == "hold"
