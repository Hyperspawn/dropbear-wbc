"""Item 462: without a LowState.arm block, request(MoveToDefault / Hold / Policy) is refused (motor_mode_off) while a
gated motor reports mode != 1, and policy_runner retries the scheduled entry on that refusal (--arm-wait-s).

Before: a producer that disarms / arms but sends no arm record (pre-451 bridge, a HAL without ID_ARM_REQ echo) was
entered at --passive-s with every motor at mode 0. motor_mode_arm_timeout_s needs one mode-1 motor and the arm entry
gate (453) needs an arm block, so nothing tripped: the FSM streamed Hold targets into the disarmed plant and the arm
landing later stepped the joints straight to the hold pose. CPU only.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pytest

import deploy_fixtures as fx
import sdk_test_paths  # noqa: F401
from dropbear_wbc.deploy.config import _fsm_from, hold_config
from dropbear_wbc.deploy.fsm import DeployController, FsmState
from dropbear_wbc.sdk import ArmState, LowCmd, LowState, motors

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_bridge_arm_nonce as B  # noqa: E402

N = motors.NUM_MOTORS
DT = 0.02
ONES = np.ones(N)
ZEROS = np.zeros(N)
ACTIVE = [FsmState.MOVE_TO_DEFAULT, FsmState.HOLD]


class Rig:
    def __init__(self, **fsm):
        cfg = hold_config()
        cfg.fsm.move_to_default_s = 0.1
        for k, v in fsm.items():
            setattr(cfg.fsm, k, v)
        self.c = DeployController(cfg)
        self.k = 0
        self.transitions: list[str] = []

    def st(self, mode, arm=None):
        st = fx.low_state(self.k)
        st.motor.mode[:] = np.asarray(mode, np.uint8)
        st.arm = arm
        return st

    def req(self, new, mode, arm=None):
        return self.c.request(new, self.st(mode, arm), self.k * DT)

    def step(self, mode, arm=None, n=1):
        for _ in range(n):
            _, info = self.c.step(self.st(mode, arm), self.k * DT)
            self.transitions += list(info.transitions)
            self.k += 1


@pytest.mark.parametrize("new", ACTIVE)
def test_all_modes_off_refuses_entry(new):
    r = Rig()
    assert r.req(new, ZEROS) is False
    r.step(ZEROS, n=30)
    assert r.c.state == FsmState.PASSIVE and r.c.latched is None and not r.c.trips
    assert r.c.refused == [{"t": 0.0, "requested": new.value, "latched": None, "reason": "motor_mode_off",
                            "motors_off": N, "t_last": 0.0, "count": 1}]
    assert r.transitions == [f"passive->{new.value}(refused:motor_mode_off)"]


def test_retry_streak_then_entry_starts_from_the_measured_pose():
    r = Rig()
    for _ in range(5):
        assert r.req(FsmState.MOVE_TO_DEFAULT, ZEROS) is False
        r.step(ZEROS)
    assert len(r.c.refused) == 1 and r.c.refused[0]["count"] == 5 and r.c.refused[0]["t_last"] == pytest.approx(4 * DT)
    assert r.transitions.count("passive->move_to_default(refused:motor_mode_off)") == 1
    assert r.req(FsmState.MOVE_TO_DEFAULT, ONES) is True
    r.step(ONES, n=10)
    assert r.c.state == FsmState.HOLD and r.c.latched is None and r.c.refusal_count == 5


def test_any_gated_motor_off_refuses_and_mask_excludes():
    m = ONES.copy(); m[3] = 0
    r = Rig()
    assert r.req(FsmState.MOVE_TO_DEFAULT, m) is False and r.c.refused[-1]["motors_off"] == 1
    mask = np.ones(N, bool); mask[3] = False
    r = Rig(motor_mode_mask=mask)
    assert r.req(FsmState.MOVE_TO_DEFAULT, m) is True


def test_policy_entry_refused_on_a_mode_glitch_then_retried():
    class P:  # policy object is only checked for presence before the gate
        pass
    r = Rig()
    r.c.policy = P()
    r.req(FsmState.MOVE_TO_DEFAULT, ONES)
    r.step(ONES, n=10)
    assert r.c.state == FsmState.HOLD
    m = ONES.copy(); m[10] = 0
    assert r.req(FsmState.POLICY, m) is False and r.c.state == FsmState.HOLD
    assert r.c.refused[-1]["requested"] == "policy" and r.c.refused[-1]["reason"] == "motor_mode_off"


@pytest.mark.parametrize("fsm", [{"motor_mode_gate": False}, {"motor_mode_entry_gate": False}])
def test_gate_off_keeps_old_behaviour(fsm):
    r = Rig(**fsm)
    assert r.req(FsmState.MOVE_TO_DEFAULT, ZEROS) is True
    r.step(ZEROS, n=30)
    assert r.c.state == FsmState.HOLD and r.c.latched is None and not r.c.trips  # the hole the gate closes


def test_arm_block_armed_but_modes_off_is_refused():
    # item 464: an arm record that says armed does not prove the motors follow LowCmd
    r = Rig()
    assert r.req(FsmState.MOVE_TO_DEFAULT, ZEROS, ArmState(5, 1)) is False
    assert r.c.refused[-1]["reason"] == "motor_mode_off" and r.c.refused[-1]["motors_off"] == N
    assert r.req(FsmState.MOVE_TO_DEFAULT, ONES, ArmState(5, 1)) is True
    r = Rig()
    assert r.req(FsmState.MOVE_TO_DEFAULT, ZEROS, ArmState(5, 0)) is False
    assert r.c.refused[-1]["reason"] == "arm_not_armed"  # arm gate first


def test_latch_takes_precedence():
    r = Rig(motor_mode_grace_steps=0)
    r.req(FsmState.MOVE_TO_DEFAULT, ONES)
    r.step(ONES, n=3)
    r.step(ZEROS)
    assert r.c.latched is not None
    assert r.req(FsmState.MOVE_TO_DEFAULT, ZEROS) is False and r.c.refused[-1]["latched"] is not None
    assert "reason" not in r.c.refused[-1]


def test_wrong_size_mode_vector_refuses():
    r = Rig()
    st = fx.low_state(0)
    st.motor.mode = np.ones(N - 1, np.uint8)
    assert r.c.request(FsmState.MOVE_TO_DEFAULT, st, 0.0) is False
    assert r.c.refused[-1]["motors_off"] == N


def test_default_lowstate_is_refused():
    assert DeployController(hold_config()).request(FsmState.MOVE_TO_DEFAULT, LowState(tick=0), 0.0) is False


def test_config_key():
    assert hold_config().fsm.motor_mode_entry_gate is True
    assert _fsm_from({}).motor_mode_entry_gate is True
    assert _fsm_from({"motor_mode_entry_gate": False}).motor_mode_entry_gate is False


# ------------------------------------------------------------------ sim2sim: bridge without an arm record


def _strip_arm(monkeypatch, wire, slow_cmd_ticks=(), slow_s=0.0):
    """``slow_cmd_ticks``: the runner's LowCmd for these state ticks leaves ``slow_s`` late (once each), standing in for
    a runner step delayed by host load (item 479)."""
    import dropbear_wbc.sdk.transport as TR
    orig = TR.ChannelPublisher.Write
    pending = set(slow_cmd_ticks)

    def spy(self, msg, *a, **k):
        if isinstance(msg, LowState):
            msg.arm = None  # producer that arms / disarms but reports no arm record
            wire.append((int(msg.tick), int(msg.motor.mode.max())))
        elif isinstance(msg, LowCmd):
            tk = int(msg.tick)
            if tk in pending:
                pending.discard(tk)
                time.sleep(slow_s)
        return orig(self, msg, *a, **k)
    monkeypatch.setattr(TR.ChannelPublisher, "Write", spy)


def test_sim2sim_late_arm_without_arm_block_waits_then_enters(tmp_path, monkeypatch):
    _late_arm_without_arm_block(tmp_path, monkeypatch)


def test_sim2sim_late_arm_entry_does_not_depend_on_runner_step_delays(tmp_path, monkeypatch):
    # item 479: runner steps around the arm (state ticks 130/140/150) each 0.3 s late, longer than the 100 ms lockstep
    # wait the sim2sim harness used: the bridge then stepped 10 ticks without the runner's command and the arm was seen
    # one runner step early (t_last 0.30 s). Lockstep now holds until the watchdog window, so sim time is unchanged.
    _late_arm_without_arm_block(tmp_path, monkeypatch, slow_cmd_ticks=(130, 140, 150), slow_s=0.3)


def _late_arm_without_arm_block(tmp_path, monkeypatch, **slow):
    af = tmp_path / "arm"
    wire = []
    _strip_arm(monkeypatch, wire, **slow)
    rc, s, b, plant = B.run_sim2sim(tmp_path, monkeypatch, ["--arm-file", str(af)], ["--arm-wait-s", "5"],
                                    {150: lambda: af.write_text("arm 5\n")})
    assert rc == 0 and s["status"] == "executed"
    g = s["motor_mode_gate"]
    assert not g["trips"]
    assert len(g["refused"]) == 1
    ref = g["refused"][0]
    assert ref["reason"] == "motor_mode_off" and ref["motors_off"] == N and ref["requested"] == "move_to_default"
    # --passive-s 0.1: the first step with t >= 0.1 is 0.10 or 0.12 (float sum of 0.02 steps); the bridge arms at plant
    # tick 150 (0.30 s), publishes mode 1 from 0.322 and the runner enters on the next step
    assert 0.10 - 1e-9 <= ref["t"] <= 0.12 + 1e-9 and ref["t_last"] == pytest.approx(0.32)
    n_steps = round((ref["t_last"] - ref["t"]) / 0.02) + 1
    assert ref["count"] in (n_steps - 1, n_steps)  # one retry per controller step (lockstep may skip one)
    ent = s["schedule"]["entries"][0]
    assert ent["outcome"] == "accepted" and ent["attempts"] == ref["count"] + 1 and ent["t_accepted"] == pytest.approx(0.34)
    assert ent["refusals"] == {"motor_mode_off": ref["count"]}
    hold = next(x["t"] for x in s["transitions"] if x["transition"] == "move_to_default->hold")
    assert 0.54 - 1e-9 <= hold <= 0.56 + 1e-9  # move-s 0.2 after entry; ratio 1.0 lands on either step (float)
    assert all(t > 0.32 for t, m in ((tk * 0.002, m) for tk, m in wire) if m == 1)  # plant armed only at the arm
    assert all(kp == 0.0 for tk, kp in plant.kp_log if tk <= 150)


def test_sim2sim_never_armed_without_arm_block_fails_and_never_enters(tmp_path, monkeypatch):
    af = tmp_path / "arm"
    _strip_arm(monkeypatch, [])
    rc, s, b, plant = B.run_sim2sim(tmp_path, monkeypatch, ["--arm-file", str(af)], ["--arm-wait-s", "0.5"], None,
                                    runner_duration=1.2)
    assert rc != 0 and s["status"] == "failed"
    ent = s["schedule"]["entries"][0]
    assert ent["outcome"] == "abandoned:arm_wait_timeout" and ent["t_accepted"] is None
    assert not any("refused" not in x["transition"] and "->move_to_default" in x["transition"] for x in s["transitions"])
    assert all(kp == 0.0 for _, kp in plant.kp_log)


def test_sim2sim_bridge_without_arm_file_enters_on_schedule(tmp_path, monkeypatch):
    rc, s, b, plant = B.run_sim2sim(tmp_path, monkeypatch, [], [], None, runner_duration=1.0)
    assert rc == 0 and s["status"] == "executed"
    assert s["motor_mode_gate"]["refused"] == [] and s["schedule"]["entries"][0]["attempts"] == 1
    assert 0.10 - 1e-9 <= s["schedule"]["entries"][0]["t_accepted"] <= 0.12 + 1e-9  # first step with t >= 0.1
