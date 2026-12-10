"""Item 453: request(MoveToDefault / Hold / Policy) is refused (arm_not_armed) while LowState.arm says the HAL is not armed.

Before: the request was accepted and the FSM streamed MoveToDefault / Hold targets into a disarmed group. With motor modes
reading 0 the mode gate never trips (motor_mode_arm_timeout needs one mode-1 motor), with stale modes reading 1 nothing
trips at all (arm_lost_gate needs a 1 -> 0 edge). CPU only.
"""
from __future__ import annotations

import numpy as np
import pytest

import deploy_fixtures as fx
import sdk_test_paths  # noqa: F401
from dropbear_wbc.deploy.config import _fsm_from, hold_config
from dropbear_wbc.deploy.fsm import DeployController, FsmState
from dropbear_wbc.sdk import ArmState, motors

N = motors.NUM_MOTORS
DT = 0.02
ONES = np.ones(N)
ZEROS = np.zeros(N)


class Rig:
    def __init__(self, **fsm):
        cfg = hold_config()
        cfg.fsm.move_to_default_s = 0.1
        for k, v in fsm.items():
            setattr(cfg.fsm, k, v)
        self.c = DeployController(cfg)
        self.k = 0
        self.transitions: list[str] = []

    def st(self, mode, arm):
        st = fx.low_state(self.k)
        st.motor.mode[:] = np.asarray(mode, np.uint8)
        st.arm = arm
        return st

    def req(self, new, mode, arm):
        return self.c.request(new, self.st(mode, arm), self.k * DT)

    def step(self, mode, arm, n=1):
        for _ in range(n):
            _, info = self.c.step(self.st(mode, arm), self.k * DT)
            self.transitions += list(info.transitions)
            self.k += 1


@pytest.mark.parametrize("arm", [ArmState(0, 0), ArmState(5, 0), ArmState(0, 1)])
@pytest.mark.parametrize("mode", [ZEROS, ONES])
def test_entry_refused_when_hal_not_armed(arm, mode):
    r = Rig()
    assert r.req(FsmState.MOVE_TO_DEFAULT, mode, arm) is False
    r.step(mode, arm, 50)
    assert r.c.state == FsmState.PASSIVE and r.c.latched is None and not r.c.trips
    assert r.c.refused[-1]["reason"] == "arm_not_armed" and r.c.refused[-1]["requested"] == "move_to_default"
    assert r.transitions == ["passive->move_to_default(refused:arm_not_armed)"]


def test_refusal_is_reported_once_per_streak_and_then_entry_works():
    r = Rig()
    for _ in range(5):
        assert r.req(FsmState.MOVE_TO_DEFAULT, ZEROS, ArmState(0, 0)) is False
        r.step(ZEROS, ArmState(0, 0))
    assert len(r.c.refused) == 1 and r.c.refused[0]["count"] == 5 and r.c.refusal_count == 5  # item 456: one streak
    assert r.transitions.count("passive->move_to_default(refused:arm_not_armed)") == 1
    assert r.req(FsmState.MOVE_TO_DEFAULT, ONES, ArmState(5, 1)) is True
    r.step(ONES, ArmState(5, 1), 20)
    assert r.c.state == FsmState.HOLD and r.c.latched is None


def test_hold_and_policy_requests_are_gated_too():
    r = Rig()
    assert r.req(FsmState.HOLD, ONES, ArmState(5, 0)) is False
    r.req(FsmState.MOVE_TO_DEFAULT, ONES, ArmState(5, 1))
    r.step(ONES, ArmState(5, 1), 20)
    assert r.c.state == FsmState.HOLD
    # same-step disarm: the request sees armed=0 before step() would latch arm_lost
    assert r.req(FsmState.MOVE_TO_DEFAULT, ONES, ArmState(5, 0)) is False and r.c.state == FsmState.HOLD
    r.step(ONES, ArmState(5, 0))
    assert r.c.latched["reason"] == "arm_lost"


def test_passive_is_never_refused():
    r = Rig()
    assert r.req(FsmState.PASSIVE, ZEROS, ArmState(0, 0)) is True


def test_no_arm_block_or_gate_off_keeps_old_behaviour():
    r = Rig()
    assert r.req(FsmState.MOVE_TO_DEFAULT, ONES, None) is True
    r = Rig(arm_entry_gate=False)
    assert r.req(FsmState.MOVE_TO_DEFAULT, ONES, ArmState(0, 0)) is True  # modes followed; arm gate off
    r.step(ZEROS, ArmState(0, 0), 50)
    assert r.c.state == FsmState.HOLD and r.c.latched is None   # the hole the gate closes


def test_rearm_path_still_refuses_unarmed_wire_first():
    r = Rig()
    r.req(FsmState.MOVE_TO_DEFAULT, ONES, ArmState(5, 1))
    r.step(ONES, ArmState(5, 1), 20)
    r.step(ONES, ArmState(5, 0))
    assert r.c.latched["reason"] == "arm_lost"
    r.step(ZEROS, ArmState(5, 0), 2)          # modes follow the disarm
    ok, why = r.c.request_rearm(7, r.st(ONES, ArmState(7, 0)), r.k * DT)
    assert not ok and why == "not_rearmed" and r.c.state == FsmState.PASSIVE
    ok, why = r.c.request_rearm(7, r.st(ONES, ArmState(7, 1)), r.k * DT)
    assert (ok, why) == (True, "rearmed") and r.c.state == FsmState.MOVE_TO_DEFAULT


def test_config_key():
    assert hold_config().fsm.arm_entry_gate is True
    assert _fsm_from({}).arm_entry_gate is True
    assert _fsm_from({"arm_entry_gate": False}).arm_entry_gate is False
