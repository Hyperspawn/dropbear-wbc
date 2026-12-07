"""Item 452: HAL-reported disarm (LowState.arm armed 1 -> 0, nonce swap, block loss) latches Passive while active. CPU only.

Before: the FSM read LowState.arm only in request_rearm (item 413); a HAL that reported armed=0 while motor.mode still read 1
(stale replies, a disarm whose mode drop lags) kept MoveToDefault / Hold / Policy running with no trip.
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

    def st(self, mode, arm):
        st = fx.low_state(self.k)
        st.motor.mode[:] = np.asarray(mode, np.uint8)
        st.arm = arm
        return st

    def step(self, mode, arm, n=1):
        for _ in range(n):
            self.c.step(self.st(mode, arm), self.k * DT)
            self.k += 1

    def hold(self, arm):
        self.c.request(FsmState.MOVE_TO_DEFAULT, self.st(ONES, arm), self.k * DT)
        self.step(ONES, arm, 20)
        assert self.c.state == FsmState.HOLD and self.c.latched is None


@pytest.mark.parametrize("after, reason", [
    (ArmState(5, 0), "arm_lost"),
    (ArmState(9, 1), "arm_nonce_changed"),
    (None, "arm_block_missing"),
])
def test_arm_loss_latches_passive_on_the_first_step(after, reason):
    r = Rig()
    r.hold(ArmState(5, 1))
    r.step(ONES, after)                       # motor modes still read 1
    assert r.c.state == FsmState.PASSIVE
    assert r.c.latched["reason"] == reason and r.c.latched["from"] == "hold"
    assert r.c.trips[-1]["reason"] == reason


def test_arm_lost_in_policy_and_move_to_default():
    r = Rig()
    arm = ArmState(5, 1)
    r.c.request(FsmState.MOVE_TO_DEFAULT, r.st(ONES, arm), 0.0)
    r.step(ONES, arm, 2)
    r.step(ONES, ArmState(5, 0))
    assert r.c.latched["reason"] == "arm_lost" and r.c.latched["from"] == "move_to_default"


def test_no_arm_block_never_trips_and_gate_off_never_trips():
    r = Rig()
    r.hold(None)
    r.step(ONES, None, 50)
    assert r.c.state == FsmState.HOLD and r.c.latched is None
    r = Rig(arm_lost_gate=False)
    r.hold(ArmState(5, 1))
    r.step(ONES, ArmState(5, 0), 50)
    assert r.c.state == FsmState.HOLD and r.c.latched is None


def test_motor_mode_gate_off_disables_arm_trip_too():
    r = Rig(motor_mode_gate=False)
    r.hold(ArmState(5, 1))
    r.step(ONES, ArmState(5, 0), 5)
    assert r.c.latched is None


def test_passive_disarm_and_new_nonce_before_activation_is_not_a_trip():
    r = Rig()
    r.step(ONES, ArmState(5, 1), 3)           # passive, armed 5
    r.step(ZEROS, ArmState(5, 0), 3)          # operator disarms in passive
    r.step(ONES, ArmState(6, 1), 3)           # and re-arms with 6
    r.step(ONES, ArmState(7, 1), 1)           # nonce swap in passive is not gated either
    r.hold(ArmState(7, 1))
    r.step(ONES, ArmState(7, 1), 30)
    assert r.c.latched is None and r.c.state == FsmState.HOLD


def test_activation_while_never_armed_is_refused_at_entry():
    r = Rig()                                 # item 453: no 1 -> 0 edge to trip on, so the entry gate refuses
    assert r.c.request(FsmState.MOVE_TO_DEFAULT, r.st(ONES, ArmState(0, 0)), 0.0) is False
    assert r.c.state == FsmState.PASSIVE and r.c.latched is None


def test_rearm_after_arm_lost_trip_and_second_trip():
    r = Rig()
    r.hold(ArmState(5, 1))
    r.step(ONES, ArmState(5, 0))
    assert r.c.latched["reason"] == "arm_lost" and r.c.latched["arm_nonce"] == 5
    r.step(ZEROS, ArmState(5, 0), 2)          # modes follow the disarm
    ok, why = r.c.request_rearm(7, r.st(ONES, ArmState(7, 1)), r.k * DT)
    assert (ok, why) == (True, "rearmed") and r.c.state == FsmState.MOVE_TO_DEFAULT
    r.step(ONES, ArmState(7, 1), 30)
    assert r.c.latched is None and r.c.state == FsmState.HOLD
    r.step(ONES, ArmState(7, 0))
    assert r.c.latched["reason"] == "arm_lost" and r.c.latched["arm_nonce"] == 7 and len(r.c.trips) == 2


def test_mode_trip_takes_precedence_in_the_same_step():
    r = Rig(motor_mode_grace_steps=0)
    r.hold(ArmState(5, 1))
    down = ONES.copy()
    down[3] = 0
    r.step(down, ArmState(5, 0))
    assert r.c.latched["reason"].startswith("motor_mode_dropped")


def test_config_key():
    assert hold_config().fsm.arm_lost_gate is True
    assert _fsm_from({}).arm_lost_gate is True
    assert _fsm_from({"arm_lost_gate": False}).arm_lost_gate is False

def test_rearm_after_mode_trip_with_missed_disarm_sample_is_not_a_nonce_trip():
    # CONFLATE can drop the single armed=0 sample: the FSM sees arm 5 armed -> 7 armed across the re-arm.
    r = Rig()
    r.hold(ArmState(5, 1))
    down = ONES.copy()
    down[3] = 0
    r.step(down, ArmState(5, 1), 3)
    assert r.c.latched["reason"].startswith("motor_mode_dropped")
    r.step(ZEROS, ArmState(5, 1), 2)
    ok, _ = r.c.request_rearm(7, r.st(ONES, ArmState(7, 1)), r.k * DT)
    assert ok
    r.step(ONES, ArmState(7, 1), 30)
    assert r.c.latched is None and r.c.state == FsmState.HOLD
