"""Item 464: motor_mode_entry_gate (462) also applies when LowState.arm is present and says armed.

Before: an arm record armed=1 / nonce != 0 skipped the 462 mode check (453 arm gate passes), so with every gated motor
at mode 0 the FSM entered MoveToDefault -> Hold and never tripped: motor_mode_arm_timeout_s only fires once ANY gated
motor reported mode 1, and motor_mode_dropped needs a motor that was 1 before. Targets streamed into motors that do not
follow LowCmd, and motors that start following later are stepped to the hold target. CPU only.
"""
from __future__ import annotations

import numpy as np
import pytest

import deploy_fixtures as fx
import sdk_test_paths  # noqa: F401
from dropbear_wbc.deploy.config import hold_config
from dropbear_wbc.deploy.fsm import DeployController, FsmState
from dropbear_wbc.sdk import ArmState, motors

N = motors.NUM_MOTORS
DT = 0.02
ARMED = ArmState(7, 1)
KNEE = motors.MOTOR_NAMES.index("LL_knee_actuator_joint")


def _modes(k, kind, t_follow=1.0):
    m = np.ones(N, np.uint8)
    if kind == "all_off" or (kind == "late" and k * DT < t_follow):
        m[:] = 0
    elif kind == "knee_off":
        m[KNEE] = 0
    return m


def _run(kind, steps=150, arm=ARMED, **fsm):
    """Request MoveToDefault every step from step 5 while Passive (the policy_runner retry); return
    (t_entered, final state, trip reason, first trip time, refusal reasons)."""
    cfg = hold_config()
    cfg.fsm.move_to_default_s = 0.1
    for k, v in fsm.items():
        setattr(cfg.fsm, k, v)
    c = DeployController(cfg)
    entered = trip = t_trip = None
    for k in range(steps):
        st = fx.low_state(k)
        st.motor.mode[:] = _modes(k, kind)
        st.arm = arm
        t = k * DT
        if k >= 5 and c.state == FsmState.PASSIVE and c.latched is None:
            if c.request(FsmState.MOVE_TO_DEFAULT, st, t) and entered is None:
                entered = t
        c.step(st, t)
        if c.latched is not None and trip is None:
            trip, t_trip = c.latched["reason"], t
    return entered, c.state, trip, t_trip, [r["reason"] for r in c.refused]


def test_armed_record_all_modes_off_trips_after_arm_timeout_with_entry_gate_off():
    # item 466: before, entered at 0.1 s and Hold to the end with no trip (arm timeout needed one mode-1 motor)
    entered, state, trip, t_trip, _ = _run("all_off", motor_mode_entry_gate=False)
    assert entered == pytest.approx(0.1) and state == FsmState.PASSIVE
    assert trip.startswith("motor_mode_never_armed:")
    assert all(n in trip for n in motors.MOTOR_NAMES)
    assert t_trip - entered > 0.5 and t_trip - entered <= 0.5 + 2 * DT + 1e-9


def test_armed_record_all_modes_off_arm_timeout_none_never_trips():
    entered, state, trip, _, _ = _run("all_off", motor_mode_entry_gate=False, motor_mode_arm_timeout_s=None)
    assert entered == pytest.approx(0.1) and state == FsmState.HOLD and trip is None


def test_no_arm_record_all_modes_off_still_not_tripped_with_entry_gate_off():
    # mode-less producers without an arm record keep the documented opt-out (item-156 run gate fails them instead)
    entered, state, trip, _, _ = _run("all_off", motor_mode_entry_gate=False, arm=None)
    assert entered == pytest.approx(0.1) and state == FsmState.HOLD and trip is None


def test_armed_record_all_modes_off_is_refused():
    entered, state, trip, _, why = _run("all_off")
    assert entered is None and state == FsmState.PASSIVE and trip is None
    assert why == ["motor_mode_off"]  # one streak (item 456 RLE)


def test_armed_record_late_follow_enters_when_modes_land():
    entered, state, trip, t_trip, _ = _run("late", motor_mode_entry_gate=False)
    # item 466: entry gate off -> entered at 0.1 s. Before: no trip, the group followed from 1.0 s (0.9 s blind, then a
    # step to the hold target). Now it trips once 0.5 s pass with an armed record and no mode-1 motor.
    assert entered == pytest.approx(0.1) and trip.startswith("motor_mode_never_armed:") and t_trip < 1.0
    entered, state, trip, _, why = _run("late")
    assert entered == pytest.approx(1.0) and state == FsmState.HOLD and trip is None and why == ["motor_mode_off"]


def test_armed_record_partial_arm_trips_after_arm_timeout_with_entry_gate_off():
    # the path motor_mode_arm_timeout_s still covers (item 464 ask): entered with the knee at 0, trip once it never arms
    entered, state, trip, t_trip, _ = _run("knee_off", motor_mode_entry_gate=False)
    assert entered == pytest.approx(0.1) and state == FsmState.PASSIVE
    assert trip == "motor_mode_never_armed:LL_knee_actuator_joint"
    assert t_trip - entered > 0.5 and t_trip - entered <= 0.5 + 2 * DT + 1e-9


def test_armed_record_partial_arm_is_refused_with_entry_gate_on():
    entered, state, trip, _, why = _run("knee_off")
    assert entered is None and state == FsmState.PASSIVE and trip is None and why == ["motor_mode_off"]


def test_armed_record_all_following_enters_at_once():
    entered, state, trip, _, why = _run("all_on")
    assert entered == pytest.approx(0.1) and state == FsmState.HOLD and trip is None and why == []
