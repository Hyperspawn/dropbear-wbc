"""Item 507: Deploy FSM slow-status gate (fault/error_flags/status_age_us) and HAL iq*Kt tau_src=1 substitution."""
from __future__ import annotations

import logging

import numpy as np
import pytest

import deploy_fixtures as fx
import sdk_test_paths  # noqa: F401
from dropbear_wbc.deploy.config import ObsTermCfg, _fsm_from, hold_config
from dropbear_wbc.deploy.fsm import DeployController, FsmState
from dropbear_wbc.robots.hw_motor_specs import motor_kts
from dropbear_wbc.sdk import motors
from dropbear_wbc.sdk.slow_status import (
    CMD_READ_STATUS_1,
    CMD_READ_STATUS_2,
    InterleavePolicy,
    RmdErrorFlag,
    SlowStatusConfig,
    SlowStatusMode,
    SlowStatusScheduler,
    encode_read_status_1_reply,
    encode_read_status_2_reply,
)
from dropbear_wbc.sdk.types import (
    MOTOR_AGE_UNKNOWN,
    MOTOR_FAULT_FAULTED,
    MOTOR_FAULT_OK,
    TAU_SRC_DIRECT,
    TAU_SRC_IQ_KT,
    ArmState,
    LowState,
    MotorMode,
)

DEF = np.asarray(motors.DEFAULT_POS, dtype=np.float64)
TICK_NS = 5_000_000  # 200 Hz


class CountingPolicy:
    has_reference = False

    def __init__(self):
        self.calls = 0

    def act(self, obs, time_step=None):
        self.calls += 1
        return np.zeros(motors.NUM_MOTORS, np.float32)


def _ctrl(**fsm):
    cfg = hold_config()
    cfg.observations = [ObsTermCfg("g", "projected_gravity")]
    for k, v in fsm.items():
        setattr(cfg.fsm, k, v)
    pol = CountingPolicy()
    return DeployController(cfg, pol), pol


def _make_state(
    tick: int = 1,
    *,
    with_status: bool = True,
    fault_slots: tuple[int, ...] = (),
    error_flags: dict[int, int] | None = None,
    status_age_us: int = 10_000,
    slot_ages: dict[int, int] | None = None,
    mode: int = MotorMode.ENABLE,
    arm_nonce: int | None = None,
    arm_armed: int = 1,
) -> LowState:
    st = fx.low_state(tick, DEF, imu_valid=1, imu_age_us=2_000)
    st.motor.mode[:] = mode
    st.motor.age_us[:] = 2_000
    st.motor.tau_valid[:] = 1
    st.motor.tau_src[:] = TAU_SRC_DIRECT
    if arm_nonce is not None:
        st.arm = ArmState(armed=arm_armed, nonce=arm_nonce)
    if with_status:
        st.motor.ensure_status()
        st.motor.fault[:] = MOTOR_FAULT_OK
        st.motor.error_flags[:] = 0
        st.motor.status_age_us[:] = status_age_us
        for s in fault_slots:
            st.motor.fault[s] = MOTOR_FAULT_FAULTED
        if error_flags:
            for s, fl in error_flags.items():
                st.motor.error_flags[s] = fl
        if slot_ages:
            for s, age in slot_ages.items():
                st.motor.status_age_us[s] = age
    return st


def _enter_policy(ctrl: DeployController, st: LowState, t0: float = 0.0) -> float:
    assert ctrl.request(FsmState.MOVE_TO_DEFAULT, st, t0)
    st_hold = LowState.from_bytes(st.to_bytes())
    st_hold.tick = st.tick + 1
    ctrl.step(st_hold, t0 + 2.01)
    assert ctrl.state == FsmState.HOLD
    st_pol = LowState.from_bytes(st.to_bytes())
    st_pol.tick = st.tick + 2
    assert ctrl.request(FsmState.POLICY, st_pol, t0 + 2.03)
    return t0 + 2.03


def _warm_scheduler(
    *,
    mode: SlowStatusMode = SlowStatusMode.ALTERNATE,
    interleave: InterleavePolicy = InterleavePolicy.POLL_9A_AND_9C,
    temp_c: int = 40,
    iq_a: float = 12.5,
    laps: int = 2,
) -> tuple[SlowStatusScheduler, int, int]:
    """Run enough 200 Hz ticks so every bus gets fresh 0x9A and 0x9C replies."""
    cfg = SlowStatusConfig(mode=mode, interleave_policy=interleave)
    sched = SlowStatusScheduler(cfg)
    max_bus = max(sched.bus_size(b) for b in sched.buses)
    ticks = max_bus * laps
    t_ns = 1_000_000_000
    for tk in range(ticks):
        t_ns += TICK_NS
        queries = sched.tick(tk, t_ns, motion_active=True)
        for q in queries:
            if q.cmd == CMD_READ_STATUS_1:
                cid, data = encode_read_status_1_reply(q.motor_id, temp_c, 48.0, 0)
            else:
                cid, data = encode_read_status_2_reply(q.motor_id, temp_c, iq_a, 0, 0)
            sched.on_can_frame(q.bus, cid, data, t_ns + 500_000)
        # Keep 0x500 alive for all motors so drop detector stays happy
        for b in sched.buses:
            for _, mid in sched._entries[b]:
                sched.on_can_frame(b, 0x500 + mid, bytes(8), t_ns + 1_000_000)
    return sched, ticks, t_ns


# ----------------------------------------------------------------------------- HAL iq*Kt tau_src=1 substitution

def test_apply_iq_substitution_railed_slot_and_wire_roundtrip():
    sched, _, t_ns = _warm_scheduler(iq_a=15.0, laps=2)
    st = _make_state(tick=50, with_status=False)
    # Simulate railed left knee (slot 3) and right knee (slot 9); slot 0 stays valid direct
    st.motor.tau_est[3] = 24.0
    st.motor.tau_valid[3] = 0
    st.motor.tau_est[9] = -24.0
    st.motor.tau_valid[9] = 0
    st.motor.tau_est[0] = 5.5
    st.motor.tau_valid[0] = 1

    kt = np.full(motors.NUM_MOTORS, 4.0, dtype=np.float64)
    sign = np.ones(motors.NUM_MOTORS, dtype=np.float64)
    sign[9] = -1.0

    sched.apply_to_lowstate(st, t_ns + 2_000_000, kt_nm_per_a=kt, sign=sign)

    assert st.motor.has_status
    assert st.motor.tau_valid[3] == 1 and st.motor.tau_src[3] == TAU_SRC_IQ_KT
    assert pytest.approx(float(st.motor.tau_est[3]), abs=1e-3) == 60.0
    assert st.motor.tau_valid[9] == 1 and st.motor.tau_src[9] == TAU_SRC_IQ_KT
    assert pytest.approx(float(st.motor.tau_est[9]), abs=1e-3) == -60.0
    # Non-railed slot untouched
    assert st.motor.tau_valid[0] == 1 and st.motor.tau_src[0] == TAU_SRC_DIRECT
    assert pytest.approx(float(st.motor.tau_est[0]), abs=1e-3) == 5.5

    # Must pass full validation + wire roundtrip
    st.validate()
    back = LowState.from_bytes(st.to_bytes())
    assert back.motor.has_status
    assert back.motor.tau_src[3] == TAU_SRC_IQ_KT
    assert pytest.approx(float(back.motor.tau_est[3]), abs=1e-3) == 60.0


def test_apply_iq_substitution_skips_stale_iq_and_unknown_kt():
    sched, _, t_ns = _warm_scheduler(iq_a=10.0, laps=2)
    st = _make_state(tick=51, with_status=False)
    st.motor.tau_est[3] = 24.0
    st.motor.tau_valid[3] = 0
    st.motor.tau_est[15] = 24.0
    st.motor.tau_valid[15] = 0

    # Unknown Kt (NaN) on slot 3, valid Kt on slot 15
    kt = np.full(motors.NUM_MOTORS, 2.5, dtype=np.float64)
    kt[3] = np.nan

    # Fresh time: slot 15 substituted, slot 3 stays railed/direct (never tau_src=1 with tau_valid=0)
    mask = sched.apply_iq_substitution(st, t_ns + 2_000_000, kt)
    assert not mask[3] and mask[15]
    assert st.motor.tau_valid[3] == 0 and st.motor.tau_src[3] == TAU_SRC_DIRECT
    assert st.motor.tau_valid[15] == 1 and st.motor.tau_src[15] == TAU_SRC_IQ_KT
    st.validate()

    # Stale time (> 150 ms arm bus 3-lap timeout): slot 15 not substituted
    st2 = _make_state(tick=52, with_status=False)
    st2.motor.tau_est[15] = 24.0
    st2.motor.tau_valid[15] = 0
    mask_stale = sched.apply_iq_substitution(st2, t_ns + 500_000_000, kt)
    assert not mask_stale[15]
    assert st2.motor.tau_valid[15] == 0 and st2.motor.tau_src[15] == TAU_SRC_DIRECT
    st2.validate()


# ----------------------------------------------------------------------------- Sim fail-open vs HW fail-closed

def test_sim_fail_open_on_absent_slow_status():
    ctrl, pol = _ctrl(motor_status_gate=True, motor_status_require=False)
    st = _make_state(tick=1, with_status=False)
    t = _enter_policy(ctrl, st)
    st_next = _make_state(tick=st.tick + 3, with_status=False)
    cmd, info = ctrl.step(st_next, t + 0.02)
    assert ctrl.state == FsmState.POLICY
    assert pol.calls == 1
    assert info.extra["motor_status_has_status"] is False
    assert info.extra["motor_status_fault"] is None
    assert np.any(cmd.motor.kp > 0)


def test_hw_fail_closed_on_absent_slow_status():
    ctrl, pol = _ctrl(motor_status_gate=True, motor_status_require=True)
    st_absent = _make_state(tick=1, with_status=False)
    # Refuses arming / MoveToDefault / Hold / Policy
    assert not ctrl.request(FsmState.MOVE_TO_DEFAULT, st_absent, 0.0)
    assert ctrl.state == FsmState.PASSIVE
    assert any("motor_status_missing" in r.get("reason", "") for r in ctrl.refused)

    # Enter POLICY with valid status, then drop status group -> trips to PASSIVE damping before policy eval
    st_ok = _make_state(tick=2, with_status=True, status_age_us=20_000)
    t = _enter_policy(ctrl, st_ok, t0=0.05)
    st_absent2 = _make_state(tick=10, with_status=False)
    cmd, info = ctrl.step(st_absent2, t + 0.02)
    assert ctrl.state == FsmState.PASSIVE
    assert pol.calls == 0  # policy NOT evaluated on the trip step
    assert info.extra["motor_status_fault"] == "motor_status_missing"
    assert np.all(cmd.motor.kp == 0.0)
    np.testing.assert_array_equal(cmd.motor.kd, ctrl.cfg.fsm.passive_kd)


def test_hw_fail_closed_on_stale_or_unknown_status_age():
    ctrl, pol = _ctrl(motor_status_gate=True, motor_status_require=True, motor_status_max_age_s=0.155)
    # Unknown status age refuses arming
    st_unk = _make_state(tick=1, with_status=True, slot_ages={3: MOTOR_AGE_UNKNOWN})
    assert not ctrl.request(FsmState.MOVE_TO_DEFAULT, st_unk, 0.0)
    assert any("motor_status_stale" in r.get("reason", "") for r in ctrl.refused)

    # Enter POLICY with fresh status, then age past 155 ms (both wire age and tick re-use aging)
    st_ok = _make_state(tick=2, with_status=True, status_age_us=30_000)
    t = _enter_policy(ctrl, st_ok, t0=0.05)
    st_run = _make_state(tick=10, with_status=True, status_age_us=30_000)
    cmd1, _ = ctrl.step(st_run, t + 0.02)
    assert ctrl.state == FsmState.POLICY and pol.calls == 1

    # Re-use same tick for 0.14 s -> 0.03 + 0.14 = 0.17 s > 0.155 s -> trips to PASSIVE
    cmd2, info2 = ctrl.step(st_run, t + 0.16)
    assert ctrl.state == FsmState.PASSIVE
    assert pol.calls == 1  # NOT evaluated on stale trip step
    assert info2.extra["motor_status_fault"].startswith("motor_status_stale:")
    assert np.all(cmd2.motor.kp == 0.0)


# ----------------------------------------------------------------------------- All 4 fault causes (real scheduler)

def test_fault_causes_refuse_arming_and_trip_policy_to_damping():
    # 1) Thermal trip (>= 100 C)
    sched, tk, t_ns = _warm_scheduler(temp_c=45, laps=2)
    t_ns += TICK_NS
    cid, data = encode_read_status_1_reply(5, 102, 48.0, 0)  # can0 motor_id 5 -> slot 3 (left_knee)
    sched.on_can_frame("can0", cid, data, t_ns)
    assert sched.fault[3] == MOTOR_FAULT_FAULTED

    st_therm = _make_state(tick=10, with_status=False)
    sched.apply_to_lowstate(st_therm, t_ns + 1_000_000)

    ctrl, pol = _ctrl(motor_status_gate=True, motor_status_require=True)
    assert not ctrl.request(FsmState.MOVE_TO_DEFAULT, st_therm, 0.0)
    assert ctrl.state == FsmState.PASSIVE

    # 2) Fatal errorState (OVER_CURRENT 0x0010) trips active POLICY immediately to PASSIVE damping
    sched2, tk2, t_ns2 = _warm_scheduler(temp_c=45, laps=2)
    st_good = _make_state(tick=20, with_status=False)
    sched2.apply_to_lowstate(st_good, t_ns2 + 1_000_000)
    t = _enter_policy(ctrl, st_good, t0=0.1)

    t_ns2 += TICK_NS
    cid_oc, data_oc = encode_read_status_1_reply(32, 50, 48.0, int(RmdErrorFlag.OVER_CURRENT))  # can2 motor 32 -> slot 15
    sched2.on_can_frame("can2", cid_oc, data_oc, t_ns2)
    st_oc = _make_state(tick=25, with_status=False)
    sched2.apply_to_lowstate(st_oc, t_ns2 + 1_000_000)
    cmd, info = ctrl.step(st_oc, t + 0.02)
    assert ctrl.state == FsmState.PASSIVE
    assert pol.calls == 0
    assert info.extra["motor_status_fault"] == f"motor_status_fault:{motors.MOTOR_NAMES[15]}"
    assert np.all(cmd.motor.kp == 0.0)
    np.testing.assert_array_equal(cmd.motor.kd, ctrl.cfg.fsm.passive_kd)

    # 3) Status timeout (3 laps without reply)
    sched3, tk3, t_ns3 = _warm_scheduler(temp_c=40, laps=2)
    for k in range(sched3.status_timeout_ticks("can0") + 2):
        t_ns3 += TICK_NS
        sched3.tick(tk3 + k, t_ns3, motion_active=True)
        for b in sched3.buses:
            for _, mid in sched3._entries[b]:
                sched3.on_can_frame(b, 0x500 + mid, bytes(8), t_ns3 + 500_000)
    assert np.any(sched3.fault[:6] == MOTOR_FAULT_FAULTED)
    st_to = _make_state(tick=30, with_status=False)
    sched3.apply_to_lowstate(st_to, t_ns3 + 1_000_000)
    assert not ctrl.request(FsmState.HOLD, st_to, t + 0.1)

    # 4) Interleave drop (no 0x500 within 3 ticks of slow-status query)
    sched4, tk4, t_ns4 = _warm_scheduler(temp_c=40, laps=2)
    # Stop sending 0x500 on can1 so queried motor drops
    for k in range(5):
        t_ns4 += TICK_NS
        sched4.tick(tk4 + k, t_ns4, motion_active=True)
        for b in ("can0", "can2"):
            for _, mid in sched4._entries[b]:
                sched4.on_can_frame(b, 0x500 + mid, bytes(8), t_ns4 + 500_000)
    assert sched4.interleave_drop_detected
    st_drop = _make_state(tick=40, with_status=False)
    sched4.apply_to_lowstate(st_drop, t_ns4 + 1_000_000)
    assert not ctrl.request(FsmState.MOVE_TO_DEFAULT, st_drop, t + 0.2)


# ----------------------------------------------------------------------------- Warning logging + rearm + mask + YAML

def test_error_flags_warning_logged_edge_triggered_without_tripping(caplog):
    ctrl, pol = _ctrl(motor_status_gate=True, motor_status_require=True)
    st_ok = _make_state(tick=1, with_status=True)
    t = _enter_policy(ctrl, st_ok)

    st_warn = _make_state(tick=10, with_status=True, error_flags={5: int(RmdErrorFlag.LOW_VOLTAGE)})
    with caplog.at_level(logging.WARNING, logger="dropbear_wbc.deploy.fsm"):
        cmd1, info1 = ctrl.step(st_warn, t + 0.02)
        # Same warning on next tick should NOT spam duplicate log
        st_warn2 = _make_state(tick=11, with_status=True, error_flags={5: int(RmdErrorFlag.LOW_VOLTAGE)})
        cmd2, info2 = ctrl.step(st_warn2, t + 0.04)

    assert ctrl.state == FsmState.POLICY
    assert pol.calls == 2
    assert info1.extra["motor_status_warn_slots"] == [5]
    assert info2.extra["motor_status_warn_slots"] == [5]
    assert len(ctrl.status_warnings) == 1
    assert ctrl.status_warnings[0]["error_flags"] == int(RmdErrorFlag.LOW_VOLTAGE)
    assert len([r for r in caplog.records if "slow-status warning" in r.message]) == 1


def test_rearm_refused_while_motor_status_fault_active():
    ctrl, _ = _ctrl(motor_status_gate=True, motor_status_require=True, motor_mode_grace_steps=0)
    st1 = _make_state(tick=1, with_status=True, arm_nonce=10)
    t = _enter_policy(ctrl, st1)
    # Trigger L4 motor-mode latch
    st_drop = _make_state(tick=10, with_status=True, mode=MotorMode.DISABLE, arm_nonce=10, arm_armed=0)
    ctrl.step(st_drop, t + 0.02)
    assert ctrl.latched is not None
    # Disarm seen; now re-arm with fresh nonce=11 BUT slot 3 has fault=1 -> refused
    st_bad = _make_state(tick=11, with_status=True, fault_slots=(3,), arm_nonce=11, arm_armed=1)
    ok, reason = ctrl.request_rearm(11, st_bad, t + 0.04)
    assert not ok and reason.startswith("motor_status_fault:")
    assert ctrl.latched is not None
    # Clear fault -> rearm succeeds with same unused nonce=11
    st_clean = _make_state(tick=12, with_status=True, arm_nonce=11, arm_armed=1)
    ok2, reason2 = ctrl.request_rearm(11, st_clean, t + 0.06)
    assert ok2 and reason2 == "rearmed"
    assert ctrl.state == FsmState.MOVE_TO_DEFAULT


def test_yaml_config_parses_motor_status_fields_and_mask():
    fsm = _fsm_from({
        "motor_status_gate": True,
        "motor_status_require": True,
        "motor_status_max_age_ms": 120.0,
        "motor_status_mask": [motors.MOTOR_NAMES[3], motors.MOTOR_NAMES[9]],
    })
    assert fsm.motor_status_gate is True
    assert fsm.motor_status_require is True
    assert pytest.approx(fsm.motor_status_max_age_s) == 0.120
    assert int(np.count_nonzero(fsm.motor_status_mask)) == 2
    assert fsm.motor_status_mask[3] and fsm.motor_status_mask[9]


def test_end_to_end_scheduler_iq_sub_with_motor_tau_gate_and_status_gate():
    """Full HAL -> DeployController integration: iq*Kt rescues railed knee torque; thermal trip drops POLICY."""
    sched, tk, t_ns = _warm_scheduler(temp_c=50, iq_a=22.0, laps=2)
    kt = np.where(np.isfinite(motor_kts("final_2026_11_27")), motor_kts("final_2026_11_27"), 3.6)
    # Ensure left_knee (slot 3) has finite Kt
    assert np.isfinite(kt[3]) and kt[3] > 0

    ctrl, pol = _ctrl(
        motor_status_gate=True,
        motor_status_require=True,
        motor_tau_gate=True,
        motor_tau_trust_iq=True,
        motor_tau_invalid_steps=1,
    )
    st = _make_state(tick=100, with_status=False)
    st.motor.tau_est[3] = 24.0
    st.motor.tau_valid[3] = 0  # railed 0x500
    sched.apply_to_lowstate(st, t_ns + 1_000_000, kt_nm_per_a=kt)
    assert st.motor.tau_valid[3] == 1 and st.motor.tau_src[3] == TAU_SRC_IQ_KT

    t = _enter_policy(ctrl, st, t0=0.0)
    st_run = _make_state(tick=105, with_status=False)
    st_run.motor.tau_est[3] = 24.0
    st_run.motor.tau_valid[3] = 0
    sched.apply_to_lowstate(st_run, t_ns + 1_000_000, kt_nm_per_a=kt)
    cmd, info = ctrl.step(st_run, t + 0.02)
    assert ctrl.state == FsmState.POLICY and pol.calls == 1
    assert info.extra["motor_tau_fault"] is None

    # Thermal trip on left_knee -> immediately leaves POLICY to PASSIVE damping
    t_ns += TICK_NS
    cid, data = encode_read_status_1_reply(5, 101, 48.0, 0)
    sched.on_can_frame("can0", cid, data, t_ns)
    st2 = _make_state(tick=106, with_status=False)
    sched.apply_to_lowstate(st2, t_ns + 1_000_000, kt_nm_per_a=kt)
    cmd2, info2 = ctrl.step(st2, t + 0.04)
    assert ctrl.state == FsmState.PASSIVE
    assert pol.calls == 1
    assert info2.extra["motor_status_fault"] == f"motor_status_fault:{motors.MOTOR_NAMES[3]}"
    assert np.all(cmd2.motor.kp == 0.0)


def test_motor_status_mask_and_gate_off_and_hold_trip():
    # Mask excludes slot 15 -> fault on slot 15 does not trip
    mask = np.ones(motors.NUM_MOTORS, dtype=bool)
    mask[15] = False
    ctrl, pol = _ctrl(motor_status_gate=True, motor_status_require=True, motor_status_mask=mask)
    st = _make_state(tick=1, with_status=True, fault_slots=(15,))
    t = _enter_policy(ctrl, st)
    st2 = _make_state(tick=10, with_status=True, fault_slots=(15,))
    ctrl.step(st2, t + 0.02)
    assert ctrl.state == FsmState.POLICY and pol.calls == 1

    # Fault during HOLD immediately drops HOLD -> PASSIVE damping
    ctrl2, _ = _ctrl(motor_status_gate=True, motor_status_require=True)
    st_ok = _make_state(tick=1, with_status=True)
    assert ctrl2.request(FsmState.MOVE_TO_DEFAULT, st_ok, 0.0)
    st_h = _make_state(tick=2, with_status=True)
    ctrl2.step(st_h, 2.01)
    assert ctrl2.state == FsmState.HOLD
    st_f = _make_state(tick=3, with_status=True, fault_slots=(0,))
    cmd_f, info_f = ctrl2.step(st_f, 2.03)
    assert ctrl2.state == FsmState.PASSIVE
    assert info_f.extra["motor_status_fault"] == f"motor_status_fault:{motors.MOTOR_NAMES[0]}"
    assert np.all(cmd_f.motor.kp == 0.0)

    # Gate off disables all slow-status checks
    ctrl3, _ = _ctrl(motor_status_gate=False, motor_status_require=True)
    st_bad = _make_state(tick=1, with_status=True, fault_slots=(0, 3))
    assert ctrl3.request(FsmState.MOVE_TO_DEFAULT, st_bad, 0.0)
