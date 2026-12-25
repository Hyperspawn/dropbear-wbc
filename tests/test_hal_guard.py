"""Tests for HAL runtime liveness guards, LowCmd watchdog, and cross-host tick freshness (items 200, 237, 262, 264, 278)."""
from __future__ import annotations

import numpy as np
import pytest

from dropbear_wbc.sdk import (
    CrossHostFreshnessConfig,
    CrossHostFreshnessState,
    CrossHostTickFreshness,
    HalLoopMonitor,
    HalLoopMonitorConfig,
    HalLowCmdWatchdog,
    LowCmd,
    LowCmdWatchdogConfig,
    LowCmdWatchdogState,
    LowState,
    MIT_MAX_FIELD_KD,
    MOTOR_AGE_UNKNOWN,
    MotorCmdBlock,
    MotorMode,
    MotorReplyAgeConfig,
    MotorReplyAgeTracker,
    NUM_MOTORS,
    RunnerDampingFlush,
    RunnerDampingFlushConfig,
    TICK_MOD,
    make_damping_lowcmd,
)

MS = 1_000_000
US = 1_000


def _active_cmd(tick: int = 1, kp: float = 200.0, kd: float = 4.0) -> LowCmd:
    return LowCmd(
        tick=tick,
        stamp_ns=tick * 5 * MS,
        motor=MotorCmdBlock.from_arrays(NUM_MOTORS, mode=MotorMode.ENABLE, q=0.1, dq=0.0, tau=1.5, kp=kp, kd=kd),
    )


# --------------------------------------------------------------------------------------
# Item 200: request-anchored motor reply aging & separate HAL loop-overrun monitor
# --------------------------------------------------------------------------------------


def test_host_18p9ms_stall_does_not_fault_motors_but_trips_loop_monitor():
    """Reproduces notes/157: an 18.9 ms host stall must trip HAL_LOOP_OVERRUN, not motors."""
    reply_tracker = MotorReplyAgeTracker(MotorReplyAgeConfig(miss_trip_count=3, stale_request_age_us=15_000))
    loop_mon = HalLoopMonitor(HalLoopMonitorConfig(period_us=5_000, warn_overrun_factor=1.5, trip_overrun_factor=3.0))

    t = 1_000 * MS
    for _ in range(10):
        st = loop_mon.record_tick(t)
        assert not st.is_warn and not st.is_trip
        faults = reply_tracker.record_request(t)
        assert not np.any(faults)
        for i in range(NUM_MOTORS):
            rtt = reply_tracker.record_reply(i, t + 300 * US)
            assert rtt == 300
        t += 5 * MS

    # Inject an 18.9 ms scheduler pause before the next tick
    t_stall = (t - 5 * MS) + int(18.9 * MS)
    st = loop_mon.record_tick(t_stall)
    assert st.is_warn and st.is_trip and st.latched_fault
    assert st.overrun_count == 1
    assert st.reason is not None and "HAL_LOOP_OVERRUN" in st.reason

    # Request-anchored motor reply age is STILL 0 us across all 22 motors (0 motor faults!)
    ages = reply_tracker.request_anchored_age_us()
    assert np.all(ages == 0)
    assert not np.any(reply_tracker.faulted)
    faults = reply_tracker.record_request(t_stall)
    assert not np.any(faults)


def test_single_motor_3_misses_faults_only_that_slot_and_clears_after_recovery():
    tracker = MotorReplyAgeTracker(MotorReplyAgeConfig(miss_trip_count=3, stale_request_age_us=25_000))
    t = 100 * MS
    # Initial clean round
    tracker.record_request(t)
    for i in range(NUM_MOTORS):
        tracker.record_reply(i, t + 250 * US)

    # Slot 3 (left knee) goes silent for 3 consecutive rounds; all others reply cleanly
    for step in range(1, 5):
        t += 5 * MS
        faults = tracker.record_request(t)
        if step < 4:
            assert not np.any(faults), f"unexpected early fault at step {step}"
        else:
            assert faults[3] and not np.any(np.delete(faults, 3))
        for i in range(NUM_MOTORS):
            if i != 3:
                tracker.record_reply(i, t + 250 * US)

    ages = tracker.request_anchored_age_us()
    assert ages[3] > 0 and ages[3] != MOTOR_AGE_UNKNOWN
    assert np.all(np.delete(ages, 3) == 0)

    # clear_faults refuses while slot 3 is still at >= miss_trip_count
    still = tracker.clear_faults()
    assert still[3]

    # Slot 3 recovers -> clear_faults succeeds
    tracker.record_reply(3, t + 300 * US)
    cleared = tracker.clear_faults()
    assert not np.any(cleared)


def test_loop_monitor_consecutive_warns_trip_and_reset():
    mon = HalLoopMonitor(HalLoopMonitorConfig(period_us=5_000, warn_overrun_factor=1.5, trip_overrun_factor=3.0, consecutive_warn_trip=3))
    t = 10 * MS
    mon.record_tick(t)
    # 2 consecutive 8 ms ticks (> 7.5 ms warn, < 15 ms trip) -> warn only
    for k in (1, 2):
        t += 8 * MS
        st = mon.record_tick(t)
        assert st.is_warn and not st.is_trip and st.consecutive_warns == k
    # Clean 5 ms tick resets consecutive_warns
    t += 5 * MS
    st = mon.record_tick(t)
    assert not st.is_warn and st.consecutive_warns == 0
    # 3 consecutive 8 ms ticks -> trip
    for k in (1, 2, 3):
        t += 8 * MS
        st = mon.record_tick(t)
        if k < 3:
            assert not st.latched_fault
        else:
            assert st.is_trip and st.latched_fault and st.reason is not None
    mon.reset()
    assert not mon.latched_fault and mon.fault_reason is None


# --------------------------------------------------------------------------------------
# Items 264 & 278: HAL LowCmd watchdog & repeatable runner damping flush
# --------------------------------------------------------------------------------------


def test_lowcmd_watchdog_boot_damping_active_timeout_and_50ms_hold():
    wd = HalLowCmdWatchdog(LowCmdWatchdogConfig(timeout_ms=60.0, min_damping_hold_ms=50.0, damping_kd=2.5))
    t0 = 1_000 * MS
    q_meas = np.linspace(-0.2, 0.2, NUM_MOTORS, dtype=np.float32)

    # Before first command: safe damping
    cmd, dec = wd.resolve_tx_command(t0, q_meas=q_meas)
    assert dec.state == LowCmdWatchdogState.WAITING_FIRST_CMD and dec.using_damping
    assert np.all(cmd.motor.kp == 0.0) and np.all(cmd.motor.tau == 0.0)
    assert np.allclose(cmd.motor.kd, 2.5) and np.allclose(cmd.motor.q, q_meas)

    # Active command accepted and passed through while fresh
    live = _active_cmd(tick=10, kp=200.0, kd=4.0)
    assert wd.on_lowcmd(live, t0 + 5 * MS)
    tx, dec = wd.resolve_tx_command(t0 + 60 * MS, q_meas=q_meas)
    assert dec.state == LowCmdWatchdogState.ACTIVE and not dec.using_damping
    assert np.allclose(tx.motor.kp, 200.0)

    # Runner dies: at +66 ms after last_cmd_rx (> 60 ms timeout), HAL immediately outputs damping
    t_trip = t0 + 71 * MS
    tx, dec = wd.resolve_tx_command(t_trip, q_meas=q_meas)
    assert dec.state == LowCmdWatchdogState.TIMED_OUT and dec.using_damping
    assert np.all(tx.motor.kp == 0.0) and np.all(tx.motor.tau == 0.0) and np.allclose(tx.motor.kd, 2.5)
    assert not dec.damping_hold_complete

    # Late arriving command during 50 ms hold is rejected; clear_latch refused until >= 50 ms
    assert not wd.on_lowcmd(_active_cmd(tick=11), t_trip + 20 * MS)
    assert not wd.clear_latch(t_trip + 45 * MS)

    # Emit damping frames across the 50 ms hold window (10 x 5 ms ticks)
    for k in range(1, 11):
        tx, dec = wd.resolve_tx_command(t_trip + k * 5 * MS, q_meas=q_meas)
        assert dec.using_damping and np.all(tx.motor.kp == 0.0)
    assert dec.damping_hold_complete and dec.damping_frames_emitted == 11
    assert wd.clear_latch(t_trip + 50 * MS)
    assert wd.state == LowCmdWatchdogState.WAITING_FIRST_CMD


def test_lowcmd_watchdog_rejects_nan_and_frozen_tick_replay():
    wd = HalLowCmdWatchdog(LowCmdWatchdogConfig(timeout_ms=60.0, require_tick_advance=True))
    t0 = 500 * MS
    assert wd.on_lowcmd(_active_cmd(tick=42), t0)
    # Duplicate tick is rejected and does NOT refresh the watchdog deadline
    assert not wd.on_lowcmd(_active_cmd(tick=42), t0 + 40 * MS)
    assert wd.duplicate_tick_count == 1
    _, dec = wd.resolve_tx_command(t0 + 65 * MS)
    assert dec.state == LowCmdWatchdogState.TIMED_OUT and dec.using_damping

    # Non-finite command immediately latches ABORTED
    wd2 = HalLowCmdWatchdog()
    bad = _active_cmd(tick=1)
    bad.motor.q[4] = np.nan
    assert not wd2.on_lowcmd(bad, t0)
    assert wd2.state == LowCmdWatchdogState.ABORTED and wd2.invalid_cmd_count == 1
    tx, dec = wd2.resolve_tx_command(t0 + 5 * MS)
    assert dec.using_damping and np.all(tx.motor.kp == 0.0)


def test_damping_kd_clamped_to_mit_ceiling():
    with pytest.raises(ValueError):
        make_damping_lowcmd(kd=MIT_MAX_FIELD_KD + 0.1)
    with pytest.raises(ValueError):
        LowCmdWatchdogConfig(damping_kd=-0.1)


def test_runner_damping_flush_never_stops_on_single_unconfirmed_frame():
    flush = RunnerDampingFlush(RunnerDampingFlushConfig(min_hold_ms=50.0, max_wait_ms=200.0, damping_kd=2.0))
    t0 = 2_000 * MS
    # First frame at t=0: never done even if unconfirmed
    s1 = flush.step(t0)
    assert not s1.done and s1.frames_sent == 1 and np.all(s1.cmd.motor.kp == 0.0)

    # Keep repeating at 5 ms intervals until >= 50 ms elapsed
    done_at_ms = None
    for k in range(1, 15):
        st = flush.step(t0 + k * 5 * MS)
        if st.done:
            done_at_ms = st.elapsed_ms
            break
    assert done_at_ms is not None and done_at_ms >= 50.0
    assert not flush.confirmed

    # With LowState confirming mode == DISABLE on all motors, flush finishes early after >=1 frame sent
    flush2 = RunnerDampingFlush(RunnerDampingFlushConfig(min_hold_ms=50.0))
    s_first = flush2.step(t0)
    assert not s_first.done
    ack_state = LowState(tick=100, stamp_ns=t0 + 5 * MS)
    ack_state.motor.mode[:] = MotorMode.DISABLE
    s_ack = flush2.step(t0 + 5 * MS, lowstate=ack_state)
    assert s_ack.done and s_ack.confirmed_by_state and s_ack.frames_sent == 2


# --------------------------------------------------------------------------------------
# Items 237 & 262: Cross-host tick freshness, uint32 wrap, and HAL boot-reset detection
# --------------------------------------------------------------------------------------


def test_cross_host_freshness_ignores_remote_stamp_ns_and_crosses_uint32_wrap():
    gate = CrossHostTickFreshness(CrossHostFreshnessConfig(tick_rate_hz=200.0, max_age_s=0.060))
    t_local = 10_000 * MS
    start_tick = TICK_MOD - 10
    for step in range(25):
        wt = (start_tick + step) & 0xFFFFFFFF
        res = gate.observe(wt, t_local + step * 5 * MS)
        assert res.is_fresh and res.state == CrossHostFreshnessState.FRESH
    assert gate.wrap_count == 1


def test_cross_host_freshness_detects_reuse_stall_and_boot_reset_past_half_range():
    gate = CrossHostTickFreshness(CrossHostFreshnessConfig(tick_rate_hz=200.0, max_age_s=0.060, max_tick_reuse_steps=1))
    t = 1_000 * MS
    assert gate.observe(100, t).is_fresh
    # 1 duplicate tick is allowed (TICK_REUSE)
    r1 = gate.observe(100, t + 5 * MS)
    assert r1.state == CrossHostFreshnessState.TICK_REUSE and r1.is_fresh
    # 2nd consecutive duplicate trips TICK_STALE
    r2 = gate.observe(100, t + 10 * MS)
    assert r2.state == CrossHostFreshnessState.TICK_STALE and not r2.is_fresh

    # Transport stall > 60 ms on advancing tick trips TICK_STALE
    gate2 = CrossHostTickFreshness(CrossHostFreshnessConfig(tick_rate_hz=200.0, max_age_s=0.060))
    assert gate2.observe(1000, t).is_fresh
    assert gate2.observe(1001, t + 5 * MS).is_fresh
    # Tick only advanced by 1 (+5 ms), but consumer wall clock jumped +80 ms -> ~75 ms lag > 60 ms
    r_lag = gate2.observe(1002, t + 85 * MS)
    assert r_lag.state == CrossHostFreshnessState.TICK_STALE and not r_lag.is_fresh
    assert r_lag.estimated_age_s > 0.060

    # Boot reset even when prior tick > 2**31 (item 262 ambiguity zone!)
    gate3 = CrossHostTickFreshness(CrossHostFreshnessConfig(tick_rate_hz=200.0))
    high_tick = (1 << 31) + 500_000  # > 2**31, well below 2**32 - 10_000
    assert gate3.observe(high_tick, t).is_fresh
    r_boot = gate3.observe(5, t + 5 * MS)
    assert r_boot.state == CrossHostFreshnessState.HAL_REBOOT_DETECTED and not r_boot.is_fresh
