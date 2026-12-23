"""Tests for item 144: LowState.sample_times wire/CRC contract and phase-locked HAL timing."""
from __future__ import annotations

import msgpack
import numpy as np
import pytest

import sdk_test_paths  # noqa: F401
from dropbear_wbc.sdk import (
    ArmState,
    CrcError,
    IMU_AGE_UNKNOWN,
    LowState,
    MOTOR_AGE_UNKNOWN,
    NUM_MOTORS,
    SAMPLE_TIME_UNKNOWN,
    SampleTimes,
)
from dropbear_wbc.sdk.hal_timing import (
    HalPhaseLockScheduler,
    HalTimingConfig,
    build_lowstate_sample_times,
    simulate_timing_comparison,
)


def test_sample_times_wire_roundtrip_and_crc_backwards_compat():
    # Legacy LowState without sample_times keeps identical CRC and decodes sample_times=None
    legacy = LowState(tick=42, stamp_ns=1_000_000_000)
    raw_legacy = legacy.to_bytes()
    dec_legacy = LowState.from_bytes(raw_legacy)
    assert dec_legacy.sample_times is None
    assert dec_legacy.crc == legacy.crc
    assert "sample_times" not in msgpack.unpackb(raw_legacy, raw=False)

    # With both arm and sample_times populated
    motor_rx = np.arange(NUM_MOTORS, dtype=np.int64) * 100_000 + 990_000_000
    st = SampleTimes(
        imu_sample_ns=980_000_000,
        motor_rx_ns=motor_rx,
        lowcmd_rx_ns=995_000_000,
        can_tx_ns=995_250_000,
    )
    msg = LowState(tick=43, stamp_ns=1_000_000_000, arm=ArmState(nonce=7, armed=1), sample_times=st)
    raw = msg.to_bytes()
    dec = LowState.from_bytes(raw)
    assert dec.arm == ArmState(nonce=7, armed=1)
    assert dec.sample_times is not None
    assert dec.sample_times.imu_sample_ns == 980_000_000
    assert np.array_equal(dec.sample_times.motor_rx_ns, motor_rx)
    assert dec.sample_times.lowcmd_rx_ns == 995_000_000
    assert dec.sample_times.can_tx_ns == 995_250_000
    assert dec.sample_times.cmd_to_tx_us() == 250

    # Tampering with sample_times must trip CRC
    d = msgpack.unpackb(raw, raw=False)
    d["sample_times"]["imu_sample_ns"] += 1000
    with pytest.raises(CrcError):
        LowState.from_bytes(msgpack.packb(d, use_bin_type=True))


def test_sample_times_validation_and_unknown_sentinels():
    st = SampleTimes.zeros()
    assert st.imu_age_us(1_000_000) == IMU_AGE_UNKNOWN
    assert np.all(st.motor_ages_us(1_000_000) == MOTOR_AGE_UNKNOWN)
    assert st.cmd_to_tx_us() is None
    assert st.end_to_end_imu_age_ms(1_000_000) is None
    assert np.all(np.isnan(st.end_to_end_motor_ages_ms(1_000_000)))

    with pytest.raises(ValueError):
        SampleTimes(imu_sample_ns=-1).validate()
    with pytest.raises(ValueError):
        SampleTimes(imu_sample_ns=True).validate()
    with pytest.raises(ValueError):
        SampleTimes(motor_rx_ns=np.zeros(5, dtype=np.int64)).validate()
    with pytest.raises(ValueError):
        SampleTimes(motor_rx_ns=-np.ones(NUM_MOTORS, dtype=np.int64)).validate()


def test_build_lowstate_sample_times_reveals_upstream_age_blind_spot():
    # IMU sampled 20 ms before publish; motors replied 1.5 ms before publish; policy reads 1.0 ms after publish
    publish_ns = 2_000_000_000
    imu_ns = publish_ns - 20_000_000
    motor_rx_ns = np.full(NUM_MOTORS, publish_ns - 1_500_000, dtype=np.int64)
    consumer_ns = publish_ns + 1_000_000

    state = LowState(tick=100)
    st = build_lowstate_sample_times(
        state,
        publish_ns=publish_ns,
        imu_sample_ns=imu_ns,
        motor_rx_ns=motor_rx_ns,
        lowcmd_rx_ns=publish_ns - 3_000_000,
        can_tx_ns=publish_ns - 2_800_000,
    )
    assert state.stamp_ns == publish_ns
    assert state.imu.age_us == 20_000
    assert np.all(state.motor.age_us == 1_500)
    # Publish-only age is just 1.0 ms, while true end-to-end IMU age is 21.0 ms (20 ms blind spot)
    publish_only_ms = (consumer_ns - state.stamp_ns) * 1e-6
    assert pytest.approx(publish_only_ms, abs=1e-6) == 1.0
    assert pytest.approx(st.end_to_end_imu_age_ms(consumer_ns), abs=1e-6) == 21.0
    assert np.allclose(st.end_to_end_motor_ages_ms(consumer_ns), 2.5)
    assert st.cmd_to_tx_us() == 200


@pytest.mark.parametrize('boot_phase_us', [0, 800, 1900, 2500, 4100, 4900])
def test_pll_converges_from_arbitrary_boot_phase_with_bounded_slew(boot_phase_us: int):
    cfg = HalTimingConfig(phase_lead_us=1500, pll_kp=0.25, max_slew_us=400, lock_tol_us=250)
    sched = HalPhaseLockScheduler(cfg, start_ns=boot_phase_us * 1000)
    pol_period = cfg.policy_period_ns

    for k in range(25):
        t_pol = (k + 1) * pol_period
        while sched.next_round_ns < t_pol:
            sched.record_can_tx(sched.next_round_ns, is_periodic=True)
        slew = sched.update_policy_phase(t_pol)
        assert abs(slew) <= cfg.max_slew_us * 1000

    assert sched.locked is True
    assert abs(sched.last_phase_error_ns) <= cfg.lock_tol_us * 1000


def test_immediate_lowcmd_tx_respects_min_tx_gap_guard():
    cfg = HalTimingConfig(min_tx_gap_us=1500, immediate_lowcmd_tx=True)
    sched = HalPhaseLockScheduler(cfg, start_ns=0)
    # Periodic TX happened at t=10.0 ms
    sched.record_can_tx(10_000_000, is_periodic=True)
    assert sched.next_round_ns == 5_000_000 or sched.next_round_ns >= 11_500_000

    # LowCmd arrives 0.4 ms after TX -> must defer by 1.1 ms to respect 1.5 ms guard
    p1 = sched.plan_lowcmd_tx(10_400_000)
    assert p1.immediate is True
    assert p1.deferred_by_guard is True
    assert p1.dispatch_ns == 11_500_000
    assert p1.waited_ns == 1_100_000
    sched.record_can_tx(p1.dispatch_ns, is_periodic=False)
    assert sched.next_round_ns >= p1.dispatch_ns + 1_500_000

    # LowCmd arrives 2.0 ms after TX -> dispatches immediately with 0 wait
    p2 = sched.plan_lowcmd_tx(13_500_000)
    assert p2.immediate is True
    assert p2.deferred_by_guard is False
    assert p2.waited_ns == 0
    assert p2.dispatch_ns == 13_500_000


def test_timing_comparison_halves_action_delay_and_exposes_imu_blind_spot():
    res = simulate_timing_comparison(n_sessions=40, duration_s=3.0, seed=144)
    a = res['config_a_free_running']
    g = res['config_g_phase_locked']

    # Phase-locked + immediate TX cuts action delay p99 dramatically (notes/39 G: ~8.4 -> ~4.1 ms)
    assert a['action_delay_ms']['p99'] > 6.5
    assert g['action_delay_ms']['p99'] < 4.5
    assert g['action_delay_ms']['p99'] < 0.65 * a['action_delay_ms']['p99']

    # True IMU age is >10 ms larger than publish-only stamp_ns lag (F6 blind spot)
    assert a['imu_blind_spot_ms']['p50'] > 15.0
    assert g['imu_blind_spot_ms']['p50'] > 8.0

    # PLL locks quickly and CAN bus load stays well below 60% per 6-motor leg bus
    assert g['pll_lock_ticks_p50'] is not None and g['pll_lock_ticks_p50'] <= 15
    assert g['bus_load_pct'] < 45.0
