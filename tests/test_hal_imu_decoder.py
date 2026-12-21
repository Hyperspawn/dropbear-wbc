"""Tests for HAL DBI v1 torso IMU decoder, item-41 lock, and 200 Hz tick aging (item 148)."""
from __future__ import annotations

import numpy as np
import pytest

import sdk_test_paths  # noqa: F401
from dropbear_wbc.deploy.config import ObsTermCfg, hold_config
from dropbear_wbc.deploy.fsm import DeployController, FsmState
from dropbear_wbc.sdk import motors
from dropbear_wbc.sdk.dbi_imu import (
    DbiFlag,
    HalImuDecoder,
    ImuAgeSource,
    TorsoImuConfig,
    encode,
    mount_rotation_from_axes,
)
from dropbear_wbc.sdk.types import IMU_AGE_UNKNOWN, LowState

DEF = np.asarray(motors.DEFAULT_POS, dtype=np.float32)
UPRIGHT = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
MOUNT_90 = mount_rotation_from_axes("+z", "+y", "-x")


class _ZeroPolicy:
    has_reference = False

    def __init__(self) -> None:
        self.calls = 0

    def act(self, obs, time_step=None):
        self.calls += 1
        return np.zeros(motors.NUM_MOTORS, dtype=np.float32)


def _make_frame_bytes(
    *,
    seq: int = 1,
    t_us: int = 100_000,
    mask: int = 0x1F,
    ch_flags: dict[int, int] | None = None,
    dt40: int = 10,  # 400 us
    accel_z_counts: int = 4096,  # +1 g at afs_sel=2 (+-8 g)
) -> bytes:
    ch_flags = {} if ch_flags is None else ch_flags
    healthy = int(DbiFlag.PRESENT | DbiFlag.CONFIGURED | DbiFlag.FRESH)
    chans = [c for c in range(8) if (mask >> c) & 1]
    samples = {ch: (ch_flags.get(ch, healthy), dt40, 0, 0, accel_z_counts, 0, 0, 0) for ch in chans}
    # cfg=0x3A: gyro +-1000 dps, accel +-8 g (4096 LSB/g), dlpf=3
    return encode(seq, t_us, 0x3A, mask, 0, samples)


def _make_controller() -> tuple[DeployController, _ZeroPolicy]:
    cfg = hold_config()
    cfg.observations = [ObsTermCfg("g", "projected_gravity")]
    cfg.fsm.imu_gate = True
    cfg.fsm.imu_max_age_s = 0.060
    pol = _ZeroPolicy()
    ctrl = DeployController(cfg, pol)
    return ctrl, pol


def _make_low_state(tick: int, stamp_ns: int, imu_state) -> LowState:
    st = LowState(tick=tick, stamp_ns=stamp_ns, imu=imu_state)
    st.motor.q[:] = DEF
    st.motor.mode[:] = 1
    return LowState.from_bytes(st.to_bytes())


def _bring_to_hold(ctrl: DeployController, ls: LowState) -> None:
    ctrl.request(FsmState.MOVE_TO_DEFAULT, ls, 0.0)
    ctrl.step(ls, 2.0)
    assert ctrl.state == FsmState.HOLD


def test_default_config_locks_out_policy_until_item_41_answered() -> None:
    dec = HalImuDecoder()  # Default TorsoImuConfig(): torso_channel=None, mount_calibrated=False
    raw = _make_frame_bytes(seq=1, t_us=500_000, mask=0x1F)
    t0_ns = 10_000_000_000
    dec.feed_bytes(raw, host_rx_ns=t0_ns, quat_wxyz=UPRIGHT)
    reading = dec.sample_at(t0_ns + 2_000_000)

    assert reading.state.valid == 0
    assert reading.state.age_us == IMU_AGE_UNKNOWN
    assert reading.age_source == ImuAgeSource.UNKNOWN
    assert reading.valid_reason == "torso_channel_unidentified"

    ctrl, pol = _make_controller()
    ls = _make_low_state(1, t0_ns + 2_000_000, reading.state)
    _bring_to_hold(ctrl, ls)
    assert ctrl.request(FsmState.POLICY, ls, 2.0) is False
    assert ctrl.state == FsmState.HOLD
    ctrl.step(ls, 2.02)
    assert ctrl.state == FsmState.HOLD
    assert pol.calls == 0


def test_uncalibrated_mount_keeps_telemetry_but_refuses_policy() -> None:
    cfg = TorsoImuConfig(torso_channel=2, mount_calibrated=False)
    dec = HalImuDecoder(cfg)
    raw = _make_frame_bytes(seq=1, t_us=1_000_000, mask=0x1F)
    t0_ns = 5_000_000_000
    dec.feed_bytes(raw, host_rx_ns=t0_ns, quat_wxyz=UPRIGHT)
    reading = dec.sample_at(t0_ns + 3_000_000)

    assert reading.state.valid == 0
    assert reading.valid_reason == "mount_uncalibrated"
    assert reading.age_source == ImuAgeSource.CLOCK_MAP
    assert reading.state.age_us == 3400  # 3000 us publish + 400 us dt40=10
    assert np.isclose(reading.state.accel[2], 9.80665, atol=1e-3)

    ctrl, pol = _make_controller()
    ls = _make_low_state(1, t0_ns + 3_000_000, reading.state)
    _bring_to_hold(ctrl, ls)
    assert ctrl.request(FsmState.POLICY, ls, 2.0) is False
    assert pol.calls == 0


def test_config_validation_rejects_invalid_settings() -> None:
    with pytest.raises(ValueError, match="mount_calibrated=True"):
        TorsoImuConfig(torso_channel=0, mount_calibrated=True)
    with pytest.raises(ValueError, match="torso_channel"):
        TorsoImuConfig(torso_channel=8)
    with pytest.raises(ValueError, match="torso_channel"):
        TorsoImuConfig(torso_channel=-1)
    with pytest.raises(TypeError, match="torso_channel"):
        TorsoImuConfig(torso_channel=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"det=\+1"):
        TorsoImuConfig(torso_channel=0, mount_rotation=np.diag([1.0, 1.0, -1.0]), mount_calibrated=True)
    with pytest.raises(ValueError, match="max_age_us"):
        TorsoImuConfig(max_age_us=IMU_AGE_UNKNOWN)
    with pytest.raises(ValueError, match="max_negative_jitter_us"):
        TorsoImuConfig(max_negative_jitter_us=-1)


def test_torso_channel_isolation_ignores_non_torso_faults() -> None:
    cfg = TorsoImuConfig(torso_channel=2, mount_rotation=MOUNT_90, mount_calibrated=True)
    dec = HalImuDecoder(cfg)
    fault_all = int(DbiFlag.PRESENT | DbiFlag.UNKNOWN_WHO | DbiFlag.SATURATED | DbiFlag.VERIFY_FAIL)
    raw = _make_frame_bytes(
        seq=7,
        t_us=2_000_000,
        mask=0x1F,
        ch_flags={0: fault_all, 1: fault_all, 3: fault_all, 4: fault_all},
    )
    t0_ns = 20_000_000_000
    dec.feed_bytes(raw, host_rx_ns=t0_ns, quat_wxyz=UPRIGHT)
    reading = dec.sample_at(t0_ns + 2_000_000)

    assert reading.state.valid == 1
    assert reading.valid_reason == "ok"
    assert reading.age_source == ImuAgeSource.CLOCK_MAP
    assert reading.state.age_us == 2400
    # MOUNT_90 maps sensor +z -> body +x
    assert np.allclose(reading.state.accel, [9.80665, 0.0, 0.0], atol=1e-3)

    ctrl, pol = _make_controller()
    ls = _make_low_state(1, t0_ns + 2_000_000, reading.state)
    _bring_to_hold(ctrl, ls)
    assert ctrl.request(FsmState.POLICY, ls, 2.0) is True
    ctrl.step(ls, 2.0)
    assert ctrl.state == FsmState.POLICY
    assert pol.calls == 1


def test_missing_torso_channel_fails_closed() -> None:
    cfg = TorsoImuConfig(torso_channel=2, mount_rotation=MOUNT_90, mount_calibrated=True)
    dec = HalImuDecoder(cfg)
    # Mask 0x1B omits bit 2
    raw = _make_frame_bytes(seq=3, t_us=500_000, mask=0x1B)
    t0_ns = 1_000_000_000
    dec.feed_bytes(raw, host_rx_ns=t0_ns, quat_wxyz=UPRIGHT)
    reading = dec.sample_at(t0_ns + 1_000_000)

    assert reading.state.valid == 0
    assert reading.state.age_us == IMU_AGE_UNKNOWN
    assert reading.valid_reason == "torso_channel_missing"


@pytest.mark.parametrize(
    ("flags", "expected_token"),
    [
        (int(DbiFlag.CONFIGURED | DbiFlag.FRESH), "missing_present"),
        (int(DbiFlag.PRESENT | DbiFlag.FRESH), "missing_configured"),
        (int(DbiFlag.PRESENT | DbiFlag.CONFIGURED), "missing_fresh"),
        (int(DbiFlag.PRESENT | DbiFlag.CONFIGURED | DbiFlag.FRESH | DbiFlag.UNKNOWN_WHO), "unknown_who"),
        (int(DbiFlag.PRESENT | DbiFlag.CONFIGURED | DbiFlag.FRESH | DbiFlag.SETTLING), "settling"),
        (int(DbiFlag.PRESENT | DbiFlag.CONFIGURED | DbiFlag.FRESH | DbiFlag.SATURATED), "saturated"),
        (int(DbiFlag.PRESENT | DbiFlag.CONFIGURED | DbiFlag.FRESH | DbiFlag.VERIFY_FAIL), "verify_fail"),
    ],
)
def test_every_torso_health_fault_gates_valid_and_trips_fsm(flags: int, expected_token: str) -> None:
    cfg = TorsoImuConfig(torso_channel=0, mount_rotation=MOUNT_90, mount_calibrated=True)
    dec = HalImuDecoder(cfg)
    t0_ns = 30_000_000_000
    dec.feed_bytes(_make_frame_bytes(seq=1, t_us=100_000, mask=0x01), host_rx_ns=t0_ns, quat_wxyz=UPRIGHT)
    good = dec.sample_at(t0_ns + 1_000_000)
    assert good.state.valid == 1

    ctrl, pol = _make_controller()
    ls_good = _make_low_state(1, t0_ns + 1_000_000, good.state)
    _bring_to_hold(ctrl, ls_good)
    assert ctrl.request(FsmState.POLICY, ls_good, 2.0) is True
    ctrl.step(ls_good, 2.0)
    assert ctrl.state == FsmState.POLICY
    assert pol.calls == 1

    # Fault appears on torso channel
    t1_ns = t0_ns + 10_000_000
    dec.feed_bytes(
        _make_frame_bytes(seq=2, t_us=110_000, mask=0x01, ch_flags={0: flags}),
        host_rx_ns=t1_ns,
        quat_wxyz=UPRIGHT,
    )
    bad = dec.sample_at(t1_ns + 1_000_000)
    assert bad.state.valid == 0
    assert expected_token in bad.valid_reason

    ls_bad = _make_low_state(2, t1_ns + 1_000_000, bad.state)
    _, info = ctrl.step(ls_bad, 2.02)
    assert ctrl.state == FsmState.PASSIVE
    assert info.transition == "policy->passive(imu_invalid)"
    assert pol.calls == 1  # policy did not run on the faulted tick


def test_missing_or_nonfinite_orientation_fails_closed() -> None:
    cfg = TorsoImuConfig(torso_channel=0, mount_rotation=MOUNT_90, mount_calibrated=True)
    dec = HalImuDecoder(cfg)
    t0_ns = 40_000_000_000
    dec.feed_bytes(_make_frame_bytes(seq=1, t_us=100_000, mask=0x01), host_rx_ns=t0_ns)

    r_missing = dec.sample_at(t0_ns + 1_000_000)
    assert r_missing.state.valid == 0
    assert r_missing.valid_reason == "orientation_missing"

    r_zero = dec.sample_at(t0_ns + 1_000_000, quat_wxyz=[0.0, 0.0, 0.0, 0.0])
    assert r_zero.state.valid == 0
    assert r_zero.valid_reason == "orientation_nonfinite"

    r_nan = dec.sample_at(t0_ns + 1_000_000, quat_wxyz=[1.0, float("nan"), 0.0, 0.0])
    assert r_nan.state.valid == 0
    assert r_nan.valid_reason == "orientation_nonfinite"

    dec.update_orientation(UPRIGHT)
    r_ok = dec.sample_at(t0_ns + 2_000_000)
    assert r_ok.state.valid == 1
    assert r_ok.valid_reason == "ok"


def test_arrival_lower_bound_fallback_is_labelled_and_strictly_below_clock_map() -> None:
    t0_ns = 50_000_000_000
    raw = _make_frame_bytes(seq=1, t_us=100_000, mask=0x01, dt40=50)  # dt_us = 2000 us

    # Clock-mapped decoder with 2500 us wire delay
    dec_cm = HalImuDecoder(
        TorsoImuConfig(
            torso_channel=0,
            mount_rotation=MOUNT_90,
            mount_calibrated=True,
            use_clock_map=True,
            wire_delay_us=2500.0,
        )
    )
    dec_cm.feed_bytes(raw, host_rx_ns=t0_ns, quat_wxyz=UPRIGHT)
    r_cm = dec_cm.sample_at(t0_ns + 3_000_000)
    assert r_cm.age_source == ImuAgeSource.CLOCK_MAP
    assert r_cm.state.age_us == 7500  # 3000 publish + 2500 wire + 2000 dt_us
    assert r_cm.state.valid == 1

    # Clock map disabled -> labelled ARRIVAL_LOWER_BOUND, fail-closed valid=0 by default
    dec_lb = HalImuDecoder(
        TorsoImuConfig(
            torso_channel=0,
            mount_rotation=MOUNT_90,
            mount_calibrated=True,
            use_clock_map=False,
        )
    )
    dec_lb.feed_bytes(raw, host_rx_ns=t0_ns, quat_wxyz=UPRIGHT)
    r_lb = dec_lb.sample_at(t0_ns + 3_000_000)
    assert r_lb.age_source == ImuAgeSource.ARRIVAL_LOWER_BOUND
    assert r_lb.state.age_us == 3000
    assert r_lb.state.age_us < r_cm.state.age_us
    assert r_lb.state.valid == 0
    assert r_lb.valid_reason == "clock_map_unsynced"

    # Explicit bench opt-in allows valid=1 on arrival lower bound, still enforcing max_age_us
    dec_lb_ok = HalImuDecoder(
        TorsoImuConfig(
            torso_channel=0,
            mount_rotation=MOUNT_90,
            mount_calibrated=True,
            use_clock_map=False,
            allow_arrival_lower_bound_valid=True,
            max_age_us=10_000,
        )
    )
    dec_lb_ok.feed_bytes(raw, host_rx_ns=t0_ns, quat_wxyz=UPRIGHT)
    r_fresh = dec_lb_ok.sample_at(t0_ns + 5_000_000)
    assert r_fresh.age_source == ImuAgeSource.ARRIVAL_LOWER_BOUND
    assert r_fresh.state.valid == 1
    assert r_fresh.valid_reason == "ok"

    r_stale = dec_lb_ok.sample_at(t0_ns + 15_000_000)
    assert r_stale.age_source == ImuAgeSource.ARRIVAL_LOWER_BOUND
    assert r_stale.state.valid == 0
    assert r_stale.valid_reason == "age_stale"


def test_200hz_hal_tick_aging_and_uart_stall_trips_fsm() -> None:
    cfg = TorsoImuConfig(
        torso_channel=2,
        mount_rotation=MOUNT_90,
        mount_calibrated=True,
        max_age_us=60_000,
        wire_delay_us=2500.0,
    )
    dec = HalImuDecoder(cfg)
    ctrl, pol = _make_controller()

    base_ns = 100_000_000_000
    seq = 0
    in_policy = False
    stall_tripped_ms: float | None = None
    sawtooth_ages_ms: list[float] = []
    bootstrapped = False

    for step_idx in range(100):  # 0.50 s at 200 Hz
        now_ns = base_ns + step_idx * 5_000_000
        t_s = 2.0 + step_idx * 0.005
        # 100 Hz frames arrive on even ticks until step_idx == 60 (0.30 s)
        if step_idx < 60 and step_idx % 2 == 0:
            seq += 1
            t_mcu_us = 1_000_000 + step_idx * 5_000
            raw = b"status ok\n" + _make_frame_bytes(seq=seq, t_us=t_mcu_us, mask=0x1F, dt40=10)
            text, frames = dec.feed_bytes(raw, host_rx_ns=now_ns - 1_000_000, quat_wxyz=UPRIGHT)
            assert text == b"status ok\n"
            assert len(frames) == 1

        reading = dec.sample_at(now_ns)
        if step_idx < 60:
            sawtooth_ages_ms.append(reading.state.age_us / 1000.0)
            assert reading.state.valid == 1
            assert reading.age_source == ImuAgeSource.CLOCK_MAP

        # Step FSM at 50 Hz (every 4th 200 Hz tick)
        if step_idx % 4 == 0:
            ls = _make_low_state(step_idx + 1, now_ns, reading.state)
            if not bootstrapped:
                _bring_to_hold(ctrl, ls)
                assert ctrl.request(FsmState.POLICY, ls, t_s) is True
                in_policy = True
                bootstrapped = True
            _, info = ctrl.step(ls, t_s)
            if in_policy and step_idx >= 60 and ctrl.state == FsmState.PASSIVE and stall_tripped_ms is None:
                stall_tripped_ms = (step_idx - 58) * 5.0
                assert info.transition in ("policy->passive(imu_invalid)", "policy->passive(imu_stale)")

    assert in_policy is True
    assert pol.calls > 0
    assert stall_tripped_ms is not None
    # Last frame at step 58 (-1 ms RX, +2.5 ms wire, +0.4 ms dt40 = 3.9 ms) -> trips ~60 ms
    assert 50.0 <= stall_tripped_ms <= 80.0
    assert min(sawtooth_ages_ms) < 5.0
    assert max(sawtooth_ages_ms) < 12.0
