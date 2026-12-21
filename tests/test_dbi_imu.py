"""Unit and integration tests for host DBI v1 IMU decoder and LowState.imu bridge (item 133)."""
from __future__ import annotations

import math
import os
import random
import subprocess
import sys

import numpy as np
import pytest

import sdk_test_paths  # noqa: F401
from dropbear_wbc.deploy.config import ObsTermCfg, hold_config
from dropbear_wbc.deploy.fsm import DeployController, FsmState
from dropbear_wbc.sdk import motors
from dropbear_wbc.sdk.dbi_imu import (
    DEFAULT_MOUNT_ROTATION,
    MAGIC,
    STANDARD_GRAVITY,
    T_US_MOD,
    VERSION,
    DbiDemux,
    DbiFlag,
    DbiToImuBridge,
    McuClockSync,
    crc16,
    decode,
    encode,
    frame_bytes,
    mount_rotation_from_axes,
    sample_to_imu_state,
    strip_dbi_frames,
    uart_budget,
    validate_mount_rotation,
)
from dropbear_wbc.sdk.types import IMU_AGE_UNKNOWN, LowState

# Golden firmware wire vectors from notes/37/37_vectors.hex (embedded for self-contained tests).
GOLDEN_VECTORS: dict[str, bytes] = {
    "all5": bytes.fromhex(
        "db49014fefbeefcdab893a1f03070a38ff008000100000ff7f000007209cff00800010f9ffff7fe803"
        "0936000000800010f2ffff7fd007074c640000800010ebffff7fb80b0762c80000800010e4ffff7fa00f662c"
    ),
    "ch0": bytes.fromhex("db4901170700e80300003a0100070a38ff008000100000ff7f0000d48d"),
    "mask1a": bytes.fromhex(
        "db4901330800d00700003a1aff07209cff00800010f9ffff7fe803074c640000800010ebffff7fb80b"
        "0762c80000800010e4ffff7fa00ff205"
    ),
}

DEF = np.asarray(motors.DEFAULT_POS, dtype=np.float32)


class _ZeroPolicy:
    has_reference = False

    def __init__(self) -> None:
        self.calls = 0

    def act(self, obs, time_step=None):
        self.calls += 1
        return np.zeros(motors.NUM_MOTORS, dtype=np.float32)


def _make_healthy_frame(seq: int = 1, t_us: int = 100_000, dt40: int = 5, mask: int = 0x01) -> bytes:
    # cfg=0x3A: gyro_fs_sel=2 (+-1000 dps, 32.75 LSB/dps), accel_afs_sel=2 (+-8 g, 4096 LSB/g), dlpf=3 (44 Hz)
    chans = [c for c in range(8) if (mask >> c) & 1]
    samples = {c: (int(DbiFlag.PRESENT | DbiFlag.CONFIGURED | DbiFlag.FRESH), dt40, 0, 0, 4096, 0, 0, 0) for c in chans}
    return encode(seq, t_us, 0x3A, mask, 0, samples)


def test_crc16_ccitt_false_check_value() -> None:
    assert crc16(b"123456789") == 0x29B1


def test_golden_firmware_vectors_decode_and_encode() -> None:
    fr = decode(GOLDEN_VECTORS["all5"])
    assert (fr.seq, fr.t_us, fr.mask, fr.dropped) == (0xBEEF, 0x89ABCDEF, 0x1F, 3)
    assert (fr.gyro_fs_sel, fr.accel_afs_sel, fr.dlpf_cfg) == (2, 2, 3)
    assert fr.cfg == 0x3A
    assert fr.gyro_lsb_per_dps == pytest.approx(32.75)
    assert fr.accel_lsb_per_g == pytest.approx(4096.0)
    assert [s.channel for s in fr.samples] == [0, 1, 2, 3, 4]

    s4 = fr.samples[4]
    assert s4.accel_raw == (200, -32768, 4096)
    assert s4.gyro_raw == (-28, 32767, 4000)
    assert s4.dt_us == (10 + 88) * 40
    assert fr.samples[2].flags == DbiFlag(0x09)
    assert not fr.samples[2].fresh
    assert not fr.samples[2].healthy

    accel_si, _ = fr.sample_to_si(fr.samples[0])
    assert accel_si[2] == pytest.approx(STANDARD_GRAVITY)
    assert len(GOLDEN_VECTORS["all5"]) == frame_bytes(5) == 85
    assert len(GOLDEN_VECTORS["ch0"]) == frame_bytes(1) == 29
    assert [s.channel for s in decode(GOLDEN_VECTORS["mask1a"]).samples] == [1, 3, 4]
    assert decode(GOLDEN_VECTORS["mask1a"]).dropped == 255

    # Byte-exact encode match against firmware C++ golden vector
    samples = {
        i: (0x07 if i != 2 else 0x09, 10 + 22 * i, 100 * i - 200, -32768, 4096, -7 * i, 32767, 1000 * i)
        for i in range(5)
    }
    assert encode(0xBEEF, 0x89ABCDEF, 0x3A, 0x1F, 3, samples) == GOLDEN_VECTORS["all5"]

    # Round-trip using DbiSample objects
    reencoded = encode(fr.seq, fr.t_us, fr.cfg, fr.mask, fr.dropped, {s.channel: s for s in fr.samples})
    assert reencoded == GOLDEN_VECTORS["all5"]


def test_uart_budget_and_frame_bytes() -> None:
    assert frame_bytes(1) == 29
    assert frame_bytes(5) == 85
    nbytes, bps, pct = uart_budget(5, 100.0, baud=115200)
    assert nbytes == 85
    assert bps == pytest.approx(8500.0)
    assert pct == pytest.approx(100.0 * 8500.0 / 11520.0)
    _, _, pct_921k = uart_budget(1, 100.0, baud=921600)
    assert pct_921k < 4.0


def test_decode_rejects_all_corruptions() -> None:
    good = GOLDEN_VECTORS["all5"]

    # Too short
    with pytest.raises(ValueError, match="too short"):
        decode(good[:10])

    # Bad magic
    bad = bytearray(good)
    bad[0] = 0xAA
    with pytest.raises(ValueError, match="bad magic"):
        decode(bytes(bad))

    # Bad version
    bad = bytearray(good)
    bad[2] = VERSION + 1
    with pytest.raises(ValueError, match="version"):
        decode(bytes(bad))

    # Bad length (extra trailing byte)
    with pytest.raises(ValueError, match="bad length"):
        decode(good + b"\x00")

    # Bad CRC across header, payload, and CRC bytes
    for pos in (4, 20, 60, 83, 84):
        corrupted = bytearray(good)
        corrupted[pos] ^= 0x10
        with pytest.raises(ValueError, match="bad crc"):
            decode(bytes(corrupted))

    # Valid CRC but len/mask mismatch (mask claims 1 channel while payload holds 5)
    mismatch = bytearray(good)
    mismatch[11] = 0x01  # mask byte in payload
    new_crc = crc16(mismatch[2 : len(mismatch) - 2])
    mismatch[-2:] = new_crc.to_bytes(2, "little")
    with pytest.raises(ValueError, match="len/mask mismatch"):
        decode(bytes(mismatch))


def test_demux_mixed_ascii_byte_by_byte_and_random_chunks() -> None:
    rng = random.Random(133)
    text_line = b"BOOT|phase=imu-init|status=ready\nDBI1,CENTER,STATUS,ready=1\n"
    stream = bytearray()
    for k in range(120):
        fr = _make_healthy_frame(seq=k, t_us=10_000 * k, mask=0x1F)
        cut = rng.randrange(len(text_line))
        stream += text_line[:cut] + fr + text_line[cut:]
    stream += MAGIC + bytes([VERSION])  # truncated tail stays buffered

    # Byte-at-a-time streaming
    demux_byte = DbiDemux()
    out_text = bytearray()
    out_frames = []
    for b in stream:
        t, f = demux_byte.feed(bytes([b]))
        out_text += t
        out_frames.extend(f)
    assert len(out_frames) == 120
    assert [f.seq for f in out_frames] == list(range(120))
    assert bytes(out_text) == text_line * 120
    assert demux_byte.crc_errors == 0
    assert demux_byte.seq_gaps == 0

    # Random chunk sizes
    demux_chunk = DbiDemux()
    out_text2 = bytearray()
    out_frames2 = []
    pos = 0
    while pos < len(stream):
        step = rng.randrange(1, 53)
        t, f = demux_chunk.feed(bytes(stream[pos : pos + step]))
        out_text2 += t
        out_frames2.extend(f)
        pos += step
    assert len(out_frames2) == 120
    assert bytes(out_text2) == text_line * 120
    assert strip_dbi_frames(bytes(stream)) == text_line * 120


def test_demux_resync_stray_0xdb_corruption_seq_wrap_stride_dropped() -> None:
    f0 = encode(65534, 1000, 0x3A, 0x01, 2, {0: (0x07, 1, 0, 0, 4096, 0, 0, 0)})
    f1 = encode(65535, 2000, 0x3A, 0x01, 0, {0: (0x07, 1, 0, 0, 4096, 0, 0, 0)})
    f2 = encode(0, 3000, 0x3A, 0x01, 5, {0: (0x07, 1, 0, 0, 4096, 0, 0, 0)})
    f_bad = bytearray(encode(1, 4000, 0x3A, 0x01, 0, {0: (0x07, 1, 0, 0, 4096, 0, 0, 0)}))
    f_bad[10] ^= 0xFF  # corrupt payload so CRC fails
    f3 = encode(2, 5000, 0x3A, 0x01, 1, {0: (0x07, 1, 0, 0, 4096, 0, 0, 0)})

    stream = b"hello" + b"\xDB" + b"world" + f0 + f1 + f2 + bytes(f_bad) + f3 + b"!\n"
    demux = DbiDemux()
    text, frames = demux.feed(stream)
    assert [f.seq for f in frames] == [65534, 65535, 0, 2]
    assert demux.crc_errors == 1
    assert demux.stride == 1
    assert demux.seq_gaps == 1  # jumped from 0 to 2
    assert demux.dropped == 2 + 0 + 5 + 1
    assert text.startswith(b"helloworld")
    assert text.endswith(b"!\n")

    # Stride learning at 50 Hz (stride = 2)
    d2 = DbiDemux()
    seq_frames = b"".join(_make_healthy_frame(seq=k, t_us=k * 1000) for k in (10, 12, 14, 18, 20))
    _, got = d2.feed(seq_frames)
    assert (len(got), d2.stride, d2.seq_gaps) == (5, 2, 1)


def test_clock_sync_uint32_multiple_wraps_and_reboot() -> None:
    sync = McuClockSync()
    base_host_ns = 1_000_000_000_000
    # Start 100 us before uint32 wrap
    t0 = T_US_MOD - 100
    u0 = sync.update(t0, base_host_ns)
    assert u0 == t0
    assert sync.wraps == 0

    # Cross wrap to +500 us (+600 us elapsed)
    u1 = sync.update(500, base_host_ns + 600_000)
    assert u1 == t0 + 600
    assert sync.wraps == 1
    assert sync.sample_age_us(u1, dt_us=200, publish_ns=base_host_ns + 600_000 + 300_000) == 500

    # Second wrap (advance in <2^31 us steps)
    step_us = 1_500_000_000  # 1500 s
    cur_u = u1
    cur_h = base_host_ns + 600_000
    for _ in range(3):  # +4500 s crosses another 4294.967 s wrap
        cur_u += step_us
        cur_h += step_us * 1000
        got_u = sync.update(cur_u & 0xFFFFFFFF, cur_h)
        assert got_u == cur_u
    assert sync.wraps == 2

    # Simulated MCU reboot (small backwards jump -> reset cleanly)
    resets_before = sync.resets
    sync.update((cur_u - 500_000) & 0xFFFFFFFF, cur_h + 10_000_000)
    assert sync.resets == resets_before + 1


@pytest.mark.parametrize("drift_ppm", [50.0, -100.0])
def test_clock_sync_drift_and_asymmetric_os_jitter(drift_ppm: float) -> None:
    rng = random.Random(42 if drift_ppm > 0 else 99)
    sync = McuClockSync(bucket_s=0.5, window_buckets=30)
    true_drift = drift_ppm * 1e-6  # host_dt = (1 + true_drift) * mcu_dt
    t_mcu_start = T_US_MOD - 5_000_000  # also crosses uint32 wrap at t=5 s
    host_base_ns = 50_000_000_000

    errors_us: list[float] = []
    # 100 Hz for 25 s (2500 frames)
    for k in range(2500):
        mcu_elapsed_us = k * 10_000
        wire_t_us = (t_mcu_start + mcu_elapsed_us) & 0xFFFFFFFF
        true_tx_host_ns = host_base_ns + int(round((1.0 + true_drift) * mcu_elapsed_us * 1000.0))
        # Asymmetric positive OS scheduling jitter: baseline 0-120 us + 10% chance of 1-8 ms spike
        jitter_us = rng.uniform(0.0, 120.0)
        if rng.random() < 0.10:
            jitter_us += rng.uniform(1000.0, 8000.0)
        host_rx_ns = true_tx_host_ns + int(round(jitter_us * 1000.0))
        u_us = sync.update(wire_t_us, host_rx_ns)
        if k >= 300:  # after 3 s warmup
            est_ns = sync.mcu_to_host_ns(u_us)
            errors_us.append(abs(est_ns - true_tx_host_ns) / 1000.0)

    assert sync.wraps == 1
    assert max(errors_us) < 500.0  # strictly < 0.5 ms worst-case despite 8 ms RX jitter spikes
    assert float(np.percentile(errors_us, 99)) < 250.0
    assert abs(sync.drift_ppm - drift_ppm) < 10.0

    # Verify per-channel dt_us is added into age_us
    last_u = sync.unwrapped_us
    pub_ns = sync.mcu_to_host_ns(last_u) + 1_200_000  # 1.2 ms after frame tx
    age_ch0 = sync.sample_age_us(last_u, dt_us=400, publish_ns=pub_ns)
    age_ch4 = sync.sample_age_us(last_u, dt_us=3600, publish_ns=pub_ns)
    assert age_ch0 == pytest.approx(1600, abs=5)
    assert age_ch4 == pytest.approx(4800, abs=5)


def test_clock_sync_fail_closed_edge_cases() -> None:
    sync = McuClockSync(max_negative_jitter_us=2000)
    # Unsynced -> IMU_AGE_UNKNOWN
    assert sync.sample_age_us(1000, 0, 1_000_000) == IMU_AGE_UNKNOWN
    u = sync.update(100_000, 10_000_000_000)
    # Small negative jitter within tolerance clamps to 0
    assert sync.sample_age_us(u, 0, 10_000_000_000 - 500_000) == 0
    # Implausibly negative beyond tolerance -> IMU_AGE_UNKNOWN
    assert sync.sample_age_us(u, 0, 10_000_000_000 - 5_000_000) == IMU_AGE_UNKNOWN
    # Overflow past uint32 max -> IMU_AGE_UNKNOWN
    assert sync.sample_age_us(u, 0, 10_000_000_000 + (IMU_AGE_UNKNOWN + 10) * 1000) == IMU_AGE_UNKNOWN


def test_mount_rotation_validation_and_90deg_transforms() -> None:
    assert np.allclose(validate_mount_rotation(DEFAULT_MOUNT_ROTATION), np.eye(3))

    # Reject wrong shape, NaN, non-orthogonal, reflection (det=-1), scaling
    with pytest.raises(ValueError, match="shape"):
        validate_mount_rotation(np.eye(2))
    bad_nan = np.eye(3)
    bad_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        validate_mount_rotation(bad_nan)
    with pytest.raises(ValueError, match="orthogonal"):
        validate_mount_rotation(np.array([[1.0, 0.1, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]))
    with pytest.raises(ValueError, match=r"det=\+1"):
        validate_mount_rotation(np.diag([1.0, 1.0, -1.0]))
    with pytest.raises(ValueError, match="orthogonal"):
        validate_mount_rotation(2.0 * np.eye(3))

    # Reject left-handed axis permutation
    with pytest.raises(ValueError, match=r"det=\+1"):
        mount_rotation_from_axes("+x", "+y", "-z")

    # 90-deg board mount: sensor +z -> body +x, sensor +y -> body +y, sensor -x -> body +z
    R = mount_rotation_from_axes("+z", "+y", "-x")
    # If body is upright (gravity = +g along body +z), sensor measures (-g, 0, 0).
    # And gyro of +100 dps about sensor -x is +100 dps about body +z.
    raw_g = 4096  # 1 g at accel_afs_sel=2
    raw_w = int(round(100.0 * 32.75))  # 100 dps at gyro_fs_sel=2
    fr = decode(encode(1, 1000, 0x3A, 0x01, 0, {0: (0x07, 2, -raw_g, 0, 0, -raw_w, 0, 0)}))
    st = sample_to_imu_state(fr, channel=0, age_us=500, mount_rotation=R)
    assert st.valid == 1
    assert np.allclose(st.accel, [0.0, 0.0, STANDARD_GRAVITY], atol=1e-4)
    assert np.allclose(st.gyro, [0.0, 0.0, math.radians(100.0)], atol=1e-3)


@pytest.mark.parametrize(
    "flags,expected_valid",
    [
        (DbiFlag.PRESENT | DbiFlag.CONFIGURED | DbiFlag.FRESH, 1),
        (DbiFlag.CONFIGURED | DbiFlag.FRESH, 0),  # missing PRESENT
        (DbiFlag.PRESENT | DbiFlag.FRESH, 0),  # missing CONFIGURED
        (DbiFlag.PRESENT | DbiFlag.CONFIGURED, 0),  # missing FRESH
        (DbiFlag.PRESENT | DbiFlag.CONFIGURED | DbiFlag.FRESH | DbiFlag.UNKNOWN_WHO, 0),
        (DbiFlag.PRESENT | DbiFlag.CONFIGURED | DbiFlag.FRESH | DbiFlag.SETTLING, 0),
        (DbiFlag.PRESENT | DbiFlag.CONFIGURED | DbiFlag.FRESH | DbiFlag.SATURATED, 0),
        (DbiFlag.PRESENT | DbiFlag.CONFIGURED | DbiFlag.FRESH | DbiFlag.VERIFY_FAIL, 0),
    ],
)
def test_fail_closed_health_gating_all_flags(flags: DbiFlag, expected_valid: int) -> None:
    fr = decode(encode(1, 10_000, 0x3A, 0x01, 0, {0: (int(flags), 3, 0, 0, 4096, 0, 0, 0)}))
    st = sample_to_imu_state(fr, channel=0, age_us=1200)
    assert st.valid == expected_valid
    assert st.age_us == 1200

    # Missing channel always fails closed with IMU_AGE_UNKNOWN
    missing = sample_to_imu_state(fr, channel=3, age_us=1200)
    assert missing.valid == 0
    assert missing.age_us == IMU_AGE_UNKNOWN

    # Unknown or capped age fails closed
    if expected_valid == 1:
        assert sample_to_imu_state(fr, channel=0, age_us=IMU_AGE_UNKNOWN).valid == 0
        assert sample_to_imu_state(fr, channel=0, age_us=25_000, max_age_us=20_000).valid == 0


def test_lowstate_crc32_roundtrip_and_deploy_fsm_gating() -> None:
    bridge = DbiToImuBridge(channel=0)
    t0_ns = 1_000_000_000

    # 1) Feed healthy frame -> LowState CRC32 round-trip -> FSM enters POLICY
    raw_ok = _make_healthy_frame(seq=1, t_us=100_000, dt40=5, mask=0x01)
    text, states = bridge.feed_bytes(b"console\n" + raw_ok, host_rx_ns=t0_ns, publish_ns=t0_ns + 500_000)
    assert text == b"console\n"
    assert len(states) == 1
    imu_ok = states[0]
    assert imu_ok.valid == 1
    assert imu_ok.age_us == 700  # 200 us dt_us + 500 us host publish latency

    ls = LowState(tick=1, stamp_ns=t0_ns + 500_000, imu=imu_ok)
    ls.motor.q[:] = DEF
    ls.motor.mode[:] = 1
    ls_rt = LowState.from_bytes(ls.to_bytes())
    assert ls_rt.imu.valid == 1
    assert ls_rt.imu.age_us == 700
    assert np.allclose(ls_rt.imu.accel, [0.0, 0.0, STANDARD_GRAVITY], atol=1e-4)

    cfg = hold_config()
    cfg.observations = [ObsTermCfg("g", "projected_gravity")]
    cfg.fsm.imu_gate = True
    cfg.fsm.imu_max_age_s = 0.020
    pol = _ZeroPolicy()
    ctrl = DeployController(cfg, pol)

    ctrl.request(FsmState.MOVE_TO_DEFAULT, ls_rt, 0.0)
    ctrl.step(ls_rt, 2.0)
    assert ctrl.state == FsmState.HOLD
    assert ctrl.request(FsmState.POLICY, ls_rt, 2.0) is True
    ctrl.step(ls_rt, 2.0)
    assert ctrl.state == FsmState.POLICY
    assert pol.calls == 1

    # 2) Fault flags (SATURATED, SETTLING, UNKNOWN_WHO) force POLICY -> PASSIVE and refuse re-entry
    for idx, fault_flag in enumerate((DbiFlag.SATURATED, DbiFlag.SETTLING, DbiFlag.UNKNOWN_WHO), start=1):
        bad_flags = int(DbiFlag.PRESENT | DbiFlag.CONFIGURED | DbiFlag.FRESH | fault_flag)
        fr_bad = decode(encode(1 + idx, 100_000 + idx * 10_000, 0x3A, 0x01, 0, {0: (bad_flags, 5, 0, 0, 4096, 0, 0, 0)}))
        imu_bad = bridge.update_frame(
            fr_bad,
            host_rx_ns=t0_ns + idx * 10_000_000,
            publish_ns=t0_ns + idx * 10_000_000 + 500_000,
        )
        assert imu_bad.valid == 0
        ls_bad = LowState(tick=1 + idx, stamp_ns=t0_ns + idx * 20_000_000, imu=imu_bad)
        ls_bad.motor.q[:] = DEF
        ls_bad.motor.mode[:] = 1
        ls_bad_rt = LowState.from_bytes(ls_bad.to_bytes())
        if idx == 1:
            _, info = ctrl.step(ls_bad_rt, 2.0 + idx * 0.02)
            assert ctrl.state == FsmState.PASSIVE
            assert info.transition == "policy->passive(imu_invalid)"
        # Refuses POLICY entry while faulted
        assert ctrl.request(FsmState.POLICY, ls_bad_rt, 2.0 + idx * 0.02) is False


def test_importable_without_pyzmq() -> None:
    code = (
        "import sys; sys.modules['zmq'] = None; "
        "import dropbear_wbc.sdk.dbi_imu as m; "
        "assert m.crc16(b'123456789') == 0x29B1"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(sys.path)
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False, env=env)
    assert proc.returncode == 0, proc.stderr
