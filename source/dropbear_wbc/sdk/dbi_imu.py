"""Host DBI v1 binary IMU decoder, clock sync, and LowState.imu bridge (CONTRACTS section 6.4, item 133).

Wire format (little-endian, emitted by ``firmware_full_libs_neck.ino`` under ``imu stream on``)::

    0xDB 0x49  ver(u8=1)  len(u8=N) | seq(u16) t_us(u32) cfg(u8) mask(u8) dropped(u8)
    per set bit in mask (ascending channel 0..7):
        flags(u8) dt40(u8, 40 us units) ax ay az gx gy gz (6 x i16)
    | crc16(u16 LE, CRC-16/CCITT-FALSE over [ver .. payload end])

ASCII console text never contains ``0xDB``, so :class:`DbiDemux` splits a mixed UART byte stream into
``(text_bytes, frames)`` without losing console output.

Importable with only the Python standard library and numpy (no pyzmq or simulator dependency).
"""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum, IntFlag
import math
import struct

import numpy as np

from .types import IMU_AGE_UNKNOWN, IMUState

MAGIC = b"\xDB\x49"
VERSION = 1
FIXED_PAYLOAD_BYTES = 9  # seq(2) + t_us(4) + cfg(1) + mask(1) + dropped(1)
PER_CHANNEL_BYTES = 14   # flags(1) + dt40(1) + 6 * i16(12)
DT_UNIT_US = 40
STANDARD_GRAVITY = 9.80665
T_US_MOD = 1 << 32       # uint32 microsecond wrap (~71.5828 min)
_T_US_HALF = T_US_MOD >> 1
_F32 = np.float32
_F64 = np.float64
_DEG_TO_RAD = math.pi / 180.0

DEFAULT_MOUNT_ROTATION = np.eye(3, dtype=_F64)
DEFAULT_MOUNT_ROTATION.setflags(write=False)


class DbiFlag(IntFlag):
    """Per-channel status and fault bitmask in DBI v1 samples."""

    PRESENT = 0x01
    CONFIGURED = 0x02
    FRESH = 0x04
    UNKNOWN_WHO = 0x08
    SETTLING = 0x10
    SATURATED = 0x20
    VERIFY_FAIL = 0x40


REQUIRED_HEALTH_FLAGS = DbiFlag.PRESENT | DbiFlag.CONFIGURED | DbiFlag.FRESH
FAULT_FLAGS = DbiFlag.UNKNOWN_WHO | DbiFlag.SETTLING | DbiFlag.SATURATED | DbiFlag.VERIFY_FAIL


def _build_crc16_table() -> tuple[int, ...]:
    tbl: list[int] = []
    for byte in range(256):
        crc = byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if (crc & 0x8000) else (crc << 1) & 0xFFFF
        tbl.append(crc)
    return tuple(tbl)


_CRC16_TABLE = _build_crc16_table()


def crc16_ccitt_false(data: bytes | bytearray | memoryview) -> int:
    """CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF, no reflection, no final XOR).

    Check value: ``crc16_ccitt_false(b"123456789") == 0x29B1``.
    """
    crc = 0xFFFF
    tbl = _CRC16_TABLE
    for b in data:
        crc = ((crc << 8) & 0xFFFF) ^ tbl[((crc >> 8) ^ b) & 0xFF]
    return crc


crc16 = crc16_ccitt_false


def frame_bytes(channels: int) -> int:
    """Total wire size in bytes of a DBI v1 frame carrying ``channels`` IMU channels."""
    if not 0 <= channels <= 8:
        raise ValueError(f"channels must be in 0..8, got {channels}")
    return 4 + FIXED_PAYLOAD_BYTES + PER_CHANNEL_BYTES * channels + 2


def uart_budget(channels: int, hz: float, baud: int = 115200) -> tuple[int, float, float]:
    """Return ``(bytes_per_frame, bytes_per_sec, utilization_pct)`` for 8N1 UART."""
    if baud <= 0:
        raise ValueError(f"baud must be positive, got {baud}")
    nbytes = frame_bytes(channels)
    bps = nbytes * float(hz)
    pct = 100.0 * bps / (baud / 10.0)
    return nbytes, bps, pct


@dataclass(frozen=True)
class DbiSample:
    """One channel IMU sample decoded from a DBI v1 frame."""

    channel: int
    flags: DbiFlag
    dt_us: int
    accel_raw: tuple[int, int, int]
    gyro_raw: tuple[int, int, int]

    @property
    def accel(self) -> tuple[int, int, int]:
        """Alias for :attr:`accel_raw` (int16 counts)."""
        return self.accel_raw

    @property
    def gyro(self) -> tuple[int, int, int]:
        """Alias for :attr:`gyro_raw` (int16 counts)."""
        return self.gyro_raw

    @property
    def fresh(self) -> bool:
        """True when FRESH is set and SETTLING is clear."""
        return bool(self.flags & DbiFlag.FRESH) and not bool(self.flags & DbiFlag.SETTLING)

    @property
    def healthy(self) -> bool:
        """Fail-closed health predicate: PRESENT|CONFIGURED|FRESH set and no fault bit set."""
        return (self.flags & REQUIRED_HEALTH_FLAGS) == REQUIRED_HEALTH_FLAGS and (self.flags & FAULT_FLAGS) == 0


@dataclass
class DbiFrame:
    """Decoded DBI v1 frame."""

    seq: int
    t_us: int
    gyro_fs_sel: int
    accel_afs_sel: int
    dlpf_cfg: int
    mask: int
    dropped: int
    samples: list[DbiSample] = field(default_factory=list)

    @property
    def cfg(self) -> int:
        """Packed ``cfg`` byte: bits [1:0]=gyro_fs_sel, [3:2]=accel_afs_sel, [6:4]=dlpf_cfg."""
        return (self.gyro_fs_sel & 0x03) | ((self.accel_afs_sel & 0x03) << 2) | ((self.dlpf_cfg & 0x07) << 4)

    @property
    def gyro_lsb_per_dps(self) -> float:
        """MPU-6050/9250 gyro sensitivity [LSB / (deg/s)]."""
        return 131.0 / (1 << self.gyro_fs_sel)

    @property
    def accel_lsb_per_g(self) -> float:
        """MPU-6050/9250 accelerometer sensitivity [LSB / g]."""
        return 16384.0 / (1 << self.accel_afs_sel)

    def sample_by_channel(self, channel: int) -> DbiSample | None:
        """Return the :class:`DbiSample` for ``channel``, or ``None`` if absent."""
        for s in self.samples:
            if s.channel == channel:
                return s
        return None

    def sample_to_si(self, sample: DbiSample, g: float = STANDARD_GRAVITY) -> tuple[np.ndarray, np.ndarray]:
        """Convert one sample from raw int16 counts to ``(accel [m/s^2], gyro [rad/s])`` in sensor axes."""
        a_scale = float(g) / self.accel_lsb_per_g
        w_scale = _DEG_TO_RAD / self.gyro_lsb_per_dps
        accel = np.array(sample.accel_raw, dtype=_F64) * a_scale
        gyro = np.array(sample.gyro_raw, dtype=_F64) * w_scale
        return accel, gyro


def encode(
    seq: int,
    t_us: int,
    cfg: int,
    mask: int,
    dropped: int,
    samples: Mapping[int, Sequence[int] | DbiSample],
) -> bytes:
    """Encode a DBI v1 frame.

    ``samples`` maps each set channel bit in ``mask`` (0..7) to either an 8-tuple
    ``(flags, dt40, ax, ay, az, gx, gy, gz)`` or a :class:`DbiSample`.
    """
    if not 0 <= mask <= 0xFF:
        raise ValueError(f"mask must be uint8, got {mask}")
    if not 0 <= cfg <= 0xFF:
        raise ValueError(f"cfg must be uint8, got {cfg}")
    if not 0 <= dropped <= 0xFF:
        raise ValueError(f"dropped must be uint8, got {dropped}")
    chans = [c for c in range(8) if (mask >> c) & 1]
    body = bytearray(struct.pack("<HIBBB", seq & 0xFFFF, t_us & 0xFFFFFFFF, cfg, mask, dropped))
    for c in chans:
        entry = samples[c]
        if isinstance(entry, DbiSample):
            dt40 = min(255, max(0, int(round(entry.dt_us / DT_UNIT_US))))
            vals = (int(entry.flags), dt40, *entry.accel_raw, *entry.gyro_raw)
        else:
            if len(entry) != 8:
                raise ValueError(f"channel {c}: expected 8 sample values, got {len(entry)}")
            vals = tuple(int(v) for v in entry)
        body += struct.pack("<BB6h", *vals)
    head = bytes((VERSION, len(body)))
    crc = crc16_ccitt_false(head + body)
    return MAGIC + head + bytes(body) + struct.pack("<H", crc)


def decode(buf: bytes | bytearray | memoryview) -> DbiFrame:
    """Decode and CRC-verify one DBI v1 frame; raises :class:`ValueError` on any framing or CRC fault."""
    raw = memoryview(buf)
    if len(raw) < 4 + FIXED_PAYLOAD_BYTES + 2:
        raise ValueError(f"frame too short: {len(raw)} bytes")
    if raw[:2].tobytes() != MAGIC:
        raise ValueError(f"bad magic: {raw[:2].tobytes()!r}")
    if raw[2] != VERSION:
        raise ValueError(f"unsupported version: {raw[2]}")
    payload_len = int(raw[3])
    expected_total = 4 + payload_len + 2
    if len(raw) != expected_total:
        raise ValueError(f"bad length: got {len(raw)}, expected {expected_total}")
    got_crc = struct.unpack_from("<H", raw, 4 + payload_len)[0]
    calc_crc = crc16_ccitt_false(raw[2 : 4 + payload_len])
    if got_crc != calc_crc:
        raise ValueError(f"bad crc: got 0x{got_crc:04X}, expected 0x{calc_crc:04X}")

    seq, t_us, cfg, mask, dropped = struct.unpack_from("<HIBBB", raw, 4)
    chans = [c for c in range(8) if (mask >> c) & 1]
    expected_payload = FIXED_PAYLOAD_BYTES + PER_CHANNEL_BYTES * len(chans)
    if payload_len != expected_payload:
        raise ValueError(f"len/mask mismatch: payload_len={payload_len}, mask=0x{mask:02X} expects {expected_payload}")

    frame = DbiFrame(
        seq=seq,
        t_us=t_us,
        gyro_fs_sel=cfg & 0x03,
        accel_afs_sel=(cfg >> 2) & 0x03,
        dlpf_cfg=(cfg >> 4) & 0x07,
        mask=mask,
        dropped=dropped,
    )
    off = 4 + FIXED_PAYLOAD_BYTES
    for c in chans:
        flags, dt40, ax, ay, az, gx, gy, gz = struct.unpack_from("<BB6h", raw, off)
        frame.samples.append(DbiSample(c, DbiFlag(flags), dt40 * DT_UNIT_US, (ax, ay, az), (gx, gy, gz)))
        off += PER_CHANNEL_BYTES
    return frame


class DbiDemux:
    """Streaming demultiplexer splitting mixed ASCII/DBI UART bytes into ``(text_bytes, frames)``.

    Resyncs cleanly on stray ``0xDB`` bytes, bad headers, or corrupted frames without discarding ASCII text.
    """

    def __init__(self, stride: int | None = None) -> None:
        self.buf = bytearray()
        self.crc_errors: int = 0
        self.seq_gaps: int = 0
        self.stride: int | None = stride
        self.dropped: int = 0
        self.frames_decoded: int = 0
        self._last_seq: int | None = None

    def feed(self, data: bytes | bytearray | memoryview) -> tuple[bytes, list[DbiFrame]]:
        """Append ``data`` to the internal buffer and return ``(ascii_text, decoded_frames)``."""
        self.buf += data
        text = bytearray()
        frames: list[DbiFrame] = []
        while True:
            idx = self.buf.find(0xDB)
            if idx < 0:
                text += self.buf
                self.buf.clear()
                break
            if idx > 0:
                text += self.buf[:idx]
                del self.buf[:idx]
            if len(self.buf) < 4:
                break
            plen = self.buf[3]
            if (
                self.buf[1] != 0x49
                or self.buf[2] != VERSION
                or plen < FIXED_PAYLOAD_BYTES
                or (plen - FIXED_PAYLOAD_BYTES) % PER_CHANNEL_BYTES != 0
                or (plen - FIXED_PAYLOAD_BYTES) // PER_CHANNEL_BYTES > 8
            ):
                # 0xDB is never valid 7-bit ASCII; drop just the leading byte and keep scanning.
                del self.buf[:1]
                continue
            need = 4 + plen + 2
            if len(self.buf) < need:
                break
            cand = bytes(self.buf[:need])
            try:
                frame = decode(cand)
            except ValueError:
                self.crc_errors += 1
                del self.buf[:1]
                continue
            del self.buf[:need]
            if self._last_seq is not None:
                delta = (frame.seq - self._last_seq) & 0xFFFF
                if self.stride is None and delta > 0:
                    self.stride = delta
                elif self.stride is not None and delta != self.stride:
                    self.seq_gaps += 1
            self._last_seq = frame.seq
            self.dropped += frame.dropped
            self.frames_decoded += 1
            frames.append(frame)
        return bytes(text), frames


def strip_dbi_frames(data: bytes | bytearray | memoryview) -> bytes:
    """Strip all complete DBI v1 frames from ``data`` and return only the remaining console text bytes."""
    demux = DbiDemux()
    text, _ = demux.feed(data)
    return text


def unwrap_u32_diff(new: int, old: int) -> int:
    """Signed shortest difference ``new - old`` modulo ``2**32`` in ``[-2**31, 2**31 - 1]``."""
    return ((int(new) - int(old) + _T_US_HALF) % T_US_MOD) - _T_US_HALF


class McuClockSync:
    """Unwraps uint32 MCU ``t_us`` timestamps and tracks MCU-to-host clock offset + crystal drift.

    UART/USB-serial reception suffers from asymmetric positive OS scheduling jitter (occasional 1-8 ms
    spikes). A lower-envelope tracker over short time buckets keeps the minimum-delay observation in
    each bucket, fits the linear drift across recent buckets, and anchors the intercept to the lowest
    residual so positive RX jitter does not bias the mapped host timestamp.
    """

    def __init__(
        self,
        *,
        bucket_s: float = 0.5,
        window_buckets: int = 30,
        max_drift_ppm: float = 500.0,
        wire_delay_us: float = 0.0,
        max_negative_jitter_us: int = 2000,
    ) -> None:
        if bucket_s <= 0.0:
            raise ValueError(f"bucket_s must be positive, got {bucket_s}")
        if window_buckets < 2:
            raise ValueError(f"window_buckets must be >= 2, got {window_buckets}")
        if max_drift_ppm < 0.0:
            raise ValueError(f"max_drift_ppm must be non-negative, got {max_drift_ppm}")
        self._bucket_us = int(round(bucket_s * 1e6))
        self._window_buckets = int(window_buckets)
        self._max_drift = float(max_drift_ppm) * 1e-6
        self._wire_delay_ns = float(wire_delay_us) * 1000.0
        self._max_neg_jitter_ns = int(max_negative_jitter_us) * 1000

        self._last_wire_us: int | None = None
        self._unwrapped_us: int = 0
        self._t_ref_us: int = 0
        self._offset_ns: float = 0.0
        self._drift: float = 0.0
        self._synced: bool = False
        self._wraps: int = 0
        self._resets: int = 0

        # Each bucket stores (bucket_id, t_mcu_us, adj_host_ns) of its minimum-delay sample.
        self._buckets: deque[tuple[int, int, float]] = deque(maxlen=self._window_buckets)

    @property
    def synced(self) -> bool:
        """True once at least one valid timestamp pair has anchored the clock model."""
        return self._synced

    @property
    def unwrapped_us(self) -> int:
        """Most recent unwrapped monotonic MCU timestamp [us]."""
        return self._unwrapped_us

    @property
    def drift_ppm(self) -> float:
        """Estimated MCU-vs-host clock drift in parts per million (positive => MCU runs slow vs host)."""
        return self._drift * 1e6

    @property
    def wraps(self) -> int:
        """Number of uint32 wraparounds observed."""
        return self._wraps

    @property
    def resets(self) -> int:
        """Number of backwards timestamp jumps (e.g. MCU reboot) that forced resync."""
        return self._resets

    def reset(self) -> None:
        """Clear all state; subsequent :meth:`sample_age_us` calls fail closed until next :meth:`update`."""
        self._last_wire_us = None
        self._unwrapped_us = 0
        self._t_ref_us = 0
        self._offset_ns = 0.0
        self._drift = 0.0
        self._synced = False
        self._buckets.clear()

    def _reanchor(self, t_mcu_us: int, adj_host_ns: float) -> None:
        self._t_ref_us = t_mcu_us
        self._offset_ns = adj_host_ns
        self._drift = 0.0
        self._buckets.clear()
        bucket_id = t_mcu_us // self._bucket_us
        self._buckets.append((bucket_id, t_mcu_us, adj_host_ns))
        self._synced = True

    def _refit(self) -> None:
        n = len(self._buckets)
        if n < 2:
            return
        t0 = self._buckets[0][1]
        xs = np.array([(b[1] - t0) * 1000.0 for b in self._buckets], dtype=_F64)
        ys = np.array([b[2] for b in self._buckets], dtype=_F64)
        span_ns = xs[-1] - xs[0]
        if span_ns < 0.25e9:
            return
        # Residual relative to nominal 1:1 clock: r_i = y_i - x_i = a + drift * x_i
        rs = ys - xs
        x_mean = float(xs.mean())
        r_mean = float(rs.mean())
        dx = xs - x_mean
        denom = float(np.dot(dx, dx))
        if denom <= 0.0:
            return
        slope = float(np.dot(dx, rs - r_mean) / denom)
        slope = max(-self._max_drift, min(self._max_drift, slope))
        # Anchor intercept to the lower envelope of bucket minima so residual positive jitter is removed.
        intercepts = rs - slope * xs
        self._t_ref_us = t0
        self._drift = slope
        self._offset_ns = float(np.min(intercepts))

    def update(self, t_us: int, host_rx_ns: int) -> int:
        """Ingest one frame ``(t_us, host_rx_ns)`` and return the unwrapped monotonic MCU time [us]."""
        wire = int(t_us) & 0xFFFFFFFF
        adj_host_ns = float(host_rx_ns) - self._wire_delay_ns

        if self._last_wire_us is None:
            self._last_wire_us = wire
            self._unwrapped_us = wire
            self._reanchor(self._unwrapped_us, adj_host_ns)
            return self._unwrapped_us

        dt = unwrap_u32_diff(wire, self._last_wire_us)
        if dt < 0:
            # Backwards jump (MCU reboot or severe clock discontinuity): re-anchor cleanly.
            self._resets += 1
            self._last_wire_us = wire
            self._unwrapped_us = wire
            self._reanchor(self._unwrapped_us, adj_host_ns)
            return self._unwrapped_us

        if wire < self._last_wire_us and dt > 0:
            self._wraps += 1

        self._last_wire_us = wire
        self._unwrapped_us += dt
        t_mcu = self._unwrapped_us

        pred_ns = self._offset_ns + (1.0 + self._drift) * (t_mcu - self._t_ref_us) * 1000.0
        err_ns = adj_host_ns - pred_ns

        # Immediate lower-envelope snap when a sample arrives with strictly less delay than predicted.
        if err_ns < 0.0:
            self._offset_ns += err_ns

        # Update per-bucket minimum-delay anchor.
        bucket_id = t_mcu // self._bucket_us
        if self._buckets and self._buckets[-1][0] == bucket_id:
            _, prev_t, prev_h = self._buckets[-1]
            prev_pred = self._offset_ns + (1.0 + self._drift) * (prev_t - self._t_ref_us) * 1000.0
            cur_pred = self._offset_ns + (1.0 + self._drift) * (t_mcu - self._t_ref_us) * 1000.0
            if (adj_host_ns - cur_pred) < (prev_h - prev_pred):
                self._buckets[-1] = (bucket_id, t_mcu, adj_host_ns)
        else:
            self._refit()
            self._buckets.append((bucket_id, t_mcu, adj_host_ns))

        return t_mcu

    def mcu_to_host_ns(self, t_mcu_us: int) -> int:
        """Map an unwrapped MCU timestamp [us] to host ``perf_counter_ns``."""
        if not self._synced:
            raise RuntimeError("McuClockSync is not synced")
        return int(round(self._offset_ns + (1.0 + self._drift) * (t_mcu_us - self._t_ref_us) * 1000.0))

    def sample_age_us(self, t_mcu_us: int, dt_us: int, publish_ns: int) -> int:
        """Compute ``age_us = (publish_ns - sample_host_ns) // 1000`` for ``t_sample = t_mcu_us - dt_us``.

        Fails closed to :data:`IMU_AGE_UNKNOWN` when unsynced, when ``dt_us < 0``, when the computed age
        is implausibly negative (beyond ``max_negative_jitter_us``), or when it exceeds uint32 range.
        """
        if not self._synced or dt_us < 0:
            return IMU_AGE_UNKNOWN
        sample_host_ns = self.mcu_to_host_ns(t_mcu_us - int(dt_us))
        delta_ns = int(publish_ns) - sample_host_ns
        if delta_ns < -self._max_neg_jitter_ns:
            return IMU_AGE_UNKNOWN
        if delta_ns < 0:
            return 0
        age_us = delta_ns // 1000
        if age_us >= IMU_AGE_UNKNOWN:
            return IMU_AGE_UNKNOWN
        return int(age_us)


def validate_mount_rotation(
    R: np.ndarray | Sequence[Sequence[float]],
    *,
    atol: float = 1e-5,
) -> np.ndarray:
    """Validate a 3x3 proper right-handed rotation matrix ``R_body_from_sensor`` in SO(3).

    Rejects non-3x3 shapes, non-finite values, non-orthogonal matrices (``||R^T R - I||_F >= atol``),
    and reflections or scaling (``|det(R) - 1| >= atol``).
    """
    mat = np.asarray(R, dtype=_F64)
    if mat.shape != (3, 3):
        raise ValueError(f"mount rotation must have shape (3, 3), got {mat.shape}")
    if not np.all(np.isfinite(mat)):
        raise ValueError("mount rotation contains non-finite values")
    ortho_err = float(np.linalg.norm(mat.T @ mat - np.eye(3, dtype=_F64)))
    if ortho_err >= atol:
        raise ValueError(f"mount rotation is not orthogonal: ||R^T R - I||_F = {ortho_err:.3e} >= {atol:.1e}")
    det = float(np.linalg.det(mat))
    if abs(det - 1.0) >= atol:
        raise ValueError(f"mount rotation must be proper right-handed SO(3) with det=+1, got det={det:.6f}")
    return mat.copy()


_AXIS_VECTORS: dict[str, tuple[float, float, float]] = {
    "+x": (1.0, 0.0, 0.0),
    "x": (1.0, 0.0, 0.0),
    "-x": (-1.0, 0.0, 0.0),
    "+y": (0.0, 1.0, 0.0),
    "y": (0.0, 1.0, 0.0),
    "-y": (0.0, -1.0, 0.0),
    "+z": (0.0, 0.0, 1.0),
    "z": (0.0, 0.0, 1.0),
    "-z": (0.0, 0.0, -1.0),
}


def mount_rotation_from_axes(body_x: str, body_y: str, body_z: str) -> np.ndarray:
    """Build ``R_body_from_sensor`` from signed sensor-axis names aligned with body ``(+x, +y, +z)``.

    Example: if sensor ``+z`` points along body ``+x``, sensor ``+y`` along body ``+y``, and sensor
    ``-x`` along body ``+z``, call ``mount_rotation_from_axes("+z", "+y", "-x")``.
    Validates right-handedness via :func:`validate_mount_rotation`.
    """
    rows = []
    for label in (body_x, body_y, body_z):
        key = label.strip().lower()
        if key not in _AXIS_VECTORS:
            raise ValueError(f"invalid axis spec {label!r}; expected one of +x/-x/+y/-y/+z/-z")
        rows.append(_AXIS_VECTORS[key])
    return validate_mount_rotation(np.array(rows, dtype=_F64))


def _quat_to_rpy(q: np.ndarray) -> np.ndarray:
    w, x, y, z = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sinp)
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return np.array([roll, pitch, yaw], dtype=_F32)


def _qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = (float(a[0]), float(a[1]), float(a[2]), float(a[3]))
    w2, x2, y2, z2 = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=_F64,
    )


def _quat_to_rot(q: np.ndarray) -> np.ndarray:
    w, x, y, z = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=_F64,
    )


def lever_arm_accel(
    gyro_b: np.ndarray | Sequence[float],
    ang_accel_b: np.ndarray | Sequence[float],
    lever_arm_b: np.ndarray | Sequence[float],
) -> np.ndarray:
    """Rigid-body accelerometer lever-arm term ``alpha x r + w x (w x r)`` in body frame [m/s^2]."""
    w = np.asarray(gyro_b, dtype=_F64).reshape(3)
    alpha = np.asarray(ang_accel_b, dtype=_F64).reshape(3)
    r = np.asarray(lever_arm_b, dtype=_F64).reshape(3)
    return np.cross(alpha, r) + np.cross(w, np.cross(w, r))


def validate_lever_arm(
    lever_arm_m: np.ndarray | Sequence[float],
    *,
    max_norm_m: float = 1.0,
) -> np.ndarray:
    """Validate a body-frame IMU lever-arm vector ``r = p_imu - p_com`` [m].

    Rejects non-3-element shapes, non-finite values, or norms exceeding ``max_norm_m``.
    """
    if not math.isfinite(max_norm_m) or max_norm_m < 0.0:
        raise ValueError(f"max_norm_m must be finite and >= 0, got {max_norm_m}")
    vec = np.asarray(lever_arm_m, dtype=_F64)
    if vec.shape != (3,):
        raise ValueError(f"lever_arm_m must have shape (3,), got {vec.shape}")
    if not np.all(np.isfinite(vec)):
        raise ValueError("lever_arm_m contains non-finite values")
    norm = float(np.linalg.norm(vec))
    if norm > max_norm_m:
        raise ValueError(f"||lever_arm_m|| = {norm:.4f} m exceeds max_norm_m = {max_norm_m:.4f} m")
    return vec.copy()


class LeverArmCompensator:
    """Full rigid-body accelerometer lever-arm compensator ``a_com = a_b - (alpha x r + w x (w x r))``.

    Differentiates body-frame angular velocity ``gyro_b`` with a 1st-order low-pass filter on
    ``alpha_b`` (cutoff ``alpha_lpf_hz``). Resets angular-acceleration state cleanly on non-positive
    or large time gaps (``dt_s <= 0`` or ``dt_s > max_dt_s``) so UART stalls never inject ``alpha`` spikes.
    """

    def __init__(
        self,
        lever_arm_m: np.ndarray | Sequence[float] = (0.0, 0.0, 0.0),
        *,
        alpha_lpf_hz: float = 15.0,
        max_dt_s: float = 0.1,
    ) -> None:
        self.lever_arm_m = validate_lever_arm(lever_arm_m)
        if not math.isfinite(alpha_lpf_hz) or alpha_lpf_hz < 0.0:
            raise ValueError(f"alpha_lpf_hz must be finite and >= 0, got {alpha_lpf_hz}")
        if not math.isfinite(max_dt_s) or max_dt_s <= 0.0:
            raise ValueError(f"max_dt_s must be finite and > 0, got {max_dt_s}")
        self.alpha_lpf_hz = float(alpha_lpf_hz)
        self.max_dt_s = float(max_dt_s)
        self._prev_gyro_b: np.ndarray | None = None
        self._alpha_b: np.ndarray = np.zeros(3, dtype=_F64)

    def reset(self) -> None:
        """Clear previous gyro sample and filtered angular acceleration."""
        self._prev_gyro_b = None
        self._alpha_b = np.zeros(3, dtype=_F64)

    def compensate(
        self,
        accel_b: np.ndarray | Sequence[float],
        gyro_b: np.ndarray | Sequence[float],
        dt_s: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(accel_com_b, lever_term_b, alpha_b)`` in body frame [m/s^2, m/s^2, rad/s^2]."""
        a = np.asarray(accel_b, dtype=_F64).reshape(3)
        w = np.asarray(gyro_b, dtype=_F64).reshape(3)
        dt = float(dt_s)
        if not math.isfinite(dt) or dt <= 0.0 or dt > self.max_dt_s or self._prev_gyro_b is None:
            self._alpha_b = np.zeros(3, dtype=_F64)
        else:
            alpha_raw = (w - self._prev_gyro_b) / dt
            if self.alpha_lpf_hz > 0.0:
                tau = 1.0 / (2.0 * math.pi * self.alpha_lpf_hz)
                coeff = dt / (tau + dt)
                self._alpha_b = self._alpha_b + coeff * (alpha_raw - self._alpha_b)
            else:
                self._alpha_b = alpha_raw
        self._prev_gyro_b = w.copy()
        lever = lever_arm_accel(w, self._alpha_b, self.lever_arm_m)
        accel_com = a - lever
        return accel_com, lever, self._alpha_b.copy()


class MahonyImuFusion:
    """6-axis Mahony complementary filter with SO(3) mount rotation and full lever-arm compensation.

    Defaults match notes/38 (``kp=1.0``, ``ki=0.02``, ``accel_gate_g=0.30``). Raw sensor axes are
    rotated into the body frame by ``mount_rotation`` (``R_bs``) BEFORE fusion when
    ``already_body_frame=False``, and full lever-arm compensation (``alpha x r + w x (w x r)``) is
    subtracted BEFORE evaluating the linear accel gate.
    """

    def __init__(
        self,
        *,
        kp: float = 1.0,
        ki: float = 0.02,
        accel_gate_g: float = 0.30,
        g: float = STANDARD_GRAVITY,
        mount_rotation: np.ndarray | Sequence[Sequence[float]] | None = None,
        lever_arm_m: np.ndarray | Sequence[float] = (0.0, 0.0, 0.0),
        alpha_lpf_hz: float = 15.0,
        max_dt_s: float = 0.1,
        bias_limit_rad_s: float = math.radians(5.0),
        anti_windup_rad: float = math.radians(10.0),
    ) -> None:
        if not math.isfinite(kp) or kp < 0.0:
            raise ValueError(f"kp must be finite and >= 0, got {kp}")
        if not math.isfinite(ki) or ki < 0.0:
            raise ValueError(f"ki must be finite and >= 0, got {ki}")
        if math.isnan(accel_gate_g) or accel_gate_g <= 0.0:
            raise ValueError(f"accel_gate_g must be > 0 (or inf for ungated), got {accel_gate_g}")
        if not math.isfinite(g) or g <= 0.0:
            raise ValueError(f"g must be finite and > 0, got {g}")
        if not math.isfinite(bias_limit_rad_s) or bias_limit_rad_s < 0.0:
            raise ValueError(f"bias_limit_rad_s must be finite and >= 0, got {bias_limit_rad_s}")
        if not math.isfinite(anti_windup_rad) or anti_windup_rad < 0.0:
            raise ValueError(f"anti_windup_rad must be finite and >= 0, got {anti_windup_rad}")
        self.kp = float(kp)
        self.ki = float(ki)
        self.accel_gate_g = float(accel_gate_g)
        self.g = float(g)
        self.mount_rotation = (
            DEFAULT_MOUNT_ROTATION.copy()
            if mount_rotation is None
            else validate_mount_rotation(mount_rotation)
        )
        self.lever_arm_m = validate_lever_arm(lever_arm_m)
        self.max_dt_s = float(max_dt_s)
        self.bias_limit_rad_s = float(bias_limit_rad_s)
        self.anti_windup_rad = float(anti_windup_rad)
        self.compensator = LeverArmCompensator(
            self.lever_arm_m,
            alpha_lpf_hz=alpha_lpf_hz,
            max_dt_s=self.max_dt_s,
        )
        self._q: np.ndarray = np.array([1.0, 0.0, 0.0, 0.0], dtype=_F64)
        self._bias: np.ndarray = np.zeros(3, dtype=_F64)
        self._gate_weight: float = 0.0
        self._steps: int = 0
        self._gate_pass_steps: int = 0

    def reset(
        self,
        quat_wxyz: np.ndarray | Sequence[float] | None = None,
        gyro_bias: np.ndarray | Sequence[float] | None = None,
    ) -> None:
        """Reset orientation, gyro bias estimate, gate statistics, and lever-arm compensator."""
        if quat_wxyz is None:
            self._q = np.array([1.0, 0.0, 0.0, 0.0], dtype=_F64)
        else:
            q = np.asarray(quat_wxyz, dtype=_F64).reshape(4)
            n = float(np.linalg.norm(q))
            if not np.all(np.isfinite(q)) or n <= 0.0:
                raise ValueError("quat_wxyz must be finite with positive norm")
            self._q = q / n
        if gyro_bias is None:
            self._bias = np.zeros(3, dtype=_F64)
        else:
            b = np.asarray(gyro_bias, dtype=_F64).reshape(3)
            if not np.all(np.isfinite(b)):
                raise ValueError("gyro_bias must be finite")
            self._bias = np.clip(b, -self.bias_limit_rad_s, self.bias_limit_rad_s)
        self._gate_weight = 0.0
        self._steps = 0
        self._gate_pass_steps = 0
        self.compensator.reset()

    @property
    def quat_wxyz(self) -> np.ndarray:
        return self._q.copy()

    @property
    def rpy(self) -> np.ndarray:
        return _quat_to_rpy(self._q)

    @property
    def gyro_bias(self) -> np.ndarray:
        return self._bias.copy()

    @property
    def gate_weight(self) -> float:
        return self._gate_weight

    @property
    def gate_pass_rate(self) -> float:
        return self._gate_pass_steps / self._steps if self._steps > 0 else 0.0

    def update(
        self,
        accel: np.ndarray | Sequence[float],
        gyro: np.ndarray | Sequence[float],
        dt_s: float,
        *,
        already_body_frame: bool = False,
    ) -> np.ndarray:
        """Advance the filter by one sample and return the updated body ``quat_wxyz``."""
        a_in = np.asarray(accel, dtype=_F64).reshape(3)
        w_in = np.asarray(gyro, dtype=_F64).reshape(3)
        if already_body_frame:
            a_b = a_in
            w_b = w_in
        else:
            a_b = self.mount_rotation @ a_in
            w_b = self.mount_rotation @ w_in

        dt = float(dt_s)
        a_com, _, _ = self.compensator.compensate(a_b, w_b, dt)
        a_norm = float(np.linalg.norm(a_com))
        if a_norm > 1e-6:
            if math.isinf(self.accel_gate_g):
                weight = 1.0
            else:
                weight = max(0.0, 1.0 - abs(a_norm - self.g) / (self.accel_gate_g * self.g))
        else:
            weight = 0.0

        self._gate_weight = weight
        self._steps += 1
        if weight > 0.0:
            self._gate_pass_steps += 1

        if weight > 0.0:
            v_est = _quat_to_rot(self._q).T @ np.array([0.0, 0.0, 1.0], dtype=_F64)
            e = np.cross(a_com / a_norm, v_est)
        else:
            e = np.zeros(3, dtype=_F64)

        if math.isfinite(dt) and 0.0 < dt <= self.max_dt_s:
            e_norm = float(np.linalg.norm(e))
            if weight > 0.0 and self.ki > 0.0 and e_norm <= math.sin(self.anti_windup_rad):
                self._bias = np.clip(
                    self._bias - self.ki * weight * e * dt,
                    -self.bias_limit_rad_s,
                    self.bias_limit_rad_s,
                )
            w_corr = w_b - self._bias + self.kp * weight * e
            dtheta = w_corr * dt
            ang = float(np.linalg.norm(dtheta))
            if ang > 1e-12:
                dq = np.concatenate([[math.cos(0.5 * ang)], math.sin(0.5 * ang) * (dtheta / ang)])
            else:
                dq = np.array([1.0, 0.5 * dtheta[0], 0.5 * dtheta[1], 0.5 * dtheta[2]], dtype=_F64)
            self._q = _qmul(self._q, dq)
            self._q = self._q / float(np.linalg.norm(self._q))
            if self._q[0] < 0.0:
                self._q = -self._q

        return self._q.copy()


def sample_to_imu_state(
    frame: DbiFrame,
    channel: int = 0,
    *,
    age_us: int = IMU_AGE_UNKNOWN,
    mount_rotation: np.ndarray | Sequence[Sequence[float]] | None = None,
    quat_wxyz: np.ndarray | Sequence[float] | None = None,
    rpy: np.ndarray | Sequence[float] | None = None,
    max_age_us: int | None = None,
    g: float = STANDARD_GRAVITY,
) -> IMUState:
    """Map one channel of a decoded :class:`DbiFrame` to an :class:`IMUState` with fail-closed health gating.

    ``valid = 1`` ONLY when:
      1. ``channel`` is present in ``frame``,
      2. ``PRESENT | CONFIGURED | FRESH`` are all set and none of
         ``UNKNOWN_WHO | SETTLING | SATURATED | VERIFY_FAIL`` are set,
      3. ``0 <= age_us < IMU_AGE_UNKNOWN`` (and ``age_us <= max_age_us`` when ``max_age_us`` is set),
      4. all rotated SI measurements and orientation fields are finite.
    """
    R = DEFAULT_MOUNT_ROTATION if mount_rotation is None else validate_mount_rotation(mount_rotation)
    sample = frame.sample_by_channel(channel)
    if sample is None:
        return IMUState(valid=0, age_us=IMU_AGE_UNKNOWN)

    accel_s, gyro_s = frame.sample_to_si(sample, g=g)
    accel_b = (R @ accel_s).astype(_F32)
    gyro_b = (R @ gyro_s).astype(_F32)

    if quat_wxyz is None:
        q = np.array([1.0, 0.0, 0.0, 0.0], dtype=_F32)
        euler = np.zeros(3, dtype=_F32) if rpy is None else np.asarray(rpy, dtype=_F32).reshape(3)
    else:
        q64 = np.asarray(quat_wxyz, dtype=_F64).reshape(4)
        norm = float(np.linalg.norm(q64))
        if not np.all(np.isfinite(q64)) or norm <= 0.0:
            return IMUState(accel=accel_b, gyro=gyro_b, valid=0, age_us=IMU_AGE_UNKNOWN)
        q = (q64 / norm).astype(_F32)
        euler = _quat_to_rpy(q) if rpy is None else np.asarray(rpy, dtype=_F32).reshape(3)

    age_int = int(age_us)
    age_ok = 0 <= age_int < IMU_AGE_UNKNOWN and (max_age_us is None or age_int <= int(max_age_us))
    finite_ok = bool(
        np.all(np.isfinite(accel_b))
        and np.all(np.isfinite(gyro_b))
        and np.all(np.isfinite(q))
        and np.all(np.isfinite(euler))
    )
    is_valid = 1 if (sample.healthy and age_ok and finite_ok) else 0
    out_age = age_int if (0 <= age_int < IMU_AGE_UNKNOWN) else IMU_AGE_UNKNOWN

    state = IMUState(
        quat_wxyz=q,
        gyro=gyro_b,
        accel=accel_b,
        rpy=euler,
        valid=is_valid,
        age_us=out_age,
    )
    state.validate()
    return state


class DbiToImuBridge:
    """End-to-end host bridge: UART bytes -> :class:`DbiDemux` -> :class:`McuClockSync` -> :class:`IMUState`."""

    def __init__(
        self,
        *,
        channel: int = 0,
        mount_rotation: np.ndarray | Sequence[Sequence[float]] | None = None,
        stride: int | None = None,
        max_age_us: int | None = None,
        wire_delay_us: float = 0.0,
        clock_sync: McuClockSync | None = None,
        g: float = STANDARD_GRAVITY,
    ) -> None:
        if not 0 <= channel <= 7:
            raise ValueError(f"channel must be in 0..7, got {channel}")
        self.channel = int(channel)
        self.mount_rotation = (
            DEFAULT_MOUNT_ROTATION.copy() if mount_rotation is None else validate_mount_rotation(mount_rotation)
        )
        self.max_age_us = max_age_us
        self.g = float(g)
        self.demux = DbiDemux(stride=stride)
        self.clock_sync = clock_sync if clock_sync is not None else McuClockSync(wire_delay_us=wire_delay_us)
        self.last_frame: DbiFrame | None = None
        self.last_state: IMUState = IMUState(valid=0, age_us=IMU_AGE_UNKNOWN)

    def update_frame(
        self,
        frame: DbiFrame,
        host_rx_ns: int,
        publish_ns: int | None = None,
        *,
        quat_wxyz: np.ndarray | Sequence[float] | None = None,
        rpy: np.ndarray | Sequence[float] | None = None,
    ) -> IMUState:
        """Update clock sync with ``frame`` received at ``host_rx_ns`` and produce an :class:`IMUState`."""
        pub_ns = host_rx_ns if publish_ns is None else int(publish_ns)
        t_mcu_us = self.clock_sync.update(frame.t_us, host_rx_ns)
        sample = frame.sample_by_channel(self.channel)
        if sample is None:
            age_us = IMU_AGE_UNKNOWN
        else:
            age_us = self.clock_sync.sample_age_us(t_mcu_us, sample.dt_us, pub_ns)
        state = sample_to_imu_state(
            frame,
            channel=self.channel,
            age_us=age_us,
            mount_rotation=self.mount_rotation,
            quat_wxyz=quat_wxyz,
            rpy=rpy,
            max_age_us=self.max_age_us,
            g=self.g,
        )
        self.last_frame = frame
        self.last_state = state
        return state

    def feed_bytes(
        self,
        data: bytes | bytearray | memoryview,
        host_rx_ns: int,
        publish_ns: int | None = None,
    ) -> tuple[bytes, list[IMUState]]:
        """Feed raw UART bytes and return ``(console_text_bytes, imu_states)``."""
        text, frames = self.demux.feed(data)
        states = [self.update_frame(fr, host_rx_ns, publish_ns) for fr in frames]
        return text, states


class ImuAgeSource(str, Enum):
    """Provenance of ``LowState.imu.age_us`` emitted by :class:`HalImuDecoder` (item 148)."""

    CLOCK_MAP = "clock_map"
    ARRIVAL_LOWER_BOUND = "arrival_lower_bound"
    UNKNOWN = "unknown"


def _health_fault_reason(flags: int) -> str | None:
    """Return a deterministic reason string if ``flags`` fails torso health gating, else ``None``."""
    reasons: list[str] = []
    if not (flags & DbiFlag.PRESENT):
        reasons.append("missing_present")
    if not (flags & DbiFlag.CONFIGURED):
        reasons.append("missing_configured")
    if not (flags & DbiFlag.FRESH):
        reasons.append("missing_fresh")
    if flags & DbiFlag.UNKNOWN_WHO:
        reasons.append("unknown_who")
    if flags & DbiFlag.SETTLING:
        reasons.append("settling")
    if flags & DbiFlag.SATURATED:
        reasons.append("saturated")
    if flags & DbiFlag.VERIFY_FAIL:
        reasons.append("verify_fail")
    return f"sensor_unhealthy:{','.join(reasons)}" if reasons else None


def _arrival_lower_bound_age_us(host_rx_ns: int, publish_ns: int, max_negative_jitter_us: int) -> int:
    """Compute host arrival-time age lower bound ``(publish_ns - host_rx_ns) // 1000`` [us]."""
    delta_ns = int(publish_ns) - int(host_rx_ns)
    if delta_ns < -int(max_negative_jitter_us) * 1000:
        return IMU_AGE_UNKNOWN
    if delta_ns < 0:
        return 0
    age_us = delta_ns // 1000
    if age_us >= IMU_AGE_UNKNOWN:
        return IMU_AGE_UNKNOWN
    return int(age_us)


@dataclass(frozen=True)
class TorsoImuConfig:
    """Fail-closed HAL configuration for :class:`HalImuDecoder` (CONTRACTS section 6.4, item 148).

    Defaults lock out ``LowState.imu.valid`` (``torso_channel=None``, ``mount_calibrated=False``)
    so ``DeployController`` refuses ``POLICY`` on hardware by design until bench item 41 identifies
    the physical torso channel and calibrated ``R_body_from_sensor`` mount matrix.
    """

    torso_channel: int | None = None
    mount_rotation: np.ndarray | Sequence[Sequence[float]] | None = None
    mount_calibrated: bool = False
    require_orientation: bool = True
    max_age_us: int | None = 60_000
    use_clock_map: bool = True
    allow_arrival_lower_bound_valid: bool = False
    wire_delay_us: float = 0.0
    max_negative_jitter_us: int = 2000
    stride: int | None = None
    g: float = STANDARD_GRAVITY
    lever_arm_m: np.ndarray | Sequence[float] = (0.0, 0.0, 0.0)
    compensate_lever_arm: bool = False
    alpha_lpf_hz: float = 15.0

    def __post_init__(self) -> None:
        if self.torso_channel is not None:
            if isinstance(self.torso_channel, bool) or not isinstance(self.torso_channel, int):
                raise TypeError(f"torso_channel must be int or None, got {type(self.torso_channel).__name__}")
            if not 0 <= self.torso_channel <= 7:
                raise ValueError(f"torso_channel must be in 0..7, got {self.torso_channel}")
        if self.mount_rotation is None:
            if self.mount_calibrated:
                raise ValueError("mount_calibrated=True requires an explicit validated mount_rotation")
            mat = DEFAULT_MOUNT_ROTATION
        else:
            mat = validate_mount_rotation(self.mount_rotation)
            mat.setflags(write=False)
        object.__setattr__(self, "mount_rotation", mat)
        if self.max_age_us is not None:
            if isinstance(self.max_age_us, bool) or not isinstance(self.max_age_us, int):
                raise TypeError(f"max_age_us must be int or None, got {type(self.max_age_us).__name__}")
            if not 0 <= self.max_age_us < IMU_AGE_UNKNOWN:
                raise ValueError(f"max_age_us must be in [0, IMU_AGE_UNKNOWN), got {self.max_age_us}")
        if self.max_negative_jitter_us < 0:
            raise ValueError(f"max_negative_jitter_us must be >= 0, got {self.max_negative_jitter_us}")
        lever_vec = validate_lever_arm(self.lever_arm_m)
        lever_vec.setflags(write=False)
        object.__setattr__(self, "lever_arm_m", lever_vec)
        if not math.isfinite(self.alpha_lpf_hz) or self.alpha_lpf_hz < 0.0:
            raise ValueError(f"alpha_lpf_hz must be finite and >= 0, got {self.alpha_lpf_hz}")


@dataclass(frozen=True)
class HalImuReading:
    """One HAL tick output from :meth:`HalImuDecoder.sample_at`."""

    state: IMUState
    age_source: ImuAgeSource
    valid_reason: str
    frame_seq: int | None = None
    torso_channel: int | None = None
    sample_flags: int = 0


class HalImuDecoder:
    """HAL-facing DBI v1 torso IMU decoder with item-41 calibration lock and 200 Hz tick aging (item 148).

    Key guarantees:
      - Torso-channel isolation: only ``config.torso_channel`` drives ``LowState.imu.valid`` and
        ``age_us``; faults on non-torso channels do not invalidate the torso channel.
      - Item-41 fail-closed default: until ``torso_channel`` is set and ``mount_calibrated=True``
        with an explicit SO(3) ``mount_rotation``, ``LowState.imu.valid`` is always ``0`` so
        ``DeployController`` refuses ``POLICY`` on hardware by design (notes/137).
      - Clock-mapped age with labelled arrival lower-bound fallback: uses :class:`McuClockSync`
        (``ImuAgeSource.CLOCK_MAP``) when enabled and synced; otherwise emits host arrival age
        ``(publish_ns - host_rx_ns) // 1000`` labelled ``ImuAgeSource.ARRIVAL_LOWER_BOUND``.
      - 200 Hz publish-tick aging: :meth:`sample_at` computes age at ``publish_ns`` rather than
        freezing age at packet arrival, so UART stalls climb past ``max_age_us`` and trip ``imu_stale``.
    """

    def __init__(
        self,
        config: TorsoImuConfig | None = None,
        *,
        clock_sync: McuClockSync | None = None,
    ) -> None:
        self.config = TorsoImuConfig() if config is None else config
        self.demux = DbiDemux(stride=self.config.stride)
        self.clock_sync = (
            clock_sync
            if clock_sync is not None
            else McuClockSync(
                wire_delay_us=self.config.wire_delay_us,
                max_negative_jitter_us=self.config.max_negative_jitter_us,
            )
        )
        self.last_frame: DbiFrame | None = None
        self.last_t_mcu_us: int | None = None
        self.last_host_rx_ns: int | None = None
        self._last_quat_wxyz: np.ndarray | None = None
        self._last_rpy: np.ndarray | None = None
        self._lever_comp = LeverArmCompensator(
            self.config.lever_arm_m,
            alpha_lpf_hz=self.config.alpha_lpf_hz,
        )
        self._prev_torso_sample_us: int | None = None
        self._last_comp_accel_b: np.ndarray | None = None
        self._last_comp_frame_seq: int | None = None
        self.last_reading: HalImuReading = HalImuReading(
            state=IMUState(valid=0, age_us=IMU_AGE_UNKNOWN),
            age_source=ImuAgeSource.UNKNOWN,
            valid_reason="no_frame",
            torso_channel=self.config.torso_channel,
        )

    def update_orientation(
        self,
        quat_wxyz: np.ndarray | Sequence[float] | None,
        rpy: np.ndarray | Sequence[float] | None = None,
    ) -> None:
        """Store fused body orientation ``quat_wxyz`` (and optional ``rpy``) for subsequent HAL ticks."""
        if quat_wxyz is None:
            self._last_quat_wxyz = None
            self._last_rpy = None
            return
        self._last_quat_wxyz = np.asarray(quat_wxyz, dtype=_F64).reshape(4).copy()
        self._last_rpy = None if rpy is None else np.asarray(rpy, dtype=_F32).reshape(3).copy()

    def ingest_frame(
        self,
        frame: DbiFrame,
        host_rx_ns: int,
        *,
        quat_wxyz: np.ndarray | Sequence[float] | None = None,
        rpy: np.ndarray | Sequence[float] | None = None,
    ) -> None:
        """Ingest one decoded :class:`DbiFrame` received at ``host_rx_ns``."""
        rx_ns = int(host_rx_ns)
        t_mcu_us = self.clock_sync.update(frame.t_us, rx_ns) if self.config.use_clock_map else None
        self.last_frame = frame
        self.last_t_mcu_us = t_mcu_us
        self.last_host_rx_ns = rx_ns
        if self.config.compensate_lever_arm and self.config.torso_channel is not None:
            sample = frame.sample_by_channel(self.config.torso_channel)
            if sample is not None and _health_fault_reason(sample.flags) is None:
                accel_s, gyro_s = frame.sample_to_si(sample, g=self.config.g)
                R = self.config.mount_rotation
                assert isinstance(R, np.ndarray)
                accel_b = R @ accel_s
                gyro_b = R @ gyro_s
                sample_t_us = (int(frame.t_us) - int(sample.dt_us)) & 0xFFFFFFFF
                if self._prev_torso_sample_us is not None:
                    dt_s = unwrap_u32_diff(sample_t_us, self._prev_torso_sample_us) * 1e-6
                else:
                    dt_s = 0.0
                self._prev_torso_sample_us = sample_t_us
                accel_com, _, _ = self._lever_comp.compensate(accel_b, gyro_b, dt_s)
                self._last_comp_accel_b = accel_com.astype(_F32)
                self._last_comp_frame_seq = frame.seq
            else:
                self._last_comp_accel_b = None
                self._last_comp_frame_seq = None
        if quat_wxyz is not None:
            self.update_orientation(quat_wxyz, rpy=rpy)

    def feed_bytes(
        self,
        data: bytes | bytearray | memoryview,
        host_rx_ns: int,
        *,
        quat_wxyz: np.ndarray | Sequence[float] | None = None,
        rpy: np.ndarray | Sequence[float] | None = None,
    ) -> tuple[bytes, list[DbiFrame]]:
        """Feed raw UART bytes, ingest every decoded frame, and return ``(console_text_bytes, frames)``."""
        text, frames = self.demux.feed(data)
        for fr in frames:
            self.ingest_frame(fr, host_rx_ns, quat_wxyz=quat_wxyz, rpy=rpy)
        return text, frames

    def sample_at(
        self,
        publish_ns: int,
        *,
        quat_wxyz: np.ndarray | Sequence[float] | None = None,
        rpy: np.ndarray | Sequence[float] | None = None,
    ) -> HalImuReading:
        """Build a :class:`HalImuReading` (and ``LowState.imu``) evaluated at HAL publish time ``publish_ns``."""
        pub_ns = int(publish_ns)
        cfg = self.config

        if cfg.torso_channel is None:
            reading = HalImuReading(
                state=IMUState(valid=0, age_us=IMU_AGE_UNKNOWN),
                age_source=ImuAgeSource.UNKNOWN,
                valid_reason="torso_channel_unidentified",
                frame_seq=None if self.last_frame is None else self.last_frame.seq,
                torso_channel=None,
            )
            self.last_reading = reading
            return reading

        if self.last_frame is None or self.last_host_rx_ns is None:
            reading = HalImuReading(
                state=IMUState(valid=0, age_us=IMU_AGE_UNKNOWN),
                age_source=ImuAgeSource.UNKNOWN,
                valid_reason="no_frame",
                torso_channel=cfg.torso_channel,
            )
            self.last_reading = reading
            return reading

        frame = self.last_frame
        sample = frame.sample_by_channel(cfg.torso_channel)
        if sample is None:
            reading = HalImuReading(
                state=IMUState(valid=0, age_us=IMU_AGE_UNKNOWN),
                age_source=ImuAgeSource.UNKNOWN,
                valid_reason="torso_channel_missing",
                frame_seq=frame.seq,
                torso_channel=cfg.torso_channel,
            )
            self.last_reading = reading
            return reading

        accel_s, gyro_s = frame.sample_to_si(sample, g=cfg.g)
        R = cfg.mount_rotation
        assert isinstance(R, np.ndarray)
        accel_b = (R @ accel_s).astype(_F32)
        gyro_b = (R @ gyro_s).astype(_F32)
        if (
            cfg.compensate_lever_arm
            and self._last_comp_accel_b is not None
            and self._last_comp_frame_seq == frame.seq
        ):
            accel_b = self._last_comp_accel_b.copy()

        age_us = IMU_AGE_UNKNOWN
        age_source = ImuAgeSource.UNKNOWN
        if cfg.use_clock_map and self.clock_sync.synced and self.last_t_mcu_us is not None:
            mapped = self.clock_sync.sample_age_us(self.last_t_mcu_us, sample.dt_us, pub_ns)
            if mapped != IMU_AGE_UNKNOWN:
                age_us = mapped
                age_source = ImuAgeSource.CLOCK_MAP
        if age_source == ImuAgeSource.UNKNOWN:
            lb = _arrival_lower_bound_age_us(self.last_host_rx_ns, pub_ns, cfg.max_negative_jitter_us)
            if lb != IMU_AGE_UNKNOWN:
                age_us = lb
                age_source = ImuAgeSource.ARRIVAL_LOWER_BOUND

        q_in = self._last_quat_wxyz if quat_wxyz is None else np.asarray(quat_wxyz, dtype=_F64).reshape(4)
        rpy_in = self._last_rpy if (quat_wxyz is None and rpy is None) else rpy
        ori_reason: str | None = None
        if q_in is None:
            q = np.array([1.0, 0.0, 0.0, 0.0], dtype=_F32)
            euler = np.zeros(3, dtype=_F32) if rpy_in is None else np.asarray(rpy_in, dtype=_F32).reshape(3)
            if cfg.require_orientation:
                ori_reason = "orientation_missing"
        else:
            norm = float(np.linalg.norm(q_in))
            if not np.all(np.isfinite(q_in)) or norm <= 0.0:
                q = np.array([1.0, 0.0, 0.0, 0.0], dtype=_F32)
                euler = np.zeros(3, dtype=_F32)
                ori_reason = "orientation_nonfinite"
            else:
                q = (q_in / norm).astype(_F32)
                euler = _quat_to_rpy(q) if rpy_in is None else np.asarray(rpy_in, dtype=_F32).reshape(3)
                if not np.all(np.isfinite(euler)):
                    euler = np.zeros(3, dtype=_F32)
                    ori_reason = "orientation_nonfinite"

        si_finite = bool(np.all(np.isfinite(accel_b)) and np.all(np.isfinite(gyro_b)))
        health_reason = _health_fault_reason(sample.flags)

        if not cfg.mount_calibrated:
            reason = "mount_uncalibrated"
        elif health_reason is not None:
            reason = health_reason
        elif not si_finite:
            reason = "nonfinite_si"
        elif ori_reason is not None:
            reason = ori_reason
        elif age_source == ImuAgeSource.UNKNOWN or age_us == IMU_AGE_UNKNOWN:
            reason = "age_unknown"
        elif age_source == ImuAgeSource.ARRIVAL_LOWER_BOUND and not cfg.allow_arrival_lower_bound_valid:
            reason = "clock_map_unsynced"
        elif cfg.max_age_us is not None and age_us > cfg.max_age_us:
            reason = "age_stale"
        else:
            reason = "ok"

        state = IMUState(
            quat_wxyz=q,
            gyro=gyro_b,
            accel=accel_b,
            rpy=euler,
            valid=1 if reason == "ok" else 0,
            age_us=age_us,
        )
        state.validate()
        reading = HalImuReading(
            state=state,
            age_source=age_source,
            valid_reason=reason,
            frame_seq=frame.seq,
            torso_channel=cfg.torso_channel,
            sample_flags=sample.flags,
        )
        self.last_reading = reading
        return reading


__all__ = [
    "DEFAULT_MOUNT_ROTATION",
    "DT_UNIT_US",
    "FAULT_FLAGS",
    "FIXED_PAYLOAD_BYTES",
    "MAGIC",
    "PER_CHANNEL_BYTES",
    "REQUIRED_HEALTH_FLAGS",
    "STANDARD_GRAVITY",
    "T_US_MOD",
    "VERSION",
    "DbiDemux",
    "DbiFlag",
    "DbiFrame",
    "DbiSample",
    "DbiToImuBridge",
    "HalImuDecoder",
    "HalImuReading",
    "ImuAgeSource",
    "LeverArmCompensator",
    "MahonyImuFusion",
    "McuClockSync",
    "TorsoImuConfig",
    "crc16",
    "crc16_ccitt_false",
    "decode",
    "encode",
    "frame_bytes",
    "mount_rotation_from_axes",
    "sample_to_imu_state",
    "strip_dbi_frames",
    "uart_budget",
    "unwrap_u32_diff",
    "lever_arm_accel",
    "validate_lever_arm",
    "validate_mount_rotation",
]
