"""Host/HAL-side L2 CAN safety-node protocol (items 161 & 166, CONTRACTS sec 6.5).

Stdlib-only (zero pyzmq/numpy/sim dependencies) so it imports cleanly in any
deploy, HAL, or test environment.

Wire layout matches the per-leg ESP32 L2 safety node (db_safety::Node):

- 0x7E0 (ID_HB, HAL -> bus, 200 Hz): <BBHI
  magic=0xDB, flags (bit0=armed_intent), seq:u16, session_nonce:u32
- 0x7E1 (ID_ARM_REQ, HAL -> bus): <BBHI
  magic=0xA1, reserved=0, crc16:u16, nonce:u32
  (CRC-16/CCITT-FALSE over the 8-byte frame with crc16=0)
- 0x7E2 (ID_ARM_ACK, safety -> bus): <BBBBI
  magic=0xAC, nack:ArmNack, state:SafetyState, reserved=0, nonce_echo:u32
- 0x7E3 (ID_TRIP, safety -> bus): <BBHI
  magic=0x54 ('T'), reason:TripReason, hb_gap_ms:u16, session_nonce:u32
- 0x7E4 (ID_IMU, safety -> bus, 200 Hz): reserved
- 0x7E5 (ID_STATUS, safety -> bus, 10 Hz): <BBHHH
  magic=0x53 ('S'), state_flags_trip:u8, tilt_mrad:u16, hb_age_ms:u16, damp_tx:u16
  where state_flags_trip = (trip_reason << 4) | (relay_cmd << 3) | (relay_fb << 2) | state.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import struct
from typing import Dict, Iterable, List, Optional, Tuple

# --- 11-bit standard CAN IDs (disjoint from RMD 0x140/0x240 and MIT 0x400/0x500) ---
ID_HB: int = 0x7E0
ID_ARM_REQ: int = 0x7E1
ID_ARM_ACK: int = 0x7E2
ID_TRIP: int = 0x7E3
ID_IMU: int = 0x7E4
ID_STATUS: int = 0x7E5

SAFETY_NODE_CAN_IDS: Tuple[int, ...] = (ID_HB, ID_ARM_REQ, ID_ARM_ACK, ID_TRIP, ID_IMU, ID_STATUS)

# --- Frame magic bytes ---
MAGIC_HB: int = 0xDB
MAGIC_ARM: int = 0xA1
MAGIC_ACK: int = 0xAC
MAGIC_TRIP: int = 0x54      # "T"
MAGIC_STATUS: int = 0x53    # "S"

# --- Flags / sentinels ---
HB_FLAG_ARMED_INTENT: int = 0x01
STATUS_FLAG_RELAY_FB: int = 0x04
STATUS_FLAG_RELAY_CMD: int = 0x08
TILT_MRAD_UNKNOWN: int = 0xFFFF
HB_AGE_MS_UNKNOWN: int = 0xFFFF

# --- Timing defaults (nanoseconds) ---
HB_PERIOD_NS_DEFAULT: int = 5_000_000           # 200 Hz
HB_TIMEOUT_NS_DEFAULT: int = 50_000_000         # 50 ms (L2 node timeout)
ARM_ACK_TIMEOUT_NS_DEFAULT: int = 50_000_000    # 50 ms HAL wait for ID_ARM_ACK
STATUS_PERIOD_NS_DEFAULT: int = 100_000_000     # 10 Hz
STATUS_STALE_NS_DEFAULT: int = 300_000_000      # 300 ms (3 missed 10 Hz status frames)

_HB_STRUCT = struct.Struct("<BBHI")
_ARM_REQ_STRUCT = struct.Struct("<BBHI")
_ARM_ACK_STRUCT = struct.Struct("<BBBBI")
_TRIP_STRUCT = struct.Struct("<BBHI")
_STATUS_STRUCT = struct.Struct("<BBHHH")


class SafetyState(IntEnum):
    """L2 safety-node firmware state (matches db_safety::State)."""
    DISARMED = 0
    ARMED = 1
    TRIP_DAMP = 2
    RELAY_OPEN = 3


class TripReason(IntEnum):
    """L2 safety-node trip reason (matches db_safety::TripReason)."""
    NONE = 0
    HB_TIMEOUT = 1
    TILT = 2
    RAIL_UV = 3
    RAIL_OV = 4
    MANUAL = 5
    ARM_REJECT = 6


class ArmNack(IntEnum):
    """L2 safety-node ARM_ACK rejection code (matches db_safety::ArmNack)."""
    OK = 0
    BAD_MAGIC = 1
    NONCE_REUSED = 2
    BAD_CRC = 3
    NOT_DISARMED_OR_RELAY = 4
    RELAY_FB_FAULT = 5


class HalBusSafetyState(IntEnum):
    """HAL-side per-bus view of the L2 safety handshake."""
    DISARMED = 0
    ARMING = 1
    ARMED = 2
    TRIPPED = 3


def crc16_ccitt(data: bytes) -> int:
    """CRC-16/CCITT-FALSE (init 0xFFFF, poly 0x1021; check value 0x29B1 on b'123456789')."""
    crc = 0xFFFF
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


@dataclass(frozen=True)
class CanFrame:
    """Minimal 11-bit standard CAN frame emitted by or fed into the safety client."""
    can_id: int
    data: bytes

    def __post_init__(self) -> None:
        if not (0 <= self.can_id <= 0x7FF):
            raise ValueError(f"11-bit CAN id out of range: {self.can_id:#x}")
        if len(self.data) != 8:
            raise ValueError(f"Expected DLC 8, got {len(self.data)}")


@dataclass(frozen=True)
class HbFrame:
    seq: int
    session_nonce: int
    armed_intent: bool = True
    flags: int = HB_FLAG_ARMED_INTENT


@dataclass(frozen=True)
class ArmReqFrame:
    nonce: int
    crc16: int
    reserved: int = 0


@dataclass(frozen=True)
class ArmAckFrame:
    nack: ArmNack
    state: SafetyState
    nonce_echo: int
    reserved: int = 0


@dataclass(frozen=True)
class TripFrame:
    reason: TripReason
    hb_gap_ms: int
    session_nonce: int


@dataclass(frozen=True)
class StatusFrame:
    """10 Hz safety-node diagnostics frame (ID_STATUS = 0x7E5, item 166)."""
    state: SafetyState
    trip_reason: TripReason
    relay_cmd_closed: bool
    relay_fb_closed: bool
    tilt_mrad: int
    hb_age_ms: int
    damp_tx: int


# --- Wire encode / decode functions ---

def encode_hb(seq: int, session_nonce: int, armed_intent: bool = True) -> bytes:
    """Encode ID_HB (0x7E0) payload."""
    flags = HB_FLAG_ARMED_INTENT if armed_intent else 0
    return _HB_STRUCT.pack(MAGIC_HB, flags, seq & 0xFFFF, session_nonce & 0xFFFFFFFF)


def decode_hb(data: bytes) -> HbFrame:
    """Decode ID_HB (0x7E0) payload; raises ValueError on bad length or magic."""
    if len(data) != 8:
        raise ValueError(f"ID_HB requires 8 bytes, got {len(data)}")
    magic, flags, seq, nonce = _HB_STRUCT.unpack(data)
    if magic != MAGIC_HB:
        raise ValueError(f"ID_HB bad magic: {magic:#04x}")
    return HbFrame(seq=seq, session_nonce=nonce, armed_intent=bool(flags & HB_FLAG_ARMED_INTENT), flags=flags)


def encode_arm_req(nonce: int, reserved: int = 0) -> bytes:
    """Encode ID_ARM_REQ (0x7E1) payload with CRC-16/CCITT-FALSE."""
    if not (0 <= nonce <= 0xFFFFFFFF):
        raise ValueError(f"nonce out of uint32 range: {nonce}")
    zeroed = _ARM_REQ_STRUCT.pack(MAGIC_ARM, reserved & 0xFF, 0, nonce)
    crc = crc16_ccitt(zeroed)
    return _ARM_REQ_STRUCT.pack(MAGIC_ARM, reserved & 0xFF, crc, nonce)


def decode_arm_req(data: bytes, *, verify_crc: bool = True) -> ArmReqFrame:
    """Decode ID_ARM_REQ (0x7E1) payload; verifies magic and optionally CRC."""
    if len(data) != 8:
        raise ValueError(f"ID_ARM_REQ requires 8 bytes, got {len(data)}")
    magic, reserved, crc, nonce = _ARM_REQ_STRUCT.unpack(data)
    if magic != MAGIC_ARM:
        raise ValueError(f"ID_ARM_REQ bad magic: {magic:#04x}")
    if verify_crc:
        zeroed = _ARM_REQ_STRUCT.pack(magic, reserved, 0, nonce)
        expected = crc16_ccitt(zeroed)
        if crc != expected:
            raise ValueError(f"ID_ARM_REQ CRC mismatch: got {crc:#06x}, expected {expected:#06x}")
    return ArmReqFrame(nonce=nonce, crc16=crc, reserved=reserved)


def encode_arm_ack(nack: ArmNack, state: SafetyState, nonce_echo: int, reserved: int = 0) -> bytes:
    """Encode ID_ARM_ACK (0x7E2) payload."""
    return _ARM_ACK_STRUCT.pack(MAGIC_ACK, int(nack), int(state), reserved & 0xFF, nonce_echo & 0xFFFFFFFF)


def decode_arm_ack(data: bytes) -> ArmAckFrame:
    """Decode ID_ARM_ACK (0x7E2) payload; raises ValueError on bad length, magic, or enum."""
    if len(data) != 8:
        raise ValueError(f"ID_ARM_ACK requires 8 bytes, got {len(data)}")
    magic, nack_raw, state_raw, reserved, nonce_echo = _ARM_ACK_STRUCT.unpack(data)
    if magic != MAGIC_ACK:
        raise ValueError(f"ID_ARM_ACK bad magic: {magic:#04x}")
    return ArmAckFrame(nack=ArmNack(nack_raw), state=SafetyState(state_raw), nonce_echo=nonce_echo, reserved=reserved)


def encode_trip(reason: TripReason, hb_gap_ms: int, session_nonce: int) -> bytes:
    """Encode ID_TRIP (0x7E3) payload."""
    gap = min(max(int(hb_gap_ms), 0), 0xFFFF)
    return _TRIP_STRUCT.pack(MAGIC_TRIP, int(reason), gap, session_nonce & 0xFFFFFFFF)


def decode_trip(data: bytes) -> TripFrame:
    """Decode ID_TRIP (0x7E3) payload; raises ValueError on bad length, magic, or enum."""
    if len(data) != 8:
        raise ValueError(f"ID_TRIP requires 8 bytes, got {len(data)}")
    magic, reason_raw, hb_gap_ms, nonce = _TRIP_STRUCT.unpack(data)
    if magic != MAGIC_TRIP:
        raise ValueError(f"ID_TRIP bad magic: {magic:#04x}")
    return TripFrame(reason=TripReason(reason_raw), hb_gap_ms=hb_gap_ms, session_nonce=nonce)


def encode_status(
    state: SafetyState,
    trip_reason: TripReason,
    tilt_mrad: int,
    hb_age_ms: int,
    damp_tx: int,
    *,
    relay_cmd_closed: bool = False,
    relay_fb_closed: bool = False,
) -> bytes:
    """Encode ID_STATUS (0x7E5) 10 Hz diagnostics payload (item 166)."""
    s = int(state)
    r = int(trip_reason)
    if not (0 <= s <= 3):
        raise ValueError(f"SafetyState out of 2-bit range: {s}")
    if not (0 <= r <= 15):
        raise ValueError(f"TripReason out of 4-bit range: {r}")
    packed_byte = (r << 4) | s
    if relay_fb_closed:
        packed_byte |= STATUS_FLAG_RELAY_FB
    if relay_cmd_closed:
        packed_byte |= STATUS_FLAG_RELAY_CMD
    t_mrad = min(max(int(tilt_mrad), 0), 0xFFFF)
    age_ms = min(max(int(hb_age_ms), 0), 0xFFFF)
    damp = min(max(int(damp_tx), 0), 0xFFFF)
    return _STATUS_STRUCT.pack(MAGIC_STATUS, packed_byte, t_mrad, age_ms, damp)


def decode_status(data: bytes) -> StatusFrame:
    """Decode ID_STATUS (0x7E5) payload; raises ValueError on bad length, magic, or enum."""
    if len(data) != 8:
        raise ValueError(f"ID_STATUS requires 8 bytes, got {len(data)}")
    magic, packed_byte, tilt_mrad, hb_age_ms, damp_tx = _STATUS_STRUCT.unpack(data)
    if magic != MAGIC_STATUS:
        raise ValueError(f"ID_STATUS bad magic: {magic:#04x}")
    state = SafetyState(packed_byte & 0x03)
    relay_fb_closed = bool(packed_byte & STATUS_FLAG_RELAY_FB)
    relay_cmd_closed = bool(packed_byte & STATUS_FLAG_RELAY_CMD)
    trip_reason = TripReason((packed_byte >> 4) & 0x0F)
    return StatusFrame(
        state=state,
        trip_reason=trip_reason,
        relay_cmd_closed=relay_cmd_closed,
        relay_fb_closed=relay_fb_closed,
        tilt_mrad=tilt_mrad,
        hb_age_ms=hb_age_ms,
        damp_tx=damp_tx,
    )


# --- Diagnostics & HAL per-bus client ---

@dataclass
class SafetyNodeDiagnostics:
    """Latest decoded 10 Hz ID_STATUS diagnostics for one safety node (item 166)."""
    seen: bool = False
    state: SafetyState = SafetyState.DISARMED
    trip_reason: TripReason = TripReason.NONE
    relay_cmd_closed: bool = False
    relay_fb_closed: bool = False
    tilt_mrad: int = TILT_MRAD_UNKNOWN
    hb_age_ms: int = HB_AGE_MS_UNKNOWN
    damp_tx: int = 0
    rx_count: int = 0
    last_rx_ns: int = -1

    def update(self, frame: StatusFrame, now_ns: int) -> None:
        self.seen = True
        self.state = frame.state
        self.trip_reason = frame.trip_reason
        self.relay_cmd_closed = frame.relay_cmd_closed
        self.relay_fb_closed = frame.relay_fb_closed
        self.tilt_mrad = frame.tilt_mrad
        self.hb_age_ms = frame.hb_age_ms
        self.damp_tx = frame.damp_tx
        self.rx_count += 1
        self.last_rx_ns = now_ns

    def age_ns(self, now_ns: int) -> Optional[int]:
        if not self.seen or self.last_rx_ns < 0:
            return None
        return max(0, now_ns - self.last_rx_ns)

    def is_fresh(self, now_ns: int, stale_ns: int = STATUS_STALE_NS_DEFAULT) -> bool:
        age = self.age_ns(now_ns)
        return age is not None and age <= stale_ns

    def to_dict(self, now_ns: int, stale_ns: int = STATUS_STALE_NS_DEFAULT) -> Dict[str, object]:
        age = self.age_ns(now_ns)
        return {
            "seen": self.seen,
            "state": self.state.name,
            "trip_reason": self.trip_reason.name,
            "relay_cmd_closed": self.relay_cmd_closed,
            "relay_fb_closed": self.relay_fb_closed,
            "tilt_mrad": None if self.tilt_mrad == TILT_MRAD_UNKNOWN else self.tilt_mrad,
            "hb_age_ms": None if self.hb_age_ms == HB_AGE_MS_UNKNOWN else self.hb_age_ms,
            "damp_tx": self.damp_tx,
            "rx_count": self.rx_count,
            "status_age_ms": None if age is None else round(age / 1e6, 3),
            "status_stale": not self.is_fresh(now_ns, stale_ns),
        }


@dataclass(frozen=True)
class SafetyNodeBusConfig:
    """Configuration for one per-leg HAL safety-node client."""
    bus_name: str = "leg"
    hb_period_ns: int = HB_PERIOD_NS_DEFAULT
    require_arm_ack: bool = True
    arm_ack_timeout_ns: int = ARM_ACK_TIMEOUT_NS_DEFAULT
    status_stale_ns: int = STATUS_STALE_NS_DEFAULT
    require_status_fresh: bool = False

    def __post_init__(self) -> None:
        if self.hb_period_ns <= 0:
            raise ValueError("hb_period_ns must be > 0")
        if self.arm_ack_timeout_ns <= 0:
            raise ValueError("arm_ack_timeout_ns must be > 0")
        if self.status_stale_ns <= 0:
            raise ValueError("status_stale_ns must be > 0")


class SafetyNodeBusClient:
    """HAL-side L2 safety protocol state machine for one leg CAN bus (items 161 & 166)."""

    def __init__(self, cfg: Optional[SafetyNodeBusConfig] = None) -> None:
        self.cfg: SafetyNodeBusConfig = cfg or SafetyNodeBusConfig()
        self.state: HalBusSafetyState = HalBusSafetyState.DISARMED
        self.l3_tripped: bool = False
        self.trip_reason: TripReason = TripReason.NONE
        self.trip_hb_gap_ms: int = HB_AGE_MS_UNKNOWN
        self.trip_session_nonce: int = 0
        self.last_trip_ns: int = -1

        self.session_nonce: int = 0
        self.pending_nonce: int = 0
        self.last_nonce: int = 0
        self._used_nonces: set[int] = set()
        self._arm_req_ns: int = -1
        self.last_nack: Optional[ArmNack] = None
        self.last_arm_error: Optional[str] = None

        self._hb_seq: int = 0
        self._last_hb_tx_ns: int = -1

        # Counters
        self.hb_tx_count: int = 0
        self.arm_req_tx_count: int = 0
        self.arm_ok_count: int = 0
        self.arm_nack_count: int = 0
        self.arm_timeout_count: int = 0
        self.ack_nonce_mismatch_count: int = 0
        self.trip_rx_count: int = 0
        self.status_trip_fallback_count: int = 0
        self.rx_malformed_count: int = 0

        self.diagnostics: SafetyNodeDiagnostics = SafetyNodeDiagnostics()

    def begin_arm(self, nonce: int, now_ns: int) -> CanFrame:
        """Start an arm handshake with a fresh u32 session nonce; returns ID_ARM_REQ frame."""
        if not isinstance(nonce, int) or isinstance(nonce, bool) or not (1 <= nonce <= 0xFFFFFFFF):
            raise ValueError(f"Arm nonce must be a non-zero uint32, got {nonce!r}")
        if nonce in self._used_nonces:
            raise ValueError(f"Arm nonce {nonce:#x} was already used on bus {self.cfg.bus_name!r}")
        if self.state == HalBusSafetyState.TRIPPED or self.l3_tripped:
            raise RuntimeError(f"Bus {self.cfg.bus_name!r} is TRIPPED ({self.trip_reason.name}); call clear_trip() first")
        if self.state in (HalBusSafetyState.ARMING, HalBusSafetyState.ARMED):
            raise RuntimeError(f"Bus {self.cfg.bus_name!r} is already {self.state.name}")

        frame = CanFrame(ID_ARM_REQ, encode_arm_req(nonce))
        self._used_nonces.add(nonce)
        self.pending_nonce = nonce
        self._arm_req_ns = now_ns
        self.last_nack = None
        self.last_arm_error = None
        self.arm_req_tx_count += 1

        if self.cfg.require_arm_ack:
            self.state = HalBusSafetyState.ARMING
        else:
            self.state = HalBusSafetyState.ARMED
            self.session_nonce = nonce
            self.last_nonce = nonce
        return frame

    def disarm(self) -> None:
        """Transition DISARMED/ARMING/ARMED -> DISARMED. Does not clear a TRIPPED latch."""
        if self.state == HalBusSafetyState.TRIPPED or self.l3_tripped:
            return
        self.state = HalBusSafetyState.DISARMED
        self.session_nonce = 0
        self.pending_nonce = 0
        self._arm_req_ns = -1

    def clear_trip(self) -> None:
        """Clear a latched L2/L3 trip so the bus can re-arm with a NEW nonce."""
        self.state = HalBusSafetyState.DISARMED
        self.l3_tripped = False
        self.trip_reason = TripReason.NONE
        self.trip_hb_gap_ms = HB_AGE_MS_UNKNOWN
        self.trip_session_nonce = 0
        self.session_nonce = 0
        self.pending_nonce = 0
        self._arm_req_ns = -1

    def _latch_trip(self, reason: TripReason, hb_gap_ms: int, session_nonce: int, now_ns: int) -> None:
        self.state = HalBusSafetyState.TRIPPED
        self.l3_tripped = True
        self.trip_reason = reason
        self.trip_hb_gap_ms = hb_gap_ms
        self.trip_session_nonce = session_nonce
        self.last_trip_ns = now_ns
        self.session_nonce = 0
        self.pending_nonce = 0
        self._arm_req_ns = -1

    def tick(self, now_ns: int) -> List[CanFrame]:
        """Advance HAL tick: enforce ARM_ACK timeout and emit 200 Hz ID_HB frames."""
        if (
            self.state == HalBusSafetyState.ARMING
            and self._arm_req_ns >= 0
            and (now_ns - self._arm_req_ns) > self.cfg.arm_ack_timeout_ns
        ):
            self.state = HalBusSafetyState.DISARMED
            self.pending_nonce = 0
            self._arm_req_ns = -1
            self.arm_timeout_count += 1
            self.last_arm_error = "arm_ack_timeout"

        out: List[CanFrame] = []
        if self._last_hb_tx_ns < 0 or (now_ns - self._last_hb_tx_ns) >= self.cfg.hb_period_ns:
            armed_intent = self.state in (HalBusSafetyState.ARMING, HalBusSafetyState.ARMED)
            if self.state == HalBusSafetyState.ARMED:
                hb_nonce = self.session_nonce
            elif self.state == HalBusSafetyState.ARMING:
                hb_nonce = self.pending_nonce
            else:
                hb_nonce = 0
            out.append(CanFrame(ID_HB, encode_hb(self._hb_seq, hb_nonce, armed_intent=armed_intent)))
            self._hb_seq = (self._hb_seq + 1) & 0xFFFF
            self._last_hb_tx_ns = now_ns
            self.hb_tx_count += 1
        return out

    def on_can_frame(self, can_id: int, data: bytes, now_ns: int) -> Optional[str]:
        """Ingest one received CAN frame from this leg bus. Returns event tag or None."""
        if can_id == ID_ARM_ACK:
            try:
                ack = decode_arm_ack(data)
            except ValueError:
                self.rx_malformed_count += 1
                return "malformed_ack"
            if self.state == HalBusSafetyState.ARMING:
                if ack.nonce_echo != self.pending_nonce:
                    self.ack_nonce_mismatch_count += 1
                    return "arm_ack_nonce_mismatch"
                if ack.nack == ArmNack.OK and ack.state == SafetyState.ARMED:
                    self.state = HalBusSafetyState.ARMED
                    self.session_nonce = self.pending_nonce
                    self.last_nonce = self.pending_nonce
                    self.pending_nonce = 0
                    self._arm_req_ns = -1
                    self.last_nack = ArmNack.OK
                    self.arm_ok_count += 1
                    return "arm_ack_ok"
                self.state = HalBusSafetyState.DISARMED
                self.pending_nonce = 0
                self._arm_req_ns = -1
                self.last_nack = ack.nack
                self.last_arm_error = f"nack:{ack.nack.name}"
                self.arm_nack_count += 1
                return "arm_ack_nack"
            if (
                not self.cfg.require_arm_ack
                and self.state == HalBusSafetyState.ARMED
                and ack.nonce_echo == self.session_nonce
                and ack.nack != ArmNack.OK
            ):
                self.state = HalBusSafetyState.DISARMED
                self.session_nonce = 0
                self.last_nack = ack.nack
                self.last_arm_error = f"nack:{ack.nack.name}"
                self.arm_nack_count += 1
                return "arm_ack_nack"
            return "arm_ack_ignored"

        if can_id == ID_TRIP:
            try:
                trip = decode_trip(data)
            except ValueError:
                self.rx_malformed_count += 1
                return "malformed_trip"
            self.trip_rx_count += 1
            self._latch_trip(trip.reason, trip.hb_gap_ms, trip.session_nonce, now_ns)
            return "trip"

        if can_id == ID_STATUS:
            try:
                st = decode_status(data)
            except ValueError:
                self.rx_malformed_count += 1
                return "malformed_status"
            self.diagnostics.update(st, now_ns)
            if self.state in (HalBusSafetyState.ARMING, HalBusSafetyState.ARMED) and st.state in (
                SafetyState.TRIP_DAMP,
                SafetyState.RELAY_OPEN,
            ):
                self.status_trip_fallback_count += 1
                self._latch_trip(st.trip_reason, st.hb_age_ms, self.session_nonce or self.pending_nonce, now_ns)
                return "status_trip_fallback"
            return "status"

        return None

    def mit_tx_allowed(self, now_ns: int) -> bool:
        """Return True iff HAL is permitted to transmit MIT 0x400 frames on this leg bus."""
        if self.l3_tripped or self.state != HalBusSafetyState.ARMED:
            return False
        if self.cfg.require_status_fresh and not self.diagnostics.is_fresh(now_ns, self.cfg.status_stale_ns):
            return False
        return True

    def diagnostics_snapshot(self, now_ns: int) -> Dict[str, object]:
        """Return a JSON-safe diagnostics dict for HAL telemetry/logging."""
        return {
            "bus_name": self.cfg.bus_name,
            "hal_state": self.state.name,
            "l3_tripped": self.l3_tripped,
            "trip_reason": self.trip_reason.name,
            "trip_hb_gap_ms": None if self.trip_hb_gap_ms == HB_AGE_MS_UNKNOWN else self.trip_hb_gap_ms,
            "mit_tx_allowed": self.mit_tx_allowed(now_ns),
            "session_nonce": self.session_nonce,
            "hb_tx_count": self.hb_tx_count,
            "arm_req_tx_count": self.arm_req_tx_count,
            "arm_ok_count": self.arm_ok_count,
            "arm_nack_count": self.arm_nack_count,
            "arm_timeout_count": self.arm_timeout_count,
            "trip_rx_count": self.trip_rx_count,
            "status_trip_fallback_count": self.status_trip_fallback_count,
            "rx_malformed_count": self.rx_malformed_count,
            "last_nack": None if self.last_nack is None else self.last_nack.name,
            "last_arm_error": self.last_arm_error,
            "node_status": self.diagnostics.to_dict(now_ns, self.cfg.status_stale_ns),
        }


class MultiBusSafetyCoordinator:
    """Coordinates per-leg SafetyNodeBusClient instances (e.g. left_leg + right_leg)."""

    def __init__(
        self,
        bus_names: Iterable[str] = ("left_leg", "right_leg"),
        *,
        hb_period_ns: int = HB_PERIOD_NS_DEFAULT,
        require_arm_ack: bool = True,
        arm_ack_timeout_ns: int = ARM_ACK_TIMEOUT_NS_DEFAULT,
        status_stale_ns: int = STATUS_STALE_NS_DEFAULT,
        require_status_fresh: bool = False,
    ) -> None:
        names = tuple(bus_names)
        if not names:
            raise ValueError("bus_names must be non-empty")
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate bus names: {names}")
        self.clients: Dict[str, SafetyNodeBusClient] = {
            name: SafetyNodeBusClient(
                SafetyNodeBusConfig(
                    bus_name=name,
                    hb_period_ns=hb_period_ns,
                    require_arm_ack=require_arm_ack,
                    arm_ack_timeout_ns=arm_ack_timeout_ns,
                    status_stale_ns=status_stale_ns,
                    require_status_fresh=require_status_fresh,
                )
            )
            for name in names
        }

    def client(self, bus_name: str) -> SafetyNodeBusClient:
        if bus_name not in self.clients:
            raise KeyError(f"Unknown safety bus {bus_name!r}; known: {tuple(self.clients)}")
        return self.clients[bus_name]

    def begin_arm_all(self, nonce: int, now_ns: int) -> Dict[str, CanFrame]:
        """Emit ID_ARM_REQ on every configured leg bus with the given session nonce."""
        for c in self.clients.values():
            if not isinstance(nonce, int) or isinstance(nonce, bool) or not (1 <= nonce <= 0xFFFFFFFF):
                raise ValueError(f"Arm nonce must be a non-zero uint32, got {nonce!r}")
            if nonce in c._used_nonces:
                raise ValueError(f"Arm nonce {nonce:#x} was already used on bus {c.cfg.bus_name!r}")
            if c.state == HalBusSafetyState.TRIPPED or c.l3_tripped:
                raise RuntimeError(f"Bus {c.cfg.bus_name!r} is TRIPPED; call clear_trip() first")
            if c.state in (HalBusSafetyState.ARMING, HalBusSafetyState.ARMED):
                raise RuntimeError(f"Bus {c.cfg.bus_name!r} is already {c.state.name}")
        return {name: c.begin_arm(nonce, now_ns) for name, c in self.clients.items()}

    def tick_all(self, now_ns: int) -> Dict[str, List[CanFrame]]:
        return {name: c.tick(now_ns) for name, c in self.clients.items()}

    def on_can_frame(self, bus_name: str, can_id: int, data: bytes, now_ns: int) -> Optional[str]:
        return self.client(bus_name).on_can_frame(can_id, data, now_ns)

    def any_tripped(self) -> bool:
        return any(c.l3_tripped or c.state == HalBusSafetyState.TRIPPED for c in self.clients.values())

    def all_armed(self, now_ns: int) -> bool:
        return all(c.mit_tx_allowed(now_ns) for c in self.clients.values())

    def mit_tx_allowed(self, bus_name: str, now_ns: int, *, stop_all_on_any_trip: bool = False) -> bool:
        if stop_all_on_any_trip and self.any_tripped():
            return False
        return self.client(bus_name).mit_tx_allowed(now_ns)

    def clear_all_trips(self) -> None:
        for c in self.clients.values():
            c.clear_trip()

    def diagnostics_snapshot(self, now_ns: int) -> Dict[str, object]:
        return {
            "any_tripped": self.any_tripped(),
            "all_armed": self.all_armed(now_ns),
            "buses": {name: c.diagnostics_snapshot(now_ns) for name, c in self.clients.items()},
        }
