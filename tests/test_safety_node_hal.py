"""Unit and closed-loop interop tests for HAL L2 CAN safety-node protocol (items 161 & 166)."""
from __future__ import annotations

import math
import struct
import pytest

from dropbear_wbc.sdk.safety_node import (
    ARM_ACK_TIMEOUT_NS_DEFAULT,
    HB_AGE_MS_UNKNOWN,
    HB_PERIOD_NS_DEFAULT,
    ID_ARM_ACK,
    ID_ARM_REQ,
    ID_HB,
    ID_IMU,
    ID_STATUS,
    ID_TRIP,
    MAGIC_ACK,
    MAGIC_ARM,
    MAGIC_HB,
    MAGIC_STATUS,
    MAGIC_TRIP,
    SAFETY_NODE_CAN_IDS,
    STATUS_PERIOD_NS_DEFAULT,
    STATUS_STALE_NS_DEFAULT,
    TILT_MRAD_UNKNOWN,
    ArmNack,
    CanFrame,
    HalBusSafetyState,
    MultiBusSafetyCoordinator,
    SafetyNodeBusClient,
    SafetyNodeBusConfig,
    SafetyState,
    TripReason,
    crc16_ccitt,
    decode_arm_ack,
    decode_arm_req,
    decode_hb,
    decode_status,
    decode_trip,
    encode_arm_ack,
    encode_arm_req,
    encode_hb,
    encode_status,
    encode_trip,
)


class ReferenceSafetyNode:
    """Pure-Python mirror of db_safety::Node (notes/47/dropbear_safety_node.h) + 10 Hz ID_STATUS."""

    def __init__(self, *, hb_timeout_ns: int = 50_000_000, relay_delay_ns: int = 500_000_000,
                 damp_period_ns: int = 2_000_000, status_period_ns: int = STATUS_PERIOD_NS_DEFAULT,
                 n_motors: int = 6) -> None:
        self.hb_timeout_ns = hb_timeout_ns
        self.relay_delay_ns = relay_delay_ns
        self.damp_period_ns = damp_period_ns
        self.status_period_ns = status_period_ns
        self.n_motors = n_motors
        self.state = SafetyState.DISARMED
        self.trip = TripReason.NONE
        self.last_nonce = 0
        self.session_nonce = 0
        self.hb_seen = False
        self.last_hb_ns = -1
        self.trip_ns = -1
        self.last_damp_ns = -1
        self.last_status_ns = -1
        self.tilt_rad = 0.0
        self.relay_cmd_closed = False
        self.relay_fb_closed = False
        self.damp_tx_count = 0
        self.tx_frames: list[CanFrame] = []

    def _emit(self, can_id: int, data: bytes) -> None:
        self.tx_frames.append(CanFrame(can_id, data))

    def _broadcast_damp(self, now_ns: int) -> None:
        damp_body = b"\x80\x00\x80\x00\x00\x66\x68\x00"  # MIT kp=0, kd=2.0 placeholder
        for i in range(self.n_motors):
            self._emit(0x401 + i, damp_body)
            self.damp_tx_count += 1
        self.last_damp_ns = now_ns

    def _enter_trip(self, reason: TripReason, now_ns: int) -> None:
        if self.state in (SafetyState.TRIP_DAMP, SafetyState.RELAY_OPEN):
            if self.trip == TripReason.NONE:
                self.trip = reason
            return
        self.trip = reason
        self.trip_ns = now_ns
        self.state = SafetyState.TRIP_DAMP
        self._broadcast_damp(now_ns)
        gap_ms = 0xFFFF if self.last_hb_ns < 0 else min(65535, max(0, int((now_ns - self.last_hb_ns) / 1e6)))
        self._emit(ID_TRIP, encode_trip(self.trip, gap_ms, self.session_nonce))

    def on_frame(self, frame: CanFrame, now_ns: int) -> None:
        if frame.can_id == ID_HB:
            try:
                decode_hb(frame.data)
            except ValueError:
                return
            self.last_hb_ns = now_ns
            self.hb_seen = True
        elif frame.can_id == ID_ARM_REQ:
            magic, _res, got_crc, nonce = struct.unpack("<BBHI", frame.data)
            if magic != MAGIC_ARM:
                self._emit(ID_ARM_ACK, encode_arm_ack(ArmNack.BAD_MAGIC, self.state, nonce))
                return
            zeroed = struct.pack("<BBHI", magic, _res, 0, nonce)
            if crc16_ccitt(zeroed) != got_crc:
                self._emit(ID_ARM_ACK, encode_arm_ack(ArmNack.BAD_CRC, self.state, nonce))
                return
            if nonce == 0 or nonce == self.last_nonce:
                self._emit(ID_ARM_ACK, encode_arm_ack(ArmNack.NONCE_REUSED, self.state, nonce))
                return
            if self.state in (SafetyState.ARMED, SafetyState.TRIP_DAMP):
                self._emit(ID_ARM_ACK, encode_arm_ack(ArmNack.NOT_DISARMED_OR_RELAY, self.state, nonce))
                return
            if self.relay_fb_closed and self.state == SafetyState.RELAY_OPEN:
                self._emit(ID_ARM_ACK, encode_arm_ack(ArmNack.RELAY_FB_FAULT, self.state, nonce))
                return
            self.last_nonce = nonce
            self.session_nonce = nonce
            self.trip = TripReason.NONE
            self.trip_ns = -1
            self.relay_cmd_closed = True
            self.relay_fb_closed = True
            self.state = SafetyState.ARMED
            if not self.hb_seen:
                self.last_hb_ns = now_ns
                self.hb_seen = True
            self._emit(ID_ARM_ACK, encode_arm_ack(ArmNack.OK, self.state, nonce))

    def trigger_tilt(self, tilt_rad: float, now_ns: int) -> None:
        self.tilt_rad = tilt_rad
        if self.state == SafetyState.ARMED and tilt_rad > 1.0:
            self._enter_trip(TripReason.TILT, now_ns)

    def clear_after_trip(self) -> None:
        if self.state == SafetyState.RELAY_OPEN and not self.relay_fb_closed:
            self.state = SafetyState.DISARMED
            self.trip = TripReason.NONE
            self.session_nonce = 0
            self.relay_cmd_closed = False

    def tick(self, now_ns: int) -> list[CanFrame]:
        if self.state == SafetyState.ARMED:
            if not self.hb_seen or self.last_hb_ns < 0 or (now_ns - self.last_hb_ns) > self.hb_timeout_ns:
                self._enter_trip(TripReason.HB_TIMEOUT, now_ns)
        if self.state == SafetyState.TRIP_DAMP:
            if self.last_damp_ns < 0 or (now_ns - self.last_damp_ns) >= self.damp_period_ns:
                self._broadcast_damp(now_ns)
            if self.trip_ns >= 0 and (now_ns - self.trip_ns) >= self.relay_delay_ns:
                self.relay_cmd_closed = False
                self.relay_fb_closed = False
                self.state = SafetyState.RELAY_OPEN
        if self.last_status_ns < 0 or (now_ns - self.last_status_ns) >= self.status_period_ns:
            hb_age = HB_AGE_MS_UNKNOWN if self.last_hb_ns < 0 else min(65534, max(0, int((now_ns - self.last_hb_ns) / 1e6)))
            tilt_mrad = min(65534, max(0, int(round(self.tilt_rad * 1000.0))))
            self._emit(
                ID_STATUS,
                encode_status(
                    self.state,
                    self.trip,
                    tilt_mrad,
                    hb_age,
                    min(65535, self.damp_tx_count),
                    relay_cmd_closed=self.relay_cmd_closed,
                    relay_fb_closed=self.relay_fb_closed,
                ),
            )
            self.last_status_ns = now_ns
        out = self.tx_frames
        self.tx_frames = []
        return out


def test_crc16_ccitt_check_value_and_can_id_disjointness() -> None:
    assert crc16_ccitt(b"123456789") == 0x29B1
    rmd_ids = set(range(0x140, 0x150)) | set(range(0x240, 0x250))
    mit_ids = set(range(0x400, 0x420)) | set(range(0x500, 0x520))
    safety_ids = set(SAFETY_NODE_CAN_IDS)
    assert len(safety_ids) == 6
    assert safety_ids.isdisjoint(rmd_ids)
    assert safety_ids.isdisjoint(mit_ids)


def test_wire_codec_roundtrips_and_validation() -> None:
    hb_raw = encode_hb(0x1234, 0xCAFEBABE, armed_intent=True)
    assert len(hb_raw) == 8 and hb_raw[0] == MAGIC_HB
    hb = decode_hb(hb_raw)
    assert (hb.seq, hb.session_nonce, hb.armed_intent) == (0x1234, 0xCAFEBABE, True)
    assert decode_hb(encode_hb(0, 0, armed_intent=False)).armed_intent is False

    arm_raw = encode_arm_req(0xDEADBEEF)
    assert len(arm_raw) == 8 and arm_raw[0] == MAGIC_ARM
    arm = decode_arm_req(arm_raw)
    assert arm.nonce == 0xDEADBEEF
    # Corrupt one bit -> CRC mismatch
    bad_arm = bytes([arm_raw[0], arm_raw[1], arm_raw[2] ^ 0x01]) + arm_raw[3:]
    with pytest.raises(ValueError, match="CRC mismatch"):
        decode_arm_req(bad_arm)

    ack_raw = encode_arm_ack(ArmNack.RELAY_FB_FAULT, SafetyState.RELAY_OPEN, 0x11223344)
    ack = decode_arm_ack(ack_raw)
    assert (ack.nack, ack.state, ack.nonce_echo) == (ArmNack.RELAY_FB_FAULT, SafetyState.RELAY_OPEN, 0x11223344)

    trip_raw = encode_trip(TripReason.HB_TIMEOUT, 52, 0x55667788)
    trip = decode_trip(trip_raw)
    assert (trip.reason, trip.hb_gap_ms, trip.session_nonce) == (TripReason.HB_TIMEOUT, 52, 0x55667788)

    st_raw = encode_status(
        SafetyState.TRIP_DAMP,
        TripReason.TILT,
        1120,
        14,
        342,
        relay_cmd_closed=True,
        relay_fb_closed=True,
    )
    assert len(st_raw) == 8 and st_raw[0] == MAGIC_STATUS
    st = decode_status(st_raw)
    assert st.state == SafetyState.TRIP_DAMP
    assert st.trip_reason == TripReason.TILT
    assert st.relay_cmd_closed is True and st.relay_fb_closed is True
    assert (st.tilt_mrad, st.hb_age_ms, st.damp_tx) == (1120, 14, 342)

    # Bad magic / bad length rejected on every decoder
    for fn in (decode_hb, decode_arm_req, decode_arm_ack, decode_trip, decode_status):
        with pytest.raises(ValueError):
            fn(b"\x00" * 8)
        with pytest.raises(ValueError):
            fn(b"\x00" * 7)


def test_hb_200hz_cadence_and_seq_wrap() -> None:
    c = SafetyNodeBusClient(SafetyNodeBusConfig(bus_name="left_leg"))
    c._hb_seq = 0xFFFE
    t0 = 1_000_000_000
    f0 = c.tick(t0)
    assert len(f0) == 1 and f0[0].can_id == ID_HB
    assert decode_hb(f0[0].data).seq == 0xFFFE
    # Before 5 ms period -> no HB emitted
    assert c.tick(t0 + 4_999_999) == []
    f1 = c.tick(t0 + HB_PERIOD_NS_DEFAULT)
    assert len(f1) == 1 and decode_hb(f1[0].data).seq == 0xFFFF
    f2 = c.tick(t0 + 2 * HB_PERIOD_NS_DEFAULT)
    assert len(f2) == 1 and decode_hb(f2[0].data).seq == 0x0000
    assert c.hb_tx_count == 3


def test_arm_handshake_fail_closed_until_matching_ack() -> None:
    c = SafetyNodeBusClient(SafetyNodeBusConfig(bus_name="left_leg", require_arm_ack=True))
    t = 0
    assert not c.mit_tx_allowed(t)
    req = c.begin_arm(0x1001, t)
    assert req.can_id == ID_ARM_REQ
    assert c.state == HalBusSafetyState.ARMING
    assert not c.mit_tx_allowed(t)

    # Stale/wrong nonce_echo is ignored -> remains ARMING and fail-closed
    ev = c.on_can_frame(ID_ARM_ACK, encode_arm_ack(ArmNack.OK, SafetyState.ARMED, 0x9999), t + 1_000_000)
    assert ev == "arm_ack_nonce_mismatch"
    assert c.state == HalBusSafetyState.ARMING
    assert not c.mit_tx_allowed(t + 1_000_000)

    # Matching OK + ARMED ack opens MIT TX gate
    ev = c.on_can_frame(ID_ARM_ACK, encode_arm_ack(ArmNack.OK, SafetyState.ARMED, 0x1001), t + 2_000_000)
    assert ev == "arm_ack_ok"
    assert c.state == HalBusSafetyState.ARMED
    assert c.mit_tx_allowed(t + 2_000_000)


def test_arm_ack_timeout_and_nack_and_nonce_reuse_rejected() -> None:
    c = SafetyNodeBusClient(SafetyNodeBusConfig(bus_name="left_leg", require_arm_ack=True))
    with pytest.raises(ValueError):
        c.begin_arm(0, 0)

    c.begin_arm(0x2001, 0)
    c.tick(ARM_ACK_TIMEOUT_NS_DEFAULT + 1)
    assert c.state == HalBusSafetyState.DISARMED
    assert c.arm_timeout_count == 1
    assert c.last_arm_error == "arm_ack_timeout"
    assert not c.mit_tx_allowed(ARM_ACK_TIMEOUT_NS_DEFAULT + 1)

    # Timed-out nonce cannot be reused
    with pytest.raises(ValueError, match="already used"):
        c.begin_arm(0x2001, 100_000_000)

    # NACK disarms and records reason
    c.begin_arm(0x2002, 100_000_000)
    ev = c.on_can_frame(ID_ARM_ACK, encode_arm_ack(ArmNack.RELAY_FB_FAULT, SafetyState.RELAY_OPEN, 0x2002), 102_000_000)
    assert ev == "arm_ack_nack"
    assert c.state == HalBusSafetyState.DISARMED
    assert c.last_nack == ArmNack.RELAY_FB_FAULT
    assert not c.mit_tx_allowed(102_000_000)


def test_optimistic_arm_mode_still_stops_on_nack_or_trip() -> None:
    c = SafetyNodeBusClient(SafetyNodeBusConfig(bus_name="left_leg", require_arm_ack=False))
    c.begin_arm(0x3001, 0)
    assert c.mit_tx_allowed(0)
    ev = c.on_can_frame(ID_ARM_ACK, encode_arm_ack(ArmNack.NONCE_REUSED, SafetyState.DISARMED, 0x3001), 1_000_000)
    assert ev == "arm_ack_nack"
    assert not c.mit_tx_allowed(1_000_000)

    c.begin_arm(0x3002, 2_000_000)
    assert c.mit_tx_allowed(2_000_000)
    ev = c.on_can_frame(ID_TRIP, encode_trip(TripReason.RAIL_UV, 5, 0x3002), 3_000_000)
    assert ev == "trip"
    assert not c.mit_tx_allowed(3_000_000)
    assert c.l3_tripped and c.trip_reason == TripReason.RAIL_UV


def test_status_trip_fallback_when_id_trip_dropped_and_staleness_gate() -> None:
    c = SafetyNodeBusClient(SafetyNodeBusConfig(bus_name="left_leg", require_status_fresh=True))
    t = 0
    c.begin_arm(0x4001, t)
    c.on_can_frame(ID_ARM_ACK, encode_arm_ack(ArmNack.OK, SafetyState.ARMED, 0x4001), t + 1_000_000)
    # No status seen yet -> require_status_fresh blocks MIT TX
    assert not c.mit_tx_allowed(t + 1_000_000)
    # Receive fresh ARMED status -> MIT TX allowed
    c.on_can_frame(
        ID_STATUS,
        encode_status(SafetyState.ARMED, TripReason.NONE, 120, 4, 0, relay_cmd_closed=True, relay_fb_closed=True),
        t + 2_000_000,
    )
    assert c.mit_tx_allowed(t + 2_000_000)
    # Stale after >300 ms without status -> fail-closed
    assert not c.mit_tx_allowed(t + 2_000_000 + STATUS_STALE_NS_DEFAULT + 1)

    # Dropped ID_TRIP: 10 Hz status reporting TRIP_DAMP still latches L3 and stops MIT TX
    ev = c.on_can_frame(
        ID_STATUS,
        encode_status(SafetyState.TRIP_DAMP, TripReason.TILT, 1150, 5, 18, relay_cmd_closed=True, relay_fb_closed=True),
        t + 102_000_000,
    )
    assert ev == "status_trip_fallback"
    assert c.l3_tripped and c.trip_reason == TripReason.TILT
    assert c.status_trip_fallback_count == 1
    assert not c.mit_tx_allowed(t + 102_000_000)
    snap = c.diagnostics_snapshot(t + 102_000_000)
    assert snap["node_status"]["damp_tx"] == 18
    assert snap["node_status"]["tilt_mrad"] == 1150


def test_closed_loop_hb_freeze_trip_bus_load_and_rearm() -> None:
    """Full HAL <-> ReferenceSafetyNode loop: arm -> 200 Hz HB -> freeze -> L2 trip -> MIT stop -> re-arm."""
    hal = SafetyNodeBusClient(SafetyNodeBusConfig(bus_name="left_leg", require_arm_ack=True))
    node = ReferenceSafetyNode()
    dt_ns = 1_000_000  # 1 ms sim step

    # 1. Arm at t=0
    arm_req = hal.begin_arm(0xABCD0001, 0)
    node.on_frame(arm_req, 0)
    for f in hal.tick(0):
        node.on_frame(f, 0)
    for f in node.tick(0):
        hal.on_can_frame(f.can_id, f.data, 0)
    assert hal.mit_tx_allowed(0)
    assert node.state == SafetyState.ARMED

    # 2. Steady 200 Hz HB for 100 ms -> stays ARMED
    for ms in range(1, 101):
        t = ms * dt_ns
        for f in hal.tick(t):
            node.on_frame(f, t)
        for f in node.tick(t):
            hal.on_can_frame(f.can_id, f.data, t)
    assert hal.mit_tx_allowed(100 * dt_ns)
    assert node.state == SafetyState.ARMED

    # 3. Simulate HAL HB freeze (do not forward HAL HBs to node) from 101..160 ms
    mit_sent_after_trip = 0
    trip_ms = None
    for ms in range(101, 705):
        t = ms * dt_ns
        # Node ticks while HB is stalled; node emits ID_TRIP + 500 Hz damp flood at ~151 ms
        for f in node.tick(t):
            ev = hal.on_can_frame(f.can_id, f.data, t)
            if ev == "trip" and trip_ms is None:
                trip_ms = ms
        if trip_ms is not None and hal.mit_tx_allowed(t):
            mit_sent_after_trip += 1

    assert trip_ms == 151
    assert mit_sent_after_trip == 0, "HAL must stop MIT TX immediately on ID_TRIP"
    assert hal.l3_tripped and hal.trip_reason == TripReason.HB_TIMEOUT
    assert node.state == SafetyState.RELAY_OPEN
    assert hal.diagnostics.state == SafetyState.RELAY_OPEN
    assert hal.diagnostics.damp_tx >= 1400  # ~250 rounds x 6 motors = ~1500 damp frames over 500 ms

    # 4. Cannot re-arm while tripped, and cannot reuse old nonce after clearing
    t_rearm = 800 * dt_ns
    with pytest.raises(RuntimeError, match="TRIPPED"):
        hal.begin_arm(0xABCD0002, t_rearm)
    node.clear_after_trip()
    hal.clear_trip()
    with pytest.raises(ValueError, match="already used"):
        hal.begin_arm(0xABCD0001, t_rearm)

    # 5. Re-arm with fresh nonce succeeds (HAL also emits fresh HB on re-arm tick)
    req2 = hal.begin_arm(0xABCD0002, t_rearm)
    node.on_frame(req2, t_rearm)
    for f in hal.tick(t_rearm):
        node.on_frame(f, t_rearm)
    for f in node.tick(t_rearm):
        hal.on_can_frame(f.can_id, f.data, t_rearm)
    assert hal.mit_tx_allowed(t_rearm)
    assert node.state == SafetyState.ARMED


def test_multibus_coordinator_cross_leg_trip_and_diagnostics() -> None:
    coord = MultiBusSafetyCoordinator(("left_leg", "right_leg"))
    t = 0
    reqs = coord.begin_arm_all(0x55550001, t)
    assert set(reqs) == {"left_leg", "right_leg"}
    assert not coord.all_armed(t)

    for bus in ("left_leg", "right_leg"):
        coord.on_can_frame(bus, ID_ARM_ACK, encode_arm_ack(ArmNack.OK, SafetyState.ARMED, 0x55550001), t + 1_000_000)
    assert coord.all_armed(t + 1_000_000)

    # Left leg trips on tilt -> left_leg blocked; right_leg blocked when stop_all_on_any_trip=True
    coord.on_can_frame("left_leg", ID_TRIP, encode_trip(TripReason.TILT, 3, 0x55550001), t + 10_000_000)
    assert coord.any_tripped()
    assert not coord.mit_tx_allowed("left_leg", t + 10_000_000)
    assert coord.mit_tx_allowed("right_leg", t + 10_000_000, stop_all_on_any_trip=False)
    assert not coord.mit_tx_allowed("right_leg", t + 10_000_000, stop_all_on_any_trip=True)

    # Atomic begin_arm_all refuses when one bus is tripped (does not half-arm the other)
    with pytest.raises(RuntimeError):
        coord.begin_arm_all(0x55550002, t + 20_000_000)
    snap = coord.diagnostics_snapshot(t + 20_000_000)
    assert snap["any_tripped"] is True and snap["all_armed"] is False
