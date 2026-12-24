"""Tests for item 158: HAL slow-status round (RMD 0x9A / 0x9C), thermal / fault flags, interleave guard, bus load."""
from __future__ import annotations

import msgpack
import numpy as np
import pytest

import sdk_test_paths  # noqa: F401
from dropbear_wbc.sdk import (MOTOR_AGE_UNKNOWN, MOTOR_FAULT_FAULTED, MOTOR_FAULT_OK, MOTOR_NAMES, CrcError, LowState,
                              MotorStateBlock, tau_est_with_iq_fallback)
from dropbear_wbc.sdk.crc import crc32_bytes
from dropbear_wbc.sdk import hal_timing
from dropbear_wbc.sdk.slow_status import (BUS_LOAD_CEILING, CAN_NOMINAL_BITS_PER_FRAME, CAN_WORST_BITS_PER_FRAME,
                                          CMD_READ_STATUS_1, CMD_READ_STATUS_2, DEFAULT_BUS_MAP, FaultReason,
                                          InterleavePolicy, RmdErrorFlag, SlowStatusConfig, SlowStatusMode,
                                          SlowStatusScheduler, can_frame_bits, classify_error_state,
                                          compute_bus_loads, decode_read_status_1, decode_read_status_2,
                                          decode_status_reply, encode_read_status_1, encode_read_status_1_reply,
                                          encode_read_status_2, encode_read_status_2_reply, encode_status_request,
                                          refresh_budget)

MS = 1_000_000


# ---------------------------------------------------------------- frames
def test_request_encoders_and_manual_examples():
    assert encode_read_status_1(1) == (0x141, bytes([0x9A, 0, 0, 0, 0, 0, 0, 0]))
    assert encode_read_status_2(35) == (0x163, bytes([0x9C, 0, 0, 0, 0, 0, 0, 0]))
    for bad in (0, 128, -1):
        with pytest.raises(ValueError):
            encode_read_status_1(bad)
    with pytest.raises(ValueError):
        encode_status_request(1, 0xA1)
    # proto_v42 sec 2.14.4 / 2.15.4 examples
    r1 = decode_read_status_1(0x241, bytes([0x9A, 0x32, 0x00, 0x01, 0xE5, 0x01, 0x04, 0x00]))
    assert (r1.motor_id, r1.temperature_c, r1.brake_released, r1.voltage_v, r1.error_state) == (1, 50, True, 48.5, 4)
    assert r1.flags == RmdErrorFlag.LOW_VOLTAGE
    r2 = decode_read_status_2(0x241, bytes([0x9C, 0x32, 0x64, 0x00, 0xF4, 0x01, 0x2D, 0x00]))
    assert (r2.temperature_c, r2.iq_a, r2.speed_dps, r2.angle_deg) == (50, 1.0, 500, 45)


def test_signed_fields_and_reply_roundtrip():
    cid, d = encode_read_status_2_reply(22, -20, -1.5, speed_dps=-500, angle_deg=-32767)
    r = decode_status_reply(cid, d)
    assert (r.motor_id, r.temperature_c, r.iq_a, r.speed_dps, r.angle_deg) == (22, -20, -1.5, -500, -32767)
    cid, d = encode_read_status_1_reply(9, -5, 47.9, 0x3FFF, brake_released=False)
    r = decode_status_reply(cid, d)
    assert (r.temperature_c, r.voltage_v, r.error_state, r.brake_released) == (-5, 47.9, 0x3FFF, False)


@pytest.mark.parametrize("can_id,data", [
    (0x241, bytes([0x9A, 0x32, 0, 1, 0xE5, 1, 4])),          # DLC 7
    (0x241, bytes([0x9A, 0x32, 0, 1, 0xE5, 1, 4, 0, 0])),    # DLC 9
    (0x141, bytes([0x9A, 0x32, 0, 1, 0xE5, 1, 4, 0])),       # request ID, not a reply
    (0x240, bytes([0x9A, 0x32, 0, 1, 0xE5, 1, 4, 0])),       # motor id 0
    (0x2C0, bytes([0x9A, 0x32, 0, 1, 0xE5, 1, 4, 0])),       # motor id 128
    (0x241, bytes([0x9A, 0x32, 0, 2, 0xE5, 1, 4, 0])),       # brake byte 2
    (0x241, bytes([0xA1, 0x32, 0, 1, 0xE5, 1, 4, 0])),       # other command
    (0x241, b""),
])
def test_malformed_replies_raise(can_id, data):
    with pytest.raises(ValueError):
        decode_status_reply(can_id, data)
    with pytest.raises(ValueError):
        (decode_read_status_1 if data[:1] != b"\x9c" else decode_read_status_2)(can_id, data)


def test_cmd_byte_mismatch_and_non_bytes():
    with pytest.raises(ValueError):
        decode_read_status_2(0x241, bytes([0x9A] + [0] * 7))
    with pytest.raises(ValueError):
        decode_read_status_1(0x241, [0x9A] + [0] * 7)  # type: ignore[arg-type]


def test_error_flag_table_and_classification():
    assert [int(f) for f in (RmdErrorFlag.MOTOR_STALL, RmdErrorFlag.LOW_VOLTAGE, RmdErrorFlag.OVER_VOLTAGE,
                             RmdErrorFlag.OVER_CURRENT, RmdErrorFlag.POWER_OVERRUN,
                             RmdErrorFlag.CALIBRATION_WRITE_ERROR, RmdErrorFlag.OVERSPEED,
                             RmdErrorFlag.MOTOR_OVERTEMP, RmdErrorFlag.ENCODER_CALIBRATION_ERROR)] == [
        0x2, 0x4, 0x8, 0x10, 0x40, 0x80, 0x100, 0x1000, 0x2000]
    assert classify_error_state(0x0016) == (True, True, 0)       # manual example: stall + low V + over current
    assert classify_error_state(0x0004) == (False, True, 0)      # low voltage: warning only
    assert classify_error_state(0x1000)[0] is True               # motor over-temperature
    assert classify_error_state(0x4000) == (False, True, 0x4000)  # unknown bit kept, warning
    assert classify_error_state(0) == (False, False, 0)
    with pytest.raises(ValueError):
        classify_error_state(0x10000)


def test_default_bus_map_matches_hw_can_ids():
    from dropbear_wbc.robots.hw_motor_specs import MOTOR_CAN_IDS
    assert [len(DEFAULT_BUS_MAP[b]) for b in ("can0", "can1", "can2")] == [6, 6, 10]
    for bus, entries in DEFAULT_BUS_MAP.items():
        for slot, mid in entries:
            assert MOTOR_CAN_IDS[MOTOR_NAMES[slot]] == mid, (bus, slot)
    assert sorted(s for e in DEFAULT_BUS_MAP.values() for s, _ in e) == list(range(22))
    assert {s for s, _ in DEFAULT_BUS_MAP["can0"]} == set(range(6))
    assert {s for s, _ in DEFAULT_BUS_MAP["can1"]} == set(range(6, 12))


def test_config_validation():
    with pytest.raises(ValueError):
        SlowStatusConfig(temp_warn_c=100.0, temp_trip_c=90.0)
    with pytest.raises(ValueError):
        SlowStatusConfig(bus_map={"a": ((0, 1),), "b": ((0, 2),)})   # slot twice
    with pytest.raises(ValueError):
        SlowStatusConfig(bus_map={"a": ((0, 1), (1, 1))})            # duplicate id on a bus
    with pytest.raises(ValueError):
        SlowStatusConfig(poll_every_n_ticks=0)
    with pytest.raises(ValueError):
        SlowStatusConfig(suspend_scope="robot")


# ---------------------------------------------------------------- scheduler helpers
def _reply_all(sched, queries, now_ns, temps=None, error_state=0, iq=0.5):
    for q in queries:
        t = 40 if temps is None else temps.get(q.slot, 40)
        if q.cmd == CMD_READ_STATUS_1:
            cid, d = encode_read_status_1_reply(q.motor_id, t, 48.0, error_state)
        else:
            cid, d = encode_read_status_2_reply(q.motor_id, t, iq)
        assert sched.on_can_frame(q.bus, cid, d, now_ns) is not None


def _mit_all(sched, now_ns, skip=()):
    for bus, entries in DEFAULT_BUS_MAP.items():
        for slot, mid in entries:
            if slot not in skip:
                assert sched.on_can_frame(bus, 0x500 + mid, bytes(8), now_ns) == "mit"


# ---------------------------------------------------------------- cadence
def test_round_robin_cadence_three_buses_alternating():
    s = SlowStatusScheduler(SlowStatusConfig(interleave_policy=InterleavePolicy.POLL_9A_AND_9C))
    seen = {b: [] for b in s.buses}
    for k in range(120):
        qs = s.tick(k, k * 5 * MS, motion_active=False)
        assert sorted(q.bus for q in qs) == ["can0", "can1", "can2"]           # exactly 1 per bus per tick
        for q in qs:
            assert q.can_id == 0x140 + q.motor_id and q.data[0] == q.cmd and len(q.data) == 8
            seen[q.bus].append((q.slot, q.cmd))
        _reply_all(s, qs, k * 5 * MS)
    # can0: lap of 6 ticks, 0x9A lap then 0x9C lap
    assert [c for _, c in seen["can0"][:12]] == [0x9A] * 6 + [0x9C] * 6
    assert [sl for sl, _ in seen["can0"][:6]] == [0, 1, 2, 3, 4, 5]
    for b, n in (("can0", 6), ("can1", 6), ("can2", 10)):
        slots = [sl for sl, _ in seen[b]]
        for sl in set(slots):
            idx = [i for i, x in enumerate(slots) if x == sl]
            assert set(np.diff(idx)) == {n}                                      # every n ticks
            cmds = [seen[b][i][1] for i in idx]
            assert cmds.count(0x9A) == cmds.count(0x9C) == 120 // n // 2
    assert s.fault.sum() == 0 and s.rx_errors == 0 and s.unsolicited_9a == 0


def test_single_command_modes_and_poll_divider():
    s = SlowStatusScheduler(SlowStatusConfig(mode=SlowStatusMode.STATUS_1_ONLY))
    assert {q.cmd for k in range(30) for q in s.tick(k, k * 5 * MS)} == {0x9A}
    s = SlowStatusScheduler(SlowStatusConfig(mode=SlowStatusMode.STATUS_2_ONLY))
    assert {q.cmd for k in range(30) for q in s.tick(k, k * 5 * MS)} == {0x9C}
    s = SlowStatusScheduler(SlowStatusConfig(poll_every_n_ticks=2))
    assert sum(len(s.tick(k, k * 5 * MS)) for k in range(40)) == 20 * 3


def test_interleave_policy_gates_motion_mode():
    s = SlowStatusScheduler()  # default OFF_UNTIL_BENCH_VERIFIED
    assert s.cfg.interleave_policy is InterleavePolicy.OFF_UNTIL_BENCH_VERIFIED
    assert s.tick(0, 0, motion_active=True) == []
    assert sorted(q.bus for q in s.tick(1, 5 * MS, motion_active={"can0": True})) == ["can1", "can2"]
    s = SlowStatusScheduler(SlowStatusConfig(interleave_policy=InterleavePolicy.POLL_9A_ONLY))
    cmds = set()
    for k in range(40):
        qs = s.tick(k, k * 5 * MS, motion_active=True)
        cmds |= {q.cmd for q in qs}
        _reply_all(s, qs, k * 5 * MS)
        _mit_all(s, k * 5 * MS)
    assert cmds == {0x9A}
    assert not s.interleave_drop_detected


def test_no_timeout_while_policy_suspends_polling():
    s = SlowStatusScheduler()
    for k in range(200):
        s.tick(k, k * 5 * MS, motion_active=True)
    assert s.fault.sum() == 0 and s.queries_sent == {"can0": 0, "can1": 0, "can2": 0}
    st = s.apply_to_lowstate(LowState(), 200 * 5 * MS)
    assert (st.motor.status_age_us == MOTOR_AGE_UNKNOWN).all() and (st.motor.fault == 0).all()


# ---------------------------------------------------------------- thermal / errorState / timeout
def test_thermal_warn_trip_latch_and_clear():
    s = SlowStatusScheduler()
    cid, d = encode_read_status_1_reply(10, 86, 48.0, 0)          # slot 0 (can0, id 10)
    s.tick(0, 0)
    s.on_can_frame("can0", cid, d, 1 * MS)
    assert s.thermal_warn[0] and s.fault[0] == MOTOR_FAULT_OK
    cid, d = encode_read_status_2_reply(10, 100, 3.0)
    s.on_can_frame("can0", cid, d, 2 * MS)
    assert s.fault[0] == MOTOR_FAULT_FAULTED and s.fault_reason[0] & FaultReason.THERMAL_TRIP
    assert s.clear_faults() == [0]                                 # still hot: stays latched
    cid, d = encode_read_status_2_reply(10, 82, 3.0)
    s.on_can_frame("can0", cid, d, 3 * MS)
    assert s.fault[0] == MOTOR_FAULT_FAULTED and s.thermal_warn[0]  # latched; warn hysteresis (clears < 80)
    assert s.clear_faults() == []
    assert s.fault[0] == MOTOR_FAULT_OK
    cid, d = encode_read_status_2_reply(10, 79, 3.0)
    s.on_can_frame("can0", cid, d, 4 * MS)
    assert not s.thermal_warn[0]


def test_error_state_fault_and_lowstate_fields():
    s = SlowStatusScheduler()
    s.tick(0, 0)
    s.on_can_frame("can1", *encode_read_status_1_reply(11, 45, 47.0, 0x0004), now_ns=1 * MS)   # slot 6 low V
    s.on_can_frame("can2", *encode_read_status_1_reply(22, 51, 47.0, 0x0010), now_ns=1 * MS)   # slot 20 over-current
    s.on_can_frame("can2", *encode_read_status_2_reply(21, 39, -2.0), now_ns=2 * MS)           # slot 21 iq
    assert s.fault[6] == 0 and s.error_flags[6] == 0x0004
    assert s.fault[20] == 1 and s.fault_reason[20] & FaultReason.ERROR_STATE
    assert s.clear_faults([20]) == [20]                           # fatal bit still reported
    st = LowState()
    st.motor.temperature[:] = 0.0
    assert not st.motor.has_status
    s.apply_to_lowstate(st, 6 * MS)
    m = st.motor
    assert m.has_status and m.temperature[6] == 45.0 and m.temperature[20] == 51.0 and m.temperature[0] == 0.0
    assert m.error_flags[6] == 4 and m.error_flags[20] == 0x10 and m.fault[20] == 1 and m.fault[6] == 0
    assert m.status_age_us[6] == 5000 and m.status_age_us[21] == 4000 and m[0].status_age_us == MOTOR_AGE_UNKNOWN
    assert m[20].fault == 1 and m[6].error_flags == 4
    # iq*Kt rail fallback with the 0x9C iq
    iq = s.iq_a(6 * MS, max_age_us=10_000)
    assert iq[21] == -2.0 and np.isnan(iq[0])
    tau = tau_est_with_iq_fallback(np.full(22, 24.0), np.zeros(22, np.uint8), iq, 2.5)
    assert tau[21] == pytest.approx(-5.0)
    assert np.isnan(s.iq_a(30 * MS, max_age_us=10_000)[21])     # stale iq -> unknown
    st2 = LowState.from_bytes(st.to_bytes())
    assert st2.motor.fault[20] == 1 and st2.motor.error_flags[6] == 4


def test_status_timeout_latches_silent_motor():
    s = SlowStatusScheduler(SlowStatusConfig(interleave_policy=InterleavePolicy.POLL_9A_AND_9C))
    for k in range(60):
        qs = s.tick(k, k * 5 * MS)
        _reply_all(s, [q for q in qs if q.slot != 3], k * 5 * MS)     # slot 3 (can0) never answers
        if k == 18:
            assert s.fault[3] == 0                                    # 3 rounds x 6 = 18 ticks
        if k == 19:
            assert s.fault[3] == 1
    assert s.fault_reason[3] == FaultReason.STATUS_TIMEOUT
    assert np.flatnonzero(s.fault).tolist() == [3]
    assert s.status_timeout_ticks("can2") == 30


def test_malformed_and_foreign_frames_do_not_raise():
    s = SlowStatusScheduler()
    s.tick(0, 0)
    assert s.on_can_frame("can0", 0x241 + 9, bytes([0x9A, 1, 2]), 0) is None      # short: counted
    assert s.on_can_frame("can0", 0x241 + 60, bytes([0x9A] + [0] * 7), 0) is None  # id not on this bus
    assert s.rx_errors == 2
    assert s.on_can_frame("can0", 0x24A, bytes([0xA1] + [0] * 7), 0) is None       # other RMD reply: ignored
    assert s.on_can_frame("can0", 0x7E5, bytes(8), 0) is None                      # L2 status: not ours
    assert s.on_can_frame("canX", 0x24A, bytes([0x9A] + [0] * 7), 0) is None
    assert s.rx_errors == 2
    # unsolicited 0x9A (RMD 0x20 error-status transmission) is accepted and counted
    assert s.on_can_frame("can0", *encode_read_status_1_reply(1, 40, 48.0, 0x0002), now_ns=0) is not None
    assert s.unsolicited_9a == 1 and s.fault[5] == 1


# ---------------------------------------------------------------- interleave drop detector (item 84)
def test_interleave_drop_detector_latches_and_suspends_bus():
    s = SlowStatusScheduler(SlowStatusConfig(interleave_policy=InterleavePolicy.POLL_9A_AND_9C))
    dead = set()
    drop_tick = None
    for k in range(80):
        qs = s.tick(k, k * 5 * MS, motion_active=True)
        if k == 20:
            victim = next(q for q in qs if q.bus == "can1")
            dead.add(victim.slot)                                      # motor leaves motion mode after this query
        _mit_all(s, k * 5 * MS, skip=dead)
        _reply_all(s, qs, k * 5 * MS)
        if s.interleave_drop_detected and drop_tick is None:
            drop_tick = k
    assert drop_tick == 20 + 3
    assert s.interleave_drop_events[0][1:] == ("can1", victim.slot, victim.cmd)
    assert s.bus_suspended == {"can0": False, "can1": True, "can2": False}
    assert s.fault[victim.slot] == 1 and s.fault_reason[victim.slot] & FaultReason.INTERLEAVE_DROP
    qs = s.tick(80, 80 * 5 * MS, motion_active=False)              # out of motion mode: pending queries dropped
    assert sorted(q.bus for q in qs) == ["can0", "can2"]            # can1 stays suspended
    assert s.clear_faults() == [victim.slot]                         # only resume_polling clears a drop
    s.resume_polling("can1")
    assert not s.interleave_drop_detected and s.fault[victim.slot] == 0


def test_interleave_drop_motor_scope_and_no_false_positive():
    s = SlowStatusScheduler(SlowStatusConfig(interleave_policy=InterleavePolicy.POLL_9A_AND_9C))
    for k in range(400):
        qs = s.tick(k, k * 5 * MS, motion_active=True)
        _mit_all(s, k * 5 * MS)
        _reply_all(s, qs, k * 5 * MS)
    assert not s.interleave_drop_detected and s.fault.sum() == 0
    s = SlowStatusScheduler(SlowStatusConfig(interleave_policy=InterleavePolicy.POLL_9A_AND_9C,
                                             suspend_scope="motor"))
    for k in range(60):
        qs = s.tick(k, k * 5 * MS, motion_active=True)
        _mit_all(s, k * 5 * MS, skip={14} if k >= 2 else ())
        _reply_all(s, qs, k * 5 * MS)
    assert s.motor_suspended[14] and not any(s.bus_suspended.values())
    assert all(q.slot != 14 for k in range(60, 80) for q in s.tick(k, k * 5 * MS, motion_active=True))


# ---------------------------------------------------------------- bus load / latency
def test_frame_bits_and_bus_load_figures():
    assert can_frame_bits(8, worst_case=False, include_ifs=False) == 108
    assert can_frame_bits(8, worst_case=True, include_ifs=False) == 132
    assert CAN_NOMINAL_BITS_PER_FRAME == 111 and CAN_WORST_BITS_PER_FRAME == 135
    assert CAN_WORST_BITS_PER_FRAME == hal_timing.CAN_WORST_BITS_PER_FRAME
    loads = compute_bus_loads()
    c0, c1, c2 = (loads[b].to_dict() for b in ("can0", "can1", "can2"))
    assert c0 == c1
    assert c0["mit_worst_pct"] == pytest.approx(32.4)               # notes/46 / notes/08
    assert c0["l2_worst_pct"] == pytest.approx(2.835)               # 0x7E0 200 Hz + 0x7E5 10 Hz
    assert c0["slow_worst_pct"] == pytest.approx(5.4)               # 1 req + 1 reply per 5 ms tick
    assert c0["total_worst_pct"] == pytest.approx(40.635)
    assert c0["total_nominal_pct"] == pytest.approx(33.411)
    assert c2["mit_worst_pct"] == pytest.approx(54.0) and c2["l2_worst_pct"] == 0.0
    assert c2["total_worst_pct"] == pytest.approx(59.4) and c2["total_nominal_pct"] == pytest.approx(48.84)
    assert all(l.load() < BUS_LOAD_CEILING for l in loads.values())
    # item 144 immediate LowCmd TX upper bound (+50 rounds/s): the 10-motor arm bus crosses the 70 % ceiling
    imm = compute_bus_loads(extra_mit_rounds_hz=50.0)
    assert imm["can0"].load() == pytest.approx(0.48735) and imm["can2"].load() == pytest.approx(0.729)
    assert imm["can2"].load() > BUS_LOAD_CEILING
    assert compute_bus_loads(extra_mit_rounds_hz=50.0, slow_poll_every_n_ticks=2)["can2"].load() == \
        pytest.approx(0.702)


def test_refresh_budget():
    a6 = refresh_budget(6, SlowStatusMode.ALTERNATE)
    assert (a6["temp_period_ms"], a6["flags_period_ms"], a6["fault_detect_worst_ms"], a6["timeout_ms"]) == \
        (30.0, 60.0, 65.0, 90.0)
    s10 = refresh_budget(10, SlowStatusMode.STATUS_1_ONLY)
    assert (s10["flags_period_ms"], s10["fault_detect_worst_ms"], s10["iq_period_ms"]) == (50.0, 55.0, float("inf"))
    assert refresh_budget(22, SlowStatusMode.STATUS_1_ONLY)["temp_period_ms"] == 110.0   # notes/46 single-bus figure


# ---------------------------------------------------------------- LowState wire / CRC compatibility
def _state(seed=1):
    rng = np.random.default_rng(seed)
    st = LowState()
    st.tick, st.stamp_ns = 1234, 987654321
    st.motor.q[:] = rng.normal(size=22).astype(np.float32)
    st.motor.temperature[:] = 41.0
    st.motor.age_us[:] = 700
    return st


def _legacy_crc(st):
    """CRC exactly as a pre-158 (0166) sender computes it: no slow-status bytes."""
    import struct
    m = st.motor
    body = b"".join(getattr(m, f).tobytes() for f in MotorStateBlock.FIELDS)
    body += m.tau_valid.tobytes() + m.age_us.tobytes() + m.tau_src.tobytes()
    parts = [struct.pack("<Iq", st.tick & 0xFFFFFFFF, st.stamp_ns), st.imu._canonical(True), body]
    return crc32_bytes(b"".join(parts))


def test_pre158_wire_bytes_and_crc_unchanged():
    st = _state()
    raw = st.to_bytes()
    d = msgpack.unpackb(raw, raw=False)
    assert not {"error_flags", "fault", "status_age_us"} & set(d["motor"])
    assert st.crc == _legacy_crc(st)
    back = LowState.from_bytes(raw)
    assert not back.motor.has_status and back.motor.error_flags is None
    assert back.motor[3].fault == MOTOR_FAULT_OK and back.motor[3].status_age_us == MOTOR_AGE_UNKNOWN
    assert back.to_bytes() == raw                                   # re-encode is byte-identical


def test_158_wire_roundtrip_crc_and_tamper():
    st = _state()
    legacy_crc = _state().compute_crc()
    st.motor.ensure_status()
    st.motor.error_flags[4] = 0x1000
    st.motor.fault[4] = 1
    st.motor.status_age_us[:] = 12_000
    raw = st.to_bytes()
    assert st.crc != legacy_crc
    d = msgpack.unpackb(raw, raw=False)
    assert len(d["motor"]["error_flags"]) == 44 and len(d["motor"]["fault"]) == 22
    assert len(d["motor"]["status_age_us"]) == 88
    back = LowState.from_bytes(raw)
    assert back.motor.error_flags[4] == 0x1000 and back.motor.fault[4] == 1 and back.motor.status_age_us[0] == 12_000
    d["motor"]["fault"] = bytes(22)                                 # flip the fault bit off in transit
    with pytest.raises(CrcError):
        LowState.from_bytes(msgpack.packb(d, use_bin_type=True))
    # defaults-only status group still differs from absent (it is in the CRC)
    st3 = _state()
    st3.motor.ensure_status()
    assert st3.compute_crc() != legacy_crc


def test_status_group_all_or_none_on_wire_and_in_validate():
    st = _state()
    st.motor.ensure_status()
    d = msgpack.unpackb(st.to_bytes(), raw=False)
    partial = {k: v for k, v in d["motor"].items() if k != "fault"}
    d2 = dict(d, motor=partial)
    with pytest.raises(ValueError):
        LowState.from_bytes(msgpack.packb(d2, use_bin_type=True), verify_crc=False)
    nosrc = {k: v for k, v in d["motor"].items() if k != "tau_src"}
    with pytest.raises(ValueError):
        LowState.from_bytes(msgpack.packb(dict(d, motor=nosrc), use_bin_type=True), verify_crc=False)
    st.motor.fault[0] = 2
    with pytest.raises(ValueError):
        st.to_bytes()
    st.motor.fault = None
    with pytest.raises(ValueError):
        st.to_bytes()
    # constructor fills the group from any one field
    m = MotorStateBlock.zeros(22)
    m2 = MotorStateBlock(mode=m.mode, q=m.q, dq=m.dq, ddq=m.ddq, tau_est=m.tau_est, temperature=m.temperature,
                         fault=np.ones(22, np.uint8))
    assert m2.has_status and (m2.error_flags == 0).all() and (m2.status_age_us == MOTOR_AGE_UNKNOWN).all()
