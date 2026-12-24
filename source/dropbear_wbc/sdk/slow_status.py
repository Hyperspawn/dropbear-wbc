"""HAL slow-status round: RMD 0x9A / 0x9C round-robin, thermal + fault flags, and interleave guard (item 158).

Stdlib + numpy only (zero simulator / pyzmq dependencies), CONTRACTS sec 6.7.

The MyActuator motion-mode reply (0x500 + ID) carries p / v / t only: no temperature and no error flags (notes/46 F5).
This module adds a slow status round on top of the 200 Hz MIT round:

* Exact RMD protocol (V3.9 / V4.2, ``notes/22/src/proto_v42.txt`` sec 2.14-2.15) request encoders and strict reply
  decoders for ``0x9A`` (Read Motor Status 1 and Error Flag: temperature, brake, voltage, ``errorState``) and ``0x9C``
  (Read Motor Status 2: temperature, ``iq``, speed, angle). Request ID ``0x140 + motor_id``, reply ``0x240 + motor_id``.
* :class:`SlowStatusScheduler`: per-bus round-robin, at most 1 query per 200 Hz tick per bus, ``0x9A`` only, ``0x9C``
  only, or alternating ``0x9A`` / ``0x9C``. It fills ``LowState.motor.temperature``, ``error_flags``, ``fault`` and
  ``status_age_us`` and exposes ``iq_a`` for :func:`dropbear_wbc.sdk.types.tau_est_with_iq_fallback`.
* Item 84 guard: whether a 0x9A / 0x9C exchange interleaved with motion mode keeps the motor in motion mode is NOT
  bench-verified. :class:`InterleavePolicy` defaults to ``OFF_UNTIL_BENCH_VERIFIED`` (no slow-status query on a bus
  while it is in motion mode). When polling in motion mode is enabled, a runtime detector latches
  ``interleave_drop_detected`` and suspends polling on the bus if a queried motor stops answering 0x500 within
  ``drop_detect_ticks`` ticks of the query.
* :func:`compute_bus_load`: classical CAN 2.0A, 1 Mbit/s, DLC 8 frame budget (111 bit nominal / 135 bit worst-case
  stuffed, both including the 3-bit intermission) for MIT ``0x400/0x500`` + L2 safety ``0x7E0/0x7E5`` + slow status.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from enum import Enum, IntFlag
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .types import (
    MOTOR_AGE_UNKNOWN,
    MOTOR_FAULT_FAULTED,
    MOTOR_FAULT_OK,
    TAU_SRC_DIRECT,
    TAU_SRC_IQ_KT,
    LowState,
    tau_est_with_iq_fallback,
)

# --------------------------------------------------------------------------------------
# CAN IDs and RMD commands
# --------------------------------------------------------------------------------------
RMD_REQ_BASE = 0x140
"""RMD single-motor command frame ID base (host -> motor): ``0x140 + motor_id``."""
RMD_REPLY_BASE = 0x240
"""RMD single-motor reply frame ID base (motor -> host): ``0x240 + motor_id``."""
MIT_CMD_BASE = 0x400
"""Motion-mode control frame ID base (host -> motor): ``0x400 + motor_id``."""
MIT_REPLY_BASE = 0x500
"""Motion-mode reply frame ID base (motor -> host): ``0x500 + motor_id``."""

MOTOR_ID_MIN = 1
MOTOR_ID_MAX = 0x7F
"""Accepted motor IDs. The RMD manual lists 1-32; the arms use 21-25 / 31-35 (myactuator-can README), so the HAL accepts
1..127, which keeps ``0x140 + id < 0x240`` and ``0x500 + id < 0x7E0`` (no collision with the L2 safety IDs)."""

CMD_READ_STATUS_1 = 0x9A
"""Read Motor Status 1 and Error Flag (temperature int8 degC, brake, voltage uint16 0.1 V, errorState uint16)."""
CMD_READ_STATUS_2 = 0x9C
"""Read Motor Status 2 (temperature int8 degC, iq int16 0.01 A, speed int16 dps, angle int16 deg)."""
SLOW_STATUS_CMDS = (CMD_READ_STATUS_1, CMD_READ_STATUS_2)

CAN_DLC = 8


class RmdErrorFlag(IntFlag):
    """RMD ``System_errorState`` bits (0x9A DATA[6..7], proto V3.9 / V4.2 sec 2.14 table 1, levels from sec 8.2)."""

    NONE = 0x0000
    MOTOR_STALL = 0x0002                 # level 1
    LOW_VOLTAGE = 0x0004                 # level 2
    OVER_VOLTAGE = 0x0008                # level 2
    OVER_CURRENT = 0x0010                # level 1 (hardware / phase over-current)
    POWER_OVERRUN = 0x0040               # level 2
    CALIBRATION_WRITE_ERROR = 0x0080     # level 1 (calibration parameter write / read error)
    OVERSPEED = 0x0100                   # level 2
    MOTOR_OVERTEMP = 0x1000              # level 2
    ENCODER_CALIBRATION_ERROR = 0x2000   # level 2


RMD_KNOWN_FLAGS = RmdErrorFlag(sum(int(f) for f in RmdErrorFlag))
RMD_LEVEL1_FLAGS = RmdErrorFlag.MOTOR_STALL | RmdErrorFlag.OVER_CURRENT | RmdErrorFlag.CALIBRATION_WRITE_ERROR
"""Manual sec 8.2 level 1: the motor cannot recover without a restart (LED flashes fast)."""
RMD_LEVEL2_FLAGS = (RmdErrorFlag.LOW_VOLTAGE | RmdErrorFlag.OVER_VOLTAGE | RmdErrorFlag.POWER_OVERRUN
                    | RmdErrorFlag.OVERSPEED | RmdErrorFlag.MOTOR_OVERTEMP | RmdErrorFlag.ENCODER_CALIBRATION_ERROR)
"""Manual sec 8.2 level 2: recoverable once the condition clears (LED flashes slowly)."""
RMD_FATAL_FLAGS_DEFAULT = RMD_LEVEL1_FLAGS | RmdErrorFlag.MOTOR_OVERTEMP | RmdErrorFlag.ENCODER_CALIBRATION_ERROR
"""Default HAL fault mask: level 1 plus motor over-temperature (the drive already cut) and encoder calibration error
(position feedback untrustworthy). Low / over voltage, power overrun and overspeed are warnings (kept raw in
``error_flags``; the L2/L3 chain and the FSM act on their consequences)."""


def classify_error_state(error_state: int, fatal_mask: int = RMD_FATAL_FLAGS_DEFAULT) -> Tuple[bool, bool, int]:
    """Return ``(fatal, warning, unknown_bits)`` for a raw 16-bit ``errorState``.

    ``fatal``: any bit of ``fatal_mask`` set; ``warning``: any other bit set; ``unknown_bits``: bits not in the
    manual's table (kept raw in ``error_flags``, treated as warnings).
    """
    es = int(error_state)
    if not 0 <= es <= 0xFFFF:
        raise ValueError(f"errorState out of uint16 range: {es}")
    fatal = bool(es & int(fatal_mask))
    unknown = es & ~int(RMD_KNOWN_FLAGS) & 0xFFFF
    warning = bool(es & ~int(fatal_mask) & 0xFFFF)
    return fatal, warning, unknown


# --------------------------------------------------------------------------------------
# Frame encode / decode
# --------------------------------------------------------------------------------------
def _check_motor_id(motor_id: int) -> int:
    mid = int(motor_id)
    if not MOTOR_ID_MIN <= mid <= MOTOR_ID_MAX:
        raise ValueError(f"motor_id {motor_id} out of range [{MOTOR_ID_MIN}, {MOTOR_ID_MAX}]")
    return mid


def encode_status_request(motor_id: int, cmd: int) -> Tuple[int, bytes]:
    """Encode a 0x9A / 0x9C request: ``(0x140 + motor_id, [cmd, 0 x 7])``."""
    mid = _check_motor_id(motor_id)
    if int(cmd) not in SLOW_STATUS_CMDS:
        raise ValueError(f"cmd {cmd:#x} is not a slow-status command {[hex(c) for c in SLOW_STATUS_CMDS]}")
    return RMD_REQ_BASE + mid, bytes([int(cmd), 0, 0, 0, 0, 0, 0, 0])


def encode_read_status_1(motor_id: int) -> Tuple[int, bytes]:
    return encode_status_request(motor_id, CMD_READ_STATUS_1)


def encode_read_status_2(motor_id: int) -> Tuple[int, bytes]:
    return encode_status_request(motor_id, CMD_READ_STATUS_2)


@dataclass(frozen=True)
class Status1Reply:
    """Decoded 0x9A reply."""

    motor_id: int
    temperature_c: int
    brake_released: bool
    voltage_v: float
    error_state: int

    @property
    def flags(self) -> RmdErrorFlag:
        return RmdErrorFlag(self.error_state & int(RMD_KNOWN_FLAGS))


@dataclass(frozen=True)
class Status2Reply:
    """Decoded 0x9C reply."""

    motor_id: int
    temperature_c: int
    iq_a: float
    speed_dps: int
    angle_deg: int


_S1 = struct.Struct("<BbBBHH")   # cmd, temp int8, NULL, brake, voltage u16, errorState u16
_S2 = struct.Struct("<Bbhhh")    # cmd, temp int8, iq i16, speed i16, angle i16


def _reply_motor_id(can_id: int) -> int:
    cid = int(can_id)
    if not RMD_REPLY_BASE + MOTOR_ID_MIN <= cid <= RMD_REPLY_BASE + MOTOR_ID_MAX:
        raise ValueError(f"CAN id {cid:#x} is not an RMD reply (0x{RMD_REPLY_BASE + MOTOR_ID_MIN:x}.."
                         f"0x{RMD_REPLY_BASE + MOTOR_ID_MAX:x})")
    return cid - RMD_REPLY_BASE


def _check_data(data: bytes, cmd: int) -> bytes:
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise ValueError(f"data must be bytes, got {type(data).__name__}")
    b = bytes(data)
    if len(b) != CAN_DLC:
        raise ValueError(f"expected DLC {CAN_DLC}, got {len(b)}")
    if b[0] != cmd:
        raise ValueError(f"command byte {b[0]:#04x} != expected {cmd:#04x}")
    return b


def decode_read_status_1(can_id: int, data: bytes) -> Status1Reply:
    """Decode a 0x9A reply (strict: reply ID range, DLC 8, command byte, brake byte 0/1)."""
    mid = _reply_motor_id(can_id)
    b = _check_data(data, CMD_READ_STATUS_1)
    _, temp, _null, brake, volt, es = _S1.unpack(b)
    if brake not in (0, 1):
        raise ValueError(f"0x9A brake byte must be 0 or 1, got {brake}")
    return Status1Reply(motor_id=mid, temperature_c=int(temp), brake_released=bool(brake),
                        voltage_v=round(volt * 0.1, 1), error_state=int(es))


def decode_read_status_2(can_id: int, data: bytes) -> Status2Reply:
    """Decode a 0x9C reply (strict: reply ID range, DLC 8, command byte; signed int8 / int16 fields)."""
    mid = _reply_motor_id(can_id)
    b = _check_data(data, CMD_READ_STATUS_2)
    _, temp, iq, speed, angle = _S2.unpack(b)
    return Status2Reply(motor_id=mid, temperature_c=int(temp), iq_a=round(iq * 0.01, 2), speed_dps=int(speed),
                        angle_deg=int(angle))


def decode_status_reply(can_id: int, data: bytes) -> Union[Status1Reply, Status2Reply]:
    """Dispatch on DATA[0]: 0x9A -> :class:`Status1Reply`, 0x9C -> :class:`Status2Reply`, else ``ValueError``."""
    if not isinstance(data, (bytes, bytearray, memoryview)) or len(bytes(data)) < 1:
        raise ValueError("empty or non-bytes frame")
    cmd = bytes(data)[0]
    if cmd == CMD_READ_STATUS_1:
        return decode_read_status_1(can_id, data)
    if cmd == CMD_READ_STATUS_2:
        return decode_read_status_2(can_id, data)
    raise ValueError(f"command byte {cmd:#04x} is not 0x9A / 0x9C")


def encode_read_status_1_reply(motor_id: int, temperature_c: int, voltage_v: float, error_state: int,
                               brake_released: bool = True) -> Tuple[int, bytes]:
    """Motor-side 0x9A reply encoder (tests / bench simulators)."""
    mid = _check_motor_id(motor_id)
    return RMD_REPLY_BASE + mid, _S1.pack(CMD_READ_STATUS_1, int(temperature_c), 0, int(bool(brake_released)),
                                          int(round(voltage_v * 10.0)), int(error_state) & 0xFFFF)


def encode_read_status_2_reply(motor_id: int, temperature_c: int, iq_a: float, speed_dps: int = 0,
                               angle_deg: int = 0) -> Tuple[int, bytes]:
    """Motor-side 0x9C reply encoder (tests / bench simulators)."""
    mid = _check_motor_id(motor_id)
    return RMD_REPLY_BASE + mid, _S2.pack(CMD_READ_STATUS_2, int(temperature_c), int(round(iq_a * 100.0)),
                                          int(speed_dps), int(angle_deg))


# --------------------------------------------------------------------------------------
# Bus map
# --------------------------------------------------------------------------------------
BusMap = Mapping[str, Sequence[Tuple[int, int]]]
"""``{bus_name: ((sdk_slot, motor_id), ...)}`` in round-robin order."""

DEFAULT_BUS_MAP: Dict[str, Tuple[Tuple[int, int], ...]] = {
    # SDK slot -> MOTOR_CAN_IDS (robots/hw_motor_specs.py; legs planned / unverified, arms from the README)
    "can0": ((0, 10), (1, 9), (2, 6), (3, 5), (4, 2), (5, 1)),               # left leg
    "can1": ((6, 11), (7, 12), (8, 7), (9, 8), (10, 3), (11, 4)),            # right leg
    "can2": ((12, 35), (13, 34), (14, 33), (15, 32), (16, 31),               # left arm
             (17, 25), (18, 24), (19, 23), (20, 22), (21, 21)),              # right arm
}
"""3-bus layout: can0 = 6 left-leg motors, can1 = 6 right-leg motors, can2 = 10 arm motors (pinned against
``robots.hw_motor_specs.MOTOR_CAN_IDS`` in tests/test_slow_status.py)."""

DEFAULT_L2_BUSES = ("can0", "can1")
"""Buses carrying an L2 safety node (0x7E0 heartbeat 200 Hz + 0x7E5 status 10 Hz): the two leg buses."""

SPLIT_ARM_BUS_MAP: Dict[str, Tuple[Tuple[int, int], ...]] = {
    "can0": DEFAULT_BUS_MAP["can0"],                                         # left leg (6)
    "can1": DEFAULT_BUS_MAP["can1"],                                         # right leg (6)
    "can2": ((12, 35), (13, 34), (14, 33), (15, 32), (16, 31)),              # left arm (5)
    "can3": ((17, 25), (18, 24), (19, 23), (20, 22), (21, 21)),              # right arm (5)
}
"""4-bus layout splitting the 10-motor arm bus into two 5-motor buses (can2 = left arm, can3 = right arm)."""

DEFAULT_CAN_LOAD_CEILING_PCT: float = 70.0
"""Hard worst-case stuffed classical CAN 1 Mbit/s bus load ceiling [%] (CONTRACTS sec 6.7)."""


# --------------------------------------------------------------------------------------
# Scheduler
# --------------------------------------------------------------------------------------
class SlowStatusMode(str, Enum):
    """Which commands the round sends."""

    STATUS_1_ONLY = "0x9A"
    STATUS_2_ONLY = "0x9C"
    ALTERNATE = "0x9A+0x9C"


class InterleavePolicy(str, Enum):
    """What the round may send on a bus while that bus is in motion mode (item 84 bench gate)."""

    OFF_UNTIL_BENCH_VERIFIED = "off_until_bench_verified"
    """Default: no 0x9A / 0x9C while in motion mode; poll only when the bus is out of motion mode."""
    POLL_9A_ONLY = "poll_9a_only"
    """In motion mode send only 0x9A (bench-verified for 0x9A); out of motion mode follow ``mode``."""
    POLL_9A_AND_9C = "poll_9a_and_9c"
    """Follow ``mode`` always (both bench-verified)."""


class FaultReason(IntFlag):
    """Why a slot's ``fault`` latched (diagnostics; the wire carries only the bit)."""

    NONE = 0
    ERROR_STATE = 0x01
    THERMAL_TRIP = 0x02
    STATUS_TIMEOUT = 0x04
    INTERLEAVE_DROP = 0x08


THERMAL_WARN_C_DEFAULT = 85.0
"""Warn at 85 degC: 15 K below the trip (notes/36 / notes/362 trip line 100 degC, ASSUMED until bench E8)."""
THERMAL_TRIP_C_DEFAULT = 100.0
"""Trip (latched fault) at 100 degC reported motor temperature (notes/36 ThermalState trip 100 C, notes/362)."""


@dataclass(frozen=True)
class SlowStatusConfig:
    """Configuration for :class:`SlowStatusScheduler`."""

    bus_map: BusMap = field(default_factory=lambda: dict(DEFAULT_BUS_MAP))
    mode: SlowStatusMode = SlowStatusMode.ALTERNATE
    interleave_policy: InterleavePolicy = InterleavePolicy.OFF_UNTIL_BENCH_VERIFIED
    tick_hz: float = 200.0
    poll_every_n_ticks: int = 1
    """1 = one query per tick per bus (5.4 % worst-case load); 2 halves load and doubles every latency."""
    temp_warn_c: float = THERMAL_WARN_C_DEFAULT
    temp_trip_c: float = THERMAL_TRIP_C_DEFAULT
    temp_warn_clear_hysteresis_c: float = 5.0
    fatal_mask: int = int(RMD_FATAL_FLAGS_DEFAULT)
    status_timeout_rounds: int = 3
    """Fault a slot after this many full bus rounds without any 0x9A/0x9C reply while polling is active."""
    drop_detect_ticks: int = 3
    """Latch an interleave drop if a queried motor sends no 0x500 within this many ticks of the query (motion mode)."""
    suspend_scope: str = "bus"
    """On an interleave drop suspend polling on the whole ``"bus"`` (default) or only that ``"motor"``."""
    num_slots: int = 22

    def __post_init__(self) -> None:
        if self.tick_hz <= 0:
            raise ValueError("tick_hz must be positive")
        if self.poll_every_n_ticks < 1:
            raise ValueError("poll_every_n_ticks must be >= 1")
        if not self.temp_warn_c < self.temp_trip_c:
            raise ValueError("temp_warn_c must be below temp_trip_c")
        if self.temp_warn_clear_hysteresis_c < 0:
            raise ValueError("temp_warn_clear_hysteresis_c must be >= 0")
        if self.status_timeout_rounds < 1 or self.drop_detect_ticks < 1:
            raise ValueError("status_timeout_rounds and drop_detect_ticks must be >= 1")
        if self.suspend_scope not in ("bus", "motor"):
            raise ValueError("suspend_scope must be 'bus' or 'motor'")
        if not 0 <= int(self.fatal_mask) <= 0xFFFF:
            raise ValueError("fatal_mask must be a uint16")
        SlowStatusMode(self.mode)
        InterleavePolicy(self.interleave_policy)
        if not self.bus_map:
            raise ValueError("bus_map must be non-empty")
        slots: List[int] = []
        for bus, entries in self.bus_map.items():
            if not entries:
                raise ValueError(f"bus {bus!r} has no motors")
            ids: List[int] = []
            for slot, mid in entries:
                if not 0 <= int(slot) < self.num_slots:
                    raise ValueError(f"bus {bus!r}: slot {slot} out of range [0, {self.num_slots})")
                ids.append(_check_motor_id(mid))
                slots.append(int(slot))
            if len(ids) != len(set(ids)):
                raise ValueError(f"bus {bus!r}: duplicate motor IDs {ids}")
        if len(slots) != len(set(slots)):
            raise ValueError("a slot appears on more than one bus / twice")

    @property
    def tick_period_s(self) -> float:
        return 1.0 / self.tick_hz


@dataclass(frozen=True)
class SlowStatusQuery:
    """One request the HAL should transmit this tick (after the MIT frames of the round)."""

    bus: str
    slot: int
    motor_id: int
    cmd: int
    can_id: int
    data: bytes


@dataclass
class _Pending:
    slot: int
    motor_id: int
    cmd: int
    tick: int


class SlowStatusScheduler:
    """Per-bus 0x9A / 0x9C round-robin with thermal / errorState / timeout fault latching and an interleave guard.

    HAL usage per 200 Hz tick ``k``::

        queries = sched.tick(k, now_ns, motion_active={"can0": armed, ...})   # after the MIT frames
        for q in queries: bus[q.bus].send(q.can_id, q.data)
        for (bus, can_id, data) in rx: sched.on_can_frame(bus, can_id, data, now_ns)  # 0x240+id and 0x500+id
        sched.apply_to_lowstate(low_state, publish_ns)
    """

    def __init__(self, cfg: Optional[SlowStatusConfig] = None) -> None:
        self.cfg = cfg or SlowStatusConfig()
        n = self.cfg.num_slots
        self.buses: Tuple[str, ...] = tuple(self.cfg.bus_map)
        self._entries: Dict[str, Tuple[Tuple[int, int], ...]] = {
            b: tuple((int(s), int(m)) for s, m in self.cfg.bus_map[b]) for b in self.buses}
        self._id_to_slot: Dict[Tuple[str, int], int] = {
            (b, m): s for b in self.buses for s, m in self._entries[b]}
        self._slot_to_bus: Dict[int, str] = {
            s: b for b in self.buses for s, _ in self._entries[b]}
        self._cursor: Dict[str, int] = {b: 0 for b in self.buses}
        self._cmd_phase: Dict[str, int] = {b: 0 for b in self.buses}   # ALTERNATE: lap 0 -> 0x9A, lap 1 -> 0x9C
        self._pending: Dict[str, List[_Pending]] = {b: [] for b in self.buses}   # queries awaiting a later 0x500
        self.tick_now: int = -1
        self._last_cmd: Dict[str, Optional[int]] = {b: None for b in self.buses}
        self._last_slot: Dict[str, Optional[int]] = {b: None for b in self.buses}
        self.bus_suspended: Dict[str, bool] = {b: False for b in self.buses}
        self.motor_suspended = np.zeros(n, dtype=bool)
        self.interleave_drop_detected = False
        self.interleave_drop_events: List[Tuple[int, str, int, int]] = []  # (tick, bus, slot, cmd)
        self.temperature_c = np.full(n, np.nan)
        self.voltage_v = np.full(n, np.nan)
        self.iq_a_raw = np.full(n, np.nan)
        self.error_flags = np.zeros(n, dtype=np.uint16)
        self.fault = np.zeros(n, dtype=np.uint8)
        self.fault_reason = np.zeros(n, dtype=np.uint8)
        self.thermal_warn = np.zeros(n, dtype=bool)
        self.last_status_ns = np.zeros(n, dtype=np.int64)       # 0 = never
        self.last_9a_ns = np.zeros(n, dtype=np.int64)
        self.last_9c_ns = np.zeros(n, dtype=np.int64)
        self.last_status_tick = np.full(n, -1, dtype=np.int64)
        self.last_mit_tick = np.full(n, -1, dtype=np.int64)
        self.polling_since_tick: Dict[str, Optional[int]] = {b: None for b in self.buses}
        self.queries_sent: Dict[str, int] = {b: 0 for b in self.buses}
        self.replies_rx: Dict[str, int] = {b: 0 for b in self.buses}
        self.rx_errors: int = 0
        self.unsolicited_9a: int = 0

    # --- timing helpers ---------------------------------------------------------------
    def bus_size(self, bus: str) -> int:
        return len(self._entries[bus])

    def status_timeout_ticks(self, bus: str) -> int:
        return self.cfg.status_timeout_rounds * self.bus_size(bus) * self.cfg.poll_every_n_ticks

    def slot_max_age_us(self) -> np.ndarray:
        """Per-slot default freshness ceiling [us] = ``status_timeout_ticks(bus) * tick_period``."""
        tick_us = self.cfg.tick_period_s * 1e6
        default_ticks = max((self.status_timeout_ticks(b) for b in self.buses), default=1)
        out = np.full(self.cfg.num_slots, int(round(default_ticks * tick_us)), dtype=np.int64)
        for s, b in self._slot_to_bus.items():
            out[s] = int(round(self.status_timeout_ticks(b) * tick_us))
        return out

    # --- per-tick query generation ----------------------------------------------------
    def _cmd_for(self, bus: str, motion: bool) -> Optional[int]:
        mode, pol = SlowStatusMode(self.cfg.mode), InterleavePolicy(self.cfg.interleave_policy)
        if motion and pol is InterleavePolicy.OFF_UNTIL_BENCH_VERIFIED:
            return None
        if motion and pol is InterleavePolicy.POLL_9A_ONLY:
            return CMD_READ_STATUS_1
        if mode is SlowStatusMode.STATUS_1_ONLY:
            return CMD_READ_STATUS_1
        if mode is SlowStatusMode.STATUS_2_ONLY:
            return CMD_READ_STATUS_2
        return CMD_READ_STATUS_1 if self._cmd_phase[bus] == 0 else CMD_READ_STATUS_2

    def tick(self, tick: int, now_ns: int, motion_active: Union[bool, Mapping[str, bool]] = False
             ) -> List[SlowStatusQuery]:
        """Advance to ``tick``; run the drop / timeout checks and return this tick's queries (<= 1 per bus)."""
        self.tick_now = int(tick)
        out: List[SlowStatusQuery] = []
        for bus in self.buses:
            motion = bool(motion_active if isinstance(motion_active, bool) else motion_active.get(bus, False))
            self._check_drop(bus, motion)
            self._check_timeouts(bus)
            if self.bus_suspended[bus]:
                self.polling_since_tick[bus] = None
                continue
            if (self.tick_now % self.cfg.poll_every_n_ticks) != 0:
                continue
            cmd = self._cmd_for(bus, motion)
            if cmd is None:
                self.polling_since_tick[bus] = None
                continue
            q = self._next_query(bus, cmd)
            if q is None:
                self.polling_since_tick[bus] = None
                continue
            if self.polling_since_tick[bus] is None:
                self.polling_since_tick[bus] = self.tick_now
            if motion:
                self._pending[bus].append(_Pending(q.slot, q.motor_id, q.cmd, self.tick_now))
            self._last_cmd[bus] = q.cmd
            self._last_slot[bus] = q.slot
            self.queries_sent[bus] += 1
            out.append(q)
        return out

    def _next_query(self, bus: str, cmd: int) -> Optional[SlowStatusQuery]:
        entries = self._entries[bus]
        for _ in range(len(entries)):
            i = self._cursor[bus]
            slot, mid = entries[i]
            self._cursor[bus] = (i + 1) % len(entries)
            if self._cursor[bus] == 0:
                self._cmd_phase[bus] ^= 1
            if self.motor_suspended[slot]:
                continue
            can_id, data = encode_status_request(mid, cmd)
            return SlowStatusQuery(bus=bus, slot=slot, motor_id=mid, cmd=cmd, can_id=can_id, data=data)
        return None

    # --- RX ---------------------------------------------------------------------------
    def on_can_frame(self, bus: str, can_id: int, data: bytes, now_ns: int
                     ) -> Optional[Union[Status1Reply, Status2Reply, str]]:
        """Ingest one received frame. Returns the decoded status reply, ``"mit"`` for a 0x500 reply, else ``None``.

        Malformed 0x9A / 0x9C replies are counted in :attr:`rx_errors` and dropped (never raise into the RT loop).
        Unsolicited 0x9A frames (RMD 0x20 "error status transmission" sends them every 100 ms while in error) are
        accepted like replies and counted in :attr:`unsolicited_9a`.
        """
        cid = int(can_id)
        if bus not in self._entries:
            return None
        if MIT_REPLY_BASE + MOTOR_ID_MIN <= cid <= MIT_REPLY_BASE + MOTOR_ID_MAX:
            slot = self._id_to_slot.get((bus, cid - MIT_REPLY_BASE))
            if slot is None:
                return None
            self.last_mit_tick[slot] = self.tick_now
            # a 0x500 in a later tick than the query: the motor stayed in motion mode
            self._pending[bus] = [p for p in self._pending[bus] if not (p.slot == slot and self.tick_now > p.tick)]
            return "mit"
        if not RMD_REPLY_BASE + MOTOR_ID_MIN <= cid <= RMD_REPLY_BASE + MOTOR_ID_MAX:
            return None
        b = bytes(data) if isinstance(data, (bytes, bytearray, memoryview)) else b""
        if not b or b[0] not in SLOW_STATUS_CMDS:
            return None  # another RMD reply (0xA1, 0x80, ...): not ours
        slot = self._id_to_slot.get((bus, cid - RMD_REPLY_BASE))
        if slot is None:
            self.rx_errors += 1
            return None
        try:
            rep = decode_status_reply(cid, b)
        except ValueError:
            self.rx_errors += 1
            return None
        if isinstance(rep, Status1Reply) and not self._was_queried(bus, slot, CMD_READ_STATUS_1):
            self.unsolicited_9a += 1
        self.replies_rx[bus] += 1
        self._ingest(slot, rep, int(now_ns))
        return rep

    def _was_queried(self, bus: str, slot: int, cmd: int) -> bool:
        """True when the most recent query on ``bus`` was ``cmd`` to ``slot`` (else a 0x9A is unsolicited)."""
        return self._last_slot[bus] == slot and self._last_cmd[bus] == cmd

    def _ingest(self, slot: int, rep: Union[Status1Reply, Status2Reply], now_ns: int) -> None:
        self.temperature_c[slot] = float(rep.temperature_c)
        self.last_status_ns[slot] = now_ns
        self.last_status_tick[slot] = self.tick_now
        if isinstance(rep, Status1Reply):
            self.last_9a_ns[slot] = now_ns
            self.voltage_v[slot] = rep.voltage_v
            self.error_flags[slot] = np.uint16(rep.error_state)
            fatal, _, _ = classify_error_state(rep.error_state, self.cfg.fatal_mask)
            if fatal:
                self._latch(slot, FaultReason.ERROR_STATE)
        else:
            self.last_9c_ns[slot] = now_ns
            self.iq_a_raw[slot] = rep.iq_a
        self._thermal(slot)

    def _thermal(self, slot: int) -> None:
        t = self.temperature_c[slot]
        if not np.isfinite(t):
            return
        if t >= self.cfg.temp_trip_c:
            self._latch(slot, FaultReason.THERMAL_TRIP)
        if t >= self.cfg.temp_warn_c:
            self.thermal_warn[slot] = True
        elif t < self.cfg.temp_warn_c - self.cfg.temp_warn_clear_hysteresis_c:
            self.thermal_warn[slot] = False

    def _latch(self, slot: int, reason: FaultReason) -> None:
        self.fault[slot] = MOTOR_FAULT_FAULTED
        self.fault_reason[slot] |= int(reason)

    # --- checks -----------------------------------------------------------------------
    def _check_drop(self, bus: str, motion: bool) -> None:
        if not motion:
            self._pending[bus] = []
            return
        keep: List[_Pending] = []
        for p in self._pending[bus]:
            if self.last_mit_tick[p.slot] > p.tick:
                continue
            if self.tick_now - p.tick >= self.cfg.drop_detect_ticks:
                self.interleave_drop_detected = True
                self.interleave_drop_events.append((self.tick_now, bus, p.slot, p.cmd))
                self._latch(p.slot, FaultReason.INTERLEAVE_DROP)
                if self.cfg.suspend_scope == "bus":
                    self.bus_suspended[bus] = True
                else:
                    self.motor_suspended[p.slot] = True
                continue
            keep.append(p)
        self._pending[bus] = [] if self.bus_suspended[bus] else keep

    def _check_timeouts(self, bus: str) -> None:
        since = self.polling_since_tick[bus]
        if since is None:
            return
        limit = self.status_timeout_ticks(bus)
        for slot, _ in self._entries[bus]:
            if self.motor_suspended[slot]:
                continue
            ref = max(int(self.last_status_tick[slot]), since)
            if self.tick_now - ref > limit:
                self._latch(slot, FaultReason.STATUS_TIMEOUT)

    # --- operator actions ---------------------------------------------------------------
    def clear_faults(self, slots: Optional[Iterable[int]] = None) -> List[int]:
        """Clear latched faults whose cause is gone (operator re-arm). Returns the slots that stay faulted.

        A slot stays faulted while its last ``errorState`` still has a fatal bit, its temperature is still at or above
        the trip, or it carries an interleave drop (cleared only by :meth:`resume_polling`).
        """
        idx = range(self.cfg.num_slots) if slots is None else [int(s) for s in slots]
        still: List[int] = []
        for s in idx:
            if not self.fault[s]:
                continue
            fatal, _, _ = classify_error_state(int(self.error_flags[s]), self.cfg.fatal_mask)
            hot = bool(np.isfinite(self.temperature_c[s]) and self.temperature_c[s] >= self.cfg.temp_trip_c)
            dropped = bool(self.fault_reason[s] & int(FaultReason.INTERLEAVE_DROP))
            if fatal or hot or dropped:
                still.append(s)
                continue
            self.fault[s] = MOTOR_FAULT_OK
            self.fault_reason[s] = 0
        for b in self.buses:
            if self.polling_since_tick[b] is not None:
                self.polling_since_tick[b] = self.tick_now
        return still

    def resume_polling(self, bus: Optional[str] = None) -> None:
        """Bench / operator only: un-suspend polling after an interleave drop was understood (item 84)."""
        for b in (self.buses if bus is None else (bus,)):
            self.bus_suspended[b] = False
            for s, _ in self._entries[b]:
                self.motor_suspended[s] = False
                self.fault_reason[s] &= ~int(FaultReason.INTERLEAVE_DROP) & 0xFF
                if self.fault_reason[s] == 0:
                    self.fault[s] = MOTOR_FAULT_OK
        self.interleave_drop_detected = any(self.bus_suspended.values()) or bool(self.motor_suspended.any())

    # --- outputs ----------------------------------------------------------------------
    def status_age_us(self, now_ns: int) -> np.ndarray:
        """Per-slot age of the last 0x9A/0x9C sample [us]; :data:`MOTOR_AGE_UNKNOWN` when never sampled."""
        out = np.full(self.cfg.num_slots, MOTOR_AGE_UNKNOWN, dtype=np.uint32)
        ok = self.last_status_ns > 0
        ages = (int(now_ns) - self.last_status_ns[ok]) // 1000
        out[ok] = np.clip(ages, 0, MOTOR_AGE_UNKNOWN - 1).astype(np.uint32)
        return out

    def iq_a(self, now_ns: int, max_age_us: Optional[int] = None) -> np.ndarray:
        """Last 0x9C ``iq`` [A] per slot, ``nan`` when never seen or older than ``max_age_us``.

        Feed into :func:`dropbear_wbc.sdk.types.tau_est_with_iq_fallback` with per-slot ``Kt``; a ``nan`` propagates
        into a ``nan`` torque for railed slots without a fresh ``iq``, which consumers must treat as unknown.
        """
        out = self.iq_a_raw.copy()
        if max_age_us is not None:
            age = (int(now_ns) - self.last_9c_ns) // 1000
            out[(self.last_9c_ns <= 0) | (age > int(max_age_us))] = np.nan
        return out

    def apply_iq_substitution(
        self,
        state: LowState,
        now_ns: int,
        kt_nm_per_a: Any,
        *,
        sign: Any = 1.0,
        max_age_us: Optional[int] = None,
    ) -> np.ndarray:
        """Substitute ``sign * iq * Kt`` for railed slots (``tau_valid == 0``) using fresh 0x9C ``iq`` (item 507).

        For each slot where ``state.motor.tau_valid == 0``, ``iq`` is fresh (not older than ``max_age_us``, defaulting
        to that slot's per-bus ``status_timeout_ticks`` ceiling) and ``kt_nm_per_a`` is positive finite: writes
        ``tau_est = sign * iq * Kt``, ``tau_valid = 1``, ``tau_src = TAU_SRC_IQ_KT``. Railed slots without fresh ``iq``
        or known ``Kt`` stay ``tau_valid = 0`` and ``tau_src = TAU_SRC_DIRECT`` (``MotorStateBlock.validate()`` rejects
        ``tau_src = 1`` with ``tau_valid = 0``). Non-railed slots are untouched. Returns bool mask of substituted slots."""
        m = state.motor
        n = self.cfg.num_slots
        if len(m) != n:
            raise ValueError(f"LowState.motor has {len(m)} slots, scheduler has {n}")
        if max_age_us is not None:
            iq = self.iq_a(now_ns, max_age_us=int(max_age_us))
        else:
            iq = self.iq_a_raw.copy()
            age_us = (int(now_ns) - self.last_9c_ns) // 1000
            iq[(self.last_9c_ns <= 0) | (age_us < 0) | (age_us > self.slot_max_age_us())] = np.nan
        kt = np.broadcast_to(np.asarray(kt_nm_per_a, dtype=np.float64), (n,))
        sgn = np.broadcast_to(np.asarray(sign, dtype=np.float64), (n,))
        railed = np.asarray(m.tau_valid, dtype=np.uint8) == 0
        can_sub = railed & np.isfinite(iq) & np.isfinite(kt) & (kt > 0.0) & np.isfinite(sgn)
        if np.any(can_sub):
            sub_tau = tau_est_with_iq_fallback(m.tau_est, (~can_sub).astype(np.uint8), sgn * iq, kt)
            m.tau_est[can_sub] = sub_tau[can_sub]
            m.tau_valid[can_sub] = 1
            m.tau_src[can_sub] = TAU_SRC_IQ_KT
        unresolved = railed & ~can_sub
        if np.any(unresolved):
            m.tau_src[unresolved] = TAU_SRC_DIRECT
        return can_sub

    def apply_to_lowstate(
        self,
        state: LowState,
        now_ns: int,
        *,
        kt_nm_per_a: Any = None,
        sign: Any = 1.0,
        iq_max_age_us: Optional[int] = None,
    ) -> LowState:
        """Write temperature (slots with a sample), error_flags, fault and status_age_us into ``state.motor``.

        When ``kt_nm_per_a`` is provided, also runs :meth:`apply_iq_substitution` so railed slots (``tau_valid == 0``)
        with fresh 0x9C ``iq`` get ``tau_est = sign * iq * Kt``, ``tau_valid = 1`` and ``tau_src = TAU_SRC_IQ_KT``."""
        m = state.motor
        if len(m) != self.cfg.num_slots:
            raise ValueError(f"LowState.motor has {len(m)} slots, scheduler has {self.cfg.num_slots}")
        m.ensure_status()
        have = np.isfinite(self.temperature_c)
        m.temperature[have] = self.temperature_c[have].astype(np.float32)
        m.error_flags[:] = self.error_flags
        m.fault[:] = self.fault
        m.status_age_us[:] = self.status_age_us(now_ns)
        if kt_nm_per_a is not None:
            self.apply_iq_substitution(state, now_ns, kt_nm_per_a, sign=sign, max_age_us=iq_max_age_us)
        return state

    def diagnostics(self, now_ns: int) -> Dict[str, object]:
        return {
            "buses": {b: {"motors": self.bus_size(b), "suspended": self.bus_suspended[b],
                          "queries_sent": self.queries_sent[b], "replies_rx": self.replies_rx[b],
                          "polling": self.polling_since_tick[b] is not None} for b in self.buses},
            "faulted_slots": np.flatnonzero(self.fault).tolist(),
            "fault_reasons": {int(s): int(self.fault_reason[s]) for s in np.flatnonzero(self.fault)},
            "thermal_warn_slots": np.flatnonzero(self.thermal_warn).tolist(),
            "max_status_age_us": int(self.status_age_us(now_ns).max()),
            "interleave_drop_detected": self.interleave_drop_detected,
            "rx_errors": self.rx_errors,
            "unsolicited_9a": self.unsolicited_9a,
        }


# --------------------------------------------------------------------------------------
# Bus load and latency budget
# --------------------------------------------------------------------------------------
CAN_BITRATE_BPS = 1_000_000
CAN_IFS_BITS = 3


def can_frame_bits(dlc: int = 8, worst_case: bool = True, include_ifs: bool = True) -> int:
    """Classical CAN 2.0A (11-bit ID) data frame length in bits.

    Unstuffed: SOF 1 + ID 11 + RTR 1 + IDE 1 + r0 1 + DLC 4 + data 8*dlc + CRC 15 + CRC delim 1 + ACK 2 + EOF 7
    = 44 + 8*dlc. Stuffing applies to the 34 + 8*dlc bits from SOF to the end of the CRC; the worst case adds
    floor((34 + 8*dlc - 1) / 4). DLC 8: 108 nominal, 132 worst-case; +3 intermission -> 111 / 135.
    """
    if not 0 <= int(dlc) <= 8:
        raise ValueError("dlc must be 0..8")
    bits = 44 + 8 * int(dlc)
    if worst_case:
        bits += (34 + 8 * int(dlc) - 1) // 4
    return bits + (CAN_IFS_BITS if include_ifs else 0)


CAN_NOMINAL_BITS_PER_FRAME = can_frame_bits(8, worst_case=False)   # 111
CAN_WORST_BITS_PER_FRAME = can_frame_bits(8, worst_case=True)      # 135 (= hal_timing.CAN_WORST_BITS_PER_FRAME)
BUS_LOAD_CEILING = 0.70
"""Design ceiling for a 1 Mbit/s bus (headroom for error frames / retransmits and RX-buffer drain)."""


@dataclass(frozen=True)
class BusLoad:
    """Per-bus frame rates [frames/s] and load fractions (0-1) at ``bitrate_bps``."""

    bus: str
    motors: int
    mit_fps: float
    l2_fps: float
    slow_fps: float
    bitrate_bps: int = CAN_BITRATE_BPS

    @property
    def total_fps(self) -> float:
        return self.mit_fps + self.l2_fps + self.slow_fps

    def load(self, part: str = "total", worst_case: bool = True) -> float:
        fps = {"mit": self.mit_fps, "l2": self.l2_fps, "slow": self.slow_fps, "total": self.total_fps}[part]
        bits = CAN_WORST_BITS_PER_FRAME if worst_case else CAN_NOMINAL_BITS_PER_FRAME
        return fps * bits / self.bitrate_bps

    def to_dict(self) -> Dict[str, float]:
        d: Dict[str, float] = {"motors": float(self.motors), "mit_fps": self.mit_fps, "l2_fps": self.l2_fps,
                               "slow_fps": self.slow_fps}
        for wc, tag in ((False, "nominal"), (True, "worst")):
            for part in ("mit", "l2", "slow", "total"):
                d[f"{part}_{tag}_pct"] = 100.0 * self.load(part, wc)
        return d


def compute_bus_load(motors: int, *, bus: str = "bus", hal_hz: float = 200.0, extra_mit_rounds_hz: float = 0.0,
                     l2_hb_hz: float = 200.0, l2_status_hz: float = 10.0, slow_status: bool = True,
                     slow_poll_every_n_ticks: int = 1, bitrate_bps: int = CAN_BITRATE_BPS) -> BusLoad:
    """Frame budget for one bus.

    MIT: ``motors`` x (0x400 cmd + 0x500 reply) per round at ``hal_hz + extra_mit_rounds_hz`` (item 144 immediate
    LowCmd TX can add up to 50 rounds/s). L2: 0x7E0 heartbeat + 0x7E5 status (0 on a bus without a safety node).
    Slow status: 1 request + 1 reply every ``slow_poll_every_n_ticks`` ticks.
    """
    if motors < 0 or hal_hz <= 0 or slow_poll_every_n_ticks < 1 or extra_mit_rounds_hz < 0:
        raise ValueError("invalid bus-load arguments")
    mit = 2.0 * motors * (hal_hz + extra_mit_rounds_hz)
    l2 = float(l2_hb_hz + l2_status_hz)
    slow = (2.0 * hal_hz / slow_poll_every_n_ticks) if slow_status else 0.0
    return BusLoad(bus=bus, motors=int(motors), mit_fps=mit, l2_fps=l2, slow_fps=slow, bitrate_bps=int(bitrate_bps))


def compute_bus_loads(bus_map: BusMap = DEFAULT_BUS_MAP, l2_buses: Sequence[str] = DEFAULT_L2_BUSES,
                      **kw: float) -> Dict[str, BusLoad]:
    """:func:`compute_bus_load` for every bus of ``bus_map`` (L2 frames only on ``l2_buses``)."""
    out: Dict[str, BusLoad] = {}
    for b, entries in bus_map.items():
        args = dict(kw)
        if b not in l2_buses:
            args["l2_hb_hz"] = 0.0
            args["l2_status_hz"] = 0.0
        out[b] = compute_bus_load(len(entries), bus=b, **args)
    return out


def refresh_budget(motors_on_bus: int, mode: SlowStatusMode = SlowStatusMode.ALTERNATE, tick_hz: float = 200.0,
                   poll_every_n_ticks: int = 1, status_timeout_rounds: int = 3) -> Dict[str, float]:
    """Per-motor refresh periods and worst-case detection latencies [ms] for one bus.

    ``temp_period_ms``: between temperature samples of one motor (both replies carry it). ``flags_period_ms``:
    between ``errorState`` samples (0x9A); ``iq_period_ms``: between ``iq`` samples (0x9C); ``inf`` when never.
    Worst-case detection = one full period (the condition appears just after a sample) + 1 tick reply latency.
    ``timeout_ms``: silent-motor fault latency (``status_timeout_rounds`` full rounds).
    """
    m = SlowStatusMode(mode)
    tick = 1000.0 / tick_hz
    lap = motors_on_bus * tick * poll_every_n_ticks
    inf = float("inf")
    if m is SlowStatusMode.STATUS_1_ONLY:
        flags, iq = lap, inf
    elif m is SlowStatusMode.STATUS_2_ONLY:
        flags, iq = inf, lap
    else:
        flags, iq = 2 * lap, 2 * lap
    return {"temp_period_ms": lap, "flags_period_ms": flags, "iq_period_ms": iq,
            "thermal_detect_worst_ms": lap + tick, "fault_detect_worst_ms": flags + tick,
            "timeout_ms": status_timeout_rounds * lap}


__all__ = [
    "BUS_LOAD_CEILING", "BusLoad", "BusMap", "CAN_BITRATE_BPS", "CAN_NOMINAL_BITS_PER_FRAME",
    "CAN_WORST_BITS_PER_FRAME", "CMD_READ_STATUS_1", "CMD_READ_STATUS_2", "DEFAULT_BUS_MAP", "DEFAULT_L2_BUSES",
    "FaultReason", "InterleavePolicy", "MIT_CMD_BASE", "MIT_REPLY_BASE", "RMD_FATAL_FLAGS_DEFAULT",
    "RMD_LEVEL1_FLAGS", "RMD_LEVEL2_FLAGS", "RMD_REPLY_BASE", "RMD_REQ_BASE", "RmdErrorFlag", "SlowStatusConfig",
    "SlowStatusMode", "SlowStatusQuery", "SlowStatusScheduler", "Status1Reply", "Status2Reply",
    "THERMAL_TRIP_C_DEFAULT", "THERMAL_WARN_C_DEFAULT", "can_frame_bits", "classify_error_state",
    "compute_bus_load", "compute_bus_loads", "decode_read_status_1", "decode_read_status_2", "decode_status_reply",
    "encode_read_status_1", "encode_read_status_1_reply", "encode_read_status_2", "encode_read_status_2_reply",
    "encode_status_request", "refresh_budget",
]
