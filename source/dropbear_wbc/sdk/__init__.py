"""Unitree-style low-level SDK for Dropbear (``dropbear_hg-v1``, CONTRACTS section 6).

Importable with only numpy, msgpack and pyzmq; no simulator dependency. The transport names (pyzmq) load on first
use, so ``motors``/``types`` and :mod:`dropbear_wbc.deploy.config` also import in a Python without pyzmq, such as
Isaac Sim's (``tools/hw_stand_test.py --motor_pose_json``, item 390).
"""
from .motors import (DEFAULT_KD, DEFAULT_KD_MOTION_MODE, DEFAULT_KP, DEFAULT_POS, EFFORT_LIMIT, MOTION_MODE_KD_MAX,
                     MOTOR_NAMES, NECK_NAMES, NUM_MOTORS, NUM_NECK)
from .kd_field import (KD_CONTRACT, KD_FIELD_MAX, KD_SIDES, KdGains, WireKdError, check_wire_kd, damping_ratio_error,
                       export_kd_block, kd_field_from_kd_sim, kd_gains_from_field, kd_gains_from_sim,
                       kd_sim_from_kd_field, parse_kd_block, plant_kd_from_wire, sidecar_kd_fields)
from .signals import STOP_SIGNALS, install_stop_handler
from .types import (CmdDecodeDrops, CmdRejectReason, CmdRejects, ArmState, IMU_AGE_UNKNOWN, MOTOR_FAULT_FAULTED, MOTOR_FAULT_OK, SAMPLE_TIME_UNKNOWN, SampleTimes, MOTOR_AGE_UNKNOWN, MOTION_MODE_KP500_RAIL_ERR_RAD, MOTION_MODE_TAU_RAIL_NM,
                    TAU_SRC_DIRECT, TAU_SRC_IQ_KT, SCHEMA, CrcError, IMUState, LowCmd, LowState, MotorCmd, MotorCmdBlock, MotorMode, MotorState,
                    MotorStateBlock, SimState, TICK_MOD, TickUnwrapper, motion_mode_tau_valid, tau_est_with_iq_fallback,
                    tick_diff)
from .slow_status import (DEFAULT_CAN_LOAD_CEILING_PCT, InterleavePolicy, RmdErrorFlag, SPLIT_ARM_BUS_MAP,
                          SlowStatusConfig, SlowStatusMode, SlowStatusScheduler, compute_bus_load)
from .hal_timing import (BusTimingSpec, HalPhaseLockScheduler, HalTimingConfig, MultiBusHalScheduler,
                         build_bus_timing_specs, can_round_duration_us)
from .hal_guard import (
    CrossHostFreshnessConfig, CrossHostFreshnessResult, CrossHostFreshnessState, CrossHostTickFreshness,
    DampingFlushStep, HalLoopMonitor, HalLoopMonitorConfig, HalLowCmdWatchdog, LoopTickStatus,
    LowCmdWatchdogConfig, LowCmdWatchdogState, MIT_MAX_FIELD_KD, MotorReplyAgeConfig, MotorReplyAgeTracker,
    RunnerDampingFlush, RunnerDampingFlushConfig, WatchdogDecision, make_damping_lowcmd,
)

__all__ = [
    "DEFAULT_KD", "DEFAULT_KP", "DEFAULT_POS", "EFFORT_LIMIT", "MOTOR_NAMES", "NECK_NAMES", "NUM_MOTORS", "NUM_NECK",
    "LOWCMD", "LOWSTATE", "ChannelFactoryInitialize", "ChannelPublisher", "ChannelSubscriber", "Endpoints",
    "ZmqPublisher", "ZmqSubscriber", "IMU_AGE_UNKNOWN", "MOTOR_AGE_UNKNOWN", "MOTION_MODE_KP500_RAIL_ERR_RAD",
    "MOTION_MODE_TAU_RAIL_NM", "TAU_SRC_DIRECT", "TAU_SRC_IQ_KT", "SCHEMA", "ArmState", "CmdRejectReason", "CmdRejects", "SAMPLE_TIME_UNKNOWN", "SampleTimes", "CrcError", "IMUState", "LowCmd", "LowState",
    "MotorCmd", "MotorCmdBlock", "MotorMode", "MotorState", "MotorStateBlock", "SimState",
    "TICK_MOD", "TickUnwrapper", "motion_mode_tau_valid", "tau_est_with_iq_fallback", "tick_diff",
    "STOP_SIGNALS", "install_stop_handler",
    "MOTOR_FAULT_FAULTED", "MOTOR_FAULT_OK", "InterleavePolicy", "RmdErrorFlag", "SlowStatusConfig", "SlowStatusMode",
    "DEFAULT_CAN_LOAD_CEILING_PCT", "SPLIT_ARM_BUS_MAP", "SlowStatusScheduler", "compute_bus_load",
    "BusTimingSpec", "HalPhaseLockScheduler", "HalTimingConfig", "MultiBusHalScheduler",
    "build_bus_timing_specs", "can_round_duration_us",
    "CrossHostFreshnessConfig", "CrossHostFreshnessResult", "CrossHostFreshnessState", "CrossHostTickFreshness",
    "DampingFlushStep", "HalLoopMonitor", "HalLoopMonitorConfig", "HalLowCmdWatchdog", "LoopTickStatus",
    "LowCmdWatchdogConfig", "LowCmdWatchdogState", "MIT_MAX_FIELD_KD", "MotorReplyAgeConfig", "MotorReplyAgeTracker",
    "RunnerDampingFlush", "RunnerDampingFlushConfig", "WatchdogDecision", "make_damping_lowcmd",
    "DEFAULT_KD_MOTION_MODE", "MOTION_MODE_KD_MAX", "KD_CONTRACT", "KD_FIELD_MAX", "KD_SIDES", "KdGains", "WireKdError",
    "check_wire_kd", "damping_ratio_error", "export_kd_block", "kd_field_from_kd_sim", "kd_gains_from_field",
    "kd_gains_from_sim", "kd_sim_from_kd_field", "parse_kd_block", "plant_kd_from_wire", "sidecar_kd_fields",
]

_TRANSPORT_NAMES = frozenset({"LOWCMD", "LOWSTATE", "ChannelFactoryInitialize", "ChannelPublisher", "ChannelSubscriber",
                              "Endpoints", "ZmqPublisher", "ZmqSubscriber"})


def __getattr__(name: str):
    if name in _TRANSPORT_NAMES:
        from . import transport
        return getattr(transport, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
