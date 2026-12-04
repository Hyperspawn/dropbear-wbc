"""--sensor-map: per-motor motion-mode q quantum in the Newton bridge LowState (item 443; no Isaac/Newton plant)."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import sdk_test_paths  # noqa: F401
from dropbear_wbc.newton_sim.imu import LowStateAssembler
from dropbear_wbc.newton_sim.sensor_gate import PolicyGatedSensorModel, make_sensor_model
from dropbear_wbc.newton_sim.sensor_model import PROFILES, SensorErrorModel, motion_mode_profile_for_map
from dropbear_wbc.robots import hw_motor_specs as hs
from dropbear_wbc.sdk import motors

_BRIDGE = Path(__file__).resolve().parents[1] / "tools" / "newton_bridge.py"
_spec = importlib.util.spec_from_file_location("newton_bridge_443", _BRIDGE)
_bridge = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_bridge)
parse_args = _bridge.parse_args

HW = "final_2026_11_27"
V39 = hs.SENSOR_JOINT_Q_LSB_V39


def _v44_slots(map_name):
    return [i for i, j in enumerate(motors.MOTOR_NAMES)
            if hs.MOTION_MODE_PROTOCOL[hs.JOINT_MOTOR_MAPS[map_name][j]] == "RMD-V4.4"]


def test_motor_order_is_one_contract():
    # the quantum tuple is built in hw_motor_specs.MOTOR_NAMES order; the plant reads motor_q in sdk motors order
    assert tuple(hs.MOTOR_NAMES) == tuple(motors.MOTOR_NAMES)
    assert len(motors.MOTOR_NAMES) == motors.NUM_MOTORS == 22


def test_parse_args_sensor_map():
    a = parse_args(["--sensor-profile", "motion_mode", "--sensor-map", HW])
    assert a.sensor_map == HW
    assert parse_args(["--sensor-profile", "center_0010", "--sensor-map", HW]).sensor_map == HW
    assert parse_args(["--sensor-profile", "motion_mode"]).sensor_map is None


@pytest.mark.parametrize("argv", [
    ["--sensor-map", HW],                                            # no profile
    ["--sensor-profile", "motion_mode", "--sensor-map", "nope"],     # unknown map
    ["--sensor-profile", "a1_reply", "--sensor-map", HW],            # 1 deg quantum is not motion mode
    ["--sensor-profile", "deployed_054", "--sensor-map", HW],
    ["--sensor-profile", "ideal", "--sensor-map", HW],
])
def test_parse_args_rejects(argv):
    with pytest.raises(SystemExit):
        parse_args(argv)


def test_make_sensor_model_joint_map():
    m = make_sensor_model("motion_mode", seed=0, joint_map=HW)
    lsb = np.asarray(m.cfg.joint_q_lsb)
    assert lsb.shape == (22,)
    assert lsb.tolist() == hs.motion_mode_q_lsbs(HW, unknown=V39)
    v44 = _v44_slots(HW)
    assert len(v44) == 14
    assert np.allclose(lsb[v44], 2 * 12.566 / 65535)
    assert np.all(lsb[[i for i in range(22) if i not in v44]] == V39)
    # V3.9-only map and no map: the scalar profile, unchanged
    assert make_sensor_model("motion_mode", seed=0, joint_map="cad_usd").cfg is PROFILES["motion_mode"]
    assert make_sensor_model("motion_mode", seed=0).cfg is PROFILES["motion_mode"]
    with pytest.raises(KeyError):
        make_sensor_model("motion_mode", joint_map="nope")
    with pytest.raises(ValueError):
        make_sensor_model("a1_reply", joint_map=HW)


def _readout(tick, q, dt=0.02):
    return SimpleNamespace(
        tick=tick, time_s=tick * dt, motor_q=np.asarray(q, float), motor_dq=np.zeros(22), motor_tau=np.zeros(22),
        neck_q=np.zeros(6), neck_dq=np.zeros(6), root_pos_w=np.array([0, 0, 1.0]),
        root_quat_wxyz=np.array([1.0, 0, 0, 0]), root_lin_vel_w=np.zeros(3), root_ang_vel_w=np.zeros(3),
        body_pos_w=np.zeros(0), body_quat_wxyz=np.zeros(0))


def _clean(cfg):
    # joint path only: no age, no stale hold, so the published q is quantize(q_true)
    from dataclasses import replace
    return replace(cfg, joint_age_ticks=(0.0, 0.0), joint_update_prob=1.0)


def test_lowstate_motor_q_on_per_slot_grid():
    """End to end through LowStateAssembler: each published motor q sits on its own slot's grid (MOTOR_NAMES order).
    A value placed on the V4.4 grid in a V4.4 slot is published exactly; the scalar profile moves it."""
    lsb = np.asarray(hs.motion_mode_q_lsbs(HW, unknown=V39))
    k = np.arange(1, 23) * 977.0                     # large counts so the two grids disagree by many micro-rad
    q_true = k * lsb
    per = SensorErrorModel(_clean(motion_mode_profile_for_map(HW)), tick_dt=0.02, seed=0)
    sca = SensorErrorModel(_clean(PROFILES["motion_mode"]), tick_dt=0.02, seed=0)
    out = {}
    for name, model in (("per", per), ("scalar", sca)):
        asm = LowStateAssembler(0.02, sensor_model=PolicyGatedSensorModel(model, 1))
        ls = asm.build(_readout(0, q_true), np.ones(22, dtype=np.uint8))
        out[name] = np.asarray(ls.motor.q, float)
    assert np.allclose(out["per"], q_true.astype(np.float32), atol=1e-6, rtol=0)
    v44 = _v44_slots(HW)
    other = [i for i in range(22) if i not in v44]
    assert np.allclose(out["scalar"][other], q_true[other].astype(np.float32), atol=1e-6, rtol=0)
    d = np.abs(out["scalar"][v44] - q_true[v44])
    assert d.min() > 1e-5, d                          # scalar 0.38e-3 grid misplaces every V4.4 slot


def test_bridge_run_path_uses_sensor_map():
    """tools/newton_bridge.py builds its model through bridge_sensor_model(args), so --sensor-map reaches the run."""
    src = _BRIDGE.read_text()
    assert src.count("raw = bridge_sensor_model(args)") == 1 and "make_sensor_model(args.sensor_profile" in src
    m = _bridge.bridge_sensor_model(parse_args(["--sensor-profile", "motion_mode", "--sensor-map", HW,
                                                "--sensor-seed", "3"]))
    assert list(m.cfg.joint_q_lsb) == hs.motion_mode_q_lsbs(HW, unknown=V39)
    assert _bridge.bridge_sensor_model(parse_args(["--sensor-profile", "motion_mode"])).cfg is PROFILES["motion_mode"]
