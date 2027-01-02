"""Item 539: the deploy CLIs share one finite-float argparse type and reject NaN/+-inf before opening a transport;
the Python configs and APIs behind them raise ValueError. Finite zero/negative disable values are preserved."""
from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import sdk_test_paths  # noqa: F401
from dropbear_wbc.deploy import config as C
from dropbear_wbc.sdk import cli_args
from dropbear_wbc.sdk.target_ramp import TargetRamp
from dropbear_wbc.sdk.types import TickStallError, TickStallWatch

ROOT = Path(__file__).resolve().parents[1]
FLAGS = {
    "policy_runner": ["motion-fps", "velocity-cmd", "tick-dt", "duration", "passive-s", "hold-s", "move-s",
                      "arm-wait-s", "imu-max-age-ms", "fall-tilt-rad", "fall-height-m", "state-max-age-ms",
                      "connect-timeout-s", "state-timeout-s", "tick-stall-s", "settle-window-s",
                      "motor-tau-max-age-ms", "motor-status-max-age-ms"],
    "teleop_arm": ["duration", "rate", "tick-dt", "move-in-s", "settle-s", "home-s", "amplitude", "period", "ramp-s",
                   "roll-amplitude", "hold-s", "pose-move-s", "xr-scale", "ik-rot-weight", "ik-restart-mm",
                   "max-joint-vel", "kp-shoulder", "kd-shoulder", "kp-elbow", "kd-elbow", "kp-wrist", "kd-wrist",
                   "leg-gain-scale", "connect-timeout-s", "state-timeout-s", "tick-stall-s", "analysis-skip-s"],
    "newton_bridge": ["hang-clearance", "render-hz", "duration", "max-wall-s", "sim-dt", "watchdog-ms",
                      "target-ramp-ms", "damping-kd", "wait-timeout-s", "lockstep-timeout-ms", "lockstep-resend-ms",
                      "status-every-s", "passive-damping", "presettle-s", "diag-eq-solref", "sensor-policy-hz"],
}
VEC = {"velocity-cmd": 3, "amplitude": 3, "diag-eq-solref": 2}
BAD = ["nan", "-nan", "NaN", "inf", "+inf", "Infinity", "-inf", "1e999"]
NONFINITE = [float("nan"), float("inf"), float("-inf")]


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MODS = {t: _load(ROOT / "tools" / f"{t}.py", f"finite539_{t}") for t in FLAGS}


def argv(flag, value, index=0):
    n = VEC.get(flag, 1)
    if n == 1:
        return [f"--{flag}={value}"]
    vals = ["0.5"] * n
    vals[index] = str(value)
    return [f"--{flag}", *vals]


@pytest.mark.parametrize("tool,flag", [(t, f) for t in FLAGS for f in FLAGS[t]])
def test_cli_rejects_nonfinite_and_keeps_finite(tool, flag, capsys):
    m = MODS[tool]
    dest = flag.replace("-", "_")
    for value in BAD:
        for index in range(VEC.get(flag, 1)):
            with pytest.raises(SystemExit) as e:
                m.parse_args(argv(flag, value, index))
            assert e.value.code == 2
            err = capsys.readouterr().err
            if flag in VEC and value in ("-nan", "-inf"):
                # argparse already refuses a vector element such as -inf as an unknown option; still exit 2
                assert f"--{flag}" in err
            else:
                assert "must be a finite number" in err and f"--{flag}" in err
    for value in ("0", "-1", "0.25"):
        if flag in VEC and value == "-1":
            assert cli_args.finite_float(value) == -1.0
            continue
        got = getattr(m.parse_args(argv(flag, value)), dest)
        assert (got[0] if VEC.get(flag) else got) == float(value)


@pytest.mark.parametrize("tool", list(FLAGS))
def test_every_float_option_uses_the_shared_type(tool, monkeypatch):
    captured = []
    orig = argparse.ArgumentParser.parse_args

    def spy(self, *a, **k):
        captured.extend(self._actions)
        return orig(self, *a, **k)

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", spy)
    MODS[tool].parse_args([])
    float_actions = [a for a in captured if a.type in (float, cli_args.finite_float)]
    assert {a.option_strings[0][2:] for a in float_actions} == set(FLAGS[tool])
    assert all(a.type is cli_args.finite_float for a in float_actions)


def test_shared_types_and_low_level_example():
    ex = _load(ROOT / "scripts/examples/dropbear_low_level_example.py", "finite539_example")
    assert ex.finite_float is cli_args.finite_float
    assert cli_args.finite_float("-2.5") == -2.5
    assert cli_args.positive_finite_float("2") == 2.0
    for bad in ("nan", "inf", "-inf", "abc", "0", "-1"):
        with pytest.raises(argparse.ArgumentTypeError):
            cli_args.positive_finite_float(bad)


@pytest.mark.parametrize("tool", list(FLAGS))
def test_main_exits_before_transport(tool, monkeypatch, capsys):
    m = MODS[tool]

    def forbidden(*a, **k):
        raise AssertionError("transport or lock opened for a nonfinite argument")

    monkeypatch.setattr(m, "ChannelSubscriber", forbidden)
    monkeypatch.setattr(m, "ChannelPublisher", forbidden)
    if tool == "newton_bridge":
        monkeypatch.setattr(m, "GpuLock", forbidden)
    for value in ("nan", "inf", "-inf"):
        with pytest.raises(SystemExit) as e:
            m.main([f"--duration={value}"])
        assert e.value.code == 2
        assert "must be a finite number" in capsys.readouterr().err


def test_subprocess_rejects_before_connecting():
    p = subprocess.run([sys.executable, str(ROOT / "tools/policy_runner.py"), "--state-timeout-s", "nan"],
                       capture_output=True, text=True, timeout=120)
    assert p.returncode == 2, p.stderr
    assert "must be a finite number" in p.stderr
    assert "[runner]" not in p.stdout


@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_timing_limit_float_must_be_finite(value, capsys):
    pr = MODS["policy_runner"]
    with pytest.raises(SystemExit) as e:
        pr.parse_args(["--clock", "wall", f"--timing-limit=max_p99_late_ms={value}"])
    assert e.value.code == 2
    assert "must be a finite number" in capsys.readouterr().err
    assert pr.parse_args(["--clock", "wall", "--timing-limit=max_p99_late_ms=3"]).timing_limits["max_p99_late_ms"] == 3.0


def test_disable_values_keep_their_meaning():
    pr, te, nb = (MODS[t] for t in FLAGS)
    a = pr.parse_args(["--tick-stall-s=0", "--arm-wait-s=0", "--imu-max-age-ms=-1", "--state-max-age-ms=0",
                       "--motor-tau-max-age-ms=0", "--motor-status-max-age-ms=-1"])
    cfg, _ = pr.build(a)
    assert cfg.fsm.imu_max_age_s is None and cfg.fsm.state_max_age_s is None
    assert cfg.fsm.motor_tau_max_age_s is None and cfg.fsm.motor_status_max_age_s is None
    assert a.tick_stall_s == 0 and a.arm_wait_s == 0
    assert te.parse_args(["--duration=0"]).duration == 0
    b = nb.parse_args(["--duration=0", "--max-wall-s=0", "--target-ramp-ms=0", "--lockstep-resend-ms=0"])
    assert (b.duration, b.max_wall_s, b.target_ramp_ms, b.lockstep_resend_ms) == (0.0, 0.0, 0.0, 0.0)
    assert pr.parse_args([]).move_s is None and nb.parse_args([]).damping_kd is None
    w = TickStallWatch(1, 0.0, now=0.0)
    w.check(1, now=1e6)
    with pytest.raises(TickStallError):
        TickStallWatch(1, 0.5, now=0.0).check(1, now=1.0)
    assert TargetRamp.from_ms(0.0, 0.002).n == 1
    assert TargetRamp.from_ms(20.0, 0.002).n == 10


@pytest.mark.parametrize("value", NONFINITE)
def test_runner_build_rejects_nonfinite_namespace(value):
    pr = MODS["policy_runner"]
    for flag in FLAGS["policy_runner"]:
        a = pr.parse_args([])
        setattr(a, flag.replace("-", "_"), [0.0, value, 0.0] if flag == "velocity-cmd" else value)
        with pytest.raises(ValueError, match="finite"):
            pr.build(a)


FSM_FIELDS = [
    ("move_to_default_s", "move_to_default_s"),
    ("imu_max_age_s", "imu_max_age_ms"),
    ("state_max_age_s", "state_max_age_ms"),
    ("motor_tau_max_age_s", "motor_tau_max_age_ms"),
    ("motor_status_max_age_s", "motor_status_max_age_ms"),
]


@pytest.mark.parametrize("field,key", FSM_FIELDS)
@pytest.mark.parametrize("value", NONFINITE)
def test_fsm_config_rejects_nonfinite(field, key, value):
    from dropbear_wbc.deploy.fsm import DeployController

    with pytest.raises(ValueError, match=field):
        C.FsmCfg(**{field: value})
    with pytest.raises(ValueError, match=field):
        C._fsm_from({key: value})
    cfg = C.hold_config(None)
    setattr(cfg.fsm, field, value)  # assigned after construction
    with pytest.raises(ValueError, match=field):
        cfg.validate()
    with pytest.raises(ValueError, match=field):
        DeployController(cfg)


def test_fsm_config_none_still_disables():
    f = C._fsm_from({"imu_max_age_ms": None, "state_max_age_ms": None, "motor_tau_max_age_ms": None,
                     "motor_status_max_age_ms": None})
    assert (f.imu_max_age_s, f.state_max_age_s, f.motor_tau_max_age_s, f.motor_status_max_age_s) == (None,) * 4


@pytest.mark.parametrize("value", NONFINITE)
def test_library_apis_reject_nonfinite(value, tmp_path):
    from dropbear_wbc.deploy.fsm import DeployController
    from dropbear_wbc.deploy.motion import load_runtime_motion
    from dropbear_wbc.newton_sim.plant import DropbearNewtonPlant, PlantConfig
    from dropbear_wbc.newton_sim.sensor_gate import bridge_sensor_tick_error, make_sensor_model, policy_steps_per_bridge

    with pytest.raises(ValueError, match="stall_s"):
        TickStallWatch(0, value, now=0.0)
    with pytest.raises(ValueError, match="ramp_ms"):
        TargetRamp.from_ms(value, 0.002)
    with pytest.raises(ValueError, match="velocity_command"):
        DeployController(C.hold_config(None), velocity_command=np.array([0.0, value, 0.0]))
    for name in ("hang_clearance", "sim_dt", "presettle_s", "passive_damping"):
        with pytest.raises(ValueError, match=name):
            PlantConfig(**{name: value})
    with pytest.raises(ValueError, match="diag_eq_solref"):
        PlantConfig(diag_eq_solref=(0.02, value))
    pc = PlantConfig()
    pc.passive_damping = value
    with pytest.raises(ValueError, match="passive_damping"):
        DropbearNewtonPlant(pc)  # fails before Newton is imported
    with pytest.raises(ValueError, match="policy_hz"):
        make_sensor_model("motion_mode", policy_hz=value)
    with pytest.raises(ValueError, match="policy_hz"):
        policy_steps_per_bridge(0.002, value)
    assert "--sensor-policy-hz" in bridge_sensor_tick_error(0.002, 1, value)
    csv = tmp_path / "m.csv"
    csv.write_text("")
    with pytest.raises(ValueError, match="fps"):
        load_runtime_motion(C.MotionCfg(source="runtime"), csv, (), 0.02, fps=value)


@pytest.mark.parametrize("value", NONFINITE)
def test_teleop_api_rejects_nonfinite_gains_and_device_parameters(value):
    te = MODS["teleop_arm"]
    for name in ("leg_gain_scale", "kp_shoulder", "kd_shoulder", "kp_elbow", "kd_elbow", "kp_wrist", "kd_wrist"):
        a = te.parse_args([])
        setattr(a, name, value)
        with pytest.raises(ValueError, match="finite"):
            te.gains(a)
    for name in ("hold_s", "pose_move_s", "period", "ramp_s", "roll_amplitude", "xr_scale", "amplitude"):
        a = te.parse_args([])
        setattr(a, name, [value, 0.0, 0.0] if name == "amplitude" else value)
        with pytest.raises(ValueError, match="finite"):
            te.build_device(a, None, None)
    kp, kd, _ = te.gains(te.parse_args(["--kp-shoulder=100", "--kd-shoulder=2"]))
    assert kp[12] == 100 and kd[12] == 2
