"""tools/bench_leg_fit.py on synthetic bench logs with known answers (gate 5, docs/BENCH_LEG.md)."""
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

import sdk_test_paths  # noqa: F401

_spec = importlib.util.spec_from_file_location(
    "bench_leg_fit", Path(__file__).resolve().parents[1] / "tools" / "bench_leg_fit.py")
blf = importlib.util.module_from_spec(_spec)
sys.modules["bench_leg_fit"] = blf  # dataclasses look the module up
_spec.loader.exec_module(blf)

KNEE = "LL_knee_actuator_joint"
RNG = np.random.default_rng(0)


def _write(path, **cols):
    names = list(cols)
    arr = np.stack([cols[n] for n in names], axis=1)
    np.savetxt(path, arr, delimiter=",", header=",".join(names), comments="")
    return path


def _sweep(coulomb, viscous, n=2000):
    t = np.linspace(0, 20, n)
    dq = 0.6 * np.sin(2 * math.pi * t / 10)
    tau = coulomb * np.sign(dq) + viscous * dq + RNG.normal(0, 0.05, n)
    return t, np.zeros(n), dq, tau


def test_final_build_knee_is_the_x10_200():
    assert blf.motor_for(KNEE).name == "RMD-X10-P20-200-V4.1"
    with pytest.raises(ValueError):
        blf.motor_for("not_a_joint")


def test_friction_recovers_and_checks_the_dr():
    m = blf.motor_for(KNEE)
    t, q, dq, tau = _sweep(m.coulomb_friction, 0.2)
    c = blf.check("friction", {"t": t, "q": q, "dq": dq, "tau": tau}, KNEE)
    assert c.passed and abs(c.measured["coulomb_nm"] - m.coulomb_friction) < 0.05
    assert abs(c.measured["viscous_nms"] - 0.2) < 0.05
    t, q, dq, tau = _sweep(3.0 * m.coulomb_friction, 0.2)
    assert not blf.check("friction", {"t": t, "q": q, "dq": dq, "tau": tau}, KNEE).passed


def _chirp_log(delay_s, dt=0.002, T=6.0):
    t = np.arange(0, T, dt)
    cmd = 0.2 * np.sin(2 * math.pi * (0.5 + 1.0 * t) * t)
    q = np.interp(t - delay_s, t, cmd, left=cmd[0])
    return {"t": t, "q_cmd": cmd, "q": q, "dq": np.gradient(q, t), "tau": np.zeros_like(t)}


def test_delay_inside_and_outside_the_latency_dr():
    c = blf.check("delay", _chirp_log(0.006), KNEE)
    assert abs(c.measured["delay_s"] - 0.006) < 0.0015 and c.passed
    c = blf.check("delay", _chirp_log(0.03), KNEE)
    assert abs(c.measured["delay_s"] - 0.03) < 0.0015 and not c.passed


def _ring(J, kp, c_visc=0.02, dt=0.0005, T=1.5, step=0.1):
    t = np.arange(0, T, dt)
    q, v, out = 0.0, 0.0, []
    for _ in t:
        a = (kp * (step - q) - c_visc * v) / J
        v += a * dt
        q += v * dt
        out.append(q)
    q = np.array(out)
    return {"t": t, "q": q, "dq": np.gradient(q, t), "tau": np.zeros_like(t)}


@pytest.mark.parametrize("reading", ["datasheet", "alt"])
def test_inertia_tells_the_two_armature_readings_apart(reading):
    m = blf.motor_for(KNEE)
    arm = m.armature if reading == "datasheet" else m.armature_alt
    link, kp = 0.01, 40.0
    c = blf.check("inertia", _ring(arm + link, kp), KNEE, kp=kp, load_inertia=link)
    assert math.isclose(c.measured["armature_kgm2"], arm, rel_tol=0.1)
    assert c.measured["closer_to"] == reading and c.passed


def test_inertia_needs_ringing():
    flat = {"t": np.linspace(0, 1, 100), "q": np.ones(100), "dq": np.zeros(100), "tau": np.zeros(100)}
    with pytest.raises(ValueError):
        blf.check("inertia", flat, KNEE, kp=40.0)


@pytest.mark.parametrize("side", ["output", "motor"])
def test_damping_finds_the_kd_side(side):
    m = blf.motor_for(KNEE)
    kd = 2.0
    eff = kd if side == "output" else kd * m.gear_ratio
    t, q, dq, _ = _sweep(0, 0)
    tau = -eff * dq - m.coulomb_friction * np.sign(dq)
    c = blf.check("damping", {"t": t, "q": q, "dq": dq, "tau": tau, "kd": np.full_like(t, kd)}, KNEE)
    assert c.measured["kd_side"] == side and c.passed


def test_load_and_track_and_envelope():
    n = 500
    t = np.linspace(0, 5, n)
    z = np.zeros(n)
    load = {"t": t, "q": z, "dq": z, "tau": np.full(n, 21.0), "tau_ref": np.full(n, 20.0)}
    assert blf.check("load", load, KNEE).passed
    load["tau"] = np.full(n, 26.0)
    assert not blf.check("load", load, KNEE).passed

    track = {"t": t, "q": 0.01 * np.sin(t), "q_sim": z, "q_cmd": z, "dq": z, "tau": z}
    assert blf.check("track", track, KNEE).passed
    track["q"] = 0.1 * np.sin(t)
    assert not blf.check("track", track, KNEE).passed

    m = blf.motor_for(KNEE)
    w = np.full(n, 0.5 * m.no_load_speed)
    line = m.saturation_effort * 0.5 if m.saturation_effort * 0.5 < m.peak_torque else m.peak_torque
    ok = {"t": t, "q": z, "dq": w, "tau": np.full(n, 0.9 * line)}
    assert blf.check("envelope", ok, KNEE).passed
    ok["tau"] = np.full(n, 1.5 * line)
    assert not blf.check("envelope", ok, KNEE).passed


def test_folder_mode_and_exit_code(tmp_path):
    m = blf.motor_for(KNEE)
    t, q, dq, tau = _sweep(m.coulomb_friction, 0.1)
    _write(tmp_path / f"{KNEE}__friction.csv", t=t, q=q, dq=dq, tau=tau)
    log = _chirp_log(0.004)
    _write(tmp_path / f"{KNEE}__delay.csv", **log)
    out = tmp_path / "report.json"
    assert blf.main(["all", str(tmp_path), "--out", str(out)]) == 0
    assert out.exists()
    t, q, dq, tau = _sweep(4 * m.coulomb_friction, 0.1)
    _write(tmp_path / f"{KNEE}__friction.csv", t=t, q=q, dq=dq, tau=tau)
    assert blf.main(["all", str(tmp_path)]) == 1
