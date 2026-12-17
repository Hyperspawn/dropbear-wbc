"""Run the gate 5 bench profiles through the motor twin itself and write the logs a real bench would.

Two uses:
* a self-check of tools/bench_leg_fit.py: on logs from the twin, every check must pass and return the twin's own
  numbers (tests/test_bench_leg_twin.py);
* the expected values per leg motor, to put beside the real bench numbers (``--table``, docs/BENCH_LEG.md).

One motor on a test arm with no gravity (axis vertical), the ``DatasheetMotor`` law from
``hw_motor_specs.hw_motor_torque`` (torque-speed line, Coulomb + viscous friction), the reflected rotor inertia, and
the command delay in 5 ms physics steps. Integration at 0.5 ms; logs at 500 Hz. Pure numpy.

    python tools/bench_leg_twin.py --out bench/twin/ --table
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "source"))
from dropbear_wbc.robots.hw_motor_specs import ARMATURE_DR_PHYSICS_DT, hw_motor_torque  # noqa: E402


def _tool(name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPO / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


blf = _tool("bench_leg_fit")
blr = _tool("bench_leg_run")

LEG = ("PG_left_leg_pitch", "PG_left_leg_roll", "LL_hip_joint", "LL_knee_actuator_joint", "LL_Revolute67",
       "LL_Revolute81")
TEST_ARM_INERTIA = 0.01  # kg*m^2 at the output, a light bar
PHYS_DT = ARMATURE_DR_PHYSICS_DT


def simulate(prof, motor, *, delay_steps: int = 2, arm_inertia: float = TEST_ARM_INERTIA, dt: float = 0.0005,
             q0: float | None = None, hand_speed: float = 0.0) -> dict[str, np.ndarray]:
    """One motor on the test arm following ``prof``. ``hand_speed`` > 0 turns the arm at that speed (a slow triangle)
    as an operator would for the damping test; the motor torque is then what resists it."""
    J = motor.armature + arm_inertia
    n_sub = int(round((1.0 / blr.RATE_HZ) / dt))
    lag = delay_steps * PHYS_DT
    q = float(prof.q_cmd[0] if q0 is None else q0)
    v = 0.0
    T = np.arange(0, prof.t[-1] + 1e-9, dt)
    cmd = np.interp(T - lag, prof.t, prof.q_cmd, left=prof.q_cmd[0])
    out = {k: [] for k in ("t", "q_cmd", "q", "dq", "tau")}
    period = 4.0
    for k, tk in enumerate(T):
        if hand_speed > 0:
            v = hand_speed * (1.0 if (tk % period) < period / 2 else -1.0)
            q += v * dt
            tau_pd = prof.kp * (cmd[k] - q) - prof.kd * v
            _, tau_m = hw_motor_torque(tau_pd, v, motor.peak_torque, motor.saturation_effort, motor.no_load_speed,
                                       motor.coulomb_friction, motor.viscous_friction)
            tau_log = float(tau_m) - (motor.coulomb_friction * np.tanh(v / 0.05) + motor.viscous_friction * v)
        else:
            tau_pd = prof.kp * (cmd[k] - q) - prof.kd * v
            applied, tau_m = hw_motor_torque(tau_pd, v, motor.peak_torque, motor.saturation_effort,
                                             motor.no_load_speed, motor.coulomb_friction, motor.viscous_friction)
            v += float(applied) / J * dt
            q += v * dt
            tau_log = float(tau_m)
        if k % n_sub == 0:
            out["t"].append(tk)
            out["q_cmd"].append(float(np.interp(tk, prof.t, prof.q_cmd)))
            out["q"].append(q)
            out["dq"].append(v)
            out["tau"].append(tau_log)
    return {k: np.asarray(x) for k, x in out.items()}


def twin_checks(joint: str, *, delay_steps: int = 2) -> list:
    """Run friction, delay, inertia and damping on the twin for one motor and fit them."""
    m = blf.motor_for(joint)
    lo, hi = -1.0, 1.0  # a test arm, not the leg: no travel limit from the linkage
    checks = []
    # B1 friction: a slow sine with a stiff PD, so the arm follows and the torque is mostly friction
    p = blr.make_profile("friction", lo, hi, kp=200.0, kd=2.0)
    checks.append(blf.check("friction", simulate(p, m, delay_steps=delay_steps), joint))
    # B2a delay at the deploy-like gains
    p = blr.make_profile("delay", lo, hi, kp=40.0, kd=1.0)
    checks.append(blf.check("delay", simulate(p, m, delay_steps=delay_steps), joint))
    # B2b inertia: a stiff kp-only step that rings well above the friction
    p = blr.make_profile("inertia", lo, hi, kp=200.0)
    checks.append(blf.check("inertia", simulate(p, m, delay_steps=0), joint, kp=200.0,
                            load_inertia=TEST_ARM_INERTIA, t_step=0.5))
    # B5 damping: kp 0, the operator turns the arm at 1 rad/s
    p = blr.make_profile("damping", lo, hi, kd=2.0)
    log = simulate(p, m, delay_steps=0, hand_speed=1.0)
    log["kd"] = np.full_like(log["t"], 2.0)
    checks.append(blf.check("damping", log, joint))
    return checks


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--joints", nargs="+", default=list(LEG))
    ap.add_argument("--delay-steps", type=int, default=2)
    ap.add_argument("--table", action="store_true", help="print the expected values as a markdown table")
    a = ap.parse_args(argv)
    rows, ok = [], True
    for j in a.joints:
        cs = {c.test: c for c in twin_checks(j, delay_steps=a.delay_steps)}
        ok &= all(c.passed is not False for c in cs.values())
        rows.append((j, cs["friction"].motor, cs["friction"].measured["coulomb_nm"], cs["delay"].measured["delay_s"],
                     cs["inertia"].measured["armature_kgm2"], cs["inertia"].measured.get("closer_to", "-"),
                     cs["damping"].measured["kd_side"], all(c.passed is not False for c in cs.values())))
    if a.table:
        print("| Motor | Model | Coulomb N·m | Delay ms | Armature kg·m² | Reading | kd side | All pass |")
        print("|---|---|---:|---:|---:|---|---|---|")
        for j, mot, cf, d, arm, rd, side, p in rows:
            print(f"| `{j}` | {mot} | {cf:.2f} | {d * 1e3:.1f} | {arm:.4f} | {rd} | {side} | {'yes' if p else 'no'} |")
    else:
        for r in rows:
            print(r)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
