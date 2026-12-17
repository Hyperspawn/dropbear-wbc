"""Gate 5 (one real leg on a bench): fit the motor numbers from a bench log and check them against the motor twin.

docs/BENCH_LEG.md has the tests (B1-B6), the rig and the log format. This tool only reads logs; it never talks to a
motor. Pure Python + numpy, no Isaac.

One log = one motor, one test, a CSV with a header row:

    t        s       sample time (any rate; 500 Hz is the LowState rate)
    q_cmd    rad     commanded position at the output shaft
    q        rad     measured position
    dq       rad/s   measured velocity
    tau      N*m     motor torque at the output (the driver's estimate, or a torque sensor if there is one)
    tau_ref  N*m     optional: the known load torque (B4)
    kd       field   optional: the motion-mode kd field sent (B5)
    q_sim    rad     optional: the same command replayed in the sim (B3)

Each test checks one thing the twin assumes (``dropbear_wbc.robots.hw_motor_specs``):

    friction  B1  Coulomb + viscous friction vs the model, inside the friction DR the policies trained on
    delay     B2  command-to-torque delay, inside the latency DR (LATENCY_STEPS x 5 ms)
    inertia   B2  reflected rotor inertia from a kp-only step that rings: datasheet or "alt" reading
    track     B3  position tracking against the sim replay of the same command
    load      B4  torque estimate against a known load
    damping   B5  whether the kd field acts on output or motor speed (kd_side)
    envelope  B6  measured torque never above the torque-speed line

    python tools/bench_leg_fit.py friction bench/knee_b1.csv --joint LL_knee_actuator_joint
    python tools/bench_leg_fit.py all bench/ --out bench/report.json    # every <joint>__<test>.csv in a folder

Exit code 0 when every check that ran passed, 1 otherwise. The pass bars marked "proposed" in docs/BENCH_LEG.md are
starting points, not settled.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))
from dropbear_wbc.robots.hw_motor_specs import (  # noqa: E402
    ARMATURE_DR_PHYSICS_DT,
    FRICTION_SCALE_RANGE,
    JOINT_MOTOR_MAPS,
    LATENCY_STEPS,
    MOTOR_MODELS,
    MotorModel,
    envelope_torque,
)

DEFAULT_MAP = "final_2026_11_29"
TESTS = ("friction", "delay", "inertia", "track", "load", "damping", "envelope")

# proposed bars (docs/BENCH_LEG.md)
LOAD_REL_TOL = 0.15
TRACK_RMS_BAR = 0.02  # rad, real against sim replay
ENVELOPE_TOL = 1.10
KD_SIDE_TOL = 0.35  # |log(ratio)| within this of output (1) or motor (N) to call it


@dataclass
class Check:
    test: str
    joint: str
    motor: str
    passed: bool | None
    """None: measured but no bar (report only)."""
    measured: dict = field(default_factory=dict)
    model: dict = field(default_factory=dict)
    note: str = ""


def motor_for(joint: str, map_name: str = DEFAULT_MAP) -> MotorModel:
    if map_name not in JOINT_MOTOR_MAPS:
        raise ValueError(f"unknown motor map {map_name!r}")
    jm = JOINT_MOTOR_MAPS[map_name]
    if joint not in jm:
        raise ValueError(f"{joint!r} is not a motor joint in {map_name!r}")
    return MOTOR_MODELS[jm[joint]]


def load_log(path: str | Path) -> dict[str, np.ndarray]:
    arr = np.genfromtxt(path, delimiter=",", names=True, dtype=float, encoding="utf-8")
    cols = {n: np.atleast_1d(arr[n]).astype(float) for n in arr.dtype.names}
    for need in ("t", "q", "dq", "tau"):
        if need not in cols:
            raise ValueError(f"{path}: missing column {need!r} (have {sorted(cols)})")
    if np.any(np.diff(cols["t"]) <= 0):
        raise ValueError(f"{path}: t must increase")
    return cols


# ---------------------------------------------------------------- fits

def fit_friction(dq: np.ndarray, tau: np.ndarray, vel_min: float = 0.05) -> tuple[float, float, float]:
    """Least squares ``tau = c*sign(dq) + b*dq`` over samples moving faster than ``vel_min``.

    The log must be a slow sweep with no load torque (joint axis vertical, or gravity removed from tau).
    Returns (coulomb c, viscous b, RMS residual)."""
    m = np.abs(dq) > vel_min
    if m.sum() < 10 or not (np.any(dq[m] > 0) and np.any(dq[m] < 0)):
        raise ValueError("friction fit needs at least 10 moving samples in both directions")
    A = np.stack([np.sign(dq[m]), dq[m]], axis=1)
    (c, b), *_ = np.linalg.lstsq(A, tau[m], rcond=None)
    res = float(np.sqrt(np.mean((A @ np.array([c, b]) - tau[m]) ** 2)))
    return float(c), float(b), res


def _uniform(t: np.ndarray, *ys: np.ndarray, dt: float | None = None):
    dt = dt or float(np.median(np.diff(t)))
    tu = np.arange(t[0], t[-1], dt)
    return dt, tu, [np.interp(tu, t, y) for y in ys]


def fit_delay(t: np.ndarray, q_cmd: np.ndarray, resp: np.ndarray, max_lag_s: float = 0.1) -> float:
    """Delay [s] from command to response (torque, or position).

    A step train (the B2a profile): for each step, the time until the response has moved 20% of its largest change
    in the next ``max_lag_s``, interpolated between samples; the median over the steps. Torque jumps one transport
    delay after the step, so this is the latency; position adds the PD's rise.
    Anything smoother (a chirp): the lag that best lines up the differenced signals (cross-correlation)."""
    d = np.diff(q_cmd)
    ad = np.abs(d)
    jumps = np.nonzero(ad > max(10 * float(np.median(ad)), 1e-4))[0]
    if len(jumps):  # one step can take two samples after resampling: keep the first of each run
        jumps = jumps[np.insert(np.diff(jumps) > 1, 0, True)]
    if len(jumps) >= 3:
        out = []
        for j in jumps:
            t_s = t[j] + (t[j + 1] - t[j]) * 0.5  # the step lands between the two samples
            w = (t > t[j]) & (t <= t_s + max_lag_s)
            if w.sum() < 3:
                continue
            ch = (resp[w] - resp[j]) * np.sign(d[j])
            peak = float(ch.max())
            if peak <= 0:
                continue
            k = int(np.argmax(ch >= 0.2 * peak))
            tw, cw = t[w], ch
            if k > 0:
                frac = (0.2 * peak - cw[k - 1]) / (cw[k] - cw[k - 1])
                t_on = tw[k - 1] + frac * (tw[k] - tw[k - 1])
            else:
                t_on = tw[0]
            out.append(max(0.0, t_on - t_s))
        if out:
            return float(np.median(out))
    dt, _, (c, m) = _uniform(t, q_cmd, resp)
    dc, dm = np.diff(c), np.diff(m)
    dc, dm = dc - dc.mean(), dm - dm.mean()
    n = len(dc)
    max_lag = max(1, min(int(round(max_lag_s / dt)), n // 2))
    lags = np.arange(0, max_lag + 1)
    xc = np.array([np.dot(dc[: n - k], dm[k:]) / (n - k) for k in lags])
    k = int(np.argmax(xc))
    if 0 < k < len(xc) - 1:
        y0, y1, y2 = xc[k - 1], xc[k], xc[k + 1]
        den = y0 - 2 * y1 + y2
        frac = 0.5 * (y0 - y2) / den if den != 0 else 0.0
    else:
        frac = 0.0
    return float((k + frac) * dt)


def fit_ringing_step(t: np.ndarray, q: np.ndarray, kp: float, t_step: float | None = None) -> dict:
    """Second-order fit of a kp-only step that rings: damped period from zero crossings of (q - final), damping ratio
    from the log decrement, inertia J = kp / wn^2 (total, at the output). ``kp`` in N*m/rad at the output."""
    if t_step is not None:
        keep = t >= t_step
        t, q = t[keep], q[keep]
    tail = max(5, len(q) // 10)
    e = q - float(np.mean(q[-tail:]))
    s = np.signbit(e)
    zc = np.nonzero(s[1:] != s[:-1])[0]
    if len(zc) < 3:
        raise ValueError("inertia fit needs a step that rings at least 1.5 periods (lower kd, or kd = 0)")
    # linear-interpolated crossing times
    tz = t[zc] - e[zc] * (t[zc + 1] - t[zc]) / (e[zc + 1] - e[zc])
    peaks = [float(np.max(np.abs(e[a:b + 1]))) for a, b in zip(zc[:-1], zc[1:])]
    # keep the half-cycles that still swing more than 20% of the first one: friction stops the tail unevenly
    n_ok = next((i for i, p in enumerate(peaks) if p < 0.2 * peaks[0]), len(peaks))
    if n_ok < 2:
        raise ValueError("inertia fit needs at least two clear half-cycles (stiffer kp, or a lighter test arm)")
    period = 2.0 * float(np.mean(np.diff(tz[: n_ok + 1])))
    peaks = [p for p in peaks[:n_ok] if p > 0]
    if len(peaks) >= 2:
        delta = 2.0 * float(np.mean(np.log(np.array(peaks[:-1]) / np.array(peaks[1:]))))  # per full period
        zeta = delta / math.sqrt(4 * math.pi**2 + delta**2)
    else:
        zeta = 0.0
    wd = 2 * math.pi / period
    wn = wd / math.sqrt(max(1e-9, 1 - zeta**2))
    return {"period_s": period, "zeta": zeta, "wn_rad_s": wn, "inertia_kgm2": kp / wn**2}


def fit_damping(dq: np.ndarray, tau: np.ndarray, coulomb: float = 0.0, vel_min: float = 0.05) -> float:
    """Effective output damping [N*m*s/rad] with kp = 0: slope of -(tau) against dq after removing Coulomb friction.
    Drive the joint by hand or a second motor at a few steady speeds."""
    m = np.abs(dq) > vel_min
    if m.sum() < 10:
        raise ValueError("damping fit needs at least 10 moving samples")
    y = -(tau[m]) - coulomb * np.sign(dq[m])
    return float(np.dot(dq[m], y) / np.dot(dq[m], dq[m]))


# ---------------------------------------------------------------- checks

def check(test: str, log: dict, joint: str, map_name: str = DEFAULT_MAP, *, kp: float | None = None,
          load_inertia: float | None = None, t_step: float | None = None) -> Check:
    mot = motor_for(joint, map_name)
    c = Check(test, joint, mot.name, None)
    lo, hi = FRICTION_SCALE_RANGE
    if test == "friction":
        cf, bv, res = fit_friction(log["dq"], log["tau"])
        c.measured = {"coulomb_nm": cf, "viscous_nms": bv, "rms_residual_nm": res}
        c.model = {"coulomb_nm": mot.coulomb_friction, "viscous_nms": mot.viscous_friction,
                   "dr_scale": [lo, hi]}
        c.passed = lo * mot.coulomb_friction <= cf <= hi * mot.coulomb_friction
        c.note = ("Coulomb inside the friction DR" if c.passed else
                  "Coulomb outside the friction DR: refit MOTOR_MODELS or widen FRICTION_SCALE_RANGE")
        c.note += "; viscous is reported only (the model's value is not published)"
    elif test == "delay":
        if "q_cmd" not in log:
            raise ValueError("delay needs q_cmd")
        # torque answers a target change one transport delay later; position also adds the PD's own lag
        use_tau = float(np.std(np.diff(log["tau"]))) > 1e-6
        d = fit_delay(log["t"], log["q_cmd"], log["tau"] if use_tau else log["q"])
        sim_max = LATENCY_STEPS[1] * ARMATURE_DR_PHYSICS_DT
        c.measured = {"delay_s": d, "from": "tau" if use_tau else "q"}
        c.model = {"latency_dr_s": [LATENCY_STEPS[0] * ARMATURE_DR_PHYSICS_DT, sim_max]}
        c.passed = d <= sim_max + 0.5 * ARMATURE_DR_PHYSICS_DT  # half a step for the sampling
        c.note = ("" if use_tau else "from position, which adds the PD's own lag; log tau for the latency alone")
        if not c.passed:
            c.note = (c.note + ". " if c.note else "") + "longer than the latency DR: widen LATENCY_STEPS and retrain"
    elif test == "inertia":
        if kp is None:
            raise ValueError("inertia needs --kp (output N*m/rad)")
        fit = fit_ringing_step(log["t"], log["q"], kp, t_step)
        link = load_inertia or 0.0
        arm = fit["inertia_kgm2"] - link
        c.measured = {**fit, "armature_kgm2": arm, "load_inertia_kgm2": link}
        c.model = {"armature_kgm2": mot.armature, "armature_alt_kgm2": mot.armature_alt}
        if mot.armature_alt:
            near = min((("datasheet", mot.armature), ("alt", mot.armature_alt)),
                       key=lambda kv: abs(math.log(max(arm, 1e-9) / kv[1])))
            c.measured["closer_to"] = near[0]
            c.passed = mot.armature_alt * 0.7 <= arm <= mot.armature * 1.3
            c.note = (f"closer to the {near[0]} reading" +
                      ("" if c.passed else "; outside the armature DR range alt..datasheet (+-30%)"))
        else:
            c.note = "no alt reading for this motor; reported only"
    elif test == "track":
        if "q_sim" not in log:
            raise ValueError("track needs q_sim (the same command replayed in the sim)")
        rms = float(np.sqrt(np.mean((log["q"] - log["q_sim"]) ** 2)))
        c.measured = {"rms_real_vs_sim_rad": rms}
        if "q_cmd" in log:
            c.measured["rms_real_vs_cmd_rad"] = float(np.sqrt(np.mean((log["q"] - log["q_cmd"]) ** 2)))
            c.measured["rms_sim_vs_cmd_rad"] = float(np.sqrt(np.mean((log["q_sim"] - log["q_cmd"]) ** 2)))
        c.model = {"bar_rad": TRACK_RMS_BAR}
        c.passed = rms <= TRACK_RMS_BAR
    elif test == "load":
        if "tau_ref" not in log:
            raise ValueError("load needs tau_ref")
        still = np.abs(log["dq"]) < 0.02
        if still.sum() < 10:
            raise ValueError("load needs at least 10 samples held still")
        ref, est = log["tau_ref"][still], log["tau"][still]
        rel = float(np.mean(est - ref) / max(1e-6, np.mean(np.abs(ref))))
        c.measured = {"mean_tau_nm": float(np.mean(est)), "mean_tau_ref_nm": float(np.mean(ref)), "rel_error": rel}
        c.model = {"rel_tol": LOAD_REL_TOL, "rated_torque_nm": mot.rated_torque}
        c.passed = abs(rel) <= LOAD_REL_TOL
    elif test == "damping":
        if "kd" not in log:
            raise ValueError("damping needs the kd column (motion-mode field value)")
        kd = float(np.median(log["kd"]))
        eff = fit_damping(log["dq"], log["tau"], coulomb=mot.coulomb_friction)
        ratio = eff / kd if kd > 0 else float("nan")
        r_out, r_mot = abs(math.log(max(ratio, 1e-9))), abs(math.log(max(ratio, 1e-9) / mot.gear_ratio))
        side = "output" if r_out <= KD_SIDE_TOL else "motor" if r_mot <= KD_SIDE_TOL else "neither"
        c.measured = {"kd_field": kd, "damping_eff_nms": eff, "ratio": ratio, "kd_side": side}
        c.model = {"output_ratio": 1.0, "motor_ratio": mot.gear_ratio}
        c.passed = side != "neither"
        c.note = f"kd acts on {side} speed" if c.passed else "ratio fits neither reading; check the fit and the log"
    elif test == "envelope":
        lim = np.array([envelope_torque(mot, abs(w)) for w in log["dq"]])
        ratio = np.abs(log["tau"]) / np.maximum(lim, 1e-6)
        driving = np.sign(log["tau"]) == np.sign(log["dq"])  # the line only binds in the driving quadrant
        r = float(ratio[driving].max()) if driving.any() else 0.0
        c.measured = {"max_tau_over_line": r}
        c.model = {"tol": ENVELOPE_TOL, "peak_nm": mot.peak_torque, "no_load_rad_s": mot.no_load_speed}
        c.passed = r <= ENVELOPE_TOL
        c.note = "" if c.passed else "the motor delivered more than the twin allows: the twin is conservative here"
    else:
        raise ValueError(f"unknown test {test!r}; known: {TESTS}")
    return c


def _parse_name(p: Path) -> tuple[str, str] | None:
    stem = p.stem
    if "__" not in stem:
        return None
    joint, test = stem.rsplit("__", 1)
    return (joint, test) if test in TESTS else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("test", choices=TESTS + ("all",))
    ap.add_argument("path", type=Path, help="a CSV log, or with 'all' a folder of <joint>__<test>.csv")
    ap.add_argument("--joint", help="motor joint name (MOTOR_NAMES), not needed with 'all'")
    ap.add_argument("--map", default=DEFAULT_MAP)
    ap.add_argument("--kp", type=float, help="inertia test: output kp [N*m/rad]")
    ap.add_argument("--load-inertia", type=float, help="inertia test: known test-arm inertia at the output [kg*m^2]")
    ap.add_argument("--t-step", type=float, help="inertia test: time of the step [s]")
    ap.add_argument("--out", type=Path, help="write the checks as JSON")
    a = ap.parse_args(argv)

    if a.test == "all":
        jobs = [(p, *jt) for p in sorted(a.path.glob("*.csv")) if (jt := _parse_name(p))]
        if not jobs:
            print(f"no <joint>__<test>.csv logs in {a.path}")
            return 1
    else:
        if not a.joint:
            ap.error("--joint is required")
        jobs = [(a.path, a.joint, a.test)]

    checks: list[Check] = []
    for path, joint, test in jobs:
        try:
            checks.append(check(test, load_log(path), joint, a.map, kp=a.kp, load_inertia=a.load_inertia,
                                t_step=a.t_step))
        except ValueError as e:
            checks.append(Check(test, joint, "?", False, note=f"{path.name}: {e}"))

    print(f"{'joint':28s} {'test':9s} {'result':7s} measured")
    for c in checks:
        res = "report" if c.passed is None else "pass" if c.passed else "FAIL"
        meas = ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in c.measured.items())
        print(f"{c.joint:28s} {c.test:9s} {res:7s} {meas}" + (f"  ({c.note})" if c.note else ""))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps([c.__dict__ for c in checks], indent=2))
    return 0 if all(c.passed is not False for c in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
