"""Run one gate 5 bench test on one motor over the SDK and write the log tools/bench_leg_fit.py reads.

docs/BENCH_LEG.md has the tests. This drives ONE motor through ``rt/lowcmd`` with the profile for the test, disables
every other motor, and records ``rt/lowstate`` to ``<out>/<joint>__<test>.csv`` (t, q_cmd, q, dq, tau, kp, kd).

    # dry run against the sim bridge on this machine, the default host
    python tools/newton_bridge.py --fixed-base --motor-profile hw_final
    python tools/bench_leg_run.py friction --joint LL_knee_actuator_joint --out bench/sim/
    # print the profile only, nothing is sent
    python tools/bench_leg_run.py delay --joint LL_knee_actuator_joint --plan-only

Safety (the robot side is the real gateway once it exists):
* any host other than 127.0.0.1 needs ``--armed``, which means someone is at the e-stop;
* every target stays ``--margin`` inside the motor's mechanical travel (``motor_stop_limits``);
* kp <= 500 and kd <= 5 (the motion-mode limits);
* the run stops and disables the motor if the tracking error passes ``--max-err`` or LowState goes stale.

``envelope`` (B6) and ``track`` (B3) have no profile here: B6 needs someone watching torque and temperature, and B3
replays a clip slice (``--from-csv`` with a ``q_cmd`` column).
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "source"))
from dropbear_wbc.robots.hw_motor_specs import MOTION_MODE_LIMITS  # noqa: E402

PROFILES = ("friction", "delay", "inertia", "load", "damping", "track")
RATE_HZ = 500.0
LOOPBACK = {"127.0.0.1", "localhost"}


@dataclass
class Profile:
    t: np.ndarray
    q_cmd: np.ndarray
    kp: float
    kd: float

    def check(self, lo: float, hi: float) -> None:
        if not (0 <= self.kp <= MOTION_MODE_LIMITS["kp_max"] and 0 <= self.kd <= MOTION_MODE_LIMITS["kd_max"]):
            raise ValueError(f"kp {self.kp} / kd {self.kd} outside the motion-mode limits {MOTION_MODE_LIMITS}")
        if self.q_cmd.min() < lo or self.q_cmd.max() > hi:
            raise ValueError(f"targets {self.q_cmd.min():.3f}..{self.q_cmd.max():.3f} rad leave {lo:.3f}..{hi:.3f}")


def make_profile(test: str, lo: float, hi: float, *, center: float | None = None, kp: float = 40.0, kd: float = 1.0,
                 seconds: float | None = None, rate_hz: float = RATE_HZ, q_cmd: np.ndarray | None = None) -> Profile:
    """The command for one test, inside [lo, hi] (already shrunk by the margin)."""
    if hi <= lo:
        raise ValueError("no travel left inside the margin")
    c = (lo + hi) / 2 if center is None else float(np.clip(center, lo, hi))
    room = min(c - lo, hi - c)
    dt = 1.0 / rate_hz
    if test == "friction":  # slow sine, about +-0.6 rad/s at the peak; on short travel a faster period keeps the speed
        T = seconds or 20.0
        t = np.arange(0, T, dt)
        amp = min(0.95, 0.9 * room)
        period = float(np.clip(2 * math.pi * amp / 0.6, 2.0, 10.0))
        return Profile(t, c + amp * np.sin(2 * math.pi * t / period), kp, kd)
    if test == "delay":  # a train of small steps, up and down every 0.5 s
        T = seconds or 6.0
        t = np.arange(0, T, dt)
        amp = min(0.05, 0.9 * room)
        return Profile(t, c + amp * np.where((t // 0.5) % 2 == 1, 1.0, -1.0), kp, kd)
    if test == "inertia":  # hold, then a 0.1 rad step with kd 0 so it rings
        T = seconds or 2.0
        t = np.arange(0, T, dt)
        step = min(0.1, 0.9 * room)
        return Profile(t, np.where(t < 0.5, c, c + step), kp, 0.0)
    if test == "load":  # hold still against the known load
        T = seconds or 10.0
        t = np.arange(0, T, dt)
        return Profile(t, np.full_like(t, c), kp, kd)
    if test == "damping":  # kp 0: the operator turns the joint; the target is irrelevant
        T = seconds or 20.0
        t = np.arange(0, T, dt)
        return Profile(t, np.full_like(t, c), 0.0, kd)
    if test == "track":
        if q_cmd is None:
            raise ValueError("track replays --from-csv")
        t = np.arange(len(q_cmd)) * dt
        return Profile(t, np.asarray(q_cmd, float), kp, kd)
    raise ValueError(f"no profile for {test!r}; known: {PROFILES}")


def write_log(path: Path, rows: list[tuple]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "q_cmd", "q", "dq", "tau", "kp", "kd"])
        w.writerows(rows)


def run(prof: Profile, joint: str, out: Path, *, host: str = "127.0.0.1", max_err: float = 0.3,
        stale_s: float = 0.1, settle_s: float = 1.0, endpoints=None) -> Path:
    """Send the profile, record LowState, write the CSV. Imports the SDK (pyzmq, msgpack) here so the profile code
    above runs without them."""
    from dropbear_wbc.sdk.motors import MOTOR_NAMES
    from dropbear_wbc.sdk.transport import LOWCMD, LOWSTATE, ChannelPublisher, ChannelSubscriber, Endpoints
    from dropbear_wbc.sdk.types import LowCmd, LowState, MotorMode

    i = MOTOR_NAMES.index(joint)
    ep = endpoints or Endpoints(host=host)
    pub = ChannelPublisher(LOWCMD, LowCmd, endpoints=ep)
    sub = ChannelSubscriber(LOWSTATE, LowState, endpoints=ep)
    pub.Init()
    sub.Init()
    rows: list[tuple] = []

    def send(q: float, kp: float, kd: float, enable: bool, tick: int) -> None:
        cmd = LowCmd(tick=tick, stamp_ns=time.perf_counter_ns())
        cmd.motor.mode[:] = int(MotorMode.DISABLE)
        if enable:
            cmd.motor.mode[i] = int(MotorMode.ENABLE)
            cmd.motor.q[i], cmd.motor.kp[i], cmd.motor.kd[i] = q, kp, kd
        pub.Write(cmd)

    try:
        st = sub.Read(timeout=2.0)
        if st is None:
            raise RuntimeError(f"no LowState from {host} in 2 s")
        # ramp from where the motor is to the first target
        q0, n_ramp = float(st.motor.q[i]), max(1, int(settle_s * RATE_HZ))
        for k in range(n_ramp):
            send(q0 + (prof.q_cmd[0] - q0) * (k + 1) / n_ramp, prof.kp or 20.0, max(prof.kd, 0.5), True, st.tick)
            time.sleep(1.0 / RATE_HZ)
        t0, last = time.perf_counter(), time.perf_counter()
        for k, (tk, qc) in enumerate(zip(prof.t, prof.q_cmd)):
            while time.perf_counter() - t0 < tk:
                time.sleep(0.0002)
            send(float(qc), prof.kp, prof.kd, True, st.tick)
            new = sub.Read(timeout=0.0)
            now = time.perf_counter()
            if new is not None:
                st, last = new, now
            elif now - last > stale_s:
                raise RuntimeError(f"LowState stale for {now - last:.3f} s at t={tk:.3f}")
            q = float(st.motor.q[i])
            if prof.kp > 0 and abs(q - qc) > max_err:
                raise RuntimeError(f"tracking error {abs(q - qc):.3f} rad > {max_err} at t={tk:.3f}")
            rows.append((now - t0, float(qc), q, float(st.motor.dq[i]), float(st.motor.tau_est[i]), prof.kp, prof.kd))
    finally:
        for _ in range(5):
            send(0.0, 0.0, 0.0, False, 0)
            time.sleep(0.002)
        pub.Close()
        sub.Close()
        if rows:
            write_log(out, rows)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("test", choices=PROFILES)
    ap.add_argument("--joint", required=True, help="motor name (MOTOR_NAMES)")
    ap.add_argument("--out", type=Path, default=REPO / "logs/bench")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--armed", action="store_true", help="required for any host but 127.0.0.1: someone is at the e-stop")
    ap.add_argument("--kp", type=float, default=40.0)
    ap.add_argument("--kd", type=float, default=1.0)
    ap.add_argument("--center", type=float, help="profile center [rad]; default mid-travel")
    ap.add_argument("--seconds", type=float)
    ap.add_argument("--margin", type=float, default=0.1, help="rad kept clear of each mechanical stop")
    ap.add_argument("--max-err", type=float, default=0.3)
    ap.add_argument("--from-csv", type=Path, help="track: a CSV with a q_cmd column at 500 Hz")
    ap.add_argument("--plan-only", action="store_true", help="print the profile, send nothing")
    a = ap.parse_args(argv)

    from dropbear_wbc.robots.hw_motor_specs import motor_stop_limits

    limits = motor_stop_limits()
    if a.joint not in limits:
        ap.error(f"unknown motor {a.joint!r}")
    lo, hi = limits[a.joint][0] + a.margin, limits[a.joint][1] - a.margin
    q_cmd = None
    if a.from_csv:
        q_cmd = np.genfromtxt(a.from_csv, delimiter=",", names=True)["q_cmd"]
    prof = make_profile(a.test, lo, hi, center=a.center, kp=a.kp, kd=a.kd, seconds=a.seconds, q_cmd=q_cmd)
    prof.check(lo, hi)
    print(f"{a.joint} {a.test}: {len(prof.t)} steps over {prof.t[-1]:.1f} s, "
          f"targets {prof.q_cmd.min():.3f}..{prof.q_cmd.max():.3f} rad (travel {lo:.3f}..{hi:.3f}), "
          f"kp {prof.kp}, kd {prof.kd}")
    if a.plan_only:
        return 0
    if a.host not in LOOPBACK and not a.armed:
        ap.error(f"{a.host} is not this machine: pass --armed only with someone at the e-stop")
    path = run(prof, a.joint, a.out / f"{a.joint}__{a.test}.csv", host=a.host, max_err=a.max_err)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
