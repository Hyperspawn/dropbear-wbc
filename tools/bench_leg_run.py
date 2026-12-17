"""Run one gate 5 bench test on one motor over the SDK and write the log tools/bench_leg_fit.py reads.

docs/BENCH_LEG.md has the tests. This drives ONE motor through ``rt/lowcmd`` with the profile for the test, disables
every other motor, and records ``rt/lowstate`` to ``<out>/<joint>__<test>.csv`` (t, q_cmd, q, dq, tau, kp, kd).

    # dry run against the sim bridge on this machine, the default host
    python tools/newton_bridge.py --fixed-base --motor-profile hw_final
    python tools/bench_leg_run.py friction --joint LL_knee_actuator_joint --out bench/sim/
    # print the profile only, nothing is sent
    python tools/bench_leg_run.py delay --joint LL_knee_actuator_joint --plan-only

Safety (the robot side is the real gateway once it exists):
* without ``--armed`` (someone at the e-stop) the run needs host 127.0.0.1 AND a state stream with the simulator's
  ground-truth block, which hardware never sends, so a tunnel or gateway on this machine cannot reach a real motor;
* every target is finite and stays ``--margin`` (>= 0) inside the motor's mechanical travel (``motor_stop_limits``),
  never jumps more than 0.1 rad in one sample, and a ``--from-csv`` replay stays under 6 rad/s;
* kp <= 500 and kd <= 5 (the motion-mode limits);
* the start position must be inside the stops, and the settle ramp moves at most 0.5 rad/s;
* from the ramp on, the run stops and disables the motor if the tracking error passes ``--max-err``, the joint
  leaves its stops, or no new state tick arrives for 0.1 s;
* only the tested motor is enabled; the 22 body motors are sent DISABLE. The neck is left to the robot side.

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
LOOPBACK = {"127.0.0.1"}
MAX_JUMP_RAD = 0.1  # largest target change in one sample: the inertia and delay steps, nothing bigger
TRACK_MAX_SPEED = 6.0  # rad/s, --from-csv replays only
RAMP_SPEED = 0.5  # rad/s, settle from where the motor is to the first target
STOP_TOL = 0.05  # rad: a start position further than this outside the stops means a bad encoder reading


@dataclass
class Profile:
    t: np.ndarray
    q_cmd: np.ndarray
    kp: float
    kd: float

    def check(self, lo: float, hi: float, max_speed: float | None = None) -> None:
        """Gains inside the motion-mode limits, every target finite and inside [lo, hi], no jump over MAX_JUMP_RAD
        between samples, and (for replays) no speed over max_speed."""
        if not (math.isfinite(self.kp) and math.isfinite(self.kd)
                and 0 <= self.kp <= MOTION_MODE_LIMITS["kp_max"] and 0 <= self.kd <= MOTION_MODE_LIMITS["kd_max"]):
            raise ValueError(f"kp {self.kp} / kd {self.kd} outside the motion-mode limits {MOTION_MODE_LIMITS}")
        if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
            raise ValueError(f"bad travel {lo}..{hi}")
        if len(self.q_cmd) == 0 or not np.all(np.isfinite(self.q_cmd)):
            raise ValueError("targets are empty or not all finite (a blank or text cell in the CSV?)")
        if self.q_cmd.min() < lo or self.q_cmd.max() > hi:
            raise ValueError(f"targets {self.q_cmd.min():.3f}..{self.q_cmd.max():.3f} rad leave {lo:.3f}..{hi:.3f}")
        jump = float(np.abs(np.diff(self.q_cmd)).max()) if len(self.q_cmd) > 1 else 0.0
        if jump > MAX_JUMP_RAD + 1e-9:
            raise ValueError(f"target jumps {jump:.3f} rad in one sample (limit {MAX_JUMP_RAD})")
        if max_speed is not None and len(self.t) > 1:
            v = float((np.abs(np.diff(self.q_cmd)) / np.diff(self.t)).max())
            if v > max_speed:
                raise ValueError(f"replay needs {v:.2f} rad/s, over the {max_speed} rad/s limit")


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
        stale_s: float = 0.1, settle_s: float = 1.0, endpoints=None, stops: tuple[float, float] | None = None,
        require_sim: bool = True) -> Path:
    """Send the profile, record LowState, write the CSV. Imports the SDK (pyzmq, msgpack) here so the profile code
    above runs without them.

    require_sim: refuse unless the state stream carries the simulator's ground-truth block, which hardware never
    sends. That is what makes a run without --armed safe, not the address: 127.0.0.1 can still be a tunnel or a
    gateway to a real motor.

    Stops (each disables the motor): tracking error over max_err, the joint past its mechanical stops, no new
    state tick for stale_s (frames repeating the same tick count as stale), all through the settle ramp too."""
    if not (math.isfinite(max_err) and max_err > 0 and math.isfinite(stale_s) and stale_s > 0):
        raise ValueError("max_err and stale_s must be positive numbers")
    from dropbear_wbc.robots.hw_motor_specs import motor_stop_limits
    from dropbear_wbc.sdk.motors import MOTOR_NAMES
    from dropbear_wbc.sdk.transport import LOWCMD, LOWSTATE, ChannelPublisher, ChannelSubscriber, Endpoints
    from dropbear_wbc.sdk.types import LowCmd, LowState, MotorMode

    i = MOTOR_NAMES.index(joint)
    s_lo, s_hi = stops if stops is not None else motor_stop_limits()[joint]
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

    class Watch:  # newest state, and when its tick last moved
        def __init__(self, st):
            self.st, self.last = st, time.perf_counter()

        def poll(self, at: str, q_target: float | None) -> float:
            new = sub.Read(timeout=0.0)
            now = time.perf_counter()
            if new is not None and new.tick != self.st.tick:
                self.st, self.last = new, now
            elif now - self.last > stale_s:
                raise RuntimeError(f"LowState stale (no new tick) for {now - self.last:.3f} s {at}")
            q = float(self.st.motor.q[i])
            if not (math.isfinite(q) and s_lo - STOP_TOL <= q <= s_hi + STOP_TOL):
                raise RuntimeError(f"joint at {q:.3f} rad, outside its stops {s_lo:.3f}..{s_hi:.3f}, {at}")
            if q_target is not None and abs(q - q_target) > max_err:
                raise RuntimeError(f"tracking error {abs(q - q_target):.3f} rad > {max_err} {at}")
            return q

    try:
        st = sub.Read(timeout=2.0)
        if st is None:
            raise RuntimeError(f"no LowState from {host} in 2 s")
        if require_sim and getattr(st, "sim", None) is None:
            raise RuntimeError("the state stream has no simulator block, so this may be a real motor: run with "
                               "--armed and someone at the e-stop")
        q0 = float(st.motor.q[i])
        if not (math.isfinite(q0) and s_lo - STOP_TOL <= q0 <= s_hi + STOP_TOL):
            raise RuntimeError(f"start position {q0} rad is outside the stops {s_lo:.3f}..{s_hi:.3f}: check the "
                               "encoder offset before moving anything")
        w = Watch(st)
        # ramp from where the motor is to the first target, no faster than RAMP_SPEED
        dist = abs(float(prof.q_cmd[0]) - q0)
        n_ramp = max(1, int(max(settle_s, dist / RAMP_SPEED) * RATE_HZ))
        kp_r, kd_r = prof.kp or 20.0, max(prof.kd, 0.5)
        for k in range(n_ramp):
            qr = q0 + (float(prof.q_cmd[0]) - q0) * (k + 1) / n_ramp
            send(qr, kp_r, kd_r, True, w.st.tick)
            time.sleep(1.0 / RATE_HZ)
            w.poll("during the settle ramp", qr)
        t0 = time.perf_counter()
        for tk, qc in zip(prof.t, prof.q_cmd):
            while time.perf_counter() - t0 < tk:
                time.sleep(0.0002)
            send(float(qc), prof.kp, prof.kd, True, w.st.tick)
            q = w.poll(f"at t={tk:.3f}", float(qc) if prof.kp > 0 else None)
            st = w.st
            rows.append((time.perf_counter() - t0, float(qc), q, float(st.motor.dq[i]), float(st.motor.tau_est[i]),
                         prof.kp, prof.kd))
    finally:
        # keep sending DISABLE for 0.1 s, then give the socket time to flush before it closes (linger 0). The
        # robot-side command watchdog is the real backstop if the link itself is what failed.
        for _ in range(50):
            send(0.0, 0.0, 0.0, False, 0)
            time.sleep(0.002)
        time.sleep(0.05)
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
    for name in ("kp", "kd", "center", "seconds", "margin", "max_err"):
        v = getattr(a, name)
        if v is not None and not math.isfinite(v):
            ap.error(f"--{name.replace('_', '-')} must be a finite number")
    if a.margin < 0:
        ap.error("--margin must be >= 0: it keeps targets inside the stops, never past them")
    if a.max_err <= 0:
        ap.error("--max-err must be > 0")

    from dropbear_wbc.robots.hw_motor_specs import motor_stop_limits

    limits = motor_stop_limits()
    if a.joint not in limits:
        ap.error(f"unknown motor {a.joint!r}")
    lo, hi = limits[a.joint][0] + a.margin, limits[a.joint][1] - a.margin
    q_cmd = None
    if a.from_csv:
        q_cmd = np.genfromtxt(a.from_csv, delimiter=",", names=True)["q_cmd"]
    prof = make_profile(a.test, lo, hi, center=a.center, kp=a.kp, kd=a.kd, seconds=a.seconds, q_cmd=q_cmd)
    stop_lo, stop_hi = limits[a.joint]
    if lo < stop_lo or hi > stop_hi:
        ap.error("travel after the margin leaves the mechanical stops")
    prof.check(lo, hi, max_speed=TRACK_MAX_SPEED if a.test == "track" else None)
    print(f"{a.joint} {a.test}: {len(prof.t)} steps over {prof.t[-1]:.1f} s, "
          f"targets {prof.q_cmd.min():.3f}..{prof.q_cmd.max():.3f} rad (travel {lo:.3f}..{hi:.3f}), "
          f"kp {prof.kp}, kd {prof.kd}")
    if a.plan_only:
        return 0
    if a.host not in LOOPBACK and not a.armed:
        ap.error(f"{a.host} is not this machine: pass --armed only with someone at the e-stop")
    path = run(prof, a.joint, a.out / f"{a.joint}__{a.test}.csv", host=a.host, max_err=a.max_err,
               stops=(stop_lo, stop_hi), require_sim=not a.armed)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
