"""tools/bench_leg_run.py: the bench profiles stay inside the travel and the gain limits, and (with pyzmq) one run
against a fake motor over the SDK writes a log that tools/bench_leg_fit.py accepts."""
import importlib.util
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

import sdk_test_paths  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


blr = _load("bench_leg_run")
blf = _load("bench_leg_fit")


@pytest.mark.parametrize("test", ["friction", "delay", "inertia", "load", "damping"])
def test_profiles_stay_inside_travel_and_limits(test):
    lo, hi = 0.1, 0.42  # the knee actuator's travel inside a 0.1 rad margin
    p = blr.make_profile(test, lo, hi)
    p.check(lo, hi)
    assert len(p.t) == len(p.q_cmd) and np.all(np.diff(p.t) > 0)
    if test == "inertia":
        assert p.kd == 0.0 and np.ptp(p.q_cmd) > 0
    if test == "damping":
        assert p.kp == 0.0
    if test == "friction":
        peak = np.max(np.abs(np.gradient(p.q_cmd, p.t)))
        assert 0.2 < peak < 0.7


def test_profile_refuses_bad_gains_and_travel():
    p = blr.make_profile("load", 0.0, 1.0, kp=600.0)
    with pytest.raises(ValueError):
        p.check(0.0, 1.0)
    with pytest.raises(ValueError):
        blr.make_profile("delay", 0.5, 0.5)
    with pytest.raises(ValueError):
        blr.make_profile("track", 0.0, 1.0)
    with pytest.raises(ValueError):
        blr.make_profile("envelope", 0.0, 1.0)


def test_remote_host_needs_armed():
    with pytest.raises(SystemExit):
        blr.main(["load", "--joint", "LL_knee_actuator_joint", "--host", "10.0.0.5", "--seconds", "0.1"])


def test_plan_only_sends_nothing(capsys):
    assert blr.main(["delay", "--joint", "LL_knee_actuator_joint", "--plan-only"]) == 0
    assert "LL_knee_actuator_joint delay" in capsys.readouterr().out


def _fake_robot(ep, i, stop, sim):
    """A first-order follower of the commanded target, ~2 ms per tick, publishing LowState like the bridge."""
    from dropbear_wbc.sdk.transport import LOWCMD, LOWSTATE, ChannelPublisher, ChannelSubscriber
    from dropbear_wbc.sdk.types import LowCmd, LowState, MotorStateBlock, SimState

    pub = ChannelPublisher(LOWSTATE, LowState, endpoints=ep, role="robot")
    sub = ChannelSubscriber(LOWCMD, LowCmd, endpoints=ep, role="robot")
    pub.Init()
    sub.Init()
    q = np.full(22, 0.2)
    q_des, tick = q.copy(), 0
    while not stop.is_set():
        cmd = sub.Read(timeout=0.0)
        if cmd is not None and cmd.motor.mode[i]:
            q_des[i] = float(cmd.motor.q[i])
        q_prev = q.copy()
        q += 0.2 * (q_des - q)
        st = LowState(tick=tick, stamp_ns=time.perf_counter_ns())
        st.motor = MotorStateBlock.zeros(22)
        st.motor.q[:] = q.astype(np.float32)
        st.motor.dq[:] = ((q - q_prev) / 0.002).astype(np.float32)
        if sim:
            st.sim = SimState()
        pub.Write(st)
        tick += 1
        time.sleep(0.002)
    pub.Close()
    sub.Close()


def _run_against_fake(tmp_path, port, sim, **kw):
    pytest.importorskip("zmq")
    pytest.importorskip("msgpack")
    from dropbear_wbc.sdk.motors import MOTOR_NAMES
    from dropbear_wbc.sdk.transport import Endpoints

    ep = Endpoints(cmd_port=port, state_port=port + 1)
    joint = "LL_knee_actuator_joint"
    stop = threading.Event()
    th = threading.Thread(target=_fake_robot, args=(ep, MOTOR_NAMES.index(joint), stop, sim), daemon=True)
    th.start()
    try:
        time.sleep(0.3)
        prof = blr.make_profile("delay", 0.1, 0.42, seconds=1.0)
        return blr.run(prof, joint, tmp_path / f"{joint}__delay.csv", host="127.0.0.1", settle_s=0.2, endpoints=ep,
                       **kw)
    finally:
        stop.set()
        th.join(timeout=2)


def test_run_against_a_fake_motor_writes_a_fittable_log(tmp_path):
    out = _run_against_fake(tmp_path, 27655, sim=True)
    log = blf.load_log(out)
    assert len(log["t"]) > 100 and np.all(np.isfinite(log["q"]))
    c = blf.check("delay", log, "LL_knee_actuator_joint")
    assert 0.0 <= c.measured["delay_s"] < 0.1


def test_run_refuses_a_stream_without_the_sim_block(tmp_path):
    with pytest.raises(RuntimeError, match="simulator block"):
        _run_against_fake(tmp_path, 27665, sim=False)
    assert not (tmp_path / "LL_knee_actuator_joint__delay.csv").exists()


def test_profile_refuses_nan_jumps_and_fast_replays():
    t = np.arange(4) * 0.002
    with pytest.raises(ValueError, match="finite"):
        blr.Profile(t, np.array([0.2, np.nan, 0.2, 0.2]), 40.0, 1.0).check(0.1, 0.42)
    with pytest.raises(ValueError, match="jumps"):
        blr.Profile(t, np.array([0.12, 0.40, 0.12, 0.12]), 40.0, 1.0).check(0.1, 0.42)
    with pytest.raises(ValueError):
        blr.Profile(t, np.full(4, 0.2), float("nan"), 1.0).check(0.1, 0.42)
    slow = blr.Profile(t, np.array([0.20, 0.21, 0.22, 0.23]), 40.0, 1.0)  # 5 rad/s
    slow.check(0.1, 0.42, max_speed=6.0)
    with pytest.raises(ValueError, match="rad/s"):
        slow.check(0.1, 0.42, max_speed=4.0)


@pytest.mark.parametrize("args", [["--margin", "-0.5"], ["--margin", "nan"], ["--center", "nan"],
                                  ["--max-err", "nan"], ["--max-err", "-1"]])
def test_cli_refuses_bad_numbers(args):
    with pytest.raises(SystemExit):
        blr.main(["delay", "--joint", "LL_knee_actuator_joint", "--plan-only", *args])


def test_cli_refuses_a_csv_with_a_blank_target(tmp_path):
    f = tmp_path / "slice.csv"
    f.write_text("t,q_cmd\n0,0.2\n0.002,\n0.004,abc\n")
    with pytest.raises(ValueError, match="finite"):
        blr.main(["track", "--joint", "LL_knee_actuator_joint", "--from-csv", str(f), "--plan-only"])
