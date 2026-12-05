"""Item 201 (notes/157 limits): operator re-arm after an L4 motor-mode trip. CPU only.

Sequence: trip -> latched PASSIVE -> robot side disarms (all gated motors mode != 1) -> robot side armed with a fresh
nonce (all gated motors mode 1) -> DeployController.request_rearm(nonce) -> MOVE_TO_DEFAULT -> HOLD (never POLICY).
"""
from __future__ import annotations

import importlib.util
import json
import math
import threading
import time
from pathlib import Path

import numpy as np
import pytest

import deploy_fixtures as fx
import sdk_test_paths  # noqa: F401
from dropbear_wbc.deploy.config import hold_config
from dropbear_wbc.deploy.fsm import DeployController, FsmState
from dropbear_wbc.sdk import motors

ROOT = Path(__file__).resolve().parents[1]
N = motors.NUM_MOTORS
DT = 0.02
ONES = np.ones(N)
ZEROS = np.zeros(N)
KNEE_DOWN = ONES.copy()
KNEE_DOWN[3] = 0
LEG_DOWN = ONES.copy()
LEG_DOWN[0:6] = 0  # HAL group latch: one leg damped, the rest still armed


class Rig:
    """Controller plus a monotonic tick/time so every call sees a new LowState tick."""

    def __init__(self, **fsm):
        cfg = hold_config()
        cfg.fsm.move_to_default_s = 0.1
        for k, v in fsm.items():
            setattr(cfg.fsm, k, v)
        self.c = DeployController(cfg)
        self.k = 0

    def st(self, mode, **kw):
        st = fx.low_state(self.k, **kw)
        st.motor.mode[:] = np.asarray(mode, np.uint8)
        return st

    def step(self, mode, n=1, **kw):
        infos = []
        for _ in range(n):
            _, info = self.c.step(self.st(mode, **kw), self.k * DT)
            infos.append(info)
            self.k += 1
        return infos

    def rearm(self, nonce, mode=ONES, state_age_s=None, **kw):
        st = self.st(mode, **kw)
        return self.c.request_rearm(nonce, st, self.k * DT, state_age_s=state_age_s)

    def trip(self):
        st = self.st(ONES)
        self.c.request(FsmState.MOVE_TO_DEFAULT, st, self.k * DT)
        self.step(ONES, 20)
        assert self.c.state == FsmState.HOLD
        self.step(KNEE_DOWN, 3)
        assert self.c.state == FsmState.PASSIVE and self.c.latched is not None

    def tripped_disarmed_rearmed(self):
        self.trip()
        self.step(ZEROS, 2)   # HAL disarm(): every motor reports mode 0
        self.step(ONES, 2)    # HAL arm(nonce): every motor reports mode 1


def _tilted_quat(rad):
    return (math.cos(rad / 2), math.sin(rad / 2), 0.0, 0.0)


def test_happy_path_goes_move_to_default_then_hold():
    r = Rig()
    r.tripped_disarmed_rearmed()
    ok, why = r.rearm(17)
    assert (ok, why) == (True, "rearmed")
    assert r.c.state == FsmState.MOVE_TO_DEFAULT and r.c.latched is None
    infos = r.step(ONES, 1)
    assert infos[0].transitions[:2] == ["passive->rearm(nonce 17)", "passive->move_to_default"]
    assert np.any(np.asarray([i.extra.get("ratio", 0) for i in infos]) < 1.0)
    states = [i.state for i in r.step(ONES, 30)]
    assert FsmState.POLICY not in states and states[-1] == FsmState.HOLD
    assert r.c.latched is None and len(r.c.trips) == 1
    assert r.c.rearms[-1]["ok"] and r.c.rearms[-1]["nonce"] == 17


def test_rearm_ramps_from_measured_pose_with_hold_gains_not_policy():
    r = Rig()
    r.tripped_disarmed_rearmed()
    q = np.linspace(-0.3, 0.3, N)
    st = fx.low_state(r.k, q=q)
    st.motor.mode[:] = 1
    assert r.c.request_rearm(3, st, r.k * DT) == (True, "rearmed")
    cmd, info = r.c.step(st, r.k * DT)
    assert info.state == FsmState.MOVE_TO_DEFAULT and info.action is None and info.policy_ms == 0.0
    np.testing.assert_allclose(cmd.motor.q, q, atol=1e-6)  # ratio 0: starts at the measured pose
    np.testing.assert_allclose(cmd.motor.kp, r.c.cfg.fsm.hold_kp)


def test_latch_kept_until_disarm_seen():
    r = Rig()
    r.trip()
    r.step(ONES, 3)                       # motor came back without a full disarm
    assert r.rearm(1) == (False, "not_disarmed")
    r.step(LEG_DOWN, 3)                   # one group off is not a disarm
    assert r.rearm(1) == (False, "not_disarmed")
    assert r.c.latched is not None and r.c.state == FsmState.PASSIVE
    assert r.c.request(FsmState.MOVE_TO_DEFAULT, r.st(ONES), r.k * DT) is False
    r.step(ZEROS, 1)
    r.step(ONES, 1)
    assert r.rearm(1) == (True, "rearmed")


def test_refused_while_robot_side_not_rearmed():
    r = Rig()
    r.trip()
    r.step(ZEROS, 2)
    assert r.rearm(9, mode=ZEROS) == (False, "not_rearmed")
    assert r.rearm(9, mode=LEG_DOWN) == (False, "not_rearmed")
    assert r.c.latched is not None and r.c.state == FsmState.PASSIVE
    assert r.rearm(9, mode=ONES) == (True, "rearmed")  # refusals did not consume the nonce


@pytest.mark.parametrize("case", ["imu_invalid", "bad_orientation", "state_stale", "motor_tau_invalid"])
def test_refused_while_trip_cause_present(case):
    fsm = {"motor_tau_gate": True} if case == "motor_tau_invalid" else {}
    r = Rig(**fsm)
    r.tripped_disarmed_rearmed()
    kw, age = {}, None
    if case == "imu_invalid":
        kw["imu_valid"] = 0
    elif case == "bad_orientation":
        kw["quat_wxyz"] = _tilted_quat(1.3)
    elif case == "state_stale":
        age = 0.5
    else:
        kw.update(motor_tau_valid=0, motor_age_us=0)
    ok, why = r.rearm(11, state_age_s=age, **kw)
    assert (ok, why) == (False, case)
    assert r.c.latched is not None and r.c.state == FsmState.PASSIVE
    assert any(f"rearm refused({case})" in t for t in r.step(ONES, 1, **kw)[0].transitions)
    ok_kw = {"motor_tau_valid": 1, "motor_age_us": 0} if case == "motor_tau_invalid" else {}
    assert r.rearm(11, **ok_kw) == (True, "rearmed")


def test_nonce_reuse_and_invalid_nonces_refused():
    r = Rig()
    r.tripped_disarmed_rearmed()
    for bad in (0, -1, 2 ** 32, "abc", True, 1.5, None):
        assert r.rearm(bad) == (False, "nonce_invalid"), bad
    assert r.rearm(np.uint32(5)) == (True, "rearmed")
    r.step(ONES, 20)
    assert r.c.state == FsmState.HOLD
    r.step(KNEE_DOWN, 3)
    assert r.c.latched is not None
    r.step(ZEROS, 1)
    r.step(ONES, 1)
    assert r.rearm(5) == (False, "nonce_reused")
    assert r.c.latched is not None
    assert r.rearm(6) == (True, "rearmed")
    assert len(r.c.trips) == 2


def test_not_latched_refused():
    r = Rig()
    assert r.rearm(1) == (False, "not_latched")           # fresh Passive, never tripped
    r.c.request(FsmState.MOVE_TO_DEFAULT, r.st(ONES), 0.0)
    r.step(ONES, 20)
    assert r.rearm(2) == (False, "not_latched")           # Hold
    assert r.c.state == FsmState.HOLD


def test_disarm_seen_reset_by_a_new_trip():
    """A disarm seen before a re-arm must not carry over to the next trip."""
    r = Rig()
    r.tripped_disarmed_rearmed()
    assert r.rearm(1)[0]
    r.step(ONES, 20)
    r.step(KNEE_DOWN, 3)
    r.step(ONES, 1)
    assert r.rearm(2) == (False, "not_disarmed")


# ------------------------------------------------------------- runner over ZMQ: trip, disarm, arm, --rearm-file

def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tests" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_runner_rearm_file(tmp_path):
    lb = _load("test_runner_loopback")
    rf = tmp_path / "rearm"
    rf.write_text("99\n")  # present at start-up: dropped unused

    class RearmRobot(lb.FakeRobot):
        """Lockstep fake robot (item 448). The plain FakeRobot ticks as fast as it can (~5x real time here), so the
        script thread, which keys on fake ticks, raced the runner, which ends at sim tick 1200: CI run 47340108836
        lost the tick-850 re-arm when the script thread woke ~70 ms late. Here every runner command buys one runner
        step of ticks (credit capped at one step) and the tick never passes the script's gate, so each stage is seen
        by the runner at the same sim time on any host, however slow or descheduled the threads are."""

        STEP = 10  # ticks per runner step: 0.02 s / 2 ms tick

        def __init__(self):
            super().__init__()
            self.gate = 0       # the tick stops here until the script moves it (None: free)
            self.credit = 0
            self.stages = []    # gates the script finished, for the failure message
            self.error = None

        def run(self):
            threading.Thread(target=self.script, daemon=True).start()
            channels = self.bind()
            if channels is None:
                return
            pub, sub = channels
            try:
                while self.running:
                    cmd = sub.Read(timeout=0.0)
                    if cmd is not None:
                        self.q_des = cmd.motor.q.astype(float)
                        self.cmds += 1
                        self.credit = self.STEP
                        if self.echo_mode:
                            self.mode = np.asarray(cmd.motor.mode, dtype=np.uint8).copy()
                    gate = self.gate
                    n = self.credit if gate is None else min(self.credit, max(0, gate - self.ticks))
                    for _ in range(n):
                        self.q += 0.05 * (self.q_des - self.q)
                    self.ticks += n
                    self.credit -= n
                    st = fx.low_state(self.ticks & 0xFFFFFFFF, self.q)
                    st.motor.mode[:] = self.mode
                    pub.Write(st)
                    time.sleep(0.0002)
            finally:
                pub.Close()
                sub.Close()

        def script(self):
            def at(tick):  # open the gate up to tick and wait until the robot stands there
                self.gate = tick
                give_up = time.monotonic() + 20.0
                while self.running and self.ticks < tick:
                    if time.monotonic() > give_up:
                        raise TimeoutError(f"robot stuck at tick {self.ticks} < {tick}")
                    time.sleep(0.001)
                self.stages.append(tick)

            try:
                at(400)
                self.echo_mode = False
                m = np.ones(N, np.uint8); m[3] = 0
                self.mode = m                                # knee stops -> FSM trip
                at(550)
                rf.write_text("7")                           # incomplete (no newline): not a request yet
                at(580)
                rf.write_text("7\n")                         # too early: not disarmed
                at(650)                                      # 7 runner steps later
                assert not rf.exists(), "runner never took the early request"
                self.mode = np.zeros(N, np.uint8)            # HAL disarm
                at(800)
                self.mode = np.ones(N, np.uint8)             # HAL arm(7)
                at(850)
                rf.write_text("0x7\n")                       # same nonce, first accepted use
            except BaseException as e:  # noqa: BLE001 - reported by the test thread
                self.error = repr(e)
            finally:
                self.gate = None

    robot = RearmRobot()
    ep = robot.start_bound()
    try:
        runner = lb._load_runner()
        sp = tmp_path / "summary.json"
        rc = runner.main(["--mode", "hold", "--duration", "2.4", "--passive-s", "0.05", "--move-s", "0.15",
                          "--cmd-port", str(ep.cmd_port), "--state-port", str(ep.state_port),
                          "--connect-timeout-s", "20", "--summary", str(sp), "--rearm-file", str(rf)])
    finally:
        robot.running = False
        robot.join(timeout=5)
    assert robot.error is None and robot.stages == [400, 550, 580, 650, 800, 850], (robot.error, robot.stages)
    s = json.loads(sp.read_text(encoding="utf-8"))
    g = s["motor_mode_gate"]
    assert s["status"] == "tripped" and rc == 1, s.get("error")
    assert [(a["nonce"], a["ok"], a["reason"]) for a in g["rearms"]] == [(7, False, "not_disarmed"),
                                                                       (7, True, "rearmed")]
    assert g["latched"] is None and len(g["trips"]) == 1 and not rf.exists()
    assert s["final_fsm"] == "hold"
    trs = [tr["transition"] for tr in s["transitions"]]
    i = trs.index("passive->rearm(nonce 7)")
    assert trs[i + 1] == "passive->move_to_default" and "move_to_default->hold" in trs[i + 2:]
    assert not any("->policy" in t for t in trs)
    t_ok = [tr["t"] for tr in s["transitions"] if tr["transition"] == "passive->rearm(nonce 7)"]
    assert len(t_ok) == 1 and 1.69 < t_ok[0] < 1.73, t_ok  # lockstep: the tick-850 write lands at 1.70-1.72 s
