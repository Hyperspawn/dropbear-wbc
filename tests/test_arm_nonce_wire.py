"""Item 413: LowState.arm{nonce, armed} on the wire and the nonce-equality check in request_rearm. CPU only.

Before: request_rearm (item 201) inferred a fresh HAL arm from motor.mode 0 -> 1 and could not check that the operator's
nonce is the one HAL.arm() accepted, so a re-arm request with any unused nonce passed while the HAL still held its old
arm, or after an arm with a different nonce.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import msgpack
import numpy as np
import pytest

import deploy_fixtures as fx
import sdk_test_paths  # noqa: F401
from dropbear_wbc.deploy.config import _fsm_from, hold_config
from dropbear_wbc.deploy.fsm import DeployController, FsmState
from dropbear_wbc.sdk import ArmState, CrcError, LowState, motors

ROOT = Path(__file__).resolve().parents[1]
N = motors.NUM_MOTORS
DT = 0.02
ONES = np.ones(N)
ZEROS = np.zeros(N)
KNEE_DOWN = ONES.copy()
KNEE_DOWN[3] = 0


# ------------------------------------------------------------------ wire

def _st(arm=None, tick=3):
    st = fx.low_state(tick)
    st.motor.mode[:] = 1
    st.arm = arm
    return st


def test_arm_block_round_trips_and_is_crc_covered():
    b = _st(ArmState(nonce=0xDEADBEEF, armed=1)).to_bytes()
    back = LowState.from_bytes(b)
    assert back.arm == ArmState(nonce=0xDEADBEEF, armed=1)
    d = msgpack.unpackb(b, raw=False)
    d["arm"]["nonce"] = 0xDEADBEEE                       # tamper with the nonce only
    with pytest.raises(CrcError):
        LowState.from_bytes(msgpack.packb(d, use_bin_type=True))
    d["arm"] = {"nonce": 0xDEADBEEF, "armed": 0}          # and with the flag only
    with pytest.raises(CrcError):
        LowState.from_bytes(msgpack.packb(d, use_bin_type=True))


def test_no_arm_block_keeps_legacy_bytes_and_decodes_none():
    st = _st(None)
    b = st.to_bytes()
    assert "arm" not in msgpack.unpackb(b, raw=False)
    assert LowState.from_bytes(b).arm is None
    # same CRC as the pre-413 canonical bytes: the arm block is the only addition
    with_arm = _st(ArmState(5, 1))
    assert with_arm.compute_crc() != st.compute_crc()
    with_arm.arm = None
    assert with_arm.compute_crc() == st.compute_crc()


@pytest.mark.parametrize("bad", [ArmState(-1, 1), ArmState(1 << 32, 1), ArmState(3, 2), ArmState(True, 1)])
def test_arm_validate_rejects_out_of_range(bad):
    with pytest.raises(ValueError):
        _st(bad).to_bytes()


def test_arm_from_wire_rejects_partial_map():
    d = msgpack.unpackb(_st(ArmState(5, 1)).to_bytes(), raw=False)
    del d["arm"]["armed"]
    with pytest.raises(ValueError):
        LowState.from_bytes(msgpack.packb(d, use_bin_type=True), verify_crc=False)


# ------------------------------------------------------------------ FSM

class Rig:
    def __init__(self, **fsm):
        cfg = hold_config()
        cfg.fsm.move_to_default_s = 0.1
        for k, v in fsm.items():
            setattr(cfg.fsm, k, v)
        self.c = DeployController(cfg)
        self.k = 0

    def st(self, mode, arm):
        st = fx.low_state(self.k)
        st.motor.mode[:] = np.asarray(mode, np.uint8)
        st.arm = arm
        return st

    def step(self, mode, arm, n=1):
        for _ in range(n):
            self.c.step(self.st(mode, arm), self.k * DT)
            self.k += 1

    def rearm(self, nonce, arm, mode=ONES):
        return self.c.request_rearm(nonce, self.st(mode, arm), self.k * DT)

    def trip_and_disarm(self, arm_nonce=5):
        armed = None if arm_nonce is None else ArmState(arm_nonce, 1)
        self.c.request(FsmState.MOVE_TO_DEFAULT, self.st(ONES, armed), self.k * DT)
        self.step(ONES, armed, 20)
        assert self.c.state == FsmState.HOLD
        self.step(KNEE_DOWN, armed, 3)
        assert self.c.state == FsmState.PASSIVE and self.c.latched is not None
        self.step(ZEROS, None if arm_nonce is None else ArmState(arm_nonce, 0), 2)  # HAL disarm()


def test_trip_records_the_armed_nonce():
    r = Rig()
    r.trip_and_disarm(5)
    assert r.c.latched["arm_nonce"] == 5 and r.c.trips[-1]["arm_nonce"] == 5


def test_rearm_requires_wire_nonce_equality():
    r = Rig()
    r.trip_and_disarm(5)
    # pre-413 the next three were all accepted (mode 1 everywhere, unused nonce)
    assert r.rearm(5, ArmState(5, 1)) == (False, "nonce_stale")      # HAL still on the pre-trip arm
    assert r.rearm(8, ArmState(9, 1)) == (False, "nonce_mismatch")   # HAL armed with another nonce
    assert r.rearm(9, ArmState(9, 0)) == (False, "not_rearmed")      # HAL says not armed though modes read 1
    assert r.c.latched is not None and r.c.state == FsmState.PASSIVE
    assert r.rearm(9, ArmState(9, 1)) == (True, "rearmed")           # refusals did not consume 9
    assert r.c.state == FsmState.MOVE_TO_DEFAULT
    assert [(a["reason"], a["wire_nonce"], a["wire_armed"]) for a in r.c.rearms] == [
        ("nonce_stale", 5, 1), ("nonce_mismatch", 9, 1), ("not_rearmed", 9, 0), ("rearmed", 9, 1)]


def test_second_trip_after_rearm_tracks_the_new_nonce():
    r = Rig()
    r.trip_and_disarm(5)
    assert r.rearm(9, ArmState(9, 1)) == (True, "rearmed")
    r.step(ONES, ArmState(9, 1), 20)
    r.step(KNEE_DOWN, ArmState(9, 1), 3)
    assert r.c.latched["arm_nonce"] == 9
    r.step(ZEROS, ArmState(9, 0), 2)
    assert r.rearm(9, ArmState(9, 1)) == (False, "nonce_reused")
    assert r.rearm(5, ArmState(5, 1)) == (True, "rearmed")  # 5 was armed before, never accepted by request_rearm


def test_no_arm_block_keeps_mode_inference_unless_required():
    r = Rig()
    r.trip_and_disarm(None)
    assert r.c.latched["arm_nonce"] is None
    assert r.rearm(4, None) == (True, "rearmed")
    assert r.c.rearms[-1]["wire_nonce"] is None

    r = Rig(rearm_require_arm_nonce=True)
    r.trip_and_disarm(None)
    assert r.rearm(4, None) == (False, "arm_nonce_unknown")
    assert r.rearm(4, ArmState(4, 1)) == (True, "rearmed")


def test_config_key():
    assert _fsm_from({"rearm_require_arm_nonce": True}).rearm_require_arm_nonce is True
    assert _fsm_from({}).rearm_require_arm_nonce is False


# ------------------------------------------------------------------ runner loopback

def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tests" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_runner_rearm_file_checks_wire_nonce(tmp_path):
    lb = _load("test_runner_loopback")
    rf = tmp_path / "rearm"

    def script(robot):
        robot.arm = ArmState(5, 1)                    # HAL arm(5) at start
        robot.at(400)
        robot.echo_mode = False
        m = np.ones(N, np.uint8); m[3] = 0
        robot.mode = m                                # knee stops -> FSM trip
        robot.at(500)
        robot.mode = np.zeros(N, np.uint8)            # HAL disarm
        robot.arm = ArmState(5, 0)
        robot.at(600)
        robot.mode = np.ones(N, np.uint8)             # HAL arm(7)
        robot.arm = ArmState(7, 1)
        robot.at(650)
        rf.write_text("6\n")                          # operator typed the wrong nonce
        robot.at(750)
        assert not rf.exists(), "runner never took the first request"
        rf.write_text("7\n")

    robot = lb.FakeRobot(lockstep=True, script=script)
    ep = robot.start_bound()
    try:
        runner = lb._load_runner()
        sp = tmp_path / "summary.json"
        rc = runner.main(["--mode", "hold", "--duration", "2.0", "--passive-s", "0.05", "--move-s", "0.15",
                          "--cmd-port", str(ep.cmd_port), "--state-port", str(ep.state_port),
                          "--connect-timeout-s", "20", "--tick-stall-s", "60", "--summary", str(sp),
                          "--rearm-file", str(rf), "--rearm-require-arm-nonce"])
    finally:
        robot.running = False
        robot.join(timeout=5)
    assert robot.error is None and robot.stages == [400, 500, 600, 650, 750], (robot.error, robot.stages)
    s = json.loads(sp.read_text(encoding="utf-8"))
    g = s["motor_mode_gate"]
    assert s["status"] == "tripped" and rc == 1, s.get("error")
    assert g["rearm_require_arm_nonce"] is True
    assert g["trips"][0]["arm_nonce"] == 5
    assert [(a["nonce"], a["ok"], a["reason"], a["wire_nonce"]) for a in g["rearms"]] == [
        (6, False, "nonce_mismatch", 7), (7, True, "rearmed", 7)]
    assert g["latched"] is None and s["final_fsm"] == "hold"
