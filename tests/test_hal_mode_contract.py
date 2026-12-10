"""Item 465: LowState.motor.mode contract for the HAL (CONTRACTS 6.1). mode = 1 means "this motor is enabled and
following LowCmd with mode 1", independent of kp/kd. The deploy runner commands Passive as mode 1, kp 0, kd > 0 before
any entry, and (item 462/464) enters MoveToDefault only once every gated motor reports mode 1.

The Newton bridge already behaves that way (published_mode: the applied LowCmd mode, 0 only while damping/disarmed).
These tests pin it on the wire and show what a HAL that reports mode 1 only once kp > 0 does to a run: the runner
never leaves Passive and fails at --arm-wait-s (safe, but the robot never stands). CPU only.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import sdk_test_paths  # noqa: F401
from dropbear_wbc.sdk import LowState, motors

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_bridge_arm_nonce as B  # noqa: E402

N = motors.NUM_MOTORS


def _wire(monkeypatch, kp_gated: bool, strip_arm: bool):
    """Record (tick, modes, kp in force) for every published LowState; optionally emulate a kp-gated HAL."""
    import dropbear_wbc.sdk.transport as TR
    last = {"kp": np.zeros(N)}
    orig_cmd = B.FakePlant.set_motor_command

    def set_cmd(self, q, dq, tau, kp, kd, mode):
        last["kp"] = np.asarray(kp, float).copy()
        return orig_cmd(self, q, dq, tau, kp, kd, mode)

    monkeypatch.setattr(B.FakePlant, "set_motor_command", set_cmd)
    orig = TR.ChannelPublisher.Write
    rows = []

    def spy(self, msg, *a, **k):
        if isinstance(msg, LowState):
            if strip_arm:
                msg.arm = None
            if kp_gated:  # non-conforming HAL: reports 1 only where the commanded kp is > 0
                msg.motor.mode[:] = np.where(last["kp"] > 0, msg.motor.mode, 0).astype(np.uint8)
            rows.append((int(msg.tick), msg.motor.mode.copy(), last["kp"].copy()))
        return orig(self, msg, *a, **k)

    monkeypatch.setattr(TR.ChannelPublisher, "Write", spy)
    return rows


def test_bridge_reports_mode_1_on_passive_kp0_commands(tmp_path, monkeypatch):
    rows = _wire(monkeypatch, kp_gated=False, strip_arm=False)
    rc, s, b, plant = B.run_sim2sim(tmp_path, monkeypatch, [], [], None, runner_duration=0.6)
    assert rc == 0 and s["status"] == "executed", s.get("error")
    ent = s["schedule"]["entries"][0]
    assert ent["attempts"] == 1 and s["motor_mode_gate"]["refused"] == []
    passive = [(t, m) for t, m, kp in rows if not kp.any()]
    # the runner's Passive LowCmds (mode 1, kp 0) are followed: the bridge reports every motor mode 1 before any kp > 0
    assert any(m.all() for _, m in passive)
    first_kp = min(t for t, m, kp in rows if kp.any())
    first_on = min(t for t, m, kp in rows if m.all())
    assert first_on < first_kp
    assert all(m.all() for t, m, kp in rows if first_on <= t <= 300)  # runner stops at 0.6 s; bridge watchdog -> 0 later


def test_kp_gated_hal_never_enters_and_fails_at_arm_wait(tmp_path, monkeypatch):
    rows = _wire(monkeypatch, kp_gated=True, strip_arm=True)
    rc, s, b, plant = B.run_sim2sim(tmp_path, monkeypatch, [], ["--arm-wait-s", "0.5"], None, runner_duration=1.2)
    assert rc != 0 and s["status"] == "failed"
    ent = s["schedule"]["entries"][0]
    assert ent["outcome"] == "abandoned:arm_wait_timeout" and ent["t_accepted"] is None
    assert set(ent["refusals"]) == {"motor_mode_off"} and ent["refusals"]["motor_mode_off"] >= 20
    assert "only while kp > 0" in s["error"]  # the failure names this cause
    assert s["motor_mode_gate"]["trips"] == []
    assert all(kp == 0.0 for _, kp in plant.kp_log)  # never left Passive: deadlock, fail-safe
    assert rows and all(not m.any() for _, m, _ in rows)


def test_kp_gated_hal_with_armed_record_never_enters(tmp_path, monkeypatch):
    """Same HAL with an armed arm record (--arm-nonce): 464 refuses entry the same way; still no kp > 0 ever."""
    _wire(monkeypatch, kp_gated=True, strip_arm=False)
    rc, s, b, plant = B.run_sim2sim(tmp_path, monkeypatch, ["--arm-nonce", "7"], ["--arm-wait-s", "0.5"], None,
                                    runner_duration=1.2)
    assert rc != 0 and s["status"] == "failed"
    ent = s["schedule"]["entries"][0]
    assert ent["t_accepted"] is None
    assert all(kp == 0.0 for _, kp in plant.kp_log)
