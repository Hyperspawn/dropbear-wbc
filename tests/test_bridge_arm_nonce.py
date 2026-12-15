"""Item 451: the Newton bridge's HAL arm record (``--arm-file``) fills LowState.arm, so the deploy FSM's wire-nonce re-arm
(item 413, ``policy_runner --rearm-require-arm-nonce``) runs end to end in sim2sim. CPU only.

Before: no sim producer filled ``LowState.arm`` (bridge: no arm concept, no way to disarm). With the require flag on, every
re-arm against the bridge was refused ``arm_nonce_unknown``; the nonce checks were only exercised against hand-set
``FakeRobot.arm`` values. Now the real ``tools/newton_bridge.py`` main loop (CPU fake plant in place of Newton, which
needs a GPU) takes ``arm N`` / ``disarm`` from the operator, echoes the accepted nonce + armed flag, ignores LowCmd and
reports mode 0 while disarmed, and the real runner gates on it over ZMQ.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import threading
import time
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import sdk_test_paths  # noqa: F401
from dropbear_wbc.sdk.sim_arm import SimArm, take_arm_requests
from dropbear_wbc.sdk.types import ArmState, LowState
from loopback_ports import bound_port

ROOT = Path(__file__).resolve().parents[1]
N = 22


# ------------------------------------------------------------------ SimArm (pure python)

def test_sim_arm_starts_disarmed_and_echoes_the_accepted_nonce():
    a = SimArm(reject_reused=False)  # 451 behaviour (--arm-allow-nonce-reuse); default since 461: tests below
    assert a.state() == ArmState(0, 0) and not a.follows
    assert a.arm(7, tick=3) == (True, "armed")
    assert a.state() == ArmState(7, 1) and a.follows
    assert a.arm(8) == (False, "already_armed") and a.state() == ArmState(7, 1)  # no nonce change under an arm
    assert a.disarm(tick=9) == (True, "disarmed") and a.state() == ArmState(7, 0)  # nonce kept for nonce_stale
    assert a.disarm() == (True, "not_armed")
    assert a.arm(7) == (True, "armed")  # reuse is the FSM's call (nonce_reused / nonce_stale)
    assert [e["reason"] for e in a.events] == ["armed", "already_armed", "disarmed", "not_armed", "armed"]
    assert a.events[0] == {"tick": 3, "op": "arm", "nonce": 7, "ok": True, "reason": "armed", "source": "api",
                           "after": {"nonce": 7, "armed": 1}}


def test_sim_arm_only_commands_from_a_state_published_with_the_arm_follow_it():
    """Item 481: a LowCmd computed before the arm (the runner step in flight, or its wall-clock keepalive re-send of that
    command) is not the first command that follows the arm."""
    a = SimArm()
    assert not a.follows_cmd(10**6)  # disarmed: nothing follows
    ok, _ = a.arm(5, tick=150, follow_from=151)  # armed while the published state was tick 150
    assert ok and a.follows
    assert not a.follows_cmd(149) and not a.follows_cmd(150)
    assert a.follows_cmd(151) and a.follows_cmd(160)
    a.disarm(200)
    assert not a.follows_cmd(300)
    b = SimArm(7, armed=True)  # armed at start: every command follows
    assert b.follows_cmd(0)
    c = SimArm()
    c.arm(3, tick=40)  # default follow_from = tick
    assert not c.follows_cmd(39) and c.follows_cmd(40)


@pytest.mark.parametrize("bad", [0, -1, 0x1_0000_0000, True, 1.0, "5", None])
def test_sim_arm_rejects_invalid_nonces(bad):
    a = SimArm()
    assert a.arm(bad) == (False, "nonce_invalid") and a.state() == ArmState(0, 0)


def test_sim_arm_start_armed_and_uint32_edge():
    assert SimArm(0xFFFFFFFF, armed=True).state() == ArmState(0xFFFFFFFF, 1)
    with pytest.raises(ValueError):
        SimArm(0, armed=True)


@pytest.mark.parametrize("line,expect", [("arm 5", (True, "armed", ArmState(5, 1))),
                                         ("5", (True, "armed", ArmState(5, 1))),
                                         ("ARM 0x10", (True, "armed", ArmState(16, 1))),
                                         ("arm 0", (False, "nonce_invalid", ArmState(0, 0))),
                                         ("arm x", (False, "bad_request", ArmState(0, 0))),
                                         ("arm 1 2", (False, "bad_request", ArmState(0, 0))),
                                         ("disarm", (True, "not_armed", ArmState(0, 0)))])
def test_sim_arm_mailbox_lines(line, expect):
    a = SimArm()
    assert (*a.apply_request(line), a.state()) == expect


def test_take_arm_requests_consumes_complete_writes_only(tmp_path):
    f = tmp_path / "arm"
    assert take_arm_requests(f) == []
    f.write_text("arm 5")                       # still being written: not taken, not deleted
    assert take_arm_requests(f) == [] and f.exists()
    f.write_text("disarm\n\narm 6\n")
    assert take_arm_requests(f) == ["disarm", "arm 6"] and not f.exists()


# ------------------------------------------------------------------ bridge main() on a CPU fake plant

class FakePlant:
    """Stands in for DropbearNewtonPlant (needs Newton + GPU): first-order lag toward q_des while kp > 0."""

    def __init__(self, cfg, log=None):
        self.cfg = cfg
        self.tick = 0
        self.q = np.zeros(N)
        self.cmd = None
        self.report = {"fake": True}
        self.extra_body_names = ()
        self.kp_log = []      # (tick, kp max) per step, to check damping while disarmed
        self.script = getattr(cfg, "script", None) or {}

    @property
    def time_s(self):
        return self.tick * self.cfg.tick_dt

    def set_motor_command(self, q, dq, tau, kp, kd, mode):
        self.cmd = (np.asarray(q, float).copy(), np.asarray(kp, float).copy())

    def set_neck_targets(self, q):
        pass

    def _readout(self):
        return SimpleNamespace(tick=self.tick, time_s=self.time_s, motor_q=self.q.copy(), motor_dq=np.zeros(N),
                               motor_tau=np.zeros(N), neck_q=np.zeros(6), neck_dq=np.zeros(6),
                               root_pos_w=np.array([0, 0, 1.0]), root_quat_wxyz=np.array([1.0, 0, 0, 0]),
                               root_lin_vel_w=np.zeros(3), root_ang_vel_w=np.zeros(3), body_pos_w=np.zeros((0, 3)),
                               body_quat_wxyz=np.zeros((0, 4)))

    initial_readout = readout = _readout

    def step(self):
        q_des, kp = self.cmd
        if kp.max() > 0:
            self.q += 0.05 * (q_des - self.q)
        self.tick += 1
        self.kp_log.append((self.tick, float(kp.max())))
        act = self.script.get(self.tick)
        if act is not None:
            act()

    def is_finite(self):
        return True

    def closure_residuals_m(self):
        return np.zeros(1)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_sim2sim(tmp_path, monkeypatch, bridge_args, runner_args, script=None, runner_duration=2.6):
    """Real newton_bridge.main() (fake plant, lockstep 10 ticks) + real policy_runner.main() over ZMQ.
    ``script`` = {plant tick: callable} run inside the plant step (deterministic sim time)."""
    holder = {}

    def make_plant(cfg, log=None):
        cfg.script = script
        holder["plant"] = FakePlant(cfg, log)
        return holder["plant"]

    fake = types.ModuleType("dropbear_wbc.newton_sim.plant")
    fake.DEFAULT_USD = Path("x.usd")
    fake.PlantConfig = lambda **kw: SimpleNamespace(**kw, tick_dt=kw["sim_dt"] * kw["substeps"])
    fake.DropbearNewtonPlant = make_plant
    monkeypatch.setitem(sys.modules, "dropbear_wbc.newton_sim.plant", fake)
    nb = _load("newton_bridge_451", ROOT / "tools" / "newton_bridge.py")
    chans = []

    def wrap(cls):
        class W(cls):
            def Init(self):  # noqa: N802
                super().Init()
                chans.append(self)
        return W

    monkeypatch.setattr(nb, "ChannelPublisher", wrap(nb.ChannelPublisher))
    monkeypatch.setattr(nb, "ChannelSubscriber", wrap(nb.ChannelSubscriber))
    monkeypatch.setattr(nb.signal, "signal", lambda *a, **k: None)  # bridge runs off the main thread here
    from dropbear_wbc.newton_sim.gpu_lock import GpuLock
    monkeypatch.setattr(nb, "GpuLock", lambda owner: GpuLock(owner, path=tmp_path / "gpu.lock", poll_s=0.01,
                                                             timeout_s=1.0))  # never the team lock
    rep = tmp_path / "bridge.json"
    res = {}
    # Item 479: the lockstep wait lasts as long as the watchdog window (2000 ms, or the test's --watchdog-ms). It was
    # 100 ms: a runner step delayed > 100 ms by host load let the bridge step 10 ticks without its command, so a
    # scripted plant-tick event was seen one runner step early (sim2sim late-arm entry 0.30 s instead of 0.32 s in
    # 12/60 runs under 64 busy loops). Now only a silent client (the watchdog) releases lockstep, i.e. after the runner
    # exited, so every lockstep timeout must fall after the runner's last step (checked below; the count after exit
    # varies with the exit damping burst and the watchdog, so ticks are checked, not the count).
    wd = bridge_args[bridge_args.index("--watchdog-ms") + 1] if "--watchdog-ms" in bridge_args else "2000"
    bt = threading.Thread(target=lambda: res.__setitem__("bridge_rc", nb.main(
        ["--device", "cpu", "--cmd-port", "0", "--state-port", "0", "--lockstep-ticks", "10",
         "--duration", str(runner_duration + 0.5), "--max-wall-s", "60", "--watchdog-ms", "2000",
         "--lockstep-timeout-ms", wd,
         "--status-every-s", "100", "--report", str(rep), *bridge_args])), daemon=True)
    bt.start()
    give_up = time.monotonic() + 20
    while len(chans) < 2:
        assert time.monotonic() < give_up and bt.is_alive(), "bridge never bound"
        time.sleep(0.005)
    pub = next(c for c in chans if isinstance(c, nb.ChannelPublisher))
    sub = next(c for c in chans if isinstance(c, nb.ChannelSubscriber))
    runner = _load("policy_runner_451", ROOT / "tools" / "policy_runner.py")
    sp = tmp_path / "summary.json"
    rc = runner.main(["--mode", "hold", "--duration", str(runner_duration), "--passive-s", "0.1", "--move-s", "0.2",
                      "--cmd-port", str(bound_port(sub)), "--state-port", str(bound_port(pub)),
                      "--connect-timeout-s", "20", "--tick-stall-s", "60", "--summary", str(sp), *runner_args])
    bt.join(timeout=60)
    assert not bt.is_alive(), "bridge did not finish"
    b = json.loads(rep.read_text(encoding="utf-8"))
    summ = json.loads(sp.read_text(encoding="utf-8"))
    # Item 482: the runner's real last step (controller_time_s of its last state, ticks of 2 ms; it then sends its exit
    # damping burst at that tick), not the nominal --duration: a runner that trips / fails / exits early by design ends
    # sooner and the bridge's lockstep waits after that are the watchdog's business. Before the end every lockstep wait
    # must have been answered; ~3 % of 10-frame bursts lost the bridge's last LowState on the conflated PUB/SUB pair
    # and cost a 2000 ms timeout (watchdog trip) until the bridge re-published the state (--lockstep-resend-ms).
    end_tick = round(summ["controller_time_s"] / 0.002)
    early = [t for t in b["lockstep_timeout_ticks"] if t <= end_tick]
    assert not early, f"bridge stepped without the runner's command at ticks {early} (runner's last step: tick {end_tick})"
    return rc, summ, b, holder["plant"]


def test_sim2sim_rearm_requires_and_checks_the_bridge_nonce(tmp_path, monkeypatch):
    """Arm late -> MoveToDefault/Hold; operator disarm trips the run; re-arm refusals not_rearmed / nonce_stale /
    nonce_mismatch against the bridge's echoed record, then rearmed with the nonce the bridge accepted."""
    af, rf = tmp_path / "arm", tmp_path / "rearm"
    w = lambda p, text: (lambda: p.write_text(text))  # noqa: E731
    script = {150: w(af, "arm 5\n"),            # HAL armed 0.3 s in: runner waited arm_not_armed until then
              700: w(af, "disarm\n"),           # 1.4 s: HAL disarm while Hold -> trip
              800: w(rf, "5\n"),                # operator re-arms before the HAL did
              900: w(af, "arm 5\n"),            # HAL re-armed with the pre-trip nonce
              950: w(rf, "5\n"),
              1000: w(af, "disarm\narm 6\n"),   # HAL re-armed with a fresh nonce
              1050: w(rf, "5\n"),               # operator typed the old one
              1100: w(rf, "6\n")}
    rc, s, b, plant = run_sim2sim(tmp_path, monkeypatch, ["--arm-file", str(af), "--arm-allow-nonce-reuse"],
                                  ["--rearm-file", str(rf), "--rearm-require-arm-nonce", "--arm-wait-s", "5"], script)
    g = s["motor_mode_gate"]
    assert b["status"] == "executed", b.get("error")
    assert s["status"] == "tripped" and rc == 1, s.get("error")
    assert g["rearm_require_arm_nonce"] is True
    # first entry waited for the bridge arm (item 455 retry), accepted once it echoed (5, 1)
    assert g["refused"][0]["reason"] == "arm_not_armed" and g["refused"][0]["wire_armed"] == 0
    assert (g["refused"][0]["count"], g["refused"][0]["t_last"]) == (11, pytest.approx(0.30)), g["refused"][0]
    # lockstep: the disarm at tick 700 is seen on the runner step at tick 710 -> arm_lost (item 452, no grace)
    assert [(tr["reason"], tr["arm_nonce"], round(tr["t"], 3)) for tr in g["trips"]] == [("arm_lost", 5, 1.42)]
    assert [(a["nonce"], a["reason"], a["wire_nonce"], a["wire_armed"]) for a in g["rearms"]] == [
        (5, "not_rearmed", 5, 0), (5, "nonce_stale", 5, 1), (5, "nonce_mismatch", 6, 1), (6, "rearmed", 6, 1)]
    assert [round(a["t"], 3) for a in g["rearms"]] == [1.6, 1.9, 2.1, 2.2]
    names = [t["transition"] for t in s["transitions"]]
    i = names.index("passive->rearm(nonce 6)")
    assert names[i + 1:i + 3] == ["passive->move_to_default", "move_to_default->hold"], names
    # item 461: after the runner exits (tick 1300) the bridge watchdog may disarm (wall-clock), not part of the script
    ev = [(e["tick"], e["op"], e["nonce"], e["reason"]) for e in b["arm"]["events"] if e["source"] != "watchdog"]
    assert all(e["tick"] > 1300 for e in b["arm"]["events"] if e["source"] == "watchdog")
    assert ev == [(150, "arm", 5, "armed"), (700, "disarm", None, "disarmed"), (900, "arm", 5, "armed"),
                  (1000, "disarm", None, "disarmed"), (1000, "arm", 6, "armed")], ev
    assert b["arm"]["final"]["nonce"] == 6 and b["arm"]["reject_reused"] is False
    assert b["arm"]["cmds_ignored_disarmed"] > 0
    # the plant was in damping (kp 0) on every tick while disarmed, never before the first arm reached a kp > 0
    assert all(kp == 0 for t, kp in plant.kp_log if t <= 150 or 701 <= t <= 900)
    assert any(kp > 0 for t, kp in plant.kp_log if 150 < t <= 700)


def test_sim2sim_bridge_without_arm_file_keeps_pre_451_behaviour(tmp_path, monkeypatch):
    """No --arm-file: no LowState.arm block (pre-451 wire bytes), no arm wait, no report key."""
    rc, s, b, _ = run_sim2sim(tmp_path, monkeypatch, [], [], runner_duration=0.8)
    assert rc == 0 and s["status"] == "executed", s.get("error")
    assert "arm" not in b and s["motor_mode_gate"]["refused"] == []
    assert [t["transition"] for t in s["transitions"]][:2] == ["passive->move_to_default", "move_to_default->hold"]


def test_sim2sim_bridge_started_armed(tmp_path, monkeypatch):
    """--arm-nonce N: armed from tick 0, scheduled MoveToDefault accepted on time (no arm_not_armed)."""
    rc, s, b, _ = run_sim2sim(tmp_path, monkeypatch, ["--arm-nonce", "0x2A"], ["--rearm-require-arm-nonce"],
                              runner_duration=0.8)
    assert rc == 0 and s["status"] == "executed", s.get("error")
    assert s["motor_mode_gate"]["refused"] == []
    assert b["arm"]["final"]["nonce"] == 42 and b["arm"]["file"] is None
    assert b["arm"]["events"][0]["source"] == "start"
    assert all(e["source"] == "watchdog" for e in b["arm"]["events"][1:])  # 461: only after the runner exited


def test_bridge_lowstate_carries_the_arm_block_on_the_wire(tmp_path, monkeypatch):
    """The published bytes carry arm{nonce, armed} (CRC-covered, item 413) and motor.mode 0 while disarmed."""
    seen = []
    import dropbear_wbc.sdk.transport as T
    orig = T.ChannelPublisher.Write

    def spy(self, msg, *a, **k):
        if isinstance(msg, LowState):
            seen.append(LowState.from_bytes(msg.to_bytes()))
        return orig(self, msg, *a, **k)

    monkeypatch.setattr(T.ChannelPublisher, "Write", spy)
    af = tmp_path / "arm"
    rc, s, b, _ = run_sim2sim(tmp_path, monkeypatch, ["--arm-file", str(af)], ["--arm-wait-s", "5"],
                              {100: lambda: af.write_text("arm 9\n")}, runner_duration=0.6)
    assert rc == 0, s.get("error")
    early = [m for m in seen if m.tick < 100]
    late = [m for m in seen if 110 < m.tick <= 300]  # first followed LowCmd at tick 110; runner ends at 0.6 s
    assert early and all(m.arm == ArmState(0, 0) and not m.motor.mode.any() for m in early)
    assert late and all(m.arm == ArmState(9, 1) and m.motor.mode.all() for m in late)


def test_bridge_arm_args():
    nb = _load("newton_bridge_451_args", ROOT / "tools" / "newton_bridge.py")
    assert nb.parse_args(["--arm-nonce", "0x10"]).arm_nonce == 16
    assert nb.parse_args([]).arm_file is None and nb.parse_args([]).arm_nonce is None
    a = nb.parse_args([])
    assert a.arm_allow_nonce_reuse is False and a.arm_keep_on_watchdog is False  # item 461 safe defaults
    for bad in ("0", "0x100000000"):
        with pytest.raises(SystemExit):
            nb.parse_args(["--arm-nonce", bad])


# ------------------------------------------------------------------ item 461: HAL-side nonce freshness + watchdog disarm

def test_sim_arm_refuses_a_nonce_not_above_every_accepted_one():
    """Default: arm(n) needs n > every nonce accepted since power-on (one uint32 of HAL state)."""
    a = SimArm()
    assert a.reject_reused is True
    assert a.arm(7) == (True, "armed") and a.disarm()[0]
    assert a.arm(7) == (False, "nonce_not_increasing") and a.state() == ArmState(7, 0)   # reuse of the trip nonce
    assert a.arm(3) == (False, "nonce_not_increasing") and a.state() == ArmState(7, 0)   # older / stale
    assert a.arm(8) == (True, "armed") and a.state() == ArmState(8, 1)
    a.disarm()
    assert a.arm(7) == (False, "nonce_not_increasing")                                  # an earlier one, not last
    b = SimArm(0x2A, armed=True)
    b.disarm()
    assert b.arm(0x2A) == (False, "nonce_not_increasing") and b.arm(0x2B) == (True, "armed")  # start nonce counts
    assert SimArm(0xFFFFFFFF, armed=True).high == 0xFFFFFFFF


def test_sim2sim_hal_refuses_the_pre_trip_nonce_by_default(tmp_path, monkeypatch):
    """451 scenario without --arm-allow-nonce-reuse: the bridge refuses the pre-trip ``arm 5`` itself, so the wire
    stays (5, 0) and the runner sees not_rearmed instead of an armed stale nonce; ``arm 6`` recovers as before."""
    af, rf = tmp_path / "arm", tmp_path / "rearm"
    w = lambda p, text: (lambda: p.write_text(text))  # noqa: E731
    script = {150: w(af, "arm 5\n"), 700: w(af, "disarm\n"), 800: w(rf, "5\n"), 900: w(af, "arm 5\n"),
              950: w(rf, "5\n"), 1000: w(af, "disarm\narm 6\n"), 1050: w(rf, "5\n"), 1100: w(rf, "6\n")}
    rc, s, b, plant = run_sim2sim(tmp_path, monkeypatch, ["--arm-file", str(af)],
                                  ["--rearm-file", str(rf), "--rearm-require-arm-nonce", "--arm-wait-s", "5"], script)
    g = s["motor_mode_gate"]
    assert b["status"] == "executed" and b["arm"]["reject_reused"] is True, b.get("error")
    assert [(tr["reason"], tr["arm_nonce"], round(tr["t"], 3)) for tr in g["trips"]] == [("arm_lost", 5, 1.42)]
    assert [(a["nonce"], a["reason"], a["wire_nonce"], a["wire_armed"]) for a in g["rearms"]] == [
        (5, "not_rearmed", 5, 0), (5, "not_rearmed", 5, 0), (5, "nonce_mismatch", 6, 1), (6, "rearmed", 6, 1)]
    # item 461: after the runner exits (tick 1300) the bridge watchdog may disarm (wall-clock), not part of the script
    ev = [(e["tick"], e["op"], e["nonce"], e["reason"]) for e in b["arm"]["events"] if e["source"] != "watchdog"]
    assert all(e["tick"] > 1300 for e in b["arm"]["events"] if e["source"] == "watchdog")
    assert ev == [(150, "arm", 5, "armed"), (700, "disarm", None, "disarmed"), (900, "arm", 5, "nonce_not_increasing"),
                  (1000, "disarm", None, "not_armed"), (1000, "arm", 6, "armed")], ev
    assert all(kp == 0 for t, kp in plant.kp_log if 701 <= t <= 1000)   # never followed LowCmd on the reused nonce


def _watchdog_run(tmp_path, monkeypatch, extra):
    """Runner holds for 0.6 s then exits (LowCmd stops); the bridge keeps stepping 2.5 s more with a 300 ms watchdog."""
    af = tmp_path / "arm"
    return run_sim2sim(tmp_path, monkeypatch, ["--arm-nonce", "9", "--arm-file", str(af), "--watchdog-ms", "300",
                                               "--duration", "3.1", *extra], ["--arm-wait-s", "5"], runner_duration=0.6)


def test_sim2sim_comm_watchdog_disarms_the_arm_record(tmp_path, monkeypatch):
    """Default: the bridge watchdog (no LowCmd > --watchdog-ms) drops armed to 0 (nonce kept), like the firmware's
    command timeout -> requestStop; a client that comes back is ignored until a fresh arm."""
    rc, s, b, plant = _watchdog_run(tmp_path, monkeypatch, [])
    assert rc == 0 and b["status"] == "executed", (s.get("error"), b.get("error"))
    wd = b["watchdog_events"]
    assert len(wd) == 1 and wd[0]["disarmed"] is True and wd[0]["silence_ms"] > 300
    ev = b["arm"]["events"]
    assert [(e["op"], e["reason"], e["source"]) for e in ev] == [("arm", "armed", "start"),
                                                                 ("disarm", "disarmed", "watchdog")]
    assert ev[1]["tick"] == wd[0]["tick"] and ev[1]["after"] == {"nonce": 9, "armed": 0}
    assert b["arm"]["final"] == {"nonce": 9, "armed": 0} and b["arm"]["watchdog_disarms"] is True
    assert all(kp == 0 for t, kp in plant.kp_log if t > wd[0]["tick"])


def test_sim2sim_arm_keep_on_watchdog_is_the_451_behaviour(tmp_path, monkeypatch):
    rc, s, b, _ = _watchdog_run(tmp_path, monkeypatch, ["--arm-keep-on-watchdog"])
    assert rc == 0 and b["status"] == "executed", (s.get("error"), b.get("error"))
    assert len(b["watchdog_events"]) == 1 and b["watchdog_events"][0]["disarmed"] is False
    assert b["arm"]["final"] == {"nonce": 9, "armed": 1} and len(b["arm"]["events"]) == 1


def test_sim_arm_after_a_watchdog_disarm_needs_a_fresh_nonce():
    """After the watchdog disarm the record does not follow LowCmd until 'arm 10' ('arm 9' is refused)."""
    a = SimArm(9, armed=True)
    a.disarm(5, source="watchdog")
    assert not a.follows and a.apply_request("arm 9") == (False, "nonce_not_increasing")
    assert a.apply_request("arm 10") == (True, "armed") and a.follows
