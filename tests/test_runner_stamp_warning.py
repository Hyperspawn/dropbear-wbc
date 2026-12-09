"""Item 261: LowState fixtures carry stamp_ns=0 (the transport fills a real same-host stamp), and the runner's
non-same-host stamp path (warning, stamp age dropped, tick re-use / tick lag gating only) is tested explicitly."""
from __future__ import annotations

import time

import numpy as np
import pytest

import deploy_fixtures as fx
from test_state_freshness_gate import _clock_tick, _run_wall


def test_fixture_low_state_leaves_stamp_to_transport():
    assert fx.low_state(5, np.zeros(22)).stamp_ns == 0


def _stamped_robot(stamp_fn, clock_fn=None):
    """500 Hz fake robot (OS-assigned ports, tests/loopback_ports.py) that writes ``stamp_fn(since_cmd_s)`` into every LowState
    (non-zero => the transport keeps it).

    Scripted events are timed from the first LowCmd the robot receives (``since_cmd_s``, ``None`` before it), which is
    within one step of the runner's own t = 0 (item 454). They used to be timed from robot thread start, so on a loaded
    host the runner's build + connect (> 0.35 s at 64 busy loops) let a 0.25-0.35 s stall pass before the runner was
    connected: 4/8 runs saw 0-2 instead of >= 3 state_stale steps.
    ``clock_fn(since_cmd_s)`` optionally maps that time to the time the tick counter reads (identity before the first
    LowCmd); returning ``None`` publishes nothing (a silent publisher or bus stall), a value behind it delivers frames
    whose tick trails wall time (a backlogged link). Ticks never move backwards (item 283)."""
    from loopback_ports import BindFirstRobot

    class R(BindFirstRobot):
        def __init__(self):
            super().__init__()
            self.running, self.ticks = True, 0
            self.q = np.zeros(22)
            self.pub_t = {}  # tick -> perf_counter() at publish (item 288: attribute state faults to publisher gaps)
            self.t_cmd0 = None  # perf_counter() at the first LowCmd received (item 454: event time origin)

        def run(self):
            channels = self.bind()
            if channels is None:
                return
            pub, sub = channels
            mode = np.zeros(22, dtype=np.uint8)
            nxt = t0 = time.perf_counter()
            try:
                while self.running:
                    cmd = sub.Read(timeout=0.0)
                    now = time.perf_counter()
                    if cmd is not None:
                        self.q += 0.05 * (cmd.motor.q.astype(float) - self.q)
                        mode = np.asarray(cmd.motor.mode, dtype=np.uint8).copy()
                        if self.t_cmd0 is None:
                            self.t_cmd0 = now
                    since_cmd = None if self.t_cmd0 is None else now - self.t_cmd0
                    t_tick = now
                    if clock_fn is not None and since_cmd is not None:
                        t_tick = clock_fn(since_cmd)
                        if t_tick is not None:
                            t_tick += self.t_cmd0
                    # clock-driven, not publish-counted (item 280)
                    tick = self.ticks if t_tick is None else _clock_tick(t0, t_tick)
                    if tick <= self.ticks:
                        nxt += 0.002
                        time.sleep(max(0.0, nxt - time.perf_counter()))
                        continue
                    self.ticks = tick
                    st = fx.low_state(self.ticks, self.q)
                    st.stamp_ns = int(stamp_fn(since_cmd))
                    st.motor.mode[:] = mode
                    pub.Write(st)
                    self.pub_t[self.ticks] = time.perf_counter()
                    nxt += 0.002
                    time.sleep(max(0.0, nxt - time.perf_counter()))
            finally:
                pub.Close()
                sub.Close()

    return R()


def summary_failure(s, robot, out=""):
    """Item 454: a runner summary without "transitions" means main() aborted before or inside the loop (CI only showed
    KeyError 'transitions'); report its status/error and what the fake robot did so the next occurrence is classifiable."""
    return {"status": s.get("status"), "error": s.get("error"), "stop": s.get("stop"),
            "robot_alive": robot.is_alive(), "robot_ticks": robot.ticks, "frames_published": len(robot.pub_t),
            "first_cmd_seen": robot.t_cmd0 is not None, "stdout_tail": out[-1500:]}


# placeholder 1 ns, a clock 10 s ahead (negative age), a clock 1 h behind (age >> 1 s), and a same-host control.
_CASES = {
    "placeholder": (lambda _s: 1, False),
    "ahead_10s": (lambda _s: time.perf_counter_ns() + 10_000_000_000, False),
    "behind_1h": (lambda _s: max(1, time.perf_counter_ns() - 3_600_000_000_000), False),
    "same_host": (lambda _s: 0, True),
}


@pytest.mark.parametrize("case", list(_CASES))
def test_runner_non_same_host_stamp_warns_and_gates_on_ticks(tmp_path, capsys, case):
    stamp_fn, expect_stamp_age = _CASES[case]
    if case == "behind_1h" and time.perf_counter_ns() < 3_600_000_000_000:
        stamp_fn = lambda _s: 1  # noqa: E731  (fresh boot: perf_counter < 1 h; still a non-same-host stamp)
    robot = _stamped_robot(stamp_fn)
    s = _run_wall(tmp_path, robot)
    out = capsys.readouterr().out
    assert "transitions" in s, summary_failure(s, robot, out)
    warned = "is not a same-host perf_counter stamp" in out
    assert warned is (not expect_stamp_age), out[-2000:]
    assert s["state_gate"]["stamp_age"] is expect_stamp_age, s["state_gate"]
    names = [t["transition"] for t in s["transitions"]]
    unexplained = fx.unexplained_state_faults(tmp_path / "steps.jsonl", robot.pub_t)
    # a foreign stamp must neither trip state_stale (seconds of fake age) nor block the policy; item 458: an entry
    # refusal on a robot publish gap (loaded host) is allowed only when the gap explains it and entry follows.
    assert "hold->policy" in names and fx.unexplained_state_transitions(names, unexplained) == [], (names, unexplained)
    # Item 288: a loaded host may stall the fake robot past 30 ms (1/6 concurrent runs got {'state_stale': 2}); such
    # faults are real and stay sub-grace. Every fault step must be explained by a robot publish gap.
    assert set(s["state_gate"]["fault_steps"]) <= {"state_stale"}, s["state_gate"]
    assert unexplained == [], (s["state_gate"], unexplained)


def test_publisher_stall_faults_are_attributed_not_hidden(tmp_path):
    """A 100 ms publisher stall during MOVE_TO_DEFAULT (no trip outside POLICY) yields state_stale steps that the
    attribution explains, so the relaxed assertion above still sees real faults and cannot mask a false trip."""
    stamp = lambda _s: max(1, time.perf_counter_ns() - 3_600_000_000_000)  # noqa: E731
    if time.perf_counter_ns() < 3_600_000_000_000:
        stamp = lambda _s: 1  # noqa: E731
    # runner t 0.25-0.35 s: passive 0.1 s, then MOVE_TO_DEFAULT 0.4 s
    robot = _stamped_robot(stamp, clock_fn=lambda e: None if 0.25 <= e < 0.35 else e)
    s = _run_wall(tmp_path, robot)
    assert "transitions" in s, summary_failure(s, robot)
    names = [t["transition"] for t in s["transitions"]]
    assert "hold->policy" in names and not any("state_" in n for n in names), names
    assert s["state_gate"]["fault_steps"].get("state_stale", 0) >= 3, s["state_gate"]
    assert fx.unexplained_state_faults(tmp_path / "steps.jsonl", robot.pub_t) == [], s["state_gate"]


def test_clock_tick_skips_instead_of_trailing():
    """A fake robot iteration that runs 13 ms late reports the tick of its own clock (item 280)."""
    assert _clock_tick(10.0, 10.0) == 1
    assert _clock_tick(10.0, 10.0019) == 1
    assert _clock_tick(10.0, 10.002) == 2
    assert _clock_tick(10.0, 10.015) == 8  # 13 ms late after tick 2: skips 3..7, no lag vs the wall clock

def test_unexplained_state_transitions_excuses_only_explained_entry_refusal():
    """Item 458: an explained hold->policy refused(state_stale) followed by entry passes; anything else fails."""
    ok = ["passive->move_to_default", "move_to_default->hold", "hold->policy refused(state_stale)", "hold->policy"]
    assert fx.unexplained_state_transitions(ok, []) == []
    # the same refusal with an unexplained fault step, or never followed by entry, fails
    assert fx.unexplained_state_transitions(ok, [123]) == ["hold->policy refused(state_stale)"]
    assert fx.unexplained_state_transitions(ok[:3], []) == ["hold->policy refused(state_stale)"]
    # trips and other faults are never excused
    trip = ok + ["policy->passive(state_stale)"]
    assert fx.unexplained_state_transitions(trip, []) == ["policy->passive(state_stale)"]
    other = ["hold->policy refused(state_tick_regressed)", "hold->policy"]
    assert fx.unexplained_state_transitions(other, []) == ["hold->policy refused(state_tick_regressed)"]
    assert fx.unexplained_state_transitions(["hold->policy"], []) == []
