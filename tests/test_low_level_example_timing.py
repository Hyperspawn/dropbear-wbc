"""Item 534: the low-level example skips missed grid slots instead of bursting, and its trajectory follows the grid.
Also locks the HAL periodic-TX behaviour after a late round (the next deadline is never in the past)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

import sdk_test_paths  # noqa: F401
from dropbear_wbc.sdk.hal_timing import HalPhaseLockScheduler, HalTimingConfig, MultiBusHalScheduler
from dropbear_wbc.sdk.types import LowState, MotorStateBlock

ROOT = Path(__file__).resolve().parents[1]
P = 0.002


def _load():
    spec = importlib.util.spec_from_file_location("ll_example_534", ROOT / "scripts/examples/dropbear_low_level_example.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ex = _load()


class Clock:
    def __init__(self):
        self.t = 100.0
        self.sleeps: list[float] = []

    def perf_counter(self):
        return self.t

    def sleep(self, seconds):
        assert seconds >= 0.0
        self.sleeps.append(seconds)
        self.t += seconds

    def __getattr__(self, name):
        import time
        return getattr(time, name)


def run(monkeypatch, stalls=None, duration=0.2, compute=0.0, fresh=True, state_timeout=0.5):
    """Run Start() on a fake clock. stalls maps a 1-based write number to the seconds that write takes."""
    stalls = stalls or {}
    clock = Clock()
    monkeypatch.setattr(ex, "time", clock)
    default = np.asarray(ex.motors.DEFAULT_POS, dtype=float).copy()
    c = ex.Custom(duration, state_timeout_s=state_timeout, default_pose=default)
    q0 = default + 0.5
    st = LowState(tick=7, stamp_ns=0)
    st.motor = MotorStateBlock.zeros(ex.NUM_MOTOR)
    st.motor.q[:] = np.asarray(q0, np.float32)
    c.LowStateHandler(st)
    log = []

    class Pub:
        def Write(self, cmd):
            log.append({"wall": round(clock.t - 100.0, 9), "traj": c.time_, "q": float(cmd.motor.q[3]),
                        "wrist": float(cmd.motor.q[ex.DropbearJointIndex.LeftWristRoll])})
            n = len(log)
            clock.t += compute + stalls.get(n, 0.0)
            if fresh:
                c.last_rx = clock.t

    c.lowcmd_publisher_ = Pub()
    error = None
    try:
        c.Start()
    except ex.StateLost as exc:
        error = exc
    return c, log, clock, error


def expected_skips(stall_periods):
    # A stall of S periods during a write makes the next write (S - 1) periods late.
    late = stall_periods - 1.0
    return int(np.floor(late)) if late >= 1.0 else 0


def test_nominal_run_writes_every_grid_slot(monkeypatch):
    c, log, clock, error = run(monkeypatch)
    assert error is None
    np.testing.assert_allclose([r["wall"] for r in log], np.arange(len(log)) * P, atol=1e-9)
    np.testing.assert_allclose([r["traj"] for r in log], (np.arange(len(log)) + 1) * P, atol=1e-9)
    assert len(log) == 100
    assert c.skipped_slots == 0
    assert clock.t - 100.0 == pytest.approx(len(log) * P)


@pytest.mark.parametrize("duration", [0.0, -1.0])
def test_nonpositive_duration_writes_nothing(monkeypatch, duration):
    c, log, clock, error = run(monkeypatch, duration=duration)
    assert error is None and log == [] and clock.sleeps == [] and c.skipped_slots == 0


@pytest.mark.parametrize("stall", [0.5, 0.99, 1.5, 1.99, 2.5, 3.5, 5.5, 10.5, 100.5])
def test_stall_skips_missed_slots_and_keeps_trajectory_on_grid(monkeypatch, stall):
    at = 10
    c, log, clock, error = run(monkeypatch, stalls={at: stall * P}, duration=0.5)
    assert error is None
    skipped = expected_skips(stall)
    assert c.skipped_slots == skipped

    wall = np.array([r["wall"] for r in log])
    traj = np.array([r["traj"] for r in log])
    assert np.all(np.diff(wall) > 0.0), "no two commands are written back-to-back"

    # The first command after the stall waits for its slot if the stall ended early; otherwise it runs immediately.
    end = (at - 1 + max(stall, 1.0)) * P
    slot = int(np.floor(end / P + 1e-7))
    assert wall[at] == pytest.approx(end, abs=1e-9)
    assert traj[at] == pytest.approx((slot + 1) * P, abs=1e-9)

    # Later commands return to the original grid.
    later = log[at + 1:]
    for r in later:
        assert r["wall"] / P == pytest.approx(round(r["wall"] / P), abs=1e-6)
        assert r["traj"] - r["wall"] == pytest.approx(P, abs=1e-9)

    # Commands before the stall are unchanged; the last command and the end stay within the run duration.
    nominal = log[:at]
    assert [r["traj"] for r in nominal] == pytest.approx([(k + 1) * P for k in range(at)])
    assert clock.t - 100.0 == pytest.approx(0.5, abs=1e-9)
    assert len(log) + skipped == pytest.approx((clock.t - 100.0) / P, abs=1e-6)

    # Stage 1 target corresponds to the reported trajectory time.
    for r in log:
        want = ex.motors.DEFAULT_POS[3] + 0.5 - 0.5 * r["traj"] / 3.0
        assert r["q"] == pytest.approx(want, abs=1e-5)


def test_repeated_stalls_do_not_drift(monkeypatch):
    c, log, clock, error = run(monkeypatch, stalls={5: 3.5 * P, 20: 2.5 * P, 40: 10.5 * P}, duration=0.2)
    assert error is None
    assert c.skipped_slots == 2 + 1 + 9
    for r in log:
        error_s = (r["traj"] - P) - r["wall"]
        assert -P < error_s <= 1e-9


def test_stall_across_stage_transition_uses_grid_time(monkeypatch):
    # Write 1498 starts at slot 1497 (grid trajectory time 2.996 s); skip slots into stage 2.
    c, log, clock, error = run(monkeypatch, stalls={1498: 10.5 * P}, duration=3.03)
    assert error is None and c.skipped_slots == 9
    after = log[1498]
    assert after["traj"] == pytest.approx(3.016, abs=1e-9)
    assert after["traj"] >= c.duration_
    wrist = ex.DropbearJointIndex.LeftWristRoll
    want = c.default[wrist] + np.deg2rad(30.0) * np.sin(2.0 * np.pi * 0.5 * (after["traj"] - c.duration_))
    assert after["wrist"] == pytest.approx(want, abs=1e-5)


def test_stall_past_the_end_writes_no_further_command(monkeypatch):
    c, log, clock, error = run(monkeypatch, stalls={95: 10.5 * P}, duration=0.2)
    assert error is None
    assert len(log) == 95
    assert c.skipped_slots == 9


def test_constant_compute_overrun_does_not_burst(monkeypatch):
    # Every write takes 2.5 periods: the loop writes once, then skips two slots each time.
    c, log, clock, error = run(monkeypatch, compute=2.5 * P, duration=0.1)
    assert error is None
    wall = np.array([r["wall"] for r in log])
    assert np.all(np.diff(wall) >= 2.0 * P - 1e-9)
    for r in log:
        assert -P < (r["traj"] - P) - r["wall"] <= 1e-9


def test_stale_state_after_stall_still_aborts(monkeypatch):
    c, log, clock, error = run(monkeypatch, stalls={10: 0.6}, duration=1.0, fresh=False, state_timeout=0.5)
    assert error is not None and "old" in str(error)
    assert len(log) == 10


@pytest.mark.parametrize("duration,expected", [
    (0.001, 1), (0.002, 1), (0.003, 2), (0.2, 100), (1.0, 500),
    (3.0, 1500), (3.001, 1501), (3.1, 1550), (8.0, 4000),
])
def test_duration_ends_on_exact_grid_slot(monkeypatch, duration, expected):
    c, log, clock, error = run(monkeypatch, duration=duration)
    assert error is None
    assert len(log) == expected
    assert c.skipped_slots == 0
    assert [r["traj"] for r in log] == [(k + 1) * P for k in range(expected)]
    grid = np.array([(k + 1) * P for k in range(expected)])
    assert np.all(grid[:-1] < duration)
    assert grid[-1] >= duration
    assert c.time_ == expected * P
    assert clock.t - 100.0 == pytest.approx(expected * P, abs=1e-8)
    assert log[-1]["wall"] < duration


def test_stage_transition_occurs_at_three_second_grid_slot(monkeypatch):
    c, log, clock, error = run(monkeypatch, duration=3.004)
    assert error is None and len(log) == 1502
    assert log[1498]["traj"] == 1499 * P
    assert log[1499]["traj"] == 3.0
    assert len(c.errors) == 3  # grid times 3.000, 3.002 and 3.004 are in stage 2
    wrist = ex.DropbearJointIndex.LeftWristRoll
    assert log[1499]["wrist"] == pytest.approx(c.default[wrist], abs=1e-6)


@pytest.mark.parametrize("duration", [3.0, 3.1, 8.0])
def test_repeated_stalls_keep_exact_duration_and_grid(monkeypatch, duration):
    c, log, clock, error = run(monkeypatch, stalls={100: 3.5 * P, 700: 2.5 * P, 1100: 5.5 * P},
                               duration=duration)
    expected = int(round(duration / P))
    assert error is None
    assert c.skipped_slots == 2 + 1 + 4
    assert len(log) + c.skipped_slots == expected
    assert c.time_ == expected * P
    assert clock.t - 100.0 == pytest.approx(duration, abs=1e-8)
    wall = np.array([r["wall"] for r in log])
    traj = np.array([r["traj"] for r in log])
    assert np.all(np.diff(wall) > 0.0)
    assert np.all(np.diff(traj) > 0.0)
    slots = np.rint(traj / P).astype(int)
    assert [r["traj"] for r in log] == [int(k) * P for k in slots]
    assert slots[-1] == expected
    # Each immediate command after a stall is less than one period late; later commands return to the grid.
    assert np.all((traj - P) - wall <= 1e-8)
    assert np.all((traj - P) - wall > -P)
    for i in (101, 701, 1101):
        assert log[i]["traj"] - log[i]["wall"] == pytest.approx(P, abs=1e-8)


@pytest.mark.parametrize("stall,written,skipped", [
    (2.0, 1499, 1),   # resumes in the last slot, 1499
    (3.0, 1498, 2),   # resumes exactly at the end, slot 1500
    (10.5, 1498, 9),  # resumes past the end
])
def test_stall_at_exact_end_boundary(monkeypatch, stall, written, skipped):
    c, log, clock, error = run(monkeypatch, stalls={1498: stall * P}, duration=3.0)
    assert error is None
    assert len(log) == written
    assert c.skipped_slots == skipped


def test_direct_write_still_advances_one_period(monkeypatch):
    c, log, clock, error = run(monkeypatch, duration=0.002)
    assert error is None and len(log) == 1
    before = c.time_
    c.LowCmdWrite()
    assert c.time_ == before + P
    assert len(log) == 2


MS = 1_000_000


@pytest.mark.parametrize("late_periods", [0.0, 0.5, 0.9, 1.5, 2.5, 3.5, 5.5, 10.5, 1000.5])
def test_hal_late_periodic_tx_never_leaves_next_deadline_in_past(late_periods):
    cfg = HalTimingConfig()
    period = cfg.hal_period_ns
    guard = cfg.min_tx_gap_us * 1000
    start = 10 * MS
    s = HalPhaseLockScheduler(cfg, start_ns=start)
    tx = start + int(round(late_periods * period))
    nxt = s.record_can_tx(tx, is_periodic=True)
    assert nxt >= tx + guard
    assert nxt == max(start + period, tx + guard)

    # Following on-time rounds: only the first can be closer than one period, all later ones are a full period apart.
    times = [tx]
    for _ in range(5):
        times.append(s.next_round_ns)
        s.record_can_tx(s.next_round_ns, is_periodic=True)
    gaps = np.diff(times)
    assert np.all(gaps >= guard)
    assert list(gaps[1:]) == [period] * 4
    if late_periods * period <= period - guard:
        assert nxt == start + period  # small jitter keeps the original grid


@pytest.mark.parametrize("subsume", [False, True])
def test_hal_late_immediate_tx_skips_to_original_grid(subsume):
    cfg = HalTimingConfig(subsume_next_periodic=subsume)
    s = HalPhaseLockScheduler(cfg, start_ns=10 * MS)
    tx = 10 * MS + int(10.5 * cfg.hal_period_ns)
    nxt = s.record_can_tx(tx, is_periodic=False)
    assert nxt >= tx + cfg.min_tx_gap_us * 1000
    assert (nxt - 10 * MS) % cfg.hal_period_ns == 0


def test_hal_late_periodic_tx_shifts_phase_until_pll_relocks():
    """Residual behaviour: a very late periodic TX reschedules one round after the guard and moves the grid phase."""
    cfg = HalTimingConfig()
    period = cfg.hal_period_ns
    s = HalPhaseLockScheduler(cfg, start_ns=10 * MS)
    tx = 10 * MS + 35 * MS // 2  # 3.5 periods late
    assert s.record_can_tx(tx, is_periodic=True) == tx + 1500 * 1000
    assert (s.next_round_ns - 10 * MS) % period == 4 * MS

    updates = 0
    policy_ref = 20 * MS + cfg.phase_lead_us * 1000
    while not s.locked and updates < 30:
        before = s.next_round_ns
        slew = s.update_policy_phase(policy_ref)
        assert abs(slew) <= cfg.max_slew_us * 1000
        updates += 1
        s.record_can_tx(s.next_round_ns, is_periodic=True)
        assert s.next_round_ns > before
    assert s.locked


def test_hal_multibus_late_periodic_tx_keeps_each_bus_guard():
    m = MultiBusHalScheduler(start_ns=10 * MS)
    tx = 10 * MS + 52_500_000
    for bus, sched in m.schedulers.items():
        nxt = m.record_can_tx(bus, tx, is_periodic=True)
        assert nxt >= tx + sched.config.min_tx_gap_us * 1000


@pytest.mark.parametrize("delta_ns", [-100_000, 0, 100_000])
def test_hal_pll_negative_slew_does_not_cause_a_catch_up_burst(delta_ns):
    cfg = HalTimingConfig()
    s = HalPhaseLockScheduler(cfg, start_ns=20 * MS)
    # Desired phase 2 ms before the current one -> negative slew.
    slew = s.update_policy_phase(18 * MS + cfg.phase_lead_us * 1000)
    assert slew < 0
    now = s.next_round_ns + 300_000 + delta_ns
    tx = max(now, s.next_round_ns)
    nxt = s.record_can_tx(tx, is_periodic=True)
    assert nxt >= tx + cfg.min_tx_gap_us * 1000
