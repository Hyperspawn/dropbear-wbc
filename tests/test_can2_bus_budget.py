"""Tests for item 506: per-bus CAN round wire-time guard, can2 bus budget, subsumption, and 4-bus split."""
from __future__ import annotations

import pytest

import sdk_test_paths  # noqa: F401
from dropbear_wbc.sdk import (
    BusTimingSpec,
    DEFAULT_CAN_LOAD_CEILING_PCT,
    HalPhaseLockScheduler,
    HalTimingConfig,
    MultiBusHalScheduler,
    NUM_MOTORS,
    SPLIT_ARM_BUS_MAP,
    build_bus_timing_specs,
    can_round_duration_us,
)
from dropbear_wbc.sdk.hal_timing import simulate_can2_budget_options
from dropbear_wbc.sdk.slow_status import DEFAULT_BUS_MAP, DEFAULT_L2_BUSES, refresh_budget


def test_split_arm_bus_map_covers_all_22_motors_disjointly():
    assert set(SPLIT_ARM_BUS_MAP.keys()) == {"can0", "can1", "can2", "can3"}
    assert len(SPLIT_ARM_BUS_MAP["can0"]) == 6
    assert len(SPLIT_ARM_BUS_MAP["can1"]) == 6
    assert len(SPLIT_ARM_BUS_MAP["can2"]) == 5
    assert len(SPLIT_ARM_BUS_MAP["can3"]) == 5
    slots = [s for entries in SPLIT_ARM_BUS_MAP.values() for s, _ in entries]
    assert sorted(slots) == list(range(NUM_MOTORS))
    # Same slot->motor_id mapping as DEFAULT_BUS_MAP
    default_map = {s: mid for entries in DEFAULT_BUS_MAP.values() for s, mid in entries}
    split_map = {s: mid for entries in SPLIT_ARM_BUS_MAP.values() for s, mid in entries}
    assert split_map == default_map


def test_can_round_duration_us_exact_and_exposes_can2_legacy_overlap():
    # 1 Mbit/s, 135 bit worst-case stuffed (111 bit nominal)
    assert can_round_duration_us(6, slow_status=False, l2_hb=False, worst_case=True) == 1620
    assert can_round_duration_us(6, slow_status=True, l2_hb=True, worst_case=True) == 2025
    assert can_round_duration_us(10, slow_status=False, l2_hb=False, worst_case=True) == 2700
    assert can_round_duration_us(10, slow_status=True, l2_hb=False, worst_case=True) == 2970
    assert can_round_duration_us(10, slow_status=True, l2_hb=False, worst_case=False) == 2442
    assert can_round_duration_us(5, slow_status=True, l2_hb=False, worst_case=True) == 1620
    # Legacy single-bus min_tx_gap_us=1500 is shorter than a 10-motor arm round
    assert HalTimingConfig().min_tx_gap_us < can_round_duration_us(10, slow_status=True, l2_hb=False)
    with pytest.raises(ValueError):
        can_round_duration_us(-1)
    with pytest.raises(ValueError):
        can_round_duration_us(6, bitrate_bps=0)


def test_build_bus_timing_specs_3bus_auto_keeps_can2_below_ceiling():
    specs = build_bus_timing_specs(DEFAULT_BUS_MAP, DEFAULT_L2_BUSES, immediate_tx_policy="auto")
    assert set(specs.keys()) == {"can0", "can1", "can2"}
    for leg in ("can0", "can1"):
        s = specs[leg]
        assert isinstance(s, BusTimingSpec)
        assert s.config.immediate_lowcmd_tx is True
        assert s.wire_safe is True
        assert s.config.min_tx_gap_us == 2125
        assert s.config.phase_lead_us == 1770
        assert pytest.approx(s.worst_load_pct, abs=0.05) == 48.735
        assert s.within_ceiling is True

    arm = specs["can2"]
    assert arm.config.immediate_lowcmd_tx is False
    assert arm.wire_safe is True
    assert arm.config.min_tx_gap_us == 3070
    assert arm.config.phase_lead_us == 2850
    assert pytest.approx(arm.worst_load_pct, abs=0.05) == 59.40
    assert arm.within_ceiling is True


def test_build_bus_timing_specs_3bus_all_flags_can2_ceiling_breach():
    specs = build_bus_timing_specs(DEFAULT_BUS_MAP, DEFAULT_L2_BUSES, immediate_tx_policy="all")
    assert specs["can2"].config.immediate_lowcmd_tx is True
    assert pytest.approx(specs["can2"].worst_load_pct, abs=0.05) == 72.90
    assert specs["can2"].within_ceiling is False
    sched = MultiBusHalScheduler(specs)
    with pytest.raises(ValueError, match="can2"):
        sched.validate_bus_loads(DEFAULT_CAN_LOAD_CEILING_PCT)


def test_build_bus_timing_specs_3bus_subsume_stays_under_ceiling():
    specs = build_bus_timing_specs(
        DEFAULT_BUS_MAP, DEFAULT_L2_BUSES, immediate_tx_policy="all", subsume_next_periodic=True
    )
    arm = specs["can2"]
    assert arm.config.immediate_lowcmd_tx is True
    assert arm.config.subsume_next_periodic is True
    assert pytest.approx(arm.worst_load_pct, abs=0.05) == 59.40
    assert arm.within_ceiling is True
    # Scheduler load helper reflects 0 extra rounds when subsuming
    s = HalPhaseLockScheduler(arm.config)
    assert pytest.approx(s.can_load_fraction(motors_per_bus=10) * 100.0, abs=0.05) == 54.00
    MultiBusHalScheduler(specs).validate_bus_loads()


def test_build_bus_timing_specs_4bus_split_allows_all_immediate_and_halves_arm_refresh():
    specs = build_bus_timing_specs(SPLIT_ARM_BUS_MAP, DEFAULT_L2_BUSES, immediate_tx_policy="auto")
    assert set(specs.keys()) == {"can0", "can1", "can2", "can3"}
    for bus, spec in specs.items():
        assert spec.config.immediate_lowcmd_tx is True
        assert spec.within_ceiling is True
        assert spec.wire_safe is True
    for arm_bus in ("can2", "can3"):
        assert pytest.approx(specs[arm_bus].worst_load_pct, abs=0.05) == 39.15
        assert specs[arm_bus].round_duration_us == 1620
    MultiBusHalScheduler(specs).validate_bus_loads()
    # Slow-status refresh halves on 5-motor arm buses vs 10-motor can2
    rb3 = refresh_budget(len(DEFAULT_BUS_MAP["can2"]))
    rb4 = refresh_budget(len(SPLIT_ARM_BUS_MAP["can2"]))
    assert rb4["temp_period_ms"] == rb3["temp_period_ms"] / 2
    assert rb4["timeout_ms"] == rb3["timeout_ms"] / 2


def test_subsume_next_periodic_caps_total_rounds_at_hal_hz():
    cfg = HalTimingConfig(
        phase_lead_us=2850, min_tx_gap_us=3070, immediate_lowcmd_tx=True, subsume_next_periodic=True
    )
    sched = HalPhaseLockScheduler(cfg, start_ns=0)
    rounds = 0
    t_pol0 = 40_000_000
    for k in range(100):  # 2.0 s at 50 Hz
        t_pol = t_pol0 + k * cfg.policy_period_ns
        while sched.next_round_ns <= t_pol:
            sched.record_can_tx(sched.next_round_ns, is_periodic=True)
            rounds += 1
        sched.update_policy_phase(t_pol)
        plan = sched.plan_lowcmd_tx(t_pol + 1_000_000)
        sched.record_can_tx(plan.dispatch_ns, is_periodic=False)
        rounds += 1
    # 2.04 s at 200 Hz = 408 rounds; subsumption must keep rate <= 202 Hz (no +50 Hz bump)
    avg_hz = rounds / 2.04
    assert avg_hz <= 202.0
    assert sched.subsumed_periodic_count >= 95


def test_multibus_scheduler_locks_all_buses_and_dispatches_per_bus():
    specs = build_bus_timing_specs(DEFAULT_BUS_MAP, immediate_tx_policy="auto")
    mb = MultiBusHalScheduler(specs, start_ns=1_700_000)
    mb.validate_bus_loads()
    pol_period = 20_000_000
    for k in range(30):
        t_pol = (k + 1) * pol_period
        for bus, s in mb.schedulers.items():
            while s.next_round_ns < t_pol:
                mb.record_can_tx(bus, s.next_round_ns, is_periodic=True)
        mb.update_policy_phase(t_pol)
        plans = mb.plan_lowcmd_tx(t_pol + 1_000_000)
        assert plans["can0"].immediate is True
        assert plans["can1"].immediate is True
        assert plans["can2"].immediate is False
    assert mb.all_locked() is True


def test_simulate_can2_budget_options_invariants():
    res = simulate_can2_budget_options(n_sessions=20, duration_s=2.0, seed=7)
    # Baseline breaches 70% ceiling AND suffers wire overlaps on can2
    b_arm = res["baseline_3bus_imm"]["arm"]
    assert b_arm["bound_worst_load_pct"] > 70.0
    assert b_arm["sim_worst_load_pct"] > 70.0
    assert b_arm["wire_overlaps"] > 0
    # All three remediations have 0 wire overlaps and stay strictly <= 70%
    for key in ("grid_3bus_no_arm_imm", "subsume_3bus_arm_imm", "split_4bus_all_imm"):
        for role in ("arm", "leg"):
            m = res[key][role]
            assert m["wire_overlaps"] == 0, f"{key}/{role} had wire overlaps"
            assert m["bound_worst_load_pct"] <= 70.0
            assert m["sim_worst_load_pct"] <= 70.0
            assert m["inter_round_gap_ms"]["max"] < 15.0  # L3 reply age budget
    # Grid-aligned can2 has 0 extra rounds (~200 Hz); subsuming can2 also stays <= 202 Hz
    assert res["grid_3bus_no_arm_imm"]["arm"]["avg_rounds_per_s"] <= 201.0
    assert res["subsume_3bus_arm_imm"]["arm"]["avg_rounds_per_s"] <= 202.0
    # 4-bus split has lowest arm bus load and lowest arm action delay
    assert res["split_4bus_all_imm"]["arm"]["bound_worst_load_pct"] < 40.0
    assert res["split_4bus_all_imm"]["arm"]["action_delay_ms"]["p99"] < res["grid_3bus_no_arm_imm"]["arm"]["action_delay_ms"]["p99"]
