"""Item 518: the Newton bridge rejects a LowCmd whole where the HAL on_lowcmd does (notes/46 hal.py:166-168):
wrong-size / non-finite q, dq, tau, kp, kd; kp < 0; kp > motion-mode field max 500; kd < 0. A rejected command is
counted per reason, never reaches the plant and does not feed the comm watchdog."""
from __future__ import annotations

import numpy as np
import pytest

import sdk_test_paths  # noqa: F401
import test_newton_bridge_kd_defaults as kdt

N, GOOD = kdt.N, kdt.GOOD
NEG_KD = GOOD.copy()
NEG_KD[0] = -0.1


def test_kp_over_field_rejected_by_default(tmp_path, monkeypatch):
    b, applied = kdt.run_bridge(tmp_path, monkeypatch, [], [(40.0, GOOD)] + [(600.0, GOOD)] * 3 + [(50.0, GOOD)])
    assert b["status"] == "executed", b.get("error")
    assert b["lowcmd_kd"]["invalid_reasons"].get("kp > field max", 0) >= 1
    assert b["lowcmd_kd"]["invalid_cmds"] <= b["lowcmd_kd"]["rejected_cmds"]
    assert not kdt.applied_for(applied, 600.0)
    assert kdt.applied_for(applied, 50.0)


def test_kp_over_field_passes_in_pass_mode(tmp_path, monkeypatch):
    b, applied = kdt.run_bridge(tmp_path, monkeypatch, ["--kd-over-field", "pass"], [(40.0, GOOD), (600.0, GOOD)])
    assert b["status"] == "executed", b.get("error")
    assert b["lowcmd_kd"]["invalid_cmds"] == 0
    assert kdt.applied_for(applied, 600.0)


@pytest.mark.parametrize("policy", [[], ["--kd-over-field", "pass"], ["--kd-over-field", "clamp"]])
@pytest.mark.parametrize("kp,kd,reason", [
    (np.full(N, np.nan), GOOD, "kp non-finite"),
    (-1.0, GOOD, "kp < 0"),
    (45.0, NEG_KD, "kd < 0"),
])
def test_malformed_lowcmd_rejected_in_every_policy(tmp_path, monkeypatch, policy, kp, kd, reason):
    b, applied = kdt.run_bridge(tmp_path, monkeypatch, policy, [(40.0, GOOD), (kp, kd), (kp, kd), (50.0, GOOD)])
    assert b["status"] == "executed", b.get("error")
    assert b["lowcmd_kd"]["invalid_reasons"].get(reason, 0) >= 1, b["lowcmd_kd"]
    for kp_a, kd_a in applied:
        assert np.all(np.isfinite(kp_a)) and np.all(kp_a >= 0.0) and np.all(np.isfinite(kd_a)) and np.all(kd_a >= 0.0)
        assert not np.isclose(kp_a.max(), 45.0)


def test_invalid_stream_does_not_feed_watchdog(tmp_path, monkeypatch):
    cmds = [(40.0, GOOD)] + [(600.0, GOOD)] * 10 + [(50.0, GOOD)]
    b, applied = kdt.run_bridge(tmp_path, monkeypatch, ["--watchdog-ms", "150"], cmds, duration=1.6)
    assert b["status"] == "executed", b.get("error")
    assert b["lowcmd_kd"]["invalid_cmds"] >= 1
    recovered = [e for e in b["watchdog_events"] if e.get("recovered_tick") is not None]
    assert recovered, f"invalid stream kept the watchdog fed: {b['watchdog_events']}"
    kps = [float(kp.max()) for kp, _ in applied]
    i40 = max(i for i, k in enumerate(kps) if np.isclose(k, 40.0))
    i50 = min(i for i, k in enumerate(kps) if np.isclose(k, 50.0))
    assert any(kps[i] == 0.0 for i in range(i40 + 1, i50)), "no damping between the last accepted and recovering cmd"
