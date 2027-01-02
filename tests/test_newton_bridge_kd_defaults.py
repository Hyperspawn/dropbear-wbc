"""Item 509: Newton bridge kd defaults match the HAL (CPU fake plant, no GPU).

Before 0176 the bridge applied LowCmd kd > 5 unchanged (\x60--kd-over-field pass\x60) and damped with the plant-side
\x60motors.DEFAULT_KD\x60 (knees 12) whenever it was not following LowCmd. The prototype HAL rejects kd > 5 and damps with the
field kd \x60min(DEFAULT_KD, 5)\x60 = \x60motors.DEFAULT_KD_MOTION_MODE\x60. Now the bridge defaults to reject and derives the
damping-mode plant kd from that field value through \x60plant_kd_from_wire\x60 / kd_side; \x60--legacy-kd-defaults\x60 restores
the old values.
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
import test_bridge_arm_nonce as tb
from dropbear_wbc.sdk import kd_field as K
from dropbear_wbc.sdk import motors
from dropbear_wbc.sdk.transport import LOWCMD, ChannelPublisher, Endpoints
from dropbear_wbc.sdk.types import LowCmd, MotorCmdBlock
from loopback_ports import bound_port

ROOT = Path(__file__).resolve().parents[1]
NAMES = list(motors.MOTOR_NAMES)
N = motors.NUM_MOTORS
LEGACY_DAMPING = np.asarray(motors.DEFAULT_KD, float)
HAL_FIELD = np.asarray(motors.DEFAULT_KD_MOTION_MODE, float)


def hal_damping_plant_kd(side: str, profile: str | None = None) -> np.ndarray:
    gear = K.gear_ratios(NAMES, {"hw_v1": "user_2026_09_25"}.get(profile or ""))
    return K.plant_kd_from_wire(HAL_FIELD, gear, side, over_field="reject")[0]


def run_bridge(tmp_path, monkeypatch, bridge_args, cmds, duration=0.6, gap_s=0.05, allow_decode_drops=False):
    """Real newton_bridge.main() on the CPU fake plant; \x60cmds\x60 = list of (kp, kd) arrays/scalars sent in order.
    Returns (report, [(kp, kd) applied to the plant])."""
    holder, applied = {}, []

    class RecPlant(tb.FakePlant):
        def set_motor_command(self, q, dq, tau, kp, kd, mode):
            applied.append((np.asarray(kp, float).copy(), np.asarray(kd, float).copy()))
            super().set_motor_command(q, dq, tau, kp, kd, mode)

    def make_plant(cfg, log=None):
        holder["plant"] = RecPlant(cfg, log)
        return holder["plant"]

    fake = types.ModuleType("dropbear_wbc.newton_sim.plant")
    fake.DEFAULT_USD = Path("x.usd")
    fake.PlantConfig = lambda **kw: SimpleNamespace(**kw, tick_dt=kw["sim_dt"] * kw["substeps"])
    fake.DropbearNewtonPlant = make_plant
    monkeypatch.setitem(sys.modules, "dropbear_wbc.newton_sim.plant", fake)
    spec = importlib.util.spec_from_file_location("newton_bridge_509", ROOT / "tools" / "newton_bridge.py")
    nb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nb)
    chans = []
    # Item 524: keep the bridge at each scheduled command until that command has crossed the real
    # transport and a following LowState has been published. The command subscriber keeps only the
    # latest frame, so sending the next command after a fixed sleep could overwrite an unread one.
    # Only this bridge module uses simulated time; host scheduling cannot consume its run window
    # or expire its watchdog while the test sender is waiting to run.
    cond = threading.Condition()
    sends = [0] * len(cmds)
    sync = {"index": 0, "ready": -1, "received": -1, "published": -1,
            "abort": False, "finished": False}
    gap_ticks = max(1, int(round(gap_s / 0.002)))

    class SimClock:
        def __getattr__(self, name):
            return getattr(time, name)

        def perf_counter(self):
            plant = holder.get("plant")
            return 1.0 + (float(plant.time_s) if plant is not None else 0.0)

        def perf_counter_ns(self):
            return int(round(self.perf_counter() * 1e9))

    monkeypatch.setattr(nb, "time", SimClock())

    class BridgePublisher(nb.ChannelPublisher):
        def Init(self):  # noqa: N802
            super().Init()
            chans.append(self)

        def Write(self, msg, *args, **kwargs):  # noqa: N802
            result = super().Write(msg, *args, **kwargs)
            with cond:
                if sync["published"] < sync["received"]:
                    sync["published"] = sync["received"]
                    cond.notify_all()
            return result

    class BridgeSubscriber(nb.ChannelSubscriber):
        def Init(self):  # noqa: N802
            super().Init()
            chans.append(self)

        def Read(self, timeout=0.0):  # noqa: N802
            i = sync["index"]
            plant = holder["plant"]
            if i >= len(cmds) or plant.tick < i * gap_ticks:
                # Still perform the read for transport counters and decode-drop injection.
                # A retransmission of an already processed command must not be applied again.
                super().Read(timeout=timeout)
                return None

            deadline = time.monotonic() + 20.0
            with cond:
                sync["ready"] = i
                cond.notify_all()
                while not sync["abort"] and sends[i] == 0:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise AssertionError(f"test sender did not send LowCmd {i + 1}")
                    cond.wait(remaining)
                if sync["abort"]:
                    raise RuntimeError("bridge test aborted")
            while True:
                drops_before = self.crc_errors + self.decode_errors
                msg = super().Read(timeout=timeout)
                drops_changed = self.crc_errors + self.decode_errors > drops_before
                assert not drops_changed or allow_decode_drops, f"bridge could not decode LowCmd {i + 1}"
                dropped = drops_changed
                if msg is not None and msg.tick != i + 1:
                    msg = None
                with cond:
                    if msg is not None or dropped:
                        sync["received"] = i
                        sync["index"] = i + 1
                        cond.notify_all()
                        return msg
                    if sync["abort"]:
                        raise RuntimeError("bridge test aborted")
                    if time.monotonic() >= deadline:
                        raise AssertionError(f"bridge did not receive LowCmd {i + 1}")
                    cond.wait(0.002)  # the frame may still be in flight

    monkeypatch.setattr(nb, "ChannelPublisher", BridgePublisher)
    monkeypatch.setattr(nb, "ChannelSubscriber", BridgeSubscriber)
    monkeypatch.setattr(nb.signal, "signal", lambda *a, **k: None)
    from dropbear_wbc.newton_sim.gpu_lock import GpuLock
    monkeypatch.setattr(nb, "GpuLock", lambda owner: GpuLock(owner, path=tmp_path / "gpu.lock", poll_s=0.01,
                                                             timeout_s=1.0))
    rep = tmp_path / "bridge.json"

    def run():
        try:
            nb.main(["--device", "cpu", "--cmd-port", "0", "--state-port", "0", "--duration", str(duration),
                     "--max-wall-s", "30", "--watchdog-ms", "5000", "--status-every-s", "100", "--report", str(rep),
                     *bridge_args])
        finally:
            with cond:
                sync["finished"] = True
                cond.notify_all()

    bt = threading.Thread(target=run, daemon=True)
    bt.start()
    give_up = time.monotonic() + 20
    while len(chans) < 2:
        assert time.monotonic() < give_up and bt.is_alive(), "bridge never bound"
        time.sleep(0.005)
    sub = next(c for c in chans if isinstance(c, nb.ChannelSubscriber))
    pub = ChannelPublisher(LOWCMD, LowCmd, Endpoints(cmd_port=bound_port(sub), state_port=1), role="client")

    def wait_for(key, i, what):
        deadline = time.monotonic() + 20.0
        with cond:
            while sync[key] < i:
                remaining = deadline - time.monotonic()
                assert not sync["finished"], f"bridge finished before {what} LowCmd {i + 1}"
                assert remaining > 0, f"timed out waiting for bridge to {what} LowCmd {i + 1}"
                cond.wait(remaining)

    try:
        pub.Init()
        for i, (kp, kd) in enumerate(cmds):
            wait_for("ready", i, "wait for")
            cmd = LowCmd(tick=i + 1, stamp_ns=nb.time.perf_counter_ns(),
                         motor=MotorCmdBlock.from_arrays(N, q=0.1, kp=kp, kd=kd))
            deadline = time.monotonic() + 20.0
            while True:
                with cond:
                    if sync["received"] >= i:
                        break
                    assert not sync["finished"], f"bridge finished before receiving LowCmd {i + 1}"
                    assert time.monotonic() < deadline, f"bridge did not receive LowCmd {i + 1}"
                    # PUB/SUB slow joiner and conflated transport: retry until this exact command is read.
                    # Serialize with the bridge's receipt so a retry cannot overlap the next command.
                    if any(not np.isfinite(getattr(cmd.motor, f)).all() for f in ("q", "dq", "tau", "kp", "kd")):
                        # Item 541: ChannelPublisher replaces non-finite commands. Send raw bytes here, as an older or
                        # non-conforming client would, to keep testing the robot side's own rejection.
                        pub._pub.publish(cmd.to_bytes())
                    else:
                        pub.Write(cmd)
                    sends[i] += 1
                    cond.notify_all()
                    retry = min(deadline, time.monotonic() + 0.05)
                    while sync["received"] < i and not sync["finished"]:
                        remaining = retry - time.monotonic()
                        if remaining <= 0:
                            break
                        cond.wait(remaining)
            wait_for("published", i, "publish after")
        bt.join(timeout=40)
    finally:
        if bt.is_alive():
            with cond:
                sync["abort"] = True
                cond.notify_all()
        pub.Close()
    assert not bt.is_alive(), "bridge did not finish"
    return json.loads(rep.read_text(encoding="utf-8")), applied


def applied_for(applied, kp_value):
    return [kd for kp, kd in applied if np.isclose(kp.max(), kp_value)]


GOOD = np.asarray(motors.DEFAULT_KD_MOTION_MODE, float)
OVER = np.asarray(motors.DEFAULT_KD, float)  # knees 12 > 5 (legacy plant kd on the wire)


# ------------------------------------------------------------------ defaults

def test_defaults_are_reject_and_hal_damping_field_kd(tmp_path, monkeypatch):
    b, applied = run_bridge(tmp_path, monkeypatch, ["--no-wait-for-cmd"], [])
    assert b["status"] == "executed", b.get("error")
    assert b["lowcmd_kd"]["over_field_policy"] == "reject" and b["lowcmd_kd"]["legacy_kd_defaults"] is False
    np.testing.assert_array_equal(b["damping_kd"]["plant_kd"], hal_damping_plant_kd("output"))
    np.testing.assert_array_equal(b["damping_kd"]["hal_field_kd"], HAL_FIELD)
    assert b["damping_kd"]["plant_kd"][3] == 5.0 and LEGACY_DAMPING[3] == 12.0
    np.testing.assert_array_equal(applied[0][1], hal_damping_plant_kd("output"))  # initial damping command


@pytest.mark.parametrize("profile,side", [(None, "motor"), ("hw_v1", "motor"), ("hw_v1", None)])
def test_damping_kd_converted_by_kd_side(tmp_path, monkeypatch, profile, side):
    args = ["--no-wait-for-cmd"] + (["--kd-side", side] if side else []) + (["--motor-profile", profile] if profile else [])
    b, applied = run_bridge(tmp_path, monkeypatch, args, [])
    assert b["status"] == "executed", b.get("error")
    want_side = b["lowcmd_kd"]["kd_side"]
    want = hal_damping_plant_kd(want_side, profile)
    np.testing.assert_allclose(b["damping_kd"]["plant_kd"], want)
    if want_side == "motor":
        d = dict(zip(NAMES, b["damping_kd"]["plant_kd"]))
        assert d["LL_knee_actuator_joint"] == 150.0 and d["LL_hip_joint"] == 175.0


def test_default_reject_drops_kd_over_field_and_counts(tmp_path, monkeypatch):
    # good (kp 40) -> over-field (kp 60, knees 12) -> good (kp 50)
    b, applied = run_bridge(tmp_path, monkeypatch, [], [(40.0, GOOD), (60.0, OVER), (50.0, GOOD)], duration=0.8)
    assert b["status"] == "executed", b.get("error")
    assert b["lowcmd_kd"]["over_field_policy"] == "reject"
    assert b["lowcmd_kd"]["rejected_cmds"] >= 1 and b["lowcmd_kd"]["over_field_cmds"] == b["lowcmd_kd"]["rejected_cmds"]
    assert not applied_for(applied, 60.0), "kd > 5 LowCmd reached the plant under the default reject"
    assert applied_for(applied, 40.0) and applied_for(applied, 50.0)
    np.testing.assert_array_equal(applied_for(applied, 40.0)[-1], GOOD)


def test_pass_and_clamp_opt_in(tmp_path, monkeypatch):
    b, applied = run_bridge(tmp_path, monkeypatch, ["--kd-over-field", "pass"], [(60.0, OVER)], duration=0.6)
    assert b["lowcmd_kd"]["over_field_policy"] == "pass" and b["lowcmd_kd"]["rejected_cmds"] == 0
    assert b["lowcmd_kd"]["over_field_cmds"] >= 1
    got = applied_for(applied, 60.0)
    assert got
    np.testing.assert_array_equal(got[-1], OVER)

    b, applied = run_bridge(tmp_path / "c", monkeypatch, ["--kd-over-field", "clamp"], [(60.0, OVER)], duration=0.6)
    assert b["lowcmd_kd"]["over_field_policy"] == "clamp" and b["lowcmd_kd"]["rejected_cmds"] == 0
    got = applied_for(applied, 60.0)
    assert got
    np.testing.assert_array_equal(got[-1], HAL_FIELD)


def test_legacy_flag_reproduces_pre_0176_defaults(tmp_path, monkeypatch):
    b, applied = run_bridge(tmp_path, monkeypatch, ["--legacy-kd-defaults", "--no-wait-for-cmd"], [(60.0, OVER)],
                            duration=0.8)
    assert b["status"] == "executed", b.get("error")
    assert b["lowcmd_kd"]["over_field_policy"] == "pass" and b["lowcmd_kd"]["legacy_kd_defaults"] is True
    assert b["lowcmd_kd"]["rejected_cmds"] == 0
    np.testing.assert_array_equal(b["damping_kd"]["plant_kd"], LEGACY_DAMPING)
    np.testing.assert_array_equal(applied[0][1], LEGACY_DAMPING)
    got = applied_for(applied, 60.0)
    assert got
    np.testing.assert_array_equal(got[-1], OVER)


def test_explicit_flags_win_over_legacy(tmp_path, monkeypatch):
    b, _ = run_bridge(tmp_path, monkeypatch, ["--legacy-kd-defaults", "--kd-over-field", "reject", "--damping-kd", "3",
                                              "--no-wait-for-cmd"], [])
    assert b["lowcmd_kd"]["over_field_policy"] == "reject"
    np.testing.assert_array_equal(b["damping_kd"]["plant_kd"], np.full(N, 3.0))


def test_damping_after_watchdog_uses_hal_kd(tmp_path, monkeypatch):
    b, applied = run_bridge(tmp_path, monkeypatch, ["--watchdog-ms", "150"], [(40.0, GOOD)], duration=0.9)
    assert b["status"] == "executed", b.get("error")
    assert b["watchdog_events"], "watchdog did not fire"
    kp, kd = applied[-1]
    assert kp.max() == 0.0
    np.testing.assert_array_equal(kd, hal_damping_plant_kd("output"))


def test_rejected_stream_does_not_feed_watchdog(tmp_path, monkeypatch):
    # Item 515: good (kp 40) -> 10 kd > 5 commands every 50 ms (0.5 s, > 150 ms watchdog) -> good (kp 50).
    # The HAL stores cmd_rx_ns only for accepted commands, so the bridge must trip into damping mid-stream and
    # recover on the next accepted command.
    cmds = [(40.0, GOOD)] + [(60.0, OVER)] * 10 + [(50.0, GOOD)]
    b, applied = run_bridge(tmp_path, monkeypatch, ["--watchdog-ms", "150"], cmds, duration=1.6)
    assert b["status"] == "executed", b.get("error")
    assert b["lowcmd_kd"]["rejected_cmds"] >= 1
    assert not applied_for(applied, 60.0)
    recovered = [e for e in b["watchdog_events"] if e.get("recovered_tick") is not None]
    assert recovered, f"rejected stream kept the watchdog fed: {b['watchdog_events']}"
    kps = [float(kp.max()) for kp, _ in applied]
    i40 = max(i for i, k in enumerate(kps) if np.isclose(k, 40.0))
    i50 = min(i for i, k in enumerate(kps) if np.isclose(k, 50.0))
    damp = [i for i in range(i40 + 1, i50) if kps[i] == 0.0]
    assert damp, "no damping command between the last accepted and the recovering LowCmd"
    np.testing.assert_array_equal(applied[damp[0]][1], hal_damping_plant_kd("output"))
