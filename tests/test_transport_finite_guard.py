"""Item 541: last-line finite check on published LowCmd; diagnostics for non-finite received LowState."""
from __future__ import annotations

import json
import threading
import time

import msgpack
import numpy as np
import pytest

import sdk_test_paths  # noqa: F401
from dropbear_wbc.sdk import motors
from dropbear_wbc.sdk import transport
from dropbear_wbc.sdk.finite_guard import transport_finite_summary
from dropbear_wbc.sdk.hal_guard import HalLowCmdWatchdog
from dropbear_wbc.sdk.signals import write_damping_burst
from dropbear_wbc.sdk.transport import LOWCMD, LOWSTATE, ChannelPublisher, ChannelSubscriber
from dropbear_wbc.sdk.types import IMUState, LowCmd, LowState, MotorCmdBlock, MotorStateBlock, SimState

CMD_FIELDS = ("q", "dq", "tau", "kp", "kd")
BAD = [float("nan"), float("inf"), float("-inf")]


class Wire:
    def __init__(self, accept=True):
        self.frames = []
        self.accept = accept
        self.sent = 0
        self.dropped = 0

    def publish(self, payload):
        if not self.accept:
            self.dropped += 1
            return False
        self.frames.append(payload)
        self.sent += 1
        return True

    def close(self):
        pass


class Inbox:
    def __init__(self):
        self.frames = []
        self.received = 0
        self.skipped = 0
        self.lock = threading.Lock()

    def recv_latest(self, timeout_ms=0.0):
        with self.lock:
            if self.frames:
                return self.frames.pop(0)
        if timeout_ms:
            time.sleep(min(timeout_ms / 1000.0, 0.005))
        return None

    def push(self, payload):
        with self.lock:
            self.frames.append(payload)
            self.received += 1

    def close(self):
        pass


@pytest.fixture
def pub():
    p = ChannelPublisher(LOWCMD, LowCmd)
    p._pub = Wire()
    yield p
    p.Close()


@pytest.fixture
def sub():
    s = ChannelSubscriber(LOWSTATE, LowState)
    s._sub = Inbox()
    yield s
    s.Close()


def active(tick=5, neck=False):
    return LowCmd(
        tick=tick, stamp_ns=123,
        motor=MotorCmdBlock.from_arrays(motors.NUM_MOTORS, q=0.2, dq=0.1, tau=0.5, kp=40.0, kd=2.0),
        neck=MotorCmdBlock.from_arrays(motors.NUM_NECK, q=0.01, kp=10.0, kd=1.0) if neck else None,
    )


def assert_damping(got, original):
    m = got.motor
    for f in CMD_FIELDS:
        assert np.isfinite(getattr(m, f)).all(), f
    np.testing.assert_array_equal(m.dq, 0.0)
    np.testing.assert_array_equal(m.tau, 0.0)
    np.testing.assert_array_equal(m.kp, 0.0)
    np.testing.assert_array_equal(m.kd, np.asarray(motors.DEFAULT_KD_MOTION_MODE, np.float32))
    assert np.all((m.kd >= 0.0) & (m.kd <= 5.0))
    np.testing.assert_array_equal(m.q, np.where(np.isfinite(original.motor.q), original.motor.q, 0.0))
    assert got.tick == original.tick and got.stamp_ns == original.stamp_ns
    assert got.neck is None  # null neck keeps the robot side's current neck targets
    assert got.crc == got.compute_crc()


@pytest.mark.parametrize("bad", BAD, ids=["nan", "inf", "-inf"])
@pytest.mark.parametrize("block", ["motor", "neck"])
@pytest.mark.parametrize("field", CMD_FIELDS)
def test_nonfinite_field_replaces_whole_frame(pub, capsys, field, block, bad):
    cmd = active(neck=True)
    getattr(getattr(cmd, block), field)[-1] = bad
    before = cmd.to_bytes()
    assert pub.Write(cmd) is True
    assert len(pub._pub.frames) == 1
    got = LowCmd.from_bytes(pub._pub.frames[0])
    assert_damping(got, cmd)
    assert cmd.to_bytes() == before  # caller's command, including the bad value, is unchanged
    assert pub.stats == {"sent": 1, "dropped": 0, "nonfinite_commands": 1}
    assert pub.nonfinite_diagnostics() == {
        "fields": {f"{block}.{field}": 1},
        "last": {"tick": 5, "fields": [f"{block}.{field}"]},
    }
    assert f"{block}.{field}" in capsys.readouterr().err
    wd = HalLowCmdWatchdog()
    assert not wd.on_lowcmd(got, 1000)
    assert wd.trip_reason == "non_finite_lowcmd"


@pytest.mark.parametrize("neck", [False, True])
def test_finite_command_is_byte_identical_and_stays_damped_after_fault(pub, neck):
    bad = active(neck=neck)
    bad.motor.tau[0] = np.nan
    pub.Write(bad)
    good = active(tick=6, neck=neck)
    expected = LowCmd.from_bytes(good.to_bytes()).to_bytes()
    assert pub.Write(good)
    assert_damping(LowCmd.from_bytes(pub._pub.frames[-1]), good)
    fresh = ChannelPublisher(LOWCMD, LowCmd)
    fresh._pub = Wire()
    assert fresh.Write(good)
    assert fresh._pub.frames[-1] == expected
    assert pub.stats["nonfinite_commands"] == 1


def test_disabled_motors_stay_disabled_and_stamp_is_filled(pub):
    cmd = active()
    cmd.stamp_ns = 0
    cmd.motor.mode[2] = 0
    cmd.motor.q[2] = np.nan
    pub.Write(cmd)
    got = LowCmd.from_bytes(pub._pub.frames[0])
    assert got.stamp_ns == cmd.stamp_ns != 0
    assert got.motor.mode[2] == 0
    assert np.all(np.delete(got.motor.mode, 2) == 1)
    assert_damping(got, cmd)


def test_malformed_shape_still_raises_and_sends_nothing(pub):
    cmd = active()
    cmd.motor.q = np.full(3, np.nan, dtype="<f4")
    with pytest.raises(ValueError, match="motor.q"):
        pub.Write(cmd)
    assert pub._pub.frames == []
    assert pub.stats["nonfinite_commands"] == 0


def test_dropped_frame_is_counted_and_counter_survives_close(pub):
    pub._pub.accept = False
    cmd = active()
    cmd.motor.kp[0] = np.inf
    assert pub.Write(cmd) is False
    assert pub.stats == {"sent": 0, "dropped": 1, "nonfinite_commands": 1}
    pub.Close()
    assert pub.stats == {"sent": 0, "dropped": 0, "nonfinite_commands": 1}
    with pytest.raises(RuntimeError, match="Init"):
        pub.Write(cmd)
    assert pub.nonfinite_commands == 1


def test_exit_damping_with_nonfinite_measured_position(pub, capsys):
    # The runners build their exit damping command from the measured q, which may itself be non-finite.
    cmd = LowCmd(tick=9, motor=MotorCmdBlock.from_arrays(
        motors.NUM_MOTORS, q=np.nan, kp=0.0, kd=motors.DEFAULT_KD_MOTION_MODE))
    assert write_damping_burst(pub, cmd, frames=5, sleep=lambda _: None) == 5
    assert pub.stats["nonfinite_commands"] == 5
    for frame in pub._pub.frames:
        assert_damping(LowCmd.from_bytes(frame), cmd)
    assert capsys.readouterr().err.count("[sdk] WARNING") == 3  # 1, 2, 4


STATE_CASES = (
    [("motor", f) for f in ("q", "dq", "ddq", "tau_est", "temperature")]
    + [("neck", f) for f in ("q", "dq", "ddq", "tau_est", "temperature")]
    + [("imu", f) for f in IMUState.FIELDS]
    + [("sim", f) for f in ("root_pos_w", "root_quat_w", "root_lin_vel_w", "root_ang_vel_w",
                            "body_pos_w", "body_quat_w")]
)


def full_state(tick=11):
    return LowState(
        tick=tick, stamp_ns=456,
        neck=MotorStateBlock.zeros(motors.NUM_NECK),
        sim=SimState(body_names=["a"], body_pos_w=np.zeros((1, 3), "<f4"),
                     body_quat_w=np.array([[1, 0, 0, 0]], "<f4")),
    )


@pytest.mark.parametrize("block,field", STATE_CASES)
def test_nonfinite_state_is_counted_and_delivered_unchanged(sub, block, field):
    st = full_state()
    arr = getattr(getattr(st, block), field).reshape(-1)
    arr[0] = np.nan
    arr[-1] = np.inf if len(arr) > 1 else np.nan
    sub._sub.push(st.to_bytes())
    got = sub.Read()
    assert got is not None and got.tick == 11
    np.testing.assert_array_equal(getattr(getattr(got, block), field), getattr(getattr(st, block), field))
    assert sub.stats["nonfinite_states"] == 1
    assert sub.stats["decode_errors"] == 0 and sub.stats["crc_errors"] == 0
    assert sub.nonfinite_diagnostics() == {
        "fields": {f"{block}.{field}": 1},
        "last": {"tick": 11, "values": {f"{block}.{field}": 2}},
    }


def test_state_diagnostics_ignore_finite_corrupt_and_malformed_frames(sub, monkeypatch):
    sub._sub.push(LowState(tick=1).to_bytes())
    sub._sub.push(full_state(2).to_bytes())
    assert sub.Read().tick == 1
    assert sub.Read().tick == 2
    bad = full_state(3)
    bad.sim.time_s = float("nan")
    sub._sub.push(bad.to_bytes())
    assert sub.Read().tick == 3
    assert sub.nonfinite_diagnostics()["last"] == {"tick": 3, "values": {"sim.time_s": 1}}

    corrupt = msgpack.unpackb(bad.to_bytes(), raw=False)
    corrupt["crc"] ^= 1
    sub._sub.push(msgpack.packb(corrupt, use_bin_type=True))
    sub._sub.push(b"garbage")
    assert sub.Read() is None and sub.Read() is None
    assert sub.stats["crc_errors"] == 1 and sub.stats["decode_errors"] == 1
    assert sub.stats["nonfinite_states"] == 1

    def broken(_):
        raise RuntimeError("diagnostic failure")

    monkeypatch.setattr(transport, "nonfinite_state_counts", broken)
    sub._sub.push(bad.to_bytes())
    assert sub.Read().tick == 3
    assert sub.stats["decode_errors"] == 1


def test_handler_counts_each_received_state_once():
    s = ChannelSubscriber(LOWSTATE, LowState)
    inbox = Inbox()
    s._sub = inbox
    done = threading.Event()

    def handler(_):
        done.set()

    s._handler = handler
    s._running = True
    s._thread = threading.Thread(target=s._loop)
    s._thread.start()
    try:
        st = LowState(tick=4)
        st.imu.gyro[1] = -np.inf
        inbox.push(st.to_bytes())
        assert done.wait(2.0)
        assert s.Read().tick == 4
        assert s.Read().tick == 4
        assert s.stats["nonfinite_states"] == 1
    finally:
        s.Close()


def test_lowstate_publisher_preserves_diagnostic_values():
    p = ChannelPublisher(LOWSTATE, LowState, role="robot")
    p._pub = Wire()
    st = LowState(tick=1, stamp_ns=2)
    st.motor.q[0] = np.nan
    p.Write(st)
    assert np.isnan(LowState.from_bytes(p._pub.frames[0]).motor.q[0])
    assert p.stats == {"sent": 1, "dropped": 0}


def test_summary_combines_both_channels_and_skips_test_doubles(pub, sub):
    cmd = active()
    cmd.motor.kd[0] = -np.inf
    pub.Write(cmd)
    st = LowState(tick=8)
    st.motor.dq[:2] = np.nan
    sub._sub.push(st.to_bytes())
    sub.Read()
    pub.Close()
    sub.Close()
    summary = transport_finite_summary(pub, sub)
    assert summary["nonfinite_commands"] == 1
    assert summary["nonfinite_states"] == 1
    assert summary["publisher"]["last"] == {"tick": 5, "fields": ["motor.kd"]}
    assert summary["subscriber"]["last"] == {"tick": 8, "values": {"motor.dq": 2}}
    assert json.loads(json.dumps(summary, allow_nan=False)) == summary
    assert transport_finite_summary(None, object()) is None


def test_real_zmq_round_trip_publishes_only_finite_command():
    from loopback_ports import bind_robot_channels
    from test_sdk_transport import _wait_connected

    robot_state_pub, robot_cmd_sub, ep = bind_robot_channels()
    client_state = ChannelSubscriber(LOWSTATE, LowState, endpoints=ep, role="client")
    client_cmd = ChannelPublisher(LOWCMD, LowCmd, endpoints=ep, role="client")
    client_state.Init()
    client_cmd.Init()
    try:
        st = LowState(tick=12)
        st.imu.quat_wxyz[0] = np.nan
        got_state = _wait_connected(robot_state_pub, client_state, lambda: st)
        assert np.isnan(got_state.imu.quat_wxyz[0])
        assert client_state.stats["nonfinite_states"] >= 1

        cmd = active(tick=12)
        cmd.motor.kp[3] = np.nan
        got = _wait_connected(client_cmd, robot_cmd_sub, lambda: cmd)
        assert_damping(got, cmd)
        assert client_cmd.stats["nonfinite_commands"] >= 1
    finally:
        for ch in (robot_state_pub, robot_cmd_sub, client_state, client_cmd):
            ch.Close()
