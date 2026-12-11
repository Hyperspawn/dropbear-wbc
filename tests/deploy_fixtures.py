"""Synthetic fixtures for the deploy tests: a BeyondMimic-layout ONNX, a contract NPZ, LowStates."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import sdk_test_paths  # noqa: F401
from dropbear_wbc.sdk import motors
from dropbear_wbc.sdk.types import IMUState, LowState, MotorStateBlock, SimState

# Policy joint order deliberately differs from SDK order (Isaac-style interleaving).
POLICY_JOINTS = tuple(motors.MOTOR_NAMES[i] for i in (0, 6, 12, 17, 1, 7, 13, 18, 2, 8, 14, 19, 3, 9, 15, 20,
                                                      4, 10, 16, 21, 5, 11))
REF_JOINTS = ("some_passive_joint",) + POLICY_JOINTS[::-1] + ("head_LeadScrew1",)  # all-joint Isaac order
BODIES = ("world", "anchor_body", "left_foot")
T_FRAMES = 40
OBS_TERMS = [  # BeyondMimic policy group, deployable variant (no privileged terms)
    {"name": "command", "func": "motion_command", "dim": 44},
    {"name": "motion_anchor_ori_b", "func": "motion_anchor_ori_b", "dim": 6},
    {"name": "base_ang_vel", "func": "base_ang_vel", "dim": 3},
    {"name": "joint_pos", "func": "joint_pos_rel", "dim": 22},
    {"name": "joint_vel", "func": "joint_vel_rel", "dim": 22},
    {"name": "actions", "func": "last_action", "dim": 22},
]
OBS_DIM = sum(t["dim"] for t in OBS_TERMS)
# Full BeyondMimic policy ObsGroup (tracking_env_cfg.PolicyCfg), including the sim-only terms.
OBS_TERMS_FULL = [
    {"name": "command", "func": "motion_command", "dim": 44},
    {"name": "motion_anchor_pos_b", "func": "motion_anchor_pos_b", "dim": 3},
    {"name": "motion_anchor_ori_b", "func": "motion_anchor_ori_b", "dim": 6},
    {"name": "base_lin_vel", "func": "base_lin_vel", "dim": 3},
    {"name": "base_ang_vel", "func": "base_ang_vel", "dim": 3},
    {"name": "joint_pos", "func": "joint_pos_rel", "dim": 22},
    {"name": "joint_vel", "func": "joint_vel_rel", "dim": 22},
    {"name": "actions", "func": "last_action", "dim": 22},
]


def reference_tables(seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    jp = rng.normal(scale=0.2, size=(T_FRAMES, len(REF_JOINTS)))
    jv = rng.normal(scale=0.5, size=(T_FRAMES, len(REF_JOINTS)))
    bp = rng.normal(size=(T_FRAMES, len(BODIES), 3))
    yaw = np.linspace(0, 0.5, T_FRAMES)
    bq = np.zeros((T_FRAMES, len(BODIES), 4))
    bq[..., 0] = np.cos(yaw / 2)[:, None]
    bq[..., 3] = np.sin(yaw / 2)[:, None]
    return {"joint_pos": jp, "joint_vel": jv, "body_pos_w": bp, "body_quat_w": bq}


def action_matrix(seed: int = 1, obs_dim: int = OBS_DIM, scale: float = 0.01) -> np.ndarray:
    return np.random.default_rng(seed).normal(scale=scale, size=(obs_dim, 22)).astype(np.float32)


def write_beyondmimic_onnx(path: Path, obs_dim: int = OBS_DIM, weight_scale: float = 0.01,
                           tables: dict[str, np.ndarray] | None = None) -> dict[str, np.ndarray]:
    """ONNX with inputs obs[1,N], time_step[1,1] -> actions = obs @ W, plus reference tables at time_step."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    tables = reference_tables() if tables is None else tables
    n_frames = tables["joint_pos"].shape[0]
    w = action_matrix(obs_dim=obs_dim, scale=weight_scale)
    inits = [numpy_helper.from_array(w, "W")]
    nodes = [helper.make_node("MatMul", ["obs", "W"], ["actions"]),
             helper.make_node("Cast", ["time_step"], ["ts_i"], to=TensorProto.INT64),
             helper.make_node("Clip", ["ts_i", "zero", "tmax"], ["ts_c"]),
             helper.make_node("Reshape", ["ts_c", "shape1"], ["idx"])]
    inits += [numpy_helper.from_array(np.array(0, np.int64), "zero"),
              numpy_helper.from_array(np.array(n_frames - 1, np.int64), "tmax"),
              numpy_helper.from_array(np.array([1], np.int64), "shape1")]
    outputs = [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, 22])]
    for name, tab in tables.items():
        inits.append(numpy_helper.from_array(tab.astype(np.float32), f"tab_{name}"))
        nodes.append(helper.make_node("Gather", [f"tab_{name}", "idx"], [name], axis=0))
        outputs.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, *tab.shape[1:]]))
    graph = helper.make_graph(nodes, "beyondmimic_like",
                              [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, obs_dim]),
                               helper.make_tensor_value_info("time_step", TensorProto.FLOAT, [1, 1])],
                              outputs, initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    for k, v in {"joint_names": ",".join(REF_JOINTS), "body_names": ",".join(BODIES),
                 "anchor_body_name": "anchor_body"}.items():
        e = model.metadata_props.add()
        e.key, e.value = k, v
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return tables


def write_sidecar(path: Path, onnx_name: str, terms: list[dict] | None = None, num_frames: int = T_FRAMES,
                  body_names: tuple[str, ...] = BODIES, anchor: str = "anchor_body", align: str = "yaw") -> dict:
    terms = OBS_TERMS if terms is None else terms
    side = {
        "schema": "dropbear-policy-sidecar-v1", "policy_onnx": onnx_name,
        "onnx_inputs": {"obs": "obs", "time_step": "time_step"}, "step_dt": 0.02,
        "joint_names": list(POLICY_JOINTS),
        "default_joint_pos": [motors.DEFAULT_POS[motors.MOTOR_NAMES.index(j)] for j in POLICY_JOINTS],
        "joint_stiffness": [motors.DEFAULT_KP[motors.MOTOR_NAMES.index(j)] for j in POLICY_JOINTS],
        "joint_damping": [motors.DEFAULT_KD[motors.MOTOR_NAMES.index(j)] for j in POLICY_JOINTS],
        "action_scale": 0.25, "observations": terms, "obs_dim": sum(t["dim"] for t in terms),
        "motion": {"source": "onnx", "anchor_body_name": anchor, "num_frames": num_frames,
                   "reference_joint_names": list(REF_JOINTS), "body_names": list(body_names), "align": align},
    }
    path.write_text(json.dumps(side, indent=1), encoding="utf-8")
    return side


def write_contract_npz(path: Path) -> dict[str, np.ndarray]:
    tables = reference_tables(seed=5)
    np.savez(path, fps=np.array(50.0), joint_pos=tables["joint_pos"], joint_vel=tables["joint_vel"],
             body_pos_w=tables["body_pos_w"], body_quat_w=tables["body_quat_w"],
             body_lin_vel_w=np.zeros_like(tables["body_pos_w"]), body_ang_vel_w=np.zeros_like(tables["body_pos_w"]),
             joint_names=np.array(REF_JOINTS), body_names=np.array(BODIES), motor_names=np.array(motors.MOTOR_NAMES),
             closure_residual_m=np.zeros(T_FRAMES), meta=np.array(json.dumps({"source": "synthetic"})))
    return tables


def low_state(tick: int, q: np.ndarray | None = None, quat_wxyz=(1.0, 0.0, 0.0, 0.0), gyro=(0.0, 0.0, 0.0),
              sim: bool = True, imu_valid: int = 1, imu_age_us: int = 0,
              motor_tau_valid: int | np.ndarray | None = None,
              motor_age_us: int | np.ndarray | None = None, motor_mode: int = 1) -> LowState:
    st = LowState(tick=tick, stamp_ns=0)
    st.imu = IMUState(quat_wxyz=np.asarray(quat_wxyz, np.float32), gyro=np.asarray(gyro, np.float32),
                      accel=np.array([0, 0, 9.81], np.float32), rpy=np.zeros(3, np.float32),
                      valid=imu_valid, age_us=imu_age_us)
    st.motor = MotorStateBlock.zeros(22)
    # Item 462: every motor reports mode 1 (armed, following LowCmd) by default, like an armed bridge / HAL; the FSM
    # refuses MoveToDefault / Hold / Policy entry (motor_mode_off) on a no-arm-block state with a gated motor at mode 0.
    st.motor.mode[:] = np.uint8(motor_mode)
    if q is not None:
        st.motor.q[:] = np.asarray(q, np.float32)
    # Item 314: optional motor tau health. Default leaves zeros() (tau_valid=1, age UNKNOWN) so existing
    # tests stay bit-identical; pass motor_age_us=0 (and tau_valid) when exercising the opt-in tau gate.
    if motor_tau_valid is not None:
        st.motor.tau_valid[:] = np.asarray(motor_tau_valid, np.uint8)
    if motor_age_us is not None:
        st.motor.age_us[:] = np.asarray(motor_age_us, np.uint32)
    if sim:
        st.sim = SimState(time_s=tick * 0.002, root_pos_w=np.array([0.1, -0.2, 0.9], np.float32),
                          root_quat_w=np.asarray(quat_wxyz, np.float32))
    return st


def unexplained_state_faults(steps_path, pub_t, max_age_s=0.030, step_dt=0.020):
    """State-gate fault steps that the fake robot's own publish timing does not explain (items 288-289).

    Under host load a fake robot thread can miss its 2 ms period by more than ``state_max_age_s`` (30 ms); the runner
    then re-uses a tick for > 30 ms and correctly records ``state_stale`` (absorbed by the hold-last grace). That is a
    real stale input, not a gate bug. A fault step is *explained* when the robot's next publish after the faulted tick
    came more than ``max_age_s / 2`` later (the rest is ZMQ delivery / runner read latency); a fault while the robot
    kept publishing at its 2 ms period is the false trip the wall-clock runner tests guard against.

    A fault is also explained when the step's logged ``state_age_ms`` (the runner's same-host transport age, logged from
    the raw stamp independently of the gated age and only when it is a valid [0, 1 s) age) is itself >= ``max_age_s``:
    the frame really was that old at receive time (ZMQ delivery or the runner thread starved under load), item 289.

    A fault is also explained when the runner itself was late reading the faulted tick: the controller step that first
    read it came more than ``max_age_s / 2`` later than its ``step_dt`` slot after the previous step (item 290). The tick-lag rule compares the step
    time with the sample's tick time, so a starved controller thread really acts on an old sample; after the stamp
    fallback ``state_age_ms`` is not logged, so this is the only record of it (probe: lag 35.7 ms after a 39.5 ms
    runner step while the robot published 7.9 ms later).

    ``steps_path`` is the runner --log JSONL, ``pub_t`` maps tick -> perf_counter() at publish."""
    import json
    from pathlib import Path

    ticks = sorted(pub_t)
    nxt = dict(zip(ticks, ticks[1:]))
    bad = []
    prev_t = prev_tick = None
    read_late = 0.0  # how late (beyond step_dt) the step that first read the current tick ran
    for line in Path(steps_path).read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        k = rec["tick"]
        if k != prev_tick:
            read_late = 0.0 if prev_t is None else rec["t"] - prev_t - step_dt
        prev_t, prev_tick = rec["t"], k
        if not rec.get("state_fault"):
            continue
        gap = (pub_t[nxt[k]] - pub_t[k]) if k in nxt else float("inf")  # no later publish: the robot stopped
        age_ms = rec.get("state_age_ms")
        if gap <= 0.5 * max_age_s and read_late <= 0.5 * max_age_s and \
                not (age_ms is not None and age_ms >= 1e3 * max_age_s):
            bad.append({"t": rec["t"], "tick": k, "fault": rec["state_fault"], "robot_gap_ms": 1e3 * gap,
                        "runner_read_late_ms": 1e3 * read_late, "state_age_ms": age_ms})
    return bad


def unexplained_state_transitions(names, unexplained, policy_trip=False):
    """Transitions naming a state-gate fault that a loaded host does not excuse (item 458).

    A ``hold->policy refused(state_stale)`` entry is the gate refusing POLICY entry on a stale sample; under host load
    the fake robot can miss its period at exactly the entry step (1/6 runs at 64 busy loops). It is excused only when
    every fault step is explained by a robot publish gap (``unexplained == []``, same rule as items 288-289) and a later
    ``hold->policy`` accept follows it. Any other ``state_`` transition (a POLICY trip, another fault, a refusal that
    is never followed by entry) is returned and fails the caller.

    ``policy_trip=True`` (item 463, tests that only guard against *false* trips): a ``policy->passive(state_stale)``
    is also excused when ``unexplained == []``, i.e. every fault step is a real stale input (robot publish gap, runner
    read late, or a logged transport age >= the 30 ms limit) that outlasted the hold-last grace. A fault the robot's
    publishing does not explain still fails, so a gate that trips on a fresh frame is caught. Do not use it where a
    trip is the expected result."""
    bad = []
    for i, n in enumerate(names):
        if 'state_' not in n:
            continue
        if policy_trip and n == 'policy->passive(state_stale)' and not unexplained:
            continue
        if n == 'hold->policy refused(state_stale)' and not unexplained and 'hold->policy' in names[i + 1:]:
            continue
        bad.append(n)
    return bad


STARVED_GAP_S = 0.06  # item 463: three 20 ms runner steps missed in a row; a healthy loop keeps ~20 ms


def host_starved_before(steps_path, until_t):
    """Item 463: True when the runner skipped >= STARVED_GAP_S between two steps (seen 116-176 ms at 400 busy loops,
    3.1 s when the run froze) and that gap began at runner time < ``until_t``. A gap that starts later cannot explain
    something that already went wrong. ``until_t=None`` never counts as starved."""
    import json
    from pathlib import Path

    if until_t is None:
        return False
    ts = [json.loads(line)["t"] for line in Path(steps_path).read_text(encoding="utf-8").splitlines()]
    return any(b - a >= STARVED_GAP_S and a < until_t for a, b in zip(ts, ts[1:]))


def unexplained_policy_state_faults(steps_path, pub_t, until_t=None):
    """Item 463: ``unexplained_state_faults`` restricted to fault steps logged while the FSM was in POLICY (the step
    that trips POLICY->Passive is logged as passive, so it is kept when the previous logged step was policy) and, when
    ``until_t`` is given, at runner time <= ``until_t``. Fault steps after POLICY ended (e.g. the injected stale stream
    of the stamp-fallback tests, seen in Passive) say nothing about why POLICY was left."""
    import json
    from pathlib import Path

    keep, prev_fsm = [], None
    for line in Path(steps_path).read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        in_policy = rec.get("fsm") == "policy" or prev_fsm == "policy"
        prev_fsm = rec.get("fsm")
        if rec.get("state_fault") and in_policy and (until_t is None or rec["t"] <= until_t + 1e-9):
            keep.append(line)
    full = unexplained_state_faults(steps_path, pub_t)
    keys = {(json.loads(l)["t"], json.loads(l)["tick"]) for l in keep}
    return [b for b in full if (b["t"], b["tick"]) in keys]


def _last_step_t(steps_path):
    import json
    from pathlib import Path

    rows = [json.loads(line) for line in Path(steps_path).read_text(encoding="utf-8").splitlines()]
    return rows[-1]["t"] + 1e-9 if rows else None


def _policy_fault_steps(steps_path, until_t=None):
    """Logged state-fault steps in POLICY (plus the step that left POLICY), up to ``until_t``."""
    import json
    from pathlib import Path

    n, prev_fsm = 0, None
    for line in Path(steps_path).read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        in_policy = rec.get("fsm") == "policy" or prev_fsm == "policy"
        prev_fsm = rec.get("fsm")
        if rec.get("state_fault") and in_policy and (until_t is None or rec["t"] <= until_t + 1e-9):
            n += 1
    return n


def wall_no_false_trip_problem(names, steps_path, pub_t):
    """Item 463 verdict of test_runner_wall_clock_no_false_trip: None when the run shows no false state-gate trip,
    else a description. Never reached POLICY: excused only when the host starved the runner (a >= 60 ms step gap) and
    no fault is unexplained. Reached POLICY: state_ transitions must be an explained entry refusal followed by entry
    (item 458) or an explained POLICY->Passive state_stale trip (policy_trip)."""
    unexplained = unexplained_state_faults(steps_path, pub_t)
    if "hold->policy" not in names:
        if host_starved_before(steps_path, _last_step_t(steps_path)) and unexplained == []:
            return None
        return ("never entered POLICY", names, unexplained)
    bad = unexplained_state_transitions(names, unexplained, policy_trip=True)
    if bad == [] and "policy->passive(state_stale)" in names and not _policy_fault_steps(steps_path):
        bad = ["policy->passive(state_stale) without a logged state fault step"]
    return None if bad == [] else ("state-gate transitions", bad, unexplained)


def stale_after_fallback_problem(summary, steps_path, pub_t):
    """Item 463 verdict of test_runner_stale_stream_after_stamp_fallback_still_trips: None when the stale stream
    tripped state_stale after the stamp fallback, or when host load ended POLICY on a real stale input before the
    fallback could be tested; else a description. Early trip (before the fallback): excused only when every POLICY
    fault step up to it is explained. Never entered POLICY: excused only with a >= 60 ms runner step gap. Entered
    POLICY and never tripped: always a problem."""
    g = summary["state_gate"]
    fb = g["stamp_fallback"]
    names = [t["transition"] for t in summary["transitions"]]
    trip = [t for t in summary["transitions"] if t["transition"] == "policy->passive(state_stale)"]
    if "hold->policy" in names and trip and trip[0]["t"] > fb["t"]:
        if g["fault_steps"].get("state_stale", 0) >= 2:
            return None
        return ("fewer than 2 state_stale fault steps", g)
    if "hold->policy" not in names:
        if host_starved_before(steps_path, _last_step_t(steps_path)):
            return None
        return ("never entered POLICY on a healthy loop", names)
    if not trip:
        return ("entered POLICY and never tripped state_stale", names)
    unexplained = unexplained_policy_state_faults(steps_path, pub_t, trip[0]["t"])
    if unexplained == [] and not _policy_fault_steps(steps_path, trip[0]["t"]):
        return ("early trip without a logged POLICY state fault step", names)
    return None if unexplained == [] else ("early trip on a fresh frame", names, unexplained)
