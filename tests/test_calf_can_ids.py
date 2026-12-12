"""Calf CAN IDs follow the outer/inner calf motor geometry and the firmware labels (item 467).

Firmware labels: 0x141 L outer, 0x142 L inner, 0x143 R inner, 0x144 R outer. In the USD (logs/calibrate_settle/
usd_joint_frames.json) *_Revolute81 drives calf_motor_driver_ext_2, farther from the leg-pair midline than the
*_Revolute67 driver (ext_1), so Revolute81 is the outer motor on both legs.
"""
import json
from pathlib import Path

import pytest

import sdk_test_paths  # noqa: F401
from dropbear_wbc.robots.hw_motor_specs import MOTOR_CAN_IDS

FRAMES = Path(__file__).resolve().parents[1] / "logs" / "calibrate_settle" / "usd_joint_frames.json"
FIRMWARE_LABELS = {("LL", "outer"): 1, ("LL", "inner"): 2, ("RL", "inner"): 3, ("RL", "outer"): 4}
CALVES = [f"{leg}_Revolute{n}" for leg in ("LL", "RL") for n in (67, 81)]


def test_calf_ids_pinned():
    assert {j: MOTOR_CAN_IDS[j] for j in CALVES} == {
        "LL_Revolute81": 1, "LL_Revolute67": 2, "RL_Revolute67": 3, "RL_Revolute81": 4}
    assert sorted(MOTOR_CAN_IDS[j] for j in CALVES) == [1, 2, 3, 4]
    ids = list(MOTOR_CAN_IDS.values())
    assert len(ids) == len(set(ids))


def _driver_y(frames, joint):
    body = frames["joints"][joint]["body1"]
    assert "calf_motor_driver" in body, (joint, body)
    return frames["bodies"][body]["pos_w"][1]


@pytest.mark.skipif(not FRAMES.exists(), reason="usd_joint_frames.json not in this checkout")
def test_calf_ids_follow_geometry_and_firmware_labels():
    frames = json.loads(FRAMES.read_text())
    ys = {j: _driver_y(frames, j) for j in CALVES}
    mid = 0.5 * (min(ys.values()) + max(ys.values()))  # leg-pair midline (left at +y, right at -y)
    for leg in ("LL", "RL"):
        d67, d81 = abs(ys[f"{leg}_Revolute67"] - mid), abs(ys[f"{leg}_Revolute81"] - mid)
        assert d81 > d67 + 0.02, (leg, d67, d81)  # 0.1035 vs 0.0635 m in USD 45586414
        assert MOTOR_CAN_IDS[f"{leg}_Revolute81"] == FIRMWARE_LABELS[(leg, "outer")]
        assert MOTOR_CAN_IDS[f"{leg}_Revolute67"] == FIRMWARE_LABELS[(leg, "inner")]
    # left leg is +y of the right leg, and the left IDs are the lower pair
    assert ys["LL_Revolute67"] > ys["RL_Revolute67"]
