"""Refuse foreign embodiments at the motor-contract boundary (``dropbear-wbc-motors-v1``).

Two other Dropbear stacks describe the robot with a different 22-motor contract (docs/CONTRACTS.md section 1.1):

* ``dropbear_control`` (``integrations/gr00t_wbc/config/dropbear_embodiment.json``, schema
  ``dropbear-sonic-embodiment-v1``) and
* ``dropbear-research`` (``dropbear_walk/dropbear_control_contract.py`` ``MOTOR_JOINTS``).

Both actuate the elbow at ``LH/RH_Revolute41`` (a passive four-bar pin here; this plant drives
``LH/RH_elbow_joint``), list the motors calf-first, and pin plant USD ``ef4434e0...`` instead of ``45586414...``.
A policy, retarget or teleop stream built on that contract is not slot-compatible with this repository: mapped by
index it scrambles all 22 slots, and mapped by name it still commands a joint this plant does not drive.

This module is stdlib-only (like :mod:`.motors`) and fails closed with :class:`ForeignEmbodimentError`. The deploy
loaders (:mod:`dropbear_wbc.deploy.config`) call it before any name is turned into an SDK slot.

CLI: ``python -m dropbear_wbc.sdk.embodiment_guard <embodiment.json> [--by-name]`` prints the verdict (exit 1 when
the file is refused).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from ..paths import USD_SHA256
from . import motors

FOREIGN_USD_PINS: dict[str, str] = {
    "ef4434e0adb5a74cb0fe8e779c49aac4ebdcba48998ed519cf17ab16d822e073":
        "dropbear_control / dropbear-research plant (Hyperspawn/dropbear_rl 3c37aed)",
}
"""Plant USDs known to belong to another contract (full SHA-256 -> where it comes from)."""

FOREIGN_ELBOW_ACTUATORS: dict[str, str] = {"LH_Revolute41": "LH_elbow_joint", "RH_Revolute41": "RH_elbow_joint"}
"""Elbow joints the dropbear_control / dropbear-research contract actuates -> the motor this plant drives instead."""

CONTROL_MOTOR_ORDER: tuple[str, ...] = (
    "LL_Revolute81", "LL_Revolute67", "RL_Revolute67", "RL_Revolute81",
    "LL_knee_actuator_joint", "LL_hip_joint", "RL_hip_joint",
    "RL_knee_actuator_joint", "PG_left_leg_roll", "PG_left_leg_pitch",
    "PG_right_leg_pitch", "PG_right_leg_roll", "LH_yaw", "LH_pitch",
    "LH_roll", "LH_Revolute41", "LH_wrist_roll", "RH_yaw", "RH_pitch",
    "RH_roll", "RH_Revolute41", "RH_wrist_roll",
)
"""The calf-first 22-motor order of dropbear_control f48c8f0 / dropbear-research 56e12bf (reference only)."""


class ForeignEmbodimentError(ValueError):
    """An input was built for a different embodiment / motor contract than ``dropbear-wbc-motors-v1``."""


def _fail(source: str, problems: Sequence[str]) -> None:
    raise ForeignEmbodimentError(
        f"{source}: refused, not a {motors.CONTRACT_ID} embodiment (plant USD {USD_SHA256[:8]}): "
        + "; ".join(problems) + ". See docs/CONTRACTS.md section 1.1.")


def joint_name_problems(names: Iterable[str]) -> list[str]:
    """Reasons why ``names`` are not distinct ``dropbear-wbc-motors-v1`` motors (empty list = fine)."""
    names = [str(n) for n in names]
    problems: list[str] = []
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        problems.append(f"duplicate joints {dup}")
    for n in names:
        if n in motors.MOTOR_NAMES:
            continue
        if n in FOREIGN_ELBOW_ACTUATORS:
            problems.append(f"{n} is the dropbear_control/dropbear-research elbow actuator; in this plant it is a "
                            f"passive four-bar pin and the elbow motor is {FOREIGN_ELBOW_ACTUATORS[n]}")
        elif n in motors.PASSIVE_JOINTS:
            problems.append(f"{n} is a passive joint in this plant (never commanded)")
        elif n in motors.NECK_NAMES:
            problems.append(f"{n} is a neck lead screw (SDK slots 22-27, held by PD, never a policy joint)")
        else:
            problems.append(f"unknown joint {n!r}")
    return problems


def check_joint_names(names: Iterable[str], source: str = "joint_names") -> None:
    """Raise :class:`ForeignEmbodimentError` unless ``names`` are distinct motors of the motor contract."""
    problems = joint_name_problems(names)
    if problems:
        _fail(source, problems)


def usd_sha256_problem(sha: Any) -> str | None:
    """Why plant SHA ``sha`` is not this repository's plant (``None`` when it matches or is not given).

    A prefix of at least 8 hex digits counts as a match (sidecars and notes often carry ``45586414``).
    """
    if sha is None or str(sha).strip() == "":
        return None
    s = str(sha).strip().lower()
    if len(s) >= 8 and USD_SHA256.startswith(s):
        return None
    known = next((why for full, why in FOREIGN_USD_PINS.items() if len(s) >= 8 and full.startswith(s)), None)
    return f"plant USD {s[:8]} != {USD_SHA256[:8]}" + (f" ({known})" if known else "")


def check_usd_sha256(sha: Any, source: str = "usd_sha256") -> None:
    """Raise :class:`ForeignEmbodimentError` when ``sha`` names a different plant USD."""
    problem = usd_sha256_problem(sha)
    if problem:
        _fail(source, [problem])


def check_motor_contract(contract: Any, source: str = "motor_contract") -> None:
    """Raise :class:`ForeignEmbodimentError` when a recorded motor-contract id is not ``dropbear-wbc-motors-v1``."""
    if contract is not None and str(contract) != motors.CONTRACT_ID:
        _fail(source, [f"motor contract {contract!r} != {motors.CONTRACT_ID!r}"])


def embodiment_motor_names(d: Mapping[str, Any]) -> tuple[str, ...]:
    """The actuated joints of an embodiment description, in its own action order.

    Accepts ``dropbear-sonic-embodiment-v1`` (``actions[].usdJoint`` sorted by ``index``) or a plain mapping with
    ``motor_names`` / ``joint_names``.
    """
    if isinstance(d.get("actions"), list):
        acts = sorted(d["actions"], key=lambda a: int(a.get("index", 0)))
        return tuple(str(a.get("usdJoint") or a.get("name")) for a in acts)
    for key in ("motor_names", "joint_names"):
        if d.get(key) is not None:
            return tuple(str(n) for n in d[key])
    raise ForeignEmbodimentError("embodiment has no actions[].usdJoint, motor_names or joint_names")


def embodiment_usd_sha256(d: Mapping[str, Any]) -> str | None:
    """The plant USD SHA-256 an embodiment description pins (``None`` if it pins none)."""
    for asset in d.get("sourceAssets") or []:
        if isinstance(asset, Mapping) and asset.get("role") == "authoritative_usd" and asset.get("sha256"):
            return str(asset["sha256"])
    for key in ("usd_sha256", "usdSha256"):
        if d.get(key):
            return str(d[key])
    return None


def check_embodiment(d: Mapping[str, Any], source: str = "embodiment", *,
                     allow_name_mapping: bool = False) -> tuple[int, ...]:
    """Check an embodiment description against ``dropbear-wbc-motors-v1``; return the SDK slot of each action.

    Refused (all problems in one :class:`ForeignEmbodimentError`): an actuated joint set other than the 22
    contract motors, a plant USD other than ``45586414``, a ``motor_contract`` other than the contract id, and an
    action order other than the SDK slot order unless ``allow_name_mapping`` (then the returned tuple maps action
    ``i`` to its slot by name, never by index).
    """
    names = embodiment_motor_names(d)
    problems = joint_name_problems(names)
    have = set(names)
    missing = [n for n in motors.MOTOR_NAMES if n not in have]
    if missing:
        problems.append(f"missing contract motors {missing}")
    if len(names) != motors.NUM_MOTORS:
        problems.append(f"{len(names)} actuated joints, expected {motors.NUM_MOTORS}")
    if not problems and tuple(names) != motors.MOTOR_NAMES and not allow_name_mapping:
        first = next(i for i, (a, b) in enumerate(zip(names, motors.MOTOR_NAMES)) if a != b)
        problems.append(f"action order differs from the SDK slot order (first at index {first}: {names[first]} vs "
                        f"{motors.MOTOR_NAMES[first]}); map by name (allow_name_mapping=True), never by index")
    sha_problem = usd_sha256_problem(embodiment_usd_sha256(d))
    if sha_problem:
        problems.append(sha_problem)
    contract = d.get("motor_contract")
    if contract is not None and str(contract) != motors.CONTRACT_ID:
        problems.append(f"motor contract {contract!r} != {motors.CONTRACT_ID!r}")
    if problems:
        _fail(source, problems)
    return tuple(motors.MOTOR_NAMES.index(n) for n in names)


def load_embodiment(path: str | Path, *, allow_name_mapping: bool = False) -> tuple[int, ...]:
    """:func:`check_embodiment` on a JSON file."""
    path = Path(path)
    return check_embodiment(json.loads(path.read_text(encoding="utf-8")), str(path),
                            allow_name_mapping=allow_name_mapping)


def main(argv: Sequence[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("embodiment", type=Path)
    ap.add_argument("--by-name", action="store_true", help="accept a different action order (map by name)")
    args = ap.parse_args(argv)
    try:
        slots = load_embodiment(args.embodiment, allow_name_mapping=args.by_name)
    except ForeignEmbodimentError as e:
        print(f"REFUSED {e}")
        return 1
    print(f"OK {args.embodiment}: {motors.CONTRACT_ID}, action -> SDK slot {list(slots)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
