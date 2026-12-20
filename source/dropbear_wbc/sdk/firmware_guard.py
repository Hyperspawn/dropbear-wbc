"""Approved ESP32 firmware gate for first-power bring-up (CONTRACTS section 6.3, item 473).

Refuses unapproved firmware scaffolds -- specifically ``Hyperspawn/dropbear_control`` ``firmware/esp32``
(``f48c8f0``, which wires ``SerialBridge`` -> ``MotorController::update`` -> ``driver->setPosition`` with
unused torque/velocity limits, an unchecked heartbeat, an unwired ``SafetySupervisor``, a stubbed
``RMDXDriver::setPosition``, and an incompatible 3rd wire protocol ``hostlink_v1``) -- as well as unknown
firmware images, observation-only builds when actuator control is requested, and unhardened runtime
configurations (auto-arm enabled, booted in play mode, open SoftAP / missing portal auth).

Importable with only the Python standard library (no numpy, pyzmq, or simulator dependency).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any, Mapping


class UnapprovedFirmwareError(ValueError):
    """Raised when a reported ESP32 firmware identity or runtime state fails the first-power gate."""


@dataclass(frozen=True)
class FirmwareProfile:
    """One approved Behemoth Low Level Control firmware image."""

    version: str
    sketch: str
    repo: str
    command_protocol: str
    telemetry_protocol: str
    control_capable: bool
    notes: str


APPROVED_FIRMWARE: dict[str, FirmwareProfile] = {
    "behemoth-observation-protocol-2026.09.54": FirmwareProfile(
        version="behemoth-observation-protocol-2026.09.54",
        sketch="Control System/Low Level Control/firmware_full_libs_neck.ino",
        repo="Hyperspawn/Dropbear",
        command_protocol="DB1",
        telemetry_protocol="DB3",
        control_capable=True,
        notes="Deployed Behemoth neck/leg/center/head image; requires hardening stack before first power.",
    ),
    "hybrid-observation-protocol-2026.09.18": FirmwareProfile(
        version="hybrid-observation-protocol-2026.09.18",
        sketch="Control System/Low Level Control/esp32_devkitc_v4_hybrid.ino",
        repo="Hyperspawn/Dropbear",
        command_protocol="LEGACY",
        telemetry_protocol="DB3",
        control_capable=True,
        notes="DevKitC v4 hybrid leg/center image; requires hardening stack before first power.",
    ),
    "legacy-v1-observation-protocol-2026.09.18": FirmwareProfile(
        version="legacy-v1-observation-protocol-2026.09.18",
        sketch="Control System/Low Level Control/esp32_devkit_v1.ino",
        repo="Hyperspawn/Dropbear",
        command_protocol="LEGACY",
        telemetry_protocol="DB3",
        control_capable=True,
        notes="Legacy DevKit v1 leg/center image; requires hardening stack before first power.",
    ),
    "observation-safe-db2-protocol-2026.09.18": FirmwareProfile(
        version="observation-safe-db2-protocol-2026.09.18",
        sketch="Control System/Low Level Control/esp32_devkit_v1_observation_safe.ino",
        repo="Hyperspawn/Dropbear",
        command_protocol="LEGACY",
        telemetry_protocol="DB2",
        control_capable=False,
        notes="Read-only observation bring-up image; refused for actuator control.",
    ),
}

# Lowercase substrings identifying the unsafe dropbear_control/firmware/esp32 scaffold (item 473).
FORBIDDEN_SCAFFOLD_MARKERS: tuple[tuple[str, str], ...] = (
    (
        "dropbear_control",
        "dropbear_control/firmware/esp32 is an unapproved scaffold (main.cpp:146-163 -> motor_controller.cpp:76 "
        "unclamped, maxTorqueLimit/maxVelocityLimit unused :13-14, lastHeartbeat never checked :55, "
        "SafetySupervisor unwired, RMDXDriver::setPosition stub rmd_x_driver.cpp:76-81); never flash",
    ),
    (
        "hostlink_v1",
        "hostlink_v1 (72-B header, CRC32, <=5000 Hz, dropbear_control/firmware/esp32/src/hostlink/hostlink_v1.h:11-20) "
        "is an unapproved 3rd wire protocol incompatible with dropbear_hg-v1 and Behemoth DB1/DB3",
    ),
    (
        "serialbridge",
        "dropbear_control SerialBridge scaffold (64-B WebSerial -> unclamped MotorController::update) is forbidden",
    ),
    (
        "webserial",
        "dropbear_control WebSerial scaffold is forbidden on Dropbear hardware",
    ),
    (
        "rmdxdriver",
        "dropbear_control RMDXDriver stub scaffold (rmd_x_driver.cpp:76-81) is forbidden on Dropbear hardware",
    ),
)

_IDENTITY_FIELDS = (
    "firmware",
    "firmware_version",
    "version",
    "command_protocol",
    "telemetry_protocol",
    "protocol",
    "transport",
    "repo",
    "source_path",
    "sketch",
    "capabilities",
    "schema",
)


def _as_bool(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    s = str(value).strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off"):
        return False
    return None


def _fail(source: str, problems: list[str]) -> None:
    raise UnapprovedFirmwareError(f"{source}: unapproved ESP32 firmware: " + "; ".join(problems))


def parse_version_record(line: str) -> dict[str, str]:
    """Parse a USB Serial ``DBV1,<role>,<firmware>,<cmd_proto>,<telem_proto>,<capabilities>`` line."""
    text = line.strip()
    if not text:
        raise UnapprovedFirmwareError("empty USB serial version record")
    parts = [p.strip() for p in text.split(",")]
    if len(parts) < 6 or parts[0] != "DBV1":
        raise UnapprovedFirmwareError(
            f"unrecognized USB serial version record {text!r} (expected DBV1,<role>,<firmware>,<cmd>,<telem>,<caps>)"
        )
    return {
        "schema": parts[0],
        "role": parts[1],
        "firmware": parts[2],
        "command_protocol": parts[3],
        "telemetry_protocol": parts[4],
        "capabilities": ",".join(parts[5:]),
    }


def check_firmware_identity(
    info: Mapping[str, Any],
    *,
    source: str = "firmware",
    require_control: bool = True,
    require_hardened: bool = True,
    allow_armed: bool = False,
) -> FirmwareProfile:
    """Validate an ESP32 node /api/version, /api/state, or preflight metadata record.

    Returns the matching :class:`FirmwareProfile` on success; raises :class:`UnapprovedFirmwareError` on any violation.
    """
    if not isinstance(info, Mapping):
        _fail(source, [f"expected mapping, got {type(info).__name__}"])

    problems: list[str] = []

    # 1. Explicitly refuse forbidden scaffold markers across every identity field.
    seen_markers: set[str] = set()
    for field in _IDENTITY_FIELDS:
        val = info.get(field)
        if val is None:
            continue
        low = str(val).lower()
        for marker, reason in FORBIDDEN_SCAFFOLD_MARKERS:
            if marker in low and marker not in seen_markers:
                seen_markers.add(marker)
                problems.append(f"{field}={val!r}: {reason}")

    # 2. Check schema when present.
    schema = info.get("schema")
    if schema is not None and str(schema).strip() != "DBV1":
        problems.append(f"schema {schema!r} != 'DBV1'")

    # 3. Check firmware version against the approved Behemoth Low Level Control list.
    fw_raw = info.get("firmware")
    if fw_raw is None or str(fw_raw).strip() == "":
        fw_raw = info.get("firmware_version")
    fw = str(fw_raw).strip() if fw_raw is not None else ""

    profile: FirmwareProfile | None = None
    if not fw:
        problems.append("missing 'firmware' / 'firmware_version' field")
    elif fw not in APPROVED_FIRMWARE:
        problems.append(
            f"firmware {fw!r} is not in APPROVED_FIRMWARE "
            f"({', '.join(sorted(APPROVED_FIRMWARE))})"
        )
    else:
        profile = APPROVED_FIRMWARE[fw]

    # 4. Protocol, repo, and control-capability checks against the matched profile.
    if profile is not None:
        cmd_proto = info.get("command_protocol")
        if cmd_proto is not None and str(cmd_proto).strip() != profile.command_protocol:
            problems.append(
                f"command_protocol {cmd_proto!r} != expected {profile.command_protocol!r} for {fw!r}"
            )
        telem_proto = info.get("telemetry_protocol")
        if telem_proto is not None and str(telem_proto).strip() != profile.telemetry_protocol:
            problems.append(
                f"telemetry_protocol {telem_proto!r} != expected {profile.telemetry_protocol!r} for {fw!r}"
            )
        repo = info.get("repo")
        if repo is not None and str(repo).strip() != profile.repo:
            problems.append(f"repo {repo!r} != expected {profile.repo!r}")

        caps = str(info.get("capabilities") or "")
        is_obs_only = (not profile.control_capable) or ("observation-only" in caps.lower())
        if require_control and is_obs_only:
            problems.append(
                f"{fw!r} is observation-only and refused when require_control=True "
                "(pass require_control=False / --allow-observation-only for read-only bring-up)"
            )

    # 5. Runtime safety / hardening checks (from /api/state or preflight snapshot).
    auto_arm = _as_bool(
        info["hyperspawn_auto_arm"]
        if "hyperspawn_auto_arm" in info
        else info.get("hyperspawnAutoArm")
    )
    if require_hardened and auto_arm is True:
        problems.append(
            "hyperspawnAutoArm is true (unpatched upstream default; auto-arm bypasses nonce arming "
            "and watchdog disarm -- require HyperspawnAutoArm:0)"
        )

    play_mode = _as_bool(info["play_mode"] if "play_mode" in info else info.get("playMode"))
    if play_mode is True and not allow_armed:
        problems.append(
            "playMode is true at pre-arm first-power check (every node must boot disarmed with playMode=false)"
        )

    if require_hardened:
        softap_open = _as_bool(info["softap_open"] if "softap_open" in info else info.get("softApOpen"))
        if softap_open is True:
            problems.append("SoftAP is open (require WPA2-PSK)")

        portal_auth = _as_bool(
            info["portal_auth"]
            if "portal_auth" in info
            else info.get("portalAuth", info.get("portal_auth_enabled"))
        )
        if portal_auth is False:
            problems.append("HTTP portal token auth is disabled (require portal_auth=true)")

    if problems:
        _fail(source, problems)
    assert profile is not None
    return profile


def check_firmware_version_line(
    line: str,
    *,
    source: str = "serial_version",
    require_control: bool = True,
    require_hardened: bool = True,
) -> FirmwareProfile:
    """Parse and validate a USB Serial ``DBV1,...`` version line."""
    record = parse_version_record(line)
    return check_firmware_identity(
        record,
        source=source,
        require_control=require_control,
        require_hardened=require_hardened,
    )


def check_firmware_fleet(
    report: Any,
    *,
    source: str = "firmware_report",
    require_control: bool = True,
    require_hardened: bool = True,
    allow_armed: bool = False,
) -> dict[str, FirmwareProfile]:
    """Validate either a single node mapping, a list of node mappings, or a ``{node_name: info}`` fleet map."""
    if isinstance(report, Mapping):
        if any(k in report for k in ("firmware", "firmware_version", "command_protocol", "protocol", "repo", "schema")):
            role = str(report.get("role") or source)
            return {
                role: check_firmware_identity(
                    report,
                    source=role,
                    require_control=require_control,
                    require_hardened=require_hardened,
                    allow_armed=allow_armed,
                )
            }
        nodes_obj = report.get("nodes") if isinstance(report.get("nodes"), (Mapping, list)) else report
        if isinstance(nodes_obj, Mapping):
            if not nodes_obj:
                _fail(source, ["empty node map"])
            out: dict[str, FirmwareProfile] = {}
            errors: list[str] = []
            for name, node_info in nodes_obj.items():
                try:
                    out[str(name)] = check_firmware_identity(
                        node_info,
                        source=f"{source}[{name}]",
                        require_control=require_control,
                        require_hardened=require_hardened,
                        allow_armed=allow_armed,
                    )
                except UnapprovedFirmwareError as exc:
                    errors.append(str(exc))
            if errors:
                raise UnapprovedFirmwareError("; ".join(errors))
            return out
        report = nodes_obj

    if isinstance(report, list):
        if not report:
            _fail(source, ["empty node list"])
        out = {}
        errors = []
        for idx, node_info in enumerate(report):
            label = str(node_info.get("role") if isinstance(node_info, Mapping) and node_info.get("role") else f"node[{idx}]")
            try:
                out[label] = check_firmware_identity(
                    node_info,
                    source=f"{source}[{label}]",
                    require_control=require_control,
                    require_hardened=require_hardened,
                    allow_armed=allow_armed,
                )
            except UnapprovedFirmwareError as exc:
                errors.append(str(exc))
        if errors:
            raise UnapprovedFirmwareError("; ".join(errors))
        return out

    _fail(source, [f"unsupported report type {type(report).__name__}"])
    raise AssertionError("unreachable")


def load_firmware_report(
    path: Path | str,
    *,
    require_control: bool = True,
    require_hardened: bool = True,
    allow_armed: bool = False,
) -> dict[str, FirmwareProfile]:
    """Read a JSON firmware preflight report (single node or fleet) and validate every node."""
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    return check_firmware_fleet(
        data,
        source=str(p),
        require_control=require_control,
        require_hardened=require_hardened,
        allow_armed=allow_armed,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check ESP32 node /api/version + /api/state JSON against the approved Behemoth firmware list."
    )
    parser.add_argument("path", help="Path to a JSON firmware report (single node or {node: info} fleet).")
    parser.add_argument(
        "--allow-observation-only",
        action="store_true",
        help="Accept observation-safe-db2-protocol-2026.09.18 (read-only bring-up only).",
    )
    parser.add_argument(
        "--allow-unhardened",
        action="store_true",
        help="Skip hardening checks (hyperspawnAutoArm, SoftAP WPA2, portal auth).",
    )
    parser.add_argument(
        "--allow-armed",
        action="store_true",
        help="Allow playMode=true (omit for pre-arm first-power checks).",
    )
    args = parser.parse_args(argv)
    try:
        profiles = load_firmware_report(
            args.path,
            require_control=not args.allow_observation_only,
            require_hardened=not args.allow_unhardened,
            allow_armed=args.allow_armed,
        )
    except (UnapprovedFirmwareError, OSError, json.JSONDecodeError) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 1
    for node, prof in profiles.items():
        print(f"OK: {node} -> {prof.version} ({prof.command_protocol}/{prof.telemetry_protocol}, {prof.sketch})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
