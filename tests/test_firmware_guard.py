"""Item 473: approved ESP32 firmware gate and refusal of dropbear_control/firmware/esp32."""
from __future__ import annotations

import json
from pathlib import Path
import pytest

from dropbear_wbc.sdk.firmware_guard import (
    APPROVED_FIRMWARE,
    UnapprovedFirmwareError,
    check_firmware_fleet,
    check_firmware_identity,
    check_firmware_version_line,
    load_firmware_report,
    main,
    parse_version_record,
)


def _neck_state(**overrides):
    base = {
        "schema": "DBV1",
        "role": "LEFT",
        "firmware": "behemoth-observation-protocol-2026.09.54",
        "command_protocol": "DB1",
        "telemetry_protocol": "DB3",
        "capabilities": "version-v1;health-v1;observe-stream-v1;db1-required;portal-safety-v1",
        "playMode": False,
        "hyperspawnAutoArm": False,
        "softap_open": False,
        "portal_auth": True,
    }
    base.update(overrides)
    return base


def test_approved_behemoth_control_images_pass():
    for fw, cmd, telem in (
        ("behemoth-observation-protocol-2026.09.54", "DB1", "DB3"),
        ("hybrid-observation-protocol-2026.09.18", "LEGACY", "DB3"),
        ("legacy-v1-observation-protocol-2026.09.18", "LEGACY", "DB3"),
    ):
        prof = check_firmware_identity(
            _neck_state(firmware=fw, command_protocol=cmd, telemetry_protocol=telem)
        )
        assert prof == APPROVED_FIRMWARE[fw]
        assert prof.control_capable is True


def test_observation_safe_refused_for_control_allowed_for_observation():
    obs = {
        "schema": "DBV1",
        "role": "LEFT",
        "firmware": "observation-safe-db2-protocol-2026.09.18",
        "command_protocol": "LEGACY",
        "telemetry_protocol": "DB2",
        "capabilities": "version-v1;health-v1;observe-stream-v1;observation-only",
        "playMode": False,
    }
    with pytest.raises(UnapprovedFirmwareError, match="observation-only"):
        check_firmware_identity(obs, require_control=True)
    prof = check_firmware_identity(obs, require_control=False)
    assert prof.control_capable is False


@pytest.mark.parametrize(
    "bad_record,expected",
    [
        (
            {"repo": "Hyperspawn/dropbear_control", "source_path": "firmware/esp32/src/main.cpp", "firmware": "esp32-scaffold"},
            "dropbear_control/firmware/esp32",
        ),
        (
            {"firmware": "myactuator-esp32", "protocol": "hostlink_v1"},
            "hostlink_v1",
        ),
        (
            {"firmware": "behemoth-observation-protocol-2026.09.54", "command_protocol": "hostlink_v1"},
            "hostlink_v1",
        ),
        (
            {"firmware": "SerialBridge-v1", "transport": "WebSerial"},
            "SerialBridge",
        ),
        (
            {"firmware": "RMDXDriver-stub"},
            "RMDXDriver",
        ),
    ],
)
def test_dropbear_control_scaffold_and_hostlink_refused(bad_record, expected):
    with pytest.raises(UnapprovedFirmwareError, match=expected):
        check_firmware_identity(bad_record)


def test_unknown_firmware_and_protocol_mismatches_refused():
    with pytest.raises(UnapprovedFirmwareError, match="not in APPROVED_FIRMWARE"):
        check_firmware_identity({"schema": "DBV1", "firmware": "custom-test-build-0.1"})

    with pytest.raises(UnapprovedFirmwareError, match="command_protocol"):
        check_firmware_identity(_neck_state(command_protocol="LEGACY"))

    with pytest.raises(UnapprovedFirmwareError, match="telemetry_protocol"):
        check_firmware_identity(_neck_state(telemetry_protocol="DB2"))

    with pytest.raises(UnapprovedFirmwareError, match="schema"):
        check_firmware_identity(_neck_state(schema="DBV2"))

    with pytest.raises(UnapprovedFirmwareError, match="missing 'firmware'"):
        check_firmware_identity({"schema": "DBV1", "role": "LEFT"})


def test_hardening_gates_refuse_auto_arm_boot_armed_open_ap_and_no_portal_auth():
    with pytest.raises(UnapprovedFirmwareError, match="hyperspawnAutoArm"):
        check_firmware_identity(_neck_state(hyperspawnAutoArm=True))

    with pytest.raises(UnapprovedFirmwareError, match="playMode"):
        check_firmware_identity(_neck_state(playMode=True))

    prof = check_firmware_identity(_neck_state(playMode=True), allow_armed=True)
    assert prof.version == "behemoth-observation-protocol-2026.09.54"

    with pytest.raises(UnapprovedFirmwareError, match="SoftAP is open"):
        check_firmware_identity(_neck_state(softap_open=True))

    with pytest.raises(UnapprovedFirmwareError, match="portal token auth"):
        check_firmware_identity(_neck_state(portal_auth=False))

    prof2 = check_firmware_identity(
        _neck_state(hyperspawnAutoArm=True, softap_open=True, portal_auth=False),
        require_hardened=False,
    )
    assert prof2.version == "behemoth-observation-protocol-2026.09.54"


def test_serial_version_record_parser_and_validator():
    line = (
        "DBV1,LEFT,behemoth-observation-protocol-2026.09.54,DB1,DB3,"
        "version-v1;health-v1;observe-stream-v1;db1-required"
    )
    rec = parse_version_record(line)
    assert rec["role"] == "LEFT"
    assert rec["command_protocol"] == "DB1"
    prof = check_firmware_version_line(line)
    assert prof.version == "behemoth-observation-protocol-2026.09.54"

    with pytest.raises(UnapprovedFirmwareError, match="unrecognized"):
        parse_version_record("hostlink_v1 ready")


def test_fleet_validation_and_cli(tmp_path: Path, capsys):
    fleet = {
        "left": _neck_state(role="LEFT"),
        "right": _neck_state(role="RIGHT"),
        "center": _neck_state(role="CENTER"),
    }
    good_path = tmp_path / "fleet_ok.json"
    good_path.write_text(json.dumps(fleet), encoding="utf-8")

    profiles = load_firmware_report(good_path)
    assert set(profiles) == {"left", "right", "center"}
    assert main([str(good_path)]) == 0
    assert "OK: left" in capsys.readouterr().out

    bad_fleet = dict(fleet)
    bad_fleet["right"] = {"repo": "Hyperspawn/dropbear_control", "protocol": "hostlink_v1"}
    bad_path = tmp_path / "fleet_bad.json"
    bad_path.write_text(json.dumps(bad_fleet), encoding="utf-8")

    with pytest.raises(UnapprovedFirmwareError, match=r"right.*dropbear_control"):
        check_firmware_fleet(bad_fleet, source="fleet")
    assert main([str(bad_path)]) == 1
    assert "REFUSED:" in capsys.readouterr().err
