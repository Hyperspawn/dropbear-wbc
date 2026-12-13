"""Newton USD adapter resolution (item 468): newton_dropbear_asset.py is not in dropbear_control.

robit-man/dropbear_control and the Hyperspawn fork (f48c8f0) never had tools/newton_dropbear_asset.py; the file
lives in Hyperspawn/dropbear_teleop source/dropbear_teleop/newton_sim/. A fresh setup following the old INSTALL.md
hit an ImportError in DropbearNewtonPlant (newton_bridge, live viewer) that the CPU suite never exercised.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from dropbear_wbc import paths

STUB = "def prepare_stage(source):\n    return ('stage', {'reversedJoints': [], 'source': str(source)})\n"
REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.setattr(paths, "_FILE", {})
    for k in ("DROPBEAR_NEWTON_ASSET", "DROPBEAR_CONTROL_DIR", "DROPBEAR_TELEOP_DIR"):
        monkeypatch.delenv(k, raising=False)
    control, teleop = tmp_path / "dropbear_control", tmp_path / "dropbear_teleop"
    control.mkdir()
    teleop.mkdir()
    monkeypatch.setenv("DROPBEAR_CONTROL_DIR", str(control))
    monkeypatch.setenv("DROPBEAR_TELEOP_DIR", str(teleop))
    return monkeypatch, control, teleop, tmp_path


def _put(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(STUB, encoding="utf-8")
    return path


def test_teleop_copy_is_found_when_control_lacks_it(env):
    _, control, teleop, _ = env
    want = _put(teleop / "source" / "dropbear_teleop" / "newton_sim" / "newton_dropbear_asset.py")
    assert (control / "tools").exists() is False
    assert paths.newton_asset_module() == ("DROPBEAR_TELEOP_DIR", want)


def test_legacy_control_copy_still_wins(env):
    _, control, teleop, _ = env
    legacy = _put(control / "tools" / "newton_dropbear_asset.py")
    _put(teleop / "source" / "dropbear_teleop" / "newton_sim" / "newton_dropbear_asset.py")
    assert paths.newton_asset_module() == ("DROPBEAR_CONTROL_DIR", legacy)


def test_explicit_path_overrides_and_does_not_fall_back(env):
    mp, _, teleop, tmp = env
    _put(teleop / "source" / "dropbear_teleop" / "newton_sim" / "newton_dropbear_asset.py")
    explicit = _put(tmp / "elsewhere" / "adapter.py")
    mp.setenv("DROPBEAR_NEWTON_ASSET", str(explicit))
    assert paths.newton_asset_module() == ("DROPBEAR_NEWTON_ASSET", explicit)
    mp.setenv("DROPBEAR_NEWTON_ASSET", str(tmp / "missing.py"))
    with pytest.raises(FileNotFoundError, match="DROPBEAR_NEWTON_ASSET"):
        paths.newton_asset_module()


def test_missing_everywhere_names_every_path_and_the_fix(env):
    _, control, teleop, _ = env
    with pytest.raises(FileNotFoundError) as e:
        paths.newton_asset_module()
    msg = str(e.value)
    assert str(control / "tools" / "newton_dropbear_asset.py") in msg
    assert str(teleop / "source" / "dropbear_teleop" / "newton_sim" / "newton_dropbear_asset.py") in msg
    assert "Hyperspawn/dropbear_teleop" in msg


def test_plant_loads_resolved_adapter_and_records_provenance(env):
    plant = pytest.importorskip("dropbear_wbc.newton_sim.plant")
    _, _, teleop, _ = env
    want = _put(teleop / "source" / "dropbear_teleop" / "newton_sim" / "newton_dropbear_asset.py")
    info = plant.newton_asset_info()
    assert info["source"] == "DROPBEAR_TELEOP_DIR" and info["path"] == str(want)
    assert info["sha256"] == plant.sha256_file(want) and len(info["sha256"]) == 64
    stage, changes = plant.load_prepare_stage()("x.usd")
    assert stage == "stage" and changes["source"] == "x.usd"
    with pytest.raises(FileNotFoundError):
        plant.load_prepare_stage(want.parent / "nope.py")


def test_install_doc_points_at_the_repo_that_has_the_adapter():
    row = next(l for l in (REPO / "docs" / "INSTALL.md").read_text(encoding="utf-8").splitlines() if ".venv-newton" in l)
    assert "Hyperspawn/dropbear_teleop" in row and "robit-man/dropbear_control" not in row
