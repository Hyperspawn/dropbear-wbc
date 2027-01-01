"""Item 538: the low-level example rejects nonfinite --duration / --connect-timeout-s / --state-timeout-s before any
transport is opened, and Custom refuses nonfinite values when used directly."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import sdk_test_paths  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/examples/dropbear_low_level_example.py"


def _load():
    spec = importlib.util.spec_from_file_location("ll_example_538", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ex = _load()
FLAGS = ["--duration", "--connect-timeout-s", "--state-timeout-s"]
BAD = ["nan", "NaN", "inf", "Infinity", "+inf", "-inf", "1e999"]


@pytest.mark.parametrize("flag", FLAGS)
@pytest.mark.parametrize("value", BAD)
def test_parse_args_rejects_nonfinite(flag, value, capsys):
    with pytest.raises(SystemExit) as e:
        ex.parse_args([f"{flag}={value}"])
    assert e.value.code == 2
    assert "must be a finite number" in capsys.readouterr().err


@pytest.mark.parametrize("flag", FLAGS)
def test_parse_args_rejects_non_numbers(flag, capsys):
    with pytest.raises(SystemExit) as e:
        ex.parse_args([flag, "abc"])
    assert e.value.code == 2
    assert "invalid float value" in capsys.readouterr().err


def test_parse_args_defaults_and_finite_values_unchanged():
    a = ex.parse_args([])
    assert (a.duration, a.connect_timeout_s, a.state_timeout_s) == (8.0, 20.0, 0.5)
    a = ex.parse_args(["--duration", "3.1", "--connect-timeout-s", "0", "--state-timeout-s=-1", "--duration=1e-3"])
    assert (a.duration, a.connect_timeout_s, a.state_timeout_s) == (1e-3, 0.0, -1.0)


@pytest.mark.parametrize("kw", ["duration", "connect_timeout_s", "state_timeout_s"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_custom_rejects_nonfinite(kw, value):
    args = {"duration": 1.0, "connect_timeout_s": 1.0, "state_timeout_s": 0.5}
    args[kw] = value
    with pytest.raises(ValueError, match=kw):
        ex.Custom(args.pop("duration"), default_pose=np.asarray(ex.motors.DEFAULT_POS, dtype=float), **args)


def test_custom_accepts_off_and_negative_timeouts():
    c = ex.Custom(0.0, connect_timeout_s=0.0, state_timeout_s=0.0,
                  default_pose=np.asarray(ex.motors.DEFAULT_POS, dtype=float))
    assert c.total_ == 0.0 and c.state_timeout_s == 0.0


@pytest.mark.parametrize("argv", [["--duration", "nan"], ["--state-timeout-s=inf"], ["--connect-timeout-s=-inf"]])
def test_cli_exits_before_transport(argv):
    # A free port is irrelevant: argparse exits before ChannelFactoryInitialize is reached.
    p = subprocess.run([sys.executable, str(SCRIPT), *argv], capture_output=True, text=True, timeout=120)
    assert p.returncode == 2, p.stderr
    assert "must be a finite number" in p.stderr
    assert "[example]" not in p.stdout
