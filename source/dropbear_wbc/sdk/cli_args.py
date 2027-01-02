"""Shared finite-number checks for command-line arguments and the Python APIs behind them (items 538, 539).

Python's float() accepts nan and inf. Comparisons with NaN are always False, so a guard such as
timeout > 0 and age > timeout is silently disabled by NaN; an infinite duration or timeout may never expire.
Only finiteness is checked by finite_float: zero and negative values keep the meaning each caller already gives
them (for example 0 = run until stopped, <= 0 = disabled).
"""
from __future__ import annotations

import argparse
import math
from typing import Any


def finite_float(text: str) -> float:
    """argparse type: a finite float. NaN and +-inf exit 2 before any transport is opened."""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid float value: {text!r}") from None
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError(f"must be a finite number, got {text!r}")
    return value


def positive_finite_float(text: str) -> float:
    """argparse type for callers that need a strictly positive finite float."""
    value = finite_float(text)
    if value <= 0.0:
        raise argparse.ArgumentTypeError(f"must be a finite number > 0, got {text!r}")
    return value


def require_finite(name: str, value: Any) -> Any:
    """Return value unchanged if it is a finite number; raise ValueError for NaN and +-inf."""
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError(f"{name} must be finite, got {value!r}")
    return value
