"""Producer and consumer bookkeeping for LowState.cmd_rejects (item 519).

The robot side (Newton bridge, later the HAL) calls CmdRejectTracker.record for every decoded LowCmd it drops as
invalid, and publishes CmdRejectTracker.state in every LowState. Clients use CmdRejectMonitor to see the cumulative
count; repeated or conflated LowState frames never double-count.
"""
from __future__ import annotations

import sys
import threading
import time
from typing import Any

from .types import CmdRejectReason, CmdRejects

R = CmdRejectReason


def reason_name(code: int) -> str:
    try:
        return CmdRejectReason(int(code)).name.lower()
    except ValueError:
        return f"unknown_{int(code)}"


def reason_code(why: str | None) -> CmdRejectReason:
    """Map the bridge's validation text ("kp non-finite", "kp > field max", ...) to a wire code."""
    if why is None:
        return R.NONE
    if why.endswith(" shape"):
        return R.SHAPE
    if why.endswith(" non-finite"):
        return R.NON_FINITE
    return {
        "kp < 0": R.KP_NEGATIVE,
        "kp > field max": R.KP_OVER_FIELD,
        "kd < 0": R.KD_NEGATIVE,
        "kd > field max": R.KD_OVER_FIELD,
    }[why]


class CmdRejectTracker:
    """Robot-side counter. The wire count saturates at uint32 max; the last rejected command is always recorded."""

    def __init__(self) -> None:
        self._state = CmdRejects()

    def record(self, reason: int, cmd_tick: int = 0) -> CmdRejects:
        nxt = CmdRejects(
            count=min(self._state.count + 1, 0xFFFFFFFF),
            last_reason=int(reason),
            last_cmd_tick=int(cmd_tick) & 0xFFFFFFFF,
        )
        nxt.validate()
        self._state = nxt
        return nxt

    def state(self) -> CmdRejects:
        return self._state


class CmdRejectMonitor:
    """Client-side view. The first reported count is a baseline (an earlier client may have caused it);
    later increases accumulate. A decreased count means the producer restarted."""

    def __init__(self) -> None:
        self.present = False
        self.supported = False
        self.initial = 0
        self.observed = 0
        self.resets = 0
        self.last: CmdRejects | None = None

    def update(self, st: Any) -> int:
        """Observe one LowState; return how many new rejections it shows since the previous reported count."""
        cur = getattr(st, "cmd_rejects", None)
        self.present = cur is not None
        if cur is None:
            return 0
        if not self.supported:
            self.supported = True
            self.initial = int(cur.count)
            self.last = cur
            return 0
        prev = self.last.count if self.last is not None else 0
        if cur.count >= prev:
            delta = int(cur.count) - int(prev)
        else:
            self.resets += 1
            delta = int(cur.count)
        self.last = cur
        self.observed += delta
        return delta

    def summary(self) -> dict[str, Any]:
        last = self.last
        return {
            "supported": self.supported,
            "present": self.present,
            "initial": self.initial if self.supported else None,
            "count": int(last.count) if last is not None else None,
            "observed": self.observed,
            "resets": self.resets,
            "last_reason": int(last.last_reason) if last is not None else None,
            "last_reason_name": reason_name(last.last_reason) if last is not None else None,
            "last_cmd_tick": int(last.last_cmd_tick) if last is not None else None,
        }


class CmdRejectDisplay:
    """Rate-limited operator display around the CmdRejectMonitor (item 522).

    Warns for the first five updates, then at most once per second, as tools/policy_runner.py does. The lock lets a
    subscriber thread observe states while the main thread builds its summary. Telemetry only.
    """

    def __init__(self, label: str, stderr: bool = False) -> None:
        self.label = label
        self.stderr = stderr
        self.monitor = CmdRejectMonitor()
        self._lock = threading.Lock()
        self._n = 0
        self._t = 0.0

    def update(self, state: Any) -> int:
        with self._lock:
            delta = self.monitor.update(state)
            if delta:
                now = time.perf_counter()
                if self._n < 5 or now - self._t >= 1.0:
                    last = self.monitor.last
                    print(f"[{self.label}] WARNING: robot side rejected {delta} new LowCmd(s) "
                          f"(total {last.count}; last reason {reason_name(last.last_reason)}, "
                          f"command tick {last.last_cmd_tick})",
                          file=sys.stderr if self.stderr else sys.stdout, flush=True)
                    self._n += 1
                    self._t = now
            return delta

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return self.monitor.summary()

    def text(self) -> str:
        s = self.summary()
        if not s["supported"]:
            return "cmd_rejects: not reported by the robot side"
        reason = f"; last reason {s['last_reason_name']}, command tick {s['last_cmd_tick']}" if s["count"] else ""
        absent = "" if s["present"] else "; latest LowState did not report it"
        return (f"cmd_rejects: total {s['count']}, {s['observed']} new since connection "
                f"(initial {s['initial']}, restarts {s['resets']}){reason}{absent}")
