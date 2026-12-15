"""Robot-side arm record for sim2sim producers: the ``arm(nonce)`` / ``disarm()`` op behind ``LowState.arm`` (item 451).

The real HAL reports its own arm in ``LowState.arm`` (item 413, ``ArmState{nonce, armed}``): the uint32 nonce it accepted
in its last ``arm(nonce)`` and whether that arm still holds. The firmware side (``ID_ARM_REQ``, item 161) is not built
yet. This module gives the Newton bridge (``tools/newton_bridge.py --arm-file``) the same record so the deploy FSM's
nonce checks (``policy_runner --rearm-require-arm-nonce``, item 413; ``arm_entry_gate`` 453; ``arm_lost_gate`` 452) run
end to end in sim2sim instead of only against hand-set test values.

Semantics (sim choice; the firmware must confirm or change them, notes/451):
    * start: ``nonce 0, armed 0`` (power-on, never armed) unless the producer starts armed with a given nonce.
    * ``arm(n)``: ``n`` must be an int in 1..0xFFFFFFFF (``nonce_invalid``); refused while armed (``already_armed``:
      a nonce change under an active arm would be an ``arm_nonce_changed`` trip, so the operator disarms first).
      Item 461: ``n`` must be greater than every nonce accepted since power-on (``nonce_not_increasing``), so the
      HAL itself never re-arms with a reused or stale nonce (one uint32 of firmware state). Accepted:
      ``nonce = n, armed = 1``. ``reject_reused=False`` (bridge ``--arm-allow-nonce-reuse``) restores the 451 sim
      behaviour that accepts reuse, so sim2sim can still exercise the FSM's own ``nonce_stale`` / ``nonce_reused``.
    * ``disarm()``: ``armed = 0``, the nonce is kept (the FSM compares it with the trip nonce). Disarming a disarmed
      record is a no-op that is still logged.
    * Item 461: the comm watchdog (no LowCmd for ``--watchdog-ms``) disarms (``disarm(source="watchdog")``): LowCmd
      that resumes afterwards is ignored until an operator ``arm`` with a fresh nonce. Same as the Hyperspawn ESP32
      firmware, whose command timeout calls ``requestStop`` (``playMode = false``).
    * Item 481: only a LowCmd with ``tick >= follow_from`` (the first state tick published with the arm) follows an
      arm (``follows_cmd``); an older command, e.g. the client's wall-clock keepalive re-send of a pre-arm command, is
      ignored like a disarmed one.
    * While not armed the producer must not follow LowCmd and must report every motor ``mode 0`` (``follows``; the
      bridge holds damping, which publishes mode 0).

Operator mailbox (``take_arm_requests``): a newline-terminated text file, one request per line: ``arm N``, ``N`` (=
``arm N``) or ``disarm``; decimal or ``0x`` hex. The producer deletes the file when it takes it, so every write is
one batch of requests (same convention as ``policy_runner --rearm-file``). A line that does not parse is logged as a
refused ``bad_request``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .types import ArmState

NONCE_MAX = 0xFFFFFFFF


class SimArm:
    """HAL arm record of a simulated robot. ``events`` logs every request (accepted or refused)."""

    def __init__(self, nonce: int = 0, armed: bool = False, reject_reused: bool = True):
        self.nonce = 0
        self.armed = 0
        self.reject_reused = bool(reject_reused)
        self.high = 0  # highest nonce accepted since power-on (item 461)
        self.follow_from = 0  # item 481: first LowCmd.tick that follows the current arm (see follows_cmd)
        self.events: list[dict] = []
        if armed:
            ok, why = self.arm(nonce, tick=0, source="start")
            if not ok:
                raise ValueError(f"start arm nonce {nonce!r}: {why}")

    def state(self) -> ArmState:
        """The ``LowState.arm`` block to publish now."""
        return ArmState(nonce=int(self.nonce), armed=int(self.armed))

    @property
    def follows(self) -> bool:
        """True while armed: the producer applies LowCmd and reports the commanded motor modes."""
        return self.armed == 1

    def follows_cmd(self, cmd_tick: int) -> bool:
        """Item 481: armed AND the command was computed from a state published with this arm (``cmd_tick >=
        follow_from``). A LowCmd from a state published before the arm (a runner step in flight, or its wall-clock
        keepalive re-send of that command) is not "the first LowCmd after the arm"; it must not end the damping /
        mode 0 hold, or entry timing depends on host load."""
        return self.armed == 1 and int(cmd_tick) >= self.follow_from

    def _log(self, tick: int, op: str, nonce, ok: bool, reason: str, source: str) -> tuple[bool, str]:
        self.events.append({"tick": int(tick), "op": op, "nonce": nonce, "ok": ok, "reason": reason, "source": source,
                            "after": self.state().to_wire()})
        return ok, reason

    def arm(self, nonce, tick: int = 0, source: str = "api", follow_from: int | None = None) -> tuple[bool, str]:
        """HAL ``arm(nonce)``. Returns ``(ok, reason)``; ``reason`` is ``"armed"`` when accepted. ``follow_from``: the
        tick of the first LowState published with the arm (default ``tick``); earlier commands do not follow (481)."""
        is_int = isinstance(nonce, (int, np.integer)) and not isinstance(nonce, bool)
        if not is_int or not 0 < int(nonce) <= NONCE_MAX:
            return self._log(tick, "arm", nonce if is_int else repr(nonce), False, "nonce_invalid", source)
        if self.armed:
            return self._log(tick, "arm", int(nonce), False, "already_armed", source)
        if self.reject_reused and int(nonce) <= self.high:
            return self._log(tick, "arm", int(nonce), False, "nonce_not_increasing", source)
        self.nonce, self.armed = int(nonce), 1
        self.follow_from = int(tick if follow_from is None else follow_from)
        self.high = max(self.high, int(nonce))
        return self._log(tick, "arm", int(nonce), True, "armed", source)

    def disarm(self, tick: int = 0, source: str = "api") -> tuple[bool, str]:
        """HAL ``disarm()``: ``armed = 0``, nonce kept."""
        was = self.armed
        self.armed = 0
        return self._log(tick, "disarm", None, True, "disarmed" if was else "not_armed", source)

    def apply_request(self, line: str, tick: int = 0, source: str = "file",
                      follow_from: int | None = None) -> tuple[bool, str]:
        """Apply one mailbox line (``arm N`` / ``N`` / ``disarm``)."""
        words = line.strip().lower().split()
        if words == ["disarm"]:
            return self.disarm(tick, source)
        if len(words) == 2 and words[0] == "arm":
            words = words[1:]
        if len(words) == 1:
            try:
                return self.arm(int(words[0], 0), tick, source, follow_from)
            except ValueError:
                pass
        return self._log(tick, "bad_request", line.strip(), False, "bad_request", source)

    def report(self) -> dict:
        return {"final": self.state().to_wire(), "events": list(self.events)}


def take_arm_requests(path: Path) -> list[str]:
    """Consume the operator arm mailbox: ``[]`` when absent or not yet newline-terminated (still being written),
    else delete the file and return its non-empty lines in order."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return []
    if not text.endswith("\n"):
        return []
    try:
        Path(path).unlink()
    except OSError:
        pass
    return [ln for ln in text.splitlines() if ln.strip()]
