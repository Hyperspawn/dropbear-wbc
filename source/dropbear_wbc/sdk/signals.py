"""Stop signals for LowCmd writers.

Every process that publishes ``rt/lowcmd`` must leave the robot in damping (kp 0) when it is asked to stop. Python
only turns SIGINT into a catchable event by default; SIGTERM (``kill``, systemd/docker stop, ``Popen.terminate``) and
SIGHUP (SSH session dropped) kill the interpreter without running ``finally`` blocks, so the last LowCmd (hold or
policy gains) stays on the robot. ``install_stop_handler`` routes all of them to the same graceful-stop handler.
"""
from __future__ import annotations

import signal
from typing import Callable

STOP_SIGNALS: tuple[signal.Signals, ...] = tuple(
    getattr(signal, n) for n in ("SIGINT", "SIGTERM", "SIGHUP") if hasattr(signal, n)
)


def install_stop_handler(handler: Callable = signal.default_int_handler) -> tuple[signal.Signals, ...]:
    """Register ``handler`` for SIGINT, SIGTERM and (POSIX) SIGHUP. The default handler raises KeyboardInterrupt,
    so ``except KeyboardInterrupt`` / ``finally`` damping paths also run on SIGTERM and SIGHUP. Main thread only."""
    for s in STOP_SIGNALS:
        signal.signal(s, handler)
    return STOP_SIGNALS


class StopRequest:
    """Records why a LowCmd writer stopped, so a signal stop is not reported as a clean, completed run.

    ``handler`` is the callable for :func:`install_stop_handler`. ``request(cause)`` marks an internal stop
    (``duration``, ``device_stop``). The first cause wins; later signals only bump ``count``.
    """

    def __init__(self) -> None:
        self.flag = False
        self.count = 0
        self.cause: str | None = None
        self.signum: int | None = None
        self.signals: list[str] = []

    def handler(self, signum, _frame=None) -> None:
        name = signal.Signals(signum).name
        self.signals.append(name)
        self.count += 1
        if self.cause is None:
            self.cause, self.signum = name, int(signum)
        self.flag = True

    def request(self, cause: str) -> None:
        if self.cause is None:
            self.cause = cause
        self.flag = True

    @property
    def by_signal(self) -> bool:
        return self.signum is not None

    def exit_code(self) -> int:
        """Shell convention for a process stopped by a signal: 128 + signum (SIGINT 130, SIGTERM 143, SIGHUP 129)."""
        return 128 + self.signum if self.signum is not None else 0

    def to_dict(self) -> dict:
        return {"cause": self.cause, "by_signal": self.by_signal, "signals": list(self.signals), "count": self.count}


# Item 478: the damping exit used to be one LowCmd frame. ChannelPublisher is a non-blocking, conflating ZMQ PUB with
# linger 0, so one frame that the I/O thread has not flushed when the process closes the socket and exits is lost
# without an error, and the robot keeps the previous hold/policy gains (kp 50-200) until its own watchdog fires. CI run
# 48954991748 saw that: the last LowCmd after SIGTERM still had kp 200. A burst of identical damping frames spread
# over ~100 ms needs every one of them to be lost before the old gains survive.
EXIT_DAMPING_FRAMES = 10
EXIT_DAMPING_PERIOD_S = 0.01


def write_damping_burst(pub, cmd, frames: int = EXIT_DAMPING_FRAMES, period_s: float = EXIT_DAMPING_PERIOD_S,
                        sleep: Callable[[float], None] | None = None) -> int:
    """Write the damping LowCmd ``cmd`` (kp 0) ``frames`` times, ``period_s`` apart (~100 ms by default).

    Returns the number of writes the publisher accepted. The first frame goes out before any sleep; a second stop
    signal (KeyboardInterrupt) during the burst ends it early instead of delaying the exit further. Exceptions from
    the first write propagate (callers record ``abort_damping_sent = False``).
    """
    import time

    sleep = time.sleep if sleep is None else sleep
    accepted = 0
    for i in range(max(1, int(frames))):
        try:
            if i:
                sleep(period_s)
            accepted += bool(pub.Write(cmd))
        except KeyboardInterrupt:
            if i == 0:
                raise
            break
    return accepted
