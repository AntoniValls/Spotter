"""Tracker process -> window process messages.

The tracker runs in its own process: the window's main loop is native code that holds the GIL, so a tracker
thread in the same process was starved (about 2 s per frame instead of 90 ms). The window only polls the
queue once per UI frame, no extra thread.
"""
from __future__ import annotations

import queue


class Channel:
    """Created in the window process, handed to the tracker process (multiprocessing 'spawn' context)."""

    def __init__(self, ctx, maxsize: int = 256):
        self.q = ctx.Queue(maxsize=maxsize)
        self.stop = ctx.Event()                 # set by the window when it closes


class Publisher:
    """Tracker side."""

    def __init__(self, chan: Channel):
        self._q = chan.q
        self.stop = chan.stop

    def _put(self, msg) -> None:
        while not self.stop.is_set():
            try:
                self._q.put(msg, timeout=0.5)   # backpressure if the window is gone/slow; never hang on exit
                return
            except queue.Full:
                continue

    def publish(self, snapshot) -> None:
        self._put(("snap", snapshot))

    def status(self, text: str) -> None:
        self._put(("status", text))

    def finished(self) -> None:
        self._put(("finished", None))

    def error(self, text: str) -> None:
        self._put(("error", text))
