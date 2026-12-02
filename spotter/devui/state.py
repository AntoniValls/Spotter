"""State shared between the tracker thread (producer) and the UI thread (consumer)."""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np


@dataclass
class Snapshot:
    """The newest processed frame (what the camera panel shows)."""
    index: int
    ts_ms: float
    preview: np.ndarray            # BGR, downscaled for display
    r: dict                        # LiveTracker.step() result
    fps: float
    n_success: int
    n_frames: int
    radius_scale: float


class SharedState:
    """Thread-safe hand-over: the tracker publishes, the UI reads.

    `latest` holds the newest frame with its image; `records` keeps a light per-frame result for every
    frame so far (trajectory, history plots), without the images.
    """

    def __init__(self, info: Optional[Dict[str, str]] = None):
        self._lock = threading.Lock()
        self._latest: Optional[Snapshot] = None
        self._records: List[dict] = []
        self.info: Dict[str, str] = info or {}      # static facts shown in the UI (mode, database, ...)
        self.stop = threading.Event()               # replaced by the channel's event when one is attached
        self.status = "waiting for the tracker ..."  # what the tracker process is doing (loading, running)
        self.finished = False                       # the source ran out of frames
        self.error: Optional[str] = None            # tracker process died with this
        self.caps: Dict[str, object] = {}           # source capabilities: {"restart": bool, "total": int | None}
        self.generation = 0                         # +1 at every restart: the UI drops what it accumulated
        self.params = None                          # spotter.params.Params (UI copy; changes are sent to the tracker)
        self._chan = None

    def attach(self, chan) -> None:
        """Receive from a tracker process (spotter.devui.ipc.Channel)."""
        self._chan = chan
        self.stop = chan.stop

    def pump(self, max_msgs: int = 200) -> None:
        """Move waiting messages into the state. Called once per UI frame by the UI thread."""
        if self._chan is None:
            return
        import queue
        for _ in range(max_msgs):
            try:
                kind, payload = self._chan.q.get_nowait()
            except queue.Empty:
                return
            if kind == "snap":
                self.publish(payload)
            elif kind == "status":
                self.status = payload
            elif kind == "finished":
                self.finished = True
            elif kind == "caps":
                self.caps = payload
            elif kind == "restart":
                with self._lock:
                    self._records.clear()
                    self._latest = None
                self.finished, self.generation = False, self.generation + 1
            elif kind == "error":
                self.error = payload

    def publish(self, snap: Snapshot) -> None:
        light = {k: v for k, v in snap.r.items() if k != "match_dbg"}
        light.update(index=snap.index, ts_ms=snap.ts_ms, fps=snap.fps)
        with self._lock:
            self._latest = snap
            self._records.append(light)

    def latest(self) -> Optional[Snapshot]:
        with self._lock:
            return self._latest

    def records_since(self, i: int) -> List[dict]:
        with self._lock:
            return self._records[i:]

    # ── playback control (window -> tracker process) ───────────────────────
    @property
    def paused(self) -> bool:
        return self._chan is not None and self._chan.paused.is_set()

    def set_paused(self, paused: bool) -> None:
        if self._chan is not None:
            (self._chan.paused.set if paused else self._chan.paused.clear)()

    def step(self) -> None:
        """One frame while paused."""
        if self._chan is not None and self.paused:
            self._chan.cmd.put("step")

    def restart(self) -> None:
        if self._chan is not None and self.caps.get("restart"):
            self._chan.cmd.put("restart")

    def send_params(self, changed: dict) -> None:
        """Apply a parameter change in the tracker process (takes effect on its next frame)."""
        if self._chan is not None and changed:
            self._chan.cmd.put(("params", dict(changed)))
