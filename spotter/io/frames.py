"""Frame sources for the real-time runner.

A FrameSource yields `Frame` objects.  Backends:
  * OpenCVFrameSource    - V4L2 device (index or /dev/videoN) or any URL/file OpenCV can open.
  * SequenceFrameSource  - recorded ZED-style sequence (data.csv + PNGs); replays frames
                           together with their recorded GPS fix.
"""
from __future__ import annotations

import sys
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Iterator, Optional, Union

import cv2
import numpy as np

if TYPE_CHECKING:
    from spotter.io.gps import GPSFix



@dataclass
class Frame:
    image_bgr: np.ndarray            # HxWx3 uint8
    ts_ms: float                     # monotonic capture time (ms)
    index: int
    gps: Optional["GPSFix"] = None   # only set by recorded sources
    name: str = ""


class FrameSource(ABC):
    @abstractmethod
    def read(self) -> Optional[Frame]:
        """Next frame, or None at end of stream / on camera failure."""

    def close(self) -> None:
        pass

    def reset(self) -> None:
        """Back to the first frame (recorded sequences only)."""
        raise NotImplementedError(f"{type(self).__name__} cannot be restarted")

    def total(self) -> Optional[int]:
        """Number of frames, when known (recorded sequences)."""
        return None

    def __iter__(self) -> Iterator[Frame]:
        while True:
            f = self.read()
            if f is None:
                return
            yield f

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class OpenCVFrameSource(FrameSource):
    """Live camera through OpenCV (V4L2 backend on Linux)."""

    def __init__(self, device: Union[int, str] = 0, width: int = 1280, height: int = 720,
                 fps: int = 30, fourcc: str = "MJPG"):
        use_v4l2 = isinstance(device, int) or str(device).startswith("/dev/video")
        if isinstance(device, str) and device.isdigit():
            device = int(device)
        self.cap = cv2.VideoCapture(device, cv2.CAP_V4L2) if use_v4l2 else cv2.VideoCapture(device)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open video device {device!r}")
        if use_v4l2:
            if fourcc:
                self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.cap.set(cv2.CAP_PROP_FPS, fps)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # keep latency low
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._i = 0

    def read(self) -> Optional[Frame]:
        ok, img = self.cap.read()
        if not ok or img is None:
            return None
        f = Frame(img, time.monotonic() * 1000.0, self._i, name=f"{self._i:06d}")
        self._i += 1
        return f

    def close(self) -> None:
        self.cap.release()


class SequenceFrameSource(FrameSource):
    """Replay a recorded ZED-style sequence (data.csv + images) through the live path.

    realtime=True sleeps to reproduce the recorded inter-frame timing; otherwise frames
    are returned as fast as the consumer asks.  Timestamps are the recorded
    host_timestamp_ms, so dt in the tracker matches the offline run.
    """

    def __init__(self, seq_dir: Union[str, Path], camera: str = "left",
                 realtime: bool = False, num_frames: Optional[int] = None):
        from spotter.io.zed_sequence import load_sequence_zed
        from spotter.io.gps import GPSFix
        entries = load_sequence_zed(Path(seq_dir), camera=camera, verbose=True)
        if num_frames is not None and num_frames < len(entries):
            idx = np.round(np.linspace(0, len(entries) - 1, num_frames)).astype(int)
            entries = [entries[i] for i in idx]
        self.entries = entries
        self.realtime = realtime
        self._GPSFix = GPSFix
        self._i = 0
        self._t_start = None
        self._ts0 = None
        # intrinsics from the recording's calibration, for the tracker
        self.K = entries[0]["K"] if entries else None
        self.dist = entries[0]["distCoeffs"] if entries else None
        self.K_hw = entries[0]["K_hw"] if entries else None

    def reset(self) -> None:
        self._i, self._t_start, self._ts0 = 0, None, None

    def total(self) -> Optional[int]:
        return len(self.entries)

    def read(self) -> Optional[Frame]:
        if self._i >= len(self.entries):
            return None
        e = self.entries[self._i]
        ts = float(e["timestamp_ms"]) if e.get("timestamp_ms") is not None else self._i * 1000.0 / 15
        if self.realtime:
            if self._t_start is None:
                self._t_start, self._ts0 = time.monotonic(), ts
            wait = (ts - self._ts0) / 1000.0 - (time.monotonic() - self._t_start)
            if wait > 0:
                time.sleep(wait)
        img = cv2.imread(e["image_path"], cv2.IMREAD_COLOR)
        if img is None:
            raise IOError(f"Cannot read {e['image_path']}")
        gps = self._GPSFix(lat=e["gps_lat"], lon=e["gps_lon"], accuracy_m=e["gps_accuracy_m"],
                           speed_mps=e.get("gps_speed_mps"), ts_ms=ts)
        f = Frame(img, ts, self._i, gps=gps, name=e["filename"])
        self._i += 1
        return f


class VitureSequenceSource(FrameSource):
    """Replay a Viture recording: <seq>/frames.txt ("timestamp_us,filename" per line) + <seq>/img/*.png.

    No GPS is recorded, so frames carry gps=None (use gps_off with a start position, or an external
    GPS/ground-truth source). Camera model comes from config/viture_luma_pro.json.
    """

    def __init__(self, seq_dir: Union[str, Path], realtime: bool = False,
                 num_frames: Optional[int] = None, calibration: Optional[Path] = None):
        from spotter.geometry import load_camera_calibration_json
        from spotter.paths import VITURE_CALIBRATION
        self.seq_dir = Path(seq_dir)
        rows = []
        for line in (self.seq_dir / "frames.txt").read_text().splitlines():
            if "," in line:
                ts, name = line.strip().split(",", 1)
                rows.append((int(ts) / 1000.0, name))   # us -> ms
        rows.sort(key=lambda r: r[0])
        if num_frames is not None and num_frames < len(rows):
            idx = np.round(np.linspace(0, len(rows) - 1, num_frames)).astype(int)
            rows = [rows[i] for i in idx]
        self.rows, self.realtime = rows, realtime
        self.K, self.dist, self.K_hw = load_camera_calibration_json(calibration or VITURE_CALIBRATION)
        self._i, self._t_start, self._ts0 = 0, None, None

    def reset(self) -> None:
        self._i, self._t_start, self._ts0 = 0, None, None

    def total(self) -> Optional[int]:
        return len(self.rows)

    def read(self) -> Optional[Frame]:
        if self._i >= len(self.rows):
            return None
        ts, name = self.rows[self._i]
        if self.realtime:
            if self._t_start is None:
                self._t_start, self._ts0 = time.monotonic(), ts
            wait = (ts - self._ts0) / 1000.0 - (time.monotonic() - self._t_start)
            if wait > 0:
                time.sleep(wait)
        img = cv2.imread(str(self.seq_dir / "img" / name), cv2.IMREAD_COLOR)
        if img is None:
            raise IOError(f"Cannot read {self.seq_dir / 'img' / name}")
        f = Frame(img, ts, self._i, gps=None, name=name)
        self._i += 1
        return f


def open_sequence(seq_dir: Union[str, Path], **kw) -> FrameSource:
    """Pick the recorded-sequence backend from the folder layout (Viture: frames.txt, ZED: data.csv)."""
    seq_dir = Path(seq_dir)
    if (seq_dir / "frames.txt").exists():
        return VitureSequenceSource(seq_dir, **kw)
    if (seq_dir / "data.csv").exists():
        return SequenceFrameSource(seq_dir, **kw)
    raise FileNotFoundError(f"{seq_dir}: neither frames.txt (Viture) nor data.csv (ZED) found")
