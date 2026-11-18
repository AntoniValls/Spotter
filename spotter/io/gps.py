"""Live GPS sources.

SensorServerGPS reads a phone running the SensorServer Android app over WebSocket.
The message format is parsed tolerantly (see _parse); the URL is passed in by the user
because it depends on the app version / chosen sensor.
"""
from __future__ import annotations

import json
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional


@dataclass
class GPSFix:
    lat: float
    lon: float
    accuracy_m: float = 10.0
    speed_mps: Optional[float] = None
    ts_ms: float = 0.0        # time.monotonic()*1000 when received


class GPSSource(ABC):
    @abstractmethod
    def latest(self) -> Optional[GPSFix]:
        """Most recent fix, or None if none received yet."""

    def start(self) -> None:
        pass

    def close(self) -> None:
        pass


class FixedGPS(GPSSource):
    """Constant position (testing / stationary demo)."""

    def __init__(self, lat: float, lon: float, accuracy_m: float = 5.0):
        self._fix = GPSFix(lat, lon, accuracy_m)

    def latest(self):
        self._fix.ts_ms = time.monotonic() * 1000.0
        return self._fix


def _parse(msg: str) -> Optional[GPSFix]:
    """Accepts {"values":[lat,lon,alt,...]} (SensorServer style) or a dict with
    latitude/longitude (+ optional accuracy, speed) keys."""
    try:
        d = json.loads(msg)
    except ValueError:
        return None
    lat = lon = acc = spd = None
    if isinstance(d, dict):
        if "latitude" in d and "longitude" in d:
            lat, lon = d["latitude"], d["longitude"]
            acc, spd = d.get("accuracy"), d.get("speed")
        elif isinstance(d.get("values"), list) and len(d["values"]) >= 2:
            v = d["values"]
            lat, lon = v[0], v[1]
            acc = d.get("accuracy") if isinstance(d.get("accuracy"), (int, float)) else None
    try:
        lat, lon = float(lat), float(lon)
    except (TypeError, ValueError):
        return None
    if not (-90 <= lat <= 90 and -180 <= lon <= 180) or (lat == 0 and lon == 0):
        return None
    return GPSFix(lat, lon, float(acc) if acc else 10.0,
                  float(spd) if isinstance(spd, (int, float)) else None,
                  time.monotonic() * 1000.0)


class SensorServerGPS(GPSSource):
    """Background WebSocket client; reconnects automatically."""

    def __init__(self, url: str, max_age_s: float = 5.0):
        self.url, self.max_age_s = url, max_age_s
        self._fix: Optional[GPSFix] = None
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True, name="gps-ws")

    def start(self) -> None:
        self._th.start()

    def _run(self) -> None:
        import websocket  # websocket-client
        while not self._stop.is_set():
            try:
                ws = websocket.create_connection(self.url, timeout=5)
                ws.settimeout(5)
                while not self._stop.is_set():
                    fix = _parse(ws.recv())
                    if fix is not None:
                        self._fix = fix
            except Exception as e:  # noqa: BLE001 - keep retrying
                print(f"[gps] {type(e).__name__}: {e} - retrying in 2 s")
                self._stop.wait(2.0)

    def latest(self) -> Optional[GPSFix]:
        f = self._fix
        if f is None or (time.monotonic() * 1000.0 - f.ts_ms) / 1000.0 > self.max_age_s:
            return None   # stale fix is treated as no fix
        return f

    def close(self) -> None:
        self._stop.set()
