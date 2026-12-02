"""Top-down map on OpenStreetMap tiles (tiles cached in tmp/osm_tiles), shared by the dev UI and the plots.

lat/lon -> pixel of the square map image `base` (database viewpoints already drawn in grey).
"""
from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np


def db_latlon_from_features(features_dir) -> np.ndarray:
    """(N, 2) lat/lon of the database viewpoints, read from the feature file names (no model loading)."""
    pts = [[float(m.group(1)), float(m.group(2))]
           for f in Path(features_dir).glob("*.pkl") if (m := re.search(r"image_(-?[\d.]+)_(-?[\d.]+)_", f.name))]
    if not pts:
        raise FileNotFoundError(f"no feature pickles with lat/lon names in {features_dir}")
    return np.unique(np.array(pts), axis=0)


class TrajectoryMap:
    """Top-down panel on OpenStreetMap tiles: database viewpoints (grey), raw PnP
    fixes (orange), filtered trajectory (green) and the current position (red)."""

    TILE_URL = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"

    def __init__(self, db_latlon, size=720, pad_frac=0.08, max_zoom=19):
        self.size = size
        lat_lo, lon_lo = db_latlon.min(0)
        lat_hi, lon_hi = db_latlon.max(0)
        # square extent in Web-Mercator world units (0..1), centred on the database
        x0, y1 = self._merc(lat_lo, lon_lo)
        x1, y0 = self._merc(lat_hi, lon_hi)
        span = max(x1 - x0, y1 - y0) * (1 + 2 * pad_frac)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        self.ox, self.oy, self.span = cx - span / 2, cy - span / 2, span
        z = max_zoom
        while span * 256 * 2 ** z > 1.5 * size and z > 1:      # ~1.5x oversampling is plenty
            z -= 1
        self.base = self._tiles(z)
        for lat, lon in db_latlon:
            cv2.circle(self.base, self._px(lat, lon), 3, (90, 90, 90), -1, cv2.LINE_AA)
        self.track, self.raw = [], []

    @staticmethod
    def _merc(lat, lon):
        x = (lon + 180.0) / 360.0
        y = (1 - np.log(np.tan(np.radians(lat)) + 1 / np.cos(np.radians(lat))) / np.pi) / 2
        return x, y

    def _px(self, lat, lon):
        x, y = self._merc(lat, lon)
        return (int((x - self.ox) / self.span * self.size), int((y - self.oy) / self.span * self.size))

    def _tiles(self, z):
        import requests
        from spotter.paths import TMP
        cache = TMP / "osm_tiles"
        cache.mkdir(parents=True, exist_ok=True)
        n = 2 ** z
        tx0, tx1 = int(self.ox * n), int((self.ox + self.span) * n)
        ty0, ty1 = int(self.oy * n), int((self.oy + self.span) * n)
        mosaic = np.full(((ty1 - ty0 + 1) * 256, (tx1 - tx0 + 1) * 256, 3), 40, np.uint8)
        ok = 0
        for tx in range(tx0, tx1 + 1):
            for ty in range(ty0, ty1 + 1):
                f = cache / f"{z}_{tx}_{ty}.png"
                try:
                    if not f.exists():
                        r = requests.get(self.TILE_URL.format(z=z, x=tx, y=ty), timeout=10,
                                         headers={"User-Agent": "spotter-research-viewer/0.1"})
                        r.raise_for_status()
                        f.write_bytes(r.content)
                    t = cv2.imread(str(f))
                    mosaic[(ty - ty0) * 256:(ty - ty0 + 1) * 256, (tx - tx0) * 256:(tx - tx0 + 1) * 256] = t
                    ok += 1
                except Exception as e:                       # offline / blocked: dark fallback tile
                    print(f"[map] tile {z}/{tx}/{ty} unavailable: {e}")
        print(f"[map] zoom {z}, {ok}/{(tx1 - tx0 + 1) * (ty1 - ty0 + 1)} OSM tiles")
        # crop mosaic to [ox, ox+span] x [oy, oy+span] and resize to the panel
        cx0, cy0 = int((self.ox * n - tx0) * 256), int((self.oy * n - ty0) * 256)
        side = int(self.span * n * 256)
        crop = mosaic[cy0:cy0 + side, cx0:cx0 + side]
        img = cv2.resize(crop, (self.size, self.size), interpolation=cv2.INTER_AREA)
        cv2.putText(img, "(c) OpenStreetMap contributors", (self.size - 215, self.size - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (40, 40, 40), 1, cv2.LINE_AA)
        return img

    def draw(self, r):
        if r.get("raw_lat") is not None:
            self.raw.append(self._px(r["raw_lat"], r["raw_lon"]))
        if r["success"]:
            self.track.append(self._px(r["lat"], r["lon"]))
        img = self.base.copy()
        for p in self.raw:
            cv2.circle(img, p, 3, (0, 140, 255), -1, cv2.LINE_AA)
        if len(self.track) > 1:
            cv2.polylines(img, [np.array(self.track, np.int32)], False, (0, 200, 0), 3, cv2.LINE_AA)
        if self.track:
            cv2.circle(img, self.track[-1], 8, (0, 0, 255), -1, cv2.LINE_AA)
            cv2.circle(img, self.track[-1], 8, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(img, "grey: GSV viewpoints  orange: raw PnP  green: filtered", (8, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1, cv2.LINE_AA)
        return img
