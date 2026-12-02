"""VIO poses (Sqrt-VINS, from vio/vio_replay) for the GPS-free tracker.

The CSV has one row per processed camera frame: t_s, px, py, pz, qx, qy, qz, qw, valid, in_drift, with
the position of the IMU in the VIO global frame (metres, gravity-aligned, arbitrary yaw). t_s is on the
recording clock, i.e. frame ts_ms / 1000 for a Viture sequence.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import numpy as np


class VioTrack:
    """Horizontal VIO position (x, y) interpolated at arbitrary timestamps."""

    def __init__(self, csv_path: Union[str, Path], max_gap_s: float = 0.5):
        d = np.genfromtxt(csv_path, delimiter=",", names=True)
        ok = (d["valid"] > 0) & (d["in_drift"] == 0)        # a drifting estimate is not used
        self.t = d["t_s"][ok]
        self.xy = np.stack([d["px"][ok], d["py"][ok]], axis=1)
        if len(self.t) < 2:
            raise ValueError(f"{csv_path}: fewer than 2 usable VIO poses")
        self.max_gap_s = max_gap_s

    def at(self, ts_ms: float) -> Optional[np.ndarray]:
        """(x, y) at ts_ms, or None outside the track or across a gap longer than max_gap_s."""
        t = ts_ms / 1000.0
        if t < self.t[0] or t > self.t[-1]:
            return None
        i = int(np.searchsorted(self.t, t))
        if i == 0:
            return self.xy[0].copy()
        t0, t1 = self.t[i - 1], self.t[i]
        if t1 - t0 > self.max_gap_s:
            return None
        a = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
        return (1 - a) * self.xy[i - 1] + a * self.xy[i]


def fit_yaw(vio_xy: np.ndarray, en: np.ndarray, w: np.ndarray, iters: int = 3, huber_m: float = 8.0):
    """Rotation about the vertical that maps VIO (x, y) onto UTM (easting, northing).

    Weighted 2-D Procrustes (rotation only: VIO is metric), reweighted a few times so that wrong PnP
    fixes do not pull the heading.  Returns (theta_rad, rms_residual_m, baseline_m).
    """
    w0 = w.astype(float)
    wt = w0.copy()
    for _ in range(iters + 1):
        ws = wt / wt.sum()
        mx, my = ws @ vio_xy, ws @ en
        x, y = vio_xy - mx, en - my
        theta = np.arctan2(np.sum(wt * (x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0])),
                           np.sum(wt * (x[:, 0] * y[:, 0] + x[:, 1] * y[:, 1])))
        c, s = np.cos(theta), np.sin(theta)
        r = np.linalg.norm(y - np.stack([c * x[:, 0] - s * x[:, 1], s * x[:, 0] + c * x[:, 1]], axis=1), axis=1)
        wt = w0 / (1.0 + (r / huber_m) ** 2)                      # IRLS: down-weight far fixes
    rms = 1.4826 * float(np.median(r))                            # robust residual: ignores the wrong fixes
    baseline = float(np.max(np.linalg.norm(vio_xy[:, None] - vio_xy[None], axis=2)))
    return float(theta), rms, baseline
