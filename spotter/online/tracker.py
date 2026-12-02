"""Live sequential Spotter tracker.

Port of the per-frame logic of models/spotter_wrapper.spotter_sequential_run
(adaptive radius, timestamp-based jump gate, 2D Kalman filter, road-graph recent
predictions in gps_off) without ground truth and without a recorded CSV: frames
and GPS are passed in one at a time.

Differences vs. the offline runner (deliberate):
  * no GT: gps_off starts from `start_latlon` (or the first GPS fix) instead of frame-0 GT;
  * no VIO odometry alignment (live sources have no VIO);
  * gps_on heading uses a time window over *new* GPS fixes (live GPS is ~1 Hz, frames ~30 Hz),
    where offline it is a 90-sample window over per-frame rows;
  * the offline runner is left untouched, so this is a re-implementation, not shared code.
"""
from __future__ import annotations

import sys
import time
from collections import deque
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch


from spotter.geo import latlon_to_utm, utm_to_latlon
from spotter.online.gate import filter_results
from spotter.geo import haversine_distance
from spotter.online.kalman import kf_init, kf_predict, kf_predict_directed, kf_pnp_sigma, kf_update

MAX_WALK_MPS = 2.5


def intrinsics_from_hfov(width: int, height: int, hfov_deg: float):
    """Pinhole K from horizontal FOV (no distortion). Approximate - calibrate for accuracy."""
    fx = (width / 2.0) / np.tan(np.radians(hfov_deg) / 2.0)
    K = np.array([[fx, 0, width / 2.0], [0, fx, height / 2.0], [0, 0, 1]], dtype=np.float32)
    return K, np.zeros(5, dtype=np.float32)


def bgr_to_tensor(img_bgr: np.ndarray, resize: int = 512) -> torch.Tensor:
    """Same preprocessing as inout.utils.load_image (RGB, INTER_AREA downscale, CHW float [0,1])."""
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    s = resize / max(h, w)
    if s < 1.0:
        img = cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
    img = np.ascontiguousarray(img.transpose(2, 0, 1))
    return torch.from_numpy(img).float().mul_(1.0 / 255.0)


class LiveTracker:
    def __init__(self, engine, K, dist, frame_hw, mode: str = "gps_on",
                 search_radius_m: float = 38.0, pnp_margin_m: float = 22.0,
                 use_kf: bool = True, use_road_graph: bool = True,
                 global_prefilter_k=None, sigma_q_scale: float = 1.0,
                 start_latlon: Optional[tuple] = None, percentile_exit: int = 70,
                 early_exit_candidates: int = 1):
        assert mode in ("gps_on", "gps_off")
        self.engine, self.mode = engine, mode
        self.K, self.dist, self.frame_hw = K, dist, frame_hw   # frame_hw = (H, W) the K refers to
        self.search_radius_m, self.pnp_margin_m = search_radius_m, pnp_margin_m
        self.use_kf, self.use_road_graph = use_kf, use_road_graph
        if global_prefilter_k is None and use_kf:     # settings of experiments/run_zed.py
            global_prefilter_k = {"gps_on": 20, "gps_off": 40}[mode]
        self.global_prefilter_k, self.sigma_q_scale = global_prefilter_k, sigma_q_scale
        self.start_latlon = start_latlon

        engine.neighbour_boosting = False
        engine.early_exit_candidates = early_exit_candidates
        engine.calibrate_thresholds(verbose=False, percentile_exit=percentile_exit)

        self.kf_state = None
        self.kf_zone = None
        self.kf_northern = None
        self.last_latlon = None
        self.last_ts_ms = None
        self.last_success_ts_ms = None
        self.radius_scale = 1.0
        self.running_heading = None
        self.recent_preds = deque(maxlen=5)
        self._gps_hist = deque()          # (t_s, easting, northing) of new fixes
        self._last_fix_ts = None
        self.n_frames = 0
        self.n_success = 0
        self.initialised = False

    # ── helpers ────────────────────────────────────────────────────────────
    def _update_heading(self, gps):
        if gps is None or gps.ts_ms == self._last_fix_ts:
            return
        self._last_fix_ts = gps.ts_ms
        e, n, _, _ = latlon_to_utm(gps.lat, gps.lon)
        self._gps_hist.append((gps.ts_ms / 1000.0, e, n))
        while self._gps_hist and self._gps_hist[-1][0] - self._gps_hist[0][0] > 6.0:
            self._gps_hist.popleft()
        if len(self._gps_hist) >= 2:
            t0, e0, n0 = self._gps_hist[0]
            t1, e1, n1 = self._gps_hist[-1]
            if t1 - t0 >= 1.0 and np.hypot(e1 - e0, n1 - n0) >= 2.0:
                self.running_heading = float(np.degrees(np.arctan2(e1 - e0, n1 - n0)) % 360)

    def _init_kf(self, lat, lon, sigma):
        e, n, self.kf_zone, ns = latlon_to_utm(lat, lon)
        self.kf_northern = (ns == "north")
        self.kf_state = kf_init(e, n, sigma_p0=sigma)

    # ── main entry ─────────────────────────────────────────────────────────
    def step(self, img_bgr: np.ndarray, ts_ms: float, gps=None, name: str = "live") -> dict:
        """Process one frame. Returns dict: success, lat, lon (filtered output), raw_lat/raw_lon,
        reason, timings_ms, plus the engine fields (inliers, ...)."""
        t_frame = time.perf_counter()
        self.n_frames += 1
        out = {"success": False, "lat": None, "lon": None, "reason": "", "timings_ms": {}}
        mode = self.mode

        if mode == "gps_on":
            self._update_heading(gps)
        if gps is None and mode == "gps_on":
            out["reason"] = "no GPS fix"
            return out

        # gps_off cold start: need a known start position (like frame-0 GT offline)
        if mode == "gps_off" and not self.initialised:
            start = self.start_latlon or ((gps.lat, gps.lon) if gps else None)
            if start is None:
                out["reason"] = "waiting for start position"
                return out
            if self.use_kf:
                self._init_kf(*start, 20.0)
            self.last_latlon = start
            self.last_ts_ms = self.last_success_ts_ms = ts_ms
            self.initialised = True
            self.n_success += 1
            out.update(success=True, lat=start[0], lon=start[1], reason="init")
            return out

        # KF predict
        t0 = time.perf_counter()
        dt_s = max((ts_ms - self.last_ts_ms) / 1000.0, 0.01) if self.last_ts_ms is not None else 1 / 15
        if self.use_kf and self.kf_state is not None:
            if mode == "gps_off":
                dt_succ = max((ts_ms - self.last_success_ts_ms) / 1000.0, dt_s) \
                    if self.last_success_ts_ms is not None else dt_s
                sq = MAX_WALK_MPS * np.sqrt(dt_succ * dt_s) * self.sigma_q_scale
                self.kf_state = kf_predict(self.kf_state, sigma_q=sq)
            else:
                sq = MAX_WALK_MPS * dt_s * self.sigma_q_scale
                if self.running_heading is not None:
                    speed = min((gps.speed_mps if gps.speed_mps else 1.0), MAX_WALK_MPS)
                    th = np.radians(self.running_heading)
                    self.kf_state = kf_predict_directed(self.kf_state, sq, speed * dt_s * np.sin(th),
                                                        speed * dt_s * np.cos(th))
                else:
                    self.kf_state = kf_predict(self.kf_state, sigma_q=sq)
        out["timings_ms"]["kf_predict"] = (time.perf_counter() - t0) * 1000

        # prior
        if mode == "gps_on":
            prior, noise = (gps.lat, gps.lon), (gps.accuracy_m or 10.0)
        else:
            noise = 0.0
            if self.use_kf and self.kf_state is not None:
                prior = utm_to_latlon(self.kf_state["x"][0], self.kf_state["x"][1],
                                      self.kf_zone, self.kf_northern)
            else:
                prior = self.last_latlon

        # engine
        t0 = time.perf_counter()
        tensor = bgr_to_tensor(img_bgr)
        out["timings_ms"]["preprocess"] = (time.perf_counter() - t0) * 1000
        seq = (mode == "gps_off") and self.use_road_graph
        meta = {"filename": name, "latitude": prior[0], "longitude": prior[1],
                "K": self.K, "distCoeffs": self.dist, "K_hw": self.frame_hw,
                "heading": None}
        t0 = time.perf_counter()
        res = self.engine.run(
            query_img_path=name, query_img_tensor=tensor, prior_location=prior,
            sequential=seq,
            search_radius_meters=self.search_radius_m * self.radius_scale + noise,
            expected_advanced_m=0, use_nearby_images=True, frame_meta=meta,
            plot=False, verbose=False, global_prefilter_k=self.global_prefilter_k,
            recent_predictions=list(self.recent_preds) if seq else None,
            is_in_street=None, prior_heading=self.running_heading)
        out["timings_ms"]["engine"] = (time.perf_counter() - t0) * 1000
        if isinstance(res, dict):
            for k, v in res.get("timings_ms", {}).items():
                if isinstance(v, (int, float)):
                    out["timings_ms"][f"engine.{k}"] = v

        # jump gate
        speed = min(((gps.speed_mps if gps and gps.speed_mps else None) or MAX_WALK_MPS) * 1.5, MAX_WALK_MPS)
        if mode == "gps_on":
            thr = noise + speed * max(dt_s, 0.0) + self.pnp_margin_m if self.last_ts_ms is not None \
                else noise + self.pnp_margin_m + 1.0
        else:
            thr = speed * max((ts_ms - self.last_success_ts_ms) / 1000.0, 0.0) + self.pnp_margin_m \
                if self.last_success_ts_ms is not None else self.search_radius_m
        plat, plon = res.get("lat", float("nan")), res.get("lon", float("nan"))
        finite = np.isfinite(plat) and np.isfinite(plon)
        jump = haversine_distance(prior[0], prior[1], plat, plon) if finite else float("inf")
        ok, reason = filter_results(res, {"jump": jump, "jump_threshold": thr, "max_conf": np.inf},
                                    verbose=False)

        # KF update / store
        if ok:
            pe, pn, zone, ns = latlon_to_utm(plat, plon)
            out["raw_lat"], out["raw_lon"] = plat, plon
            if self.use_kf:
                sr = kf_pnp_sigma(res)
                if self.kf_state is None:
                    self.kf_state = kf_init(pe, pn, sigma_p0=max(sr * 2, 20.0))
                    self.kf_zone, self.kf_northern = zone, (ns == "north")
                self.kf_state = kf_update(self.kf_state, [pe, pn], sr)
                olat, olon = utm_to_latlon(*self.kf_state["x"], self.kf_zone, self.kf_northern)
            else:
                olat, olon = plat, plon
            self.last_latlon, self.last_success_ts_ms = (olat, olon), ts_ms
            self.n_success += 1
            self.radius_scale = max(0.5, self.radius_scale * 0.85)
            if seq and self.engine._gsv_graph is not None:
                self.recent_preds.append((olat, olon, self.engine._compute_node((olat, olon))))
            out.update(success=True, lat=olat, lon=olon, reason="ok")
        else:
            self.radius_scale = min(2.0, self.radius_scale * 1.3)
            out["reason"] = reason
        if isinstance(res, dict) and "debug_q_xy" in res:
            out["match_dbg"] = {k: res[k] for k in ("debug_q_xy", "debug_r_xy", "debug_sources", "debug_inlier_mask")}
        out["prop_lat"], out["prop_lon"] = (plat, plon) if finite else (None, None)   # proposed (PnP), gated or not
        for k in ("inliers", "reproj_rmse_px", "confidence_score", "matches", "reference_matches", "reference_file"):
            if isinstance(res, dict) and k in res:
                out[k] = res[k]
        self.last_ts_ms = ts_ms
        out["jump_m"], out["jump_thr_m"], out["prior"] = jump, thr, prior
        out["timings_ms"]["total"] = (time.perf_counter() - t_frame) * 1000
        return out
