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
    def __init__(self, engine, K, dist, frame_hw, params, mode: str = "gps_on",
                 use_kf: bool = True, use_road_graph: bool = True,
                 start_latlon: Optional[tuple] = None, vio=None):
        """`params` is a spotter.params.Params: the values are read every frame, so they can change live."""
        assert mode in ("gps_on", "gps_off")
        self.engine, self.mode, self.P = engine, mode, params
        self.K, self.dist, self.frame_hw = K, dist, frame_hw   # frame_hw = (H, W) the K refers to
        self.use_kf, self.use_road_graph = use_kf, use_road_graph
        self.start_latlon = start_latlon
        self.vio = vio

        engine.neighbour_boosting = False
        self.apply_params()
        engine.calibrate_thresholds(verbose=False, percentile_exit=params.percentile_exit)
        self._calibrated_percentile = params.percentile_exit
        self.reset()

    def apply_params(self) -> None:
        """Push the values that live inside the engine's models (the rest is read where it is used)."""
        P, e = self.P, self.engine
        e.filter_threshold = P.filter_threshold
        if e.matcher is not None:
            e.matcher.conf.filter_threshold = P.filter_threshold
        e.extractor.conf.detection_threshold = P.detection_threshold
        e.extractor.conf.max_num_keypoints = int(P.max_keypoints)
        e.early_exit_candidates = int(P.early_exit_candidates)
        e.pnp_reproj_error, e.pnp_iterations = float(P.pnp_reproj_error), int(P.pnp_iterations)
        e.prefilter_gap, e.prefilter_min_keep = float(P.prefilter_gap), int(P.prefilter_min_keep)

    def recalibrate_if_needed(self) -> None:
        """The early-exit percentile changed: recompute the thresholds (takes a few seconds)."""
        if self.P.percentile_exit != self._calibrated_percentile:
            self.engine.calibrate_thresholds(verbose=False, percentile_exit=self.P.percentile_exit)
            self._calibrated_percentile = self.P.percentile_exit

    def _prefilter_k(self):
        k = int(self.P.prefilter_k)
        if k > 0:
            return k
        return {"gps_on": 20, "gps_off": 40}[self.mode] if self.use_kf else None   # settings of run_zed.py

    def reset(self) -> None:
        """Forget the run (filter, alignment, counters) but keep the engine and its calibration."""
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
        # VIO motion model (gps_off): replaces the random-walk predict step once the VIO frame is aligned to UTM
        self.vio_prev = None              # VIO (x, y) at the previous frame
        self.vio_theta = None             # rotation VIO frame -> (easting, northing), rad
        self.vio_rms = None
        self._vio_fixes = deque(maxlen=300)   # (t_s, vio_xy, [easting, northing], weight) of accepted PnP fixes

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

    def _add_vio_fix(self, t_s, vio_xy, en, sigma_r):
        """Store an accepted PnP fix and re-estimate the yaw that aligns the VIO frame to UTM."""
        from spotter.io.vio import fit_yaw
        # one fix per metre walked (VIO distance), not per frame: a 90 s window then spans the whole walk
        # instead of the last ~10 s, which is what the yaw needs (a short baseline gives a noisy heading)
        if self._vio_fixes and np.hypot(*(np.asarray(vio_xy, float) - self._vio_fixes[-1][1])) < self.P.vio_fix_spacing_m:
            return
        self._vio_fixes.append((t_s, np.asarray(vio_xy, float), np.asarray(en, float), 1.0 / sigma_r ** 2))
        while self._vio_fixes and t_s - self._vio_fixes[0][0] > self.P.vio_window_s:
            self._vio_fixes.popleft()
        if len(self._vio_fixes) < self.P.vio_min_fixes:
            return
        v = np.stack([f[1] for f in self._vio_fixes])
        e = np.stack([f[2] for f in self._vio_fixes])
        w = np.array([f[3] for f in self._vio_fixes])
        theta, rms, baseline = fit_yaw(v, e, w, huber_m=self.P.vio_huber_m)
        if baseline >= self.P.vio_min_baseline_m and rms < self.P.vio_max_rms_m:       # enough walked distance, and the fixes agree with it
            self.vio_theta, self.vio_rms = theta, rms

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
                self._init_kf(*start, self.P.kf_init_sigma_m)
            self.last_latlon = start
            self.last_ts_ms = self.last_success_ts_ms = ts_ms
            self.initialised = True
            self.vio_prev = self.vio.at(ts_ms) if (self.vio is not None and mode == "gps_off") else None
            self.n_success += 1
            out.update(success=True, lat=start[0], lon=start[1], reason="init")
            return out

        # VIO displacement since the previous frame (gps_off only)
        vio_xy = self.vio.at(ts_ms) if (self.vio is not None and mode == "gps_off") else None
        d_vio = (vio_xy - self.vio_prev) if (vio_xy is not None and self.vio_prev is not None) else None
        self.vio_prev = vio_xy
        vio_active = False

        # KF predict
        t0 = time.perf_counter()
        dt_s = max((ts_ms - self.last_ts_ms) / 1000.0, 0.01) if self.last_ts_ms is not None else 1 / 15
        if self.use_kf and self.kf_state is not None:
            if mode == "gps_off" and d_vio is not None and self.vio_theta is not None:
                c, s = np.cos(self.vio_theta), np.sin(self.vio_theta)
                de, dn = c * d_vio[0] - s * d_vio[1], s * d_vio[0] + c * d_vio[1]
                dist = float(np.hypot(*d_vio))
                # variance grows with the distance walked, not with time: frame-rate independent
                self.kf_state = kf_predict_directed(self.kf_state, self.P.vio_sigma_m * np.sqrt(dist + 1e-3), de, dn)
                vio_active = True
            elif mode == "gps_off":
                dt_succ = max((ts_ms - self.last_success_ts_ms) / 1000.0, dt_s) \
                    if self.last_success_ts_ms is not None else dt_s
                sq = self.P.max_walk_mps * np.sqrt(dt_succ * dt_s) * self.P.sigma_q_scale
                self.kf_state = kf_predict(self.kf_state, sigma_q=sq)
            else:
                sq = self.P.max_walk_mps * dt_s * self.P.sigma_q_scale
                if self.running_heading is not None:
                    speed = min((gps.speed_mps if gps.speed_mps else 1.0), self.P.max_walk_mps)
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
            search_radius_meters=self.P.search_radius_m * self.radius_scale + noise,
            expected_advanced_m=0, topK=int(self.P.top_k), use_nearby_images=self.P.nearby_images,
            nearby_max_images=int(self.P.nearby_max_images), frame_meta=meta,
            plot=False, verbose=False, global_prefilter_k=self._prefilter_k(),
            recent_predictions=list(self.recent_preds) if seq else None,
            is_in_street=None, prior_heading=self.running_heading,
            heading_tolerance=self.P.heading_tolerance_deg)
        out["timings_ms"]["engine"] = (time.perf_counter() - t0) * 1000
        if isinstance(res, dict):
            for k, v in res.get("timings_ms", {}).items():
                if isinstance(v, (int, float)):
                    out["timings_ms"][f"engine.{k}"] = v

        # jump gate
        speed = min(((gps.speed_mps if gps and gps.speed_mps else None) or self.P.max_walk_mps) * self.P.gate_speed_factor,
                    self.P.max_walk_mps)
        if mode == "gps_on":
            thr = noise + speed * max(dt_s, 0.0) + self.P.pnp_margin_m if self.last_ts_ms is not None \
                else noise + self.P.pnp_margin_m + 1.0
        elif vio_active:
            # the prior already moves with the VIO: it can only be off by its own uncertainty plus the PnP error
            thr = self.P.pnp_margin_m + self.P.gate_vio_sigmas * float(np.sqrt(max(self.kf_state["P"][0, 0], self.kf_state["P"][1, 1])))
        else:
            thr = speed * max((ts_ms - self.last_success_ts_ms) / 1000.0, 0.0) + self.P.pnp_margin_m \
                if self.last_success_ts_ms is not None else self.P.search_radius_m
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
                sr = kf_pnp_sigma(res, scale=self.P.kf_pnp_scale, sigma_min=self.P.kf_pnp_sigma_min,
                                   sigma_max=self.P.kf_pnp_sigma_max)
                if self.kf_state is None:
                    self.kf_state = kf_init(pe, pn, sigma_p0=max(sr * 2, self.P.kf_init_sigma_m))
                    self.kf_zone, self.kf_northern = zone, (ns == "north")
                self.kf_state = kf_update(self.kf_state, [pe, pn], sr)
                if vio_xy is not None:
                    self._add_vio_fix(ts_ms / 1000.0, vio_xy, (pe, pn), sr)
                olat, olon = utm_to_latlon(*self.kf_state["x"], self.kf_zone, self.kf_northern)
            else:
                olat, olon = plat, plon
            self.last_latlon, self.last_success_ts_ms = (olat, olon), ts_ms
            self.n_success += 1
            self.radius_scale = max(self.P.radius_min_scale, self.radius_scale * self.P.radius_shrink)
            if seq and self.engine._gsv_graph is not None:
                self.recent_preds.append((olat, olon, self.engine._compute_node((olat, olon))))
            out.update(success=True, lat=olat, lon=olon, reason="ok")
        else:
            self.radius_scale = min(self.P.radius_max_scale, self.radius_scale * self.P.radius_grow)
            out["reason"] = reason
        if isinstance(res, dict) and "debug_q_xy" in res:
            out["match_dbg"] = {k: res[k] for k in ("debug_q_xy", "debug_r_xy", "debug_sources", "debug_inlier_mask")}
        out["prop_lat"], out["prop_lon"] = (plat, plon) if finite else (None, None)   # proposed (PnP), gated or not
        for k in ("inliers", "reproj_rmse_px", "confidence_score", "matches", "reference_matches", "reference_file", "yaw"):
            if isinstance(res, dict) and k in res:
                out[k] = res[k]
        self.last_ts_ms = ts_ms
        out["jump_m"], out["jump_thr_m"], out["prior"] = jump, thr, prior
        out["vio_active"] = vio_active
        out["vio_theta_deg"] = float(np.degrees(self.vio_theta)) if self.vio_theta is not None else None
        out["vio_rms_m"], out["vio_fixes"] = self.vio_rms, len(self._vio_fixes)
        out["timings_ms"]["total"] = (time.perf_counter() - t_frame) * 1000
        return out
