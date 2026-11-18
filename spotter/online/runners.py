import json
import sys
from pathlib import Path


import random
from collections import deque
from PIL import Image
import numpy as np
import time
from concurrent.futures import ThreadPoolExecutor
from spotter.io.utils import Tee, load_image
from spotter.online.engine import Spotter
from spotter.metrics import evaluate
from spotter.online.gate import filter_results
from spotter.geo import haversine_distance, latlon_to_utm
from spotter.online.kalman import kf_init, kf_pnp_sigma, kf_predict, kf_predict_directed, kf_update
from spotter.io.zed_sequence import load_sequence_zed
from concurrent.futures import Future
from spotter.geo import utm_to_latlon
from spotter.viz import plot_filter_by_graph_debug

"""
Functions that allows you to run SPOTTER:
It can be runned in two modes:
    1) Random mode: randomly selects an image, shows it,
    and asks if you want to localize it, skip, or advance to the next one.
    2) Sequential mode: runs through the whole sequence and 
    localizes frames that are spaced by a certain distance (e.g., every 20m). 
    If a frame fails, it retries the same target until it succeeds before advancing.
    Finally it evaluates the results and saves them to a file.
"""

def load_sequence(base_path, verbose=True):
    """Default sequence loader: a recorded ZED sequence directory (data.csv + images).
    localization.py rebinds this (e.g. to inject synthetic GPS noise)."""
    return load_sequence_zed(Path(base_path), verbose=verbose)


def spotter_single(engine,
                base_path,
                entry,
                sequential,
                prior_location=None,
                search_radius_meters=30.0,
                expected_advanced_m=0,
                plot=True,
                verbose=True,
                global_prefilter_k=25,
                recent_predictions=None,
                is_in_street=None,
                prior_heading=None,
                query_img_tensor=None, 
    ):
    """
    Basic single run. Spotter engine must be pre-loaded and passed in. "
    Returns the localization result dict.
    """

    image_path = Path(entry["image_path"])

    if verbose:
        print("=" * 70)
        print(f"Running localization on: {entry['filename']}. ")

    # Run localization
    result = engine.run(
        query_img_path=str(image_path),
        query_img_tensor=query_img_tensor,
        prior_location=prior_location or (entry["latitude"], entry["longitude"]),
        sequential=sequential,
        search_radius_meters=search_radius_meters,
        expected_advanced_m=expected_advanced_m,
        use_nearby_images=True,
        frame_meta=entry,
        plot=plot,
        verbose=verbose,
        global_prefilter_k=global_prefilter_k,
        recent_predictions=recent_predictions,
        is_in_street=is_in_street,
        prior_heading=prior_heading,
    )

    if isinstance(result, dict):
        result["image_path"] = str(image_path)

    return result




def spotter_single_run(
    base_path,
    prior_noise_m=10.0,
    seed=42,
    search_radius_meters=10.0,
    global_prefilter_k=15,
    building_restriction=False,
    num_frames=None,
    eval=True,
    log=True,
    verbose=True,
    features_folder=None,
    percentile_exit=70,
    early_exit_candidates=1):
    """
    Localize every frame in the sequence independently (no sequentialization).

    Each frame is treated as a completely standalone prediction.  The prior is
    the GT position with optional Gaussian noise (gps_on style).  No state is
    propagated between frames: no prior reliability, no success/failure
    streaks, no jump filter, no adaptive thresholds.

    Parameters
    ----------
    base_path : Path
    prior_noise_m : float
        Std-dev of Gaussian noise added to the GT prior (metres).  0 = exact GT.
    seed : int or None
        NumPy random seed for reproducible noise draws.
    search_radius_meters : float
        Fixed candidate search radius around the prior (metres).
    global_prefilter_k : int
        Number of top-K candidates kept by the global descriptor pre-filter.
    building_restriction : bool
    eval : bool
        If True, calls evaluate() and prints metrics to console.
    log : bool
        If True, tees stdout to a log file.
    verbose : bool

    Returns
    -------
    dict  (same format as spotter_sequential_run)
    """
    if log:
        _log_path = base_path.parent / "logs" / "spotter_single_run.log"
        _tee = Tee(_log_path)
        print(f"Logging to: {_log_path}\n")

    valid_entries = load_sequence(base_path, verbose)

    if num_frames is not None and num_frames < len(valid_entries):
        indices = np.linspace(0, len(valid_entries) - 1, num_frames, dtype=int)
        valid_entries = [valid_entries[i] for i in indices]
        if verbose:
            print(f"Subsampled to {len(valid_entries)} frames (num_frames={num_frames})")

    if verbose:
        print("Using SPOTTER model (single-frame independent mode)\n")

    engine = Spotter(
        features_folder=features_folder or str(base_path / "features"),
        building_restriction=building_restriction,
        detection_threhold=0.1,
        filter_threshold=0.1,
        use_netvlad=True,
        force_cpu=False)

    engine.load_database()
    engine.early_exit_candidates = early_exit_candidates
    engine.neighbour_boosting = False

    engine.calibrate_thresholds(
        verbose=verbose,
        percentile_exit=percentile_exit)

    if seed is not None:
        np.random.seed(seed)

    result_dict = {}
    attempted_frames = 0
    start_time = time.time()

    for idx, entry in enumerate(valid_entries):
        gt_lat = entry.get('gt_lat', entry['latitude'])
        gt_lon = entry.get('gt_lon', entry['longitude'])

        # Build noisy prior
        if "gps_lat" in entry and "gps_lon" in entry:
            # Use real GPS position directly — noise is already present
            prior = (entry["gps_lat"], entry["gps_lon"])
            prior_noise_m = entry['gps_accuracy_m'] 

        elif prior_noise_m > 0.0:
            # Simulate GPS noise around GT when no real GPS is available
            lat_noise = np.random.normal(0, prior_noise_m / 111_320)
            lon_noise = np.random.normal(0, prior_noise_m / (111_320 * np.cos(np.radians(gt_lat))))
            prior = (gt_lat + lat_noise, gt_lon + lon_noise)
        else:
            prior = (gt_lat, gt_lon)

        if verbose:
            progress = (idx / len(valid_entries)) * 100
            filled = int(progress)
            print(f"\r|{'='*filled}>{' '*(100-filled)}| {progress:.1f}%  "
                  f"Frame {idx+1}/{len(valid_entries)}", end="", flush=True)

        attempted_frames += 1
        res = spotter_single(
            engine, base_path, entry,
            sequential=False,
            prior_location=prior,
            search_radius_meters=search_radius_meters+prior_noise_m,
            expected_advanced_m=0,
            plot=False,
            verbose=False,
            global_prefilter_k=global_prefilter_k,
            recent_predictions=None,
            is_in_street=None,
        )

        pred_lat = res.get("lat", float("nan"))
        pred_lon = res.get("lon", float("nan"))
        # Always store the entry so evaluate() has the full GT trajectory.
        # Inject GT fields in case the engine didn't propagate them.
        if not isinstance(res, dict):
            res = {}
        res.setdefault("gt_lat",  gt_lat)
        res.setdefault("gt_lon",  gt_lon)
        res.setdefault("gt_yaw",  entry.get("heading"))
        if np.isfinite(pred_lat) and np.isfinite(pred_lon):
            res["_seq_order"] = idx
            result_dict[entry['filename']] = res
        else:
            # Failed frame — store GT only (no lat/lon) so the trajectory is complete
            result_dict[entry['filename']] = {
                "gt_lat": gt_lat, "gt_lon": gt_lon,
                "gt_yaw": entry.get("gt_yaw"),
                "_seq_order": idx,
            }

    if verbose:
        print()  # newline after progress bar

    end_time = time.time()
    processed_count = sum(
        1 for v in result_dict.values()
        if isinstance(v, dict) and v.get("lat") is not None
    )

    if attempted_frames > 0:
        fps = attempted_frames / (end_time - start_time)
        result_dict["fps"] = fps
        result_dict["frames_attempted"] = attempted_frames
        result_dict["frames_localized"] = processed_count
        result_dict["segment_success_rate"] = processed_count / attempted_frames * 100
        result_dict["model"] = "Spotter"
        result_dict["mode"] = "gps_on_single"
        result_dict["prior_noise_m"] = prior_noise_m

        if verbose:
            print(f"\n{'='*70}")
            print(f"Summary: {processed_count}/{attempted_frames} frames localized")
            print(f"Localization rate: {result_dict['segment_success_rate']:.1f}%")
            print(f"Processing speed: {fps:.2f} frames/sec")
            print(f"{'='*70}\n")
    else:
        if verbose:
            print("No frames were successfully processed.")

    if eval:
        evaluate(result_dict, base_path / "results" / "spotter_single", sequential=False)

    if log:
        _tee.close()

    return result_dict

def spotter_sequential_run(
    base_path,
    num_frames=None,
    mode="gps_on",
    building_restriction=False,
    prior_noise_m=0.0,
    seed=42,
    eval=True,
    plot=False,
    log=True,
    verbose=True,
    features_folder=None,
    max_conf=0.12,
    search_radius_meters=38.0,
    global_prefilter_k=None,
    use_kf=True,
    engine=None,
    percentile_exit=70,
    early_exit_candidates=1,
    pnp_margin_m=22.0,
    timing_analysis=False,
    sigma_q_scale=1.0,
    kf_gate_mult=3.0,
    use_road_graph=True,
    ):
    """
    Localise every frame in the sequence, one by one.

    Each frame is searched with the GPS prior at full radius.  After a
    successful prediction, the result position is stored and can be used
    in future layers to add temporal consistency filtering.
    """
    if log:
        _log_path = base_path.parent / "logs" / f"spotter_{mode}.log"
        _tee = Tee(_log_path)
        print(f"Logging to: {_log_path}\n")

    valid_entries = load_sequence(base_path, verbose)

    # Subsample equally if requested
    if num_frames is not None and num_frames < len(valid_entries):
        indices = np.round(np.linspace(0, len(valid_entries) - 1, num_frames)).astype(int)
        valid_entries = [valid_entries[i] for i in indices]
        if verbose:
            print(f"Subsampled to {len(valid_entries)} frames (num_frames={num_frames})\n")

    valid_entries = [dict(e, _seq_order=i) for i, e in enumerate(valid_entries)]
    n_total = len(valid_entries)

    if verbose:
        print(f"Using SPOTTER model — {n_total} frames to process\n")

    if engine is None:
        engine = Spotter(
            features_folder=features_folder or str(base_path / "features"),
            building_restriction=building_restriction,
            use_netvlad=True,
            detection_threhold=0.1,
            filter_threshold=0.1,
            force_cpu=False)
        engine.load_database()

    engine.neighbour_boosting = False
    engine.early_exit_candidates = early_exit_candidates
    engine.calibrate_thresholds(verbose=verbose, percentile_exit=percentile_exit)

    if seed is not None:
        np.random.seed(seed)

    # PnP from a single GSV view can produce 10-15m residual even on a correct
    # match due to feature localization noise. This margin keeps valid predictions
    # from being rejected while still catching wrong-image outliers.
    _PNP_MARGIN_M   = pnp_margin_m
    _MAX_WALK_MPS   = 2.5   # conservative cap in case GPS speed is unavailable

    result_dict = {}
    last_latlon = None          # last successful prediction position (raw)
    last_ts_ms  = None          # timestamp of previous frame (for GPS+ inter-frame dt)
    last_success_ts_ms = None   # timestamp of last successful prediction (for GPS- dt)
    kf_state    = None          # Kalman filter state dict (x, P) in UTM
    kf_zone     = None          # UTM zone for KF state
    kf_northern = None          # True = northern hemisphere
    # Sliding window of (easting, northing) GPS positions for heading estimation.
    # 90 frames at 15fps = 6 seconds; ~6m displacement at walking pace gives ~40° accuracy.
    gps_utm_history = deque(maxlen=90)
    # Recent successful predictions for graph-based candidate filtering (GPS- mode).
    recent_preds = deque(maxlen=5)   # (lat, lon, node_id)
    _radius_scale = 1.0              # adaptive multiplier: tightens on success, widens on failure
    running_heading = None      # compass heading (0=N, clockwise), None until enough movement
    # VIO odometry alignment (GPS- mode only)
    _vio_R       = None   # 2×2 rotation matrix: VIO (tx,ty) → UTM (east,north)
    _vio_prev_xy = None   # (vio_tx, vio_ty) at previous frame
    _vio_pairs   = []     # [(vio_xy, utm_xy)] accumulated for SVD alignment
    n_success = 0
    start_time = time.time()
    _ta: dict[str, list] = {}  # timing accumulator: step_name → [ms, ...]

    def _ta_add(key: str, ms: float):
        _ta.setdefault(key, []).append(ms)

    def _entry_img_path(e):
        return str(Path(e["image_path"]))

    _prefetch_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="img_prefetch")
    _prefetch_futures: dict[int, "Future"] = {}
    if valid_entries:
        _prefetch_futures[0] = _prefetch_executor.submit(load_image, _entry_img_path(valid_entries[0]), 512)

    for idx, entry in enumerate(valid_entries):
        # Kick prefetch for NEXT frame immediately so it overlaps with current frame's compute
        if idx + 1 < len(valid_entries):
            _prefetch_futures[idx + 1] = _prefetch_executor.submit(
                load_image, _entry_img_path(valid_entries[idx + 1]), 512
            )
        _t_frame = time.perf_counter()
        gt_lat = entry.get("gt_lat", entry["latitude"])
        gt_lon = entry.get("gt_lon", entry["longitude"])
        curr_ts_ms = entry.get("timestamp_ms")  # None for non-ZED datasets

        # ── GPS- cold-start: inject frame 0 GT directly as the initial prediction ──
        # The system is told its starting position; Spotter is not called for this frame.
        if mode == "gps_off" and idx == 0:
            _pe0, _pn0, kf_zone, _ns0 = latlon_to_utm(gt_lat, gt_lon)
            kf_northern = (_ns0 == "north")
            if use_kf:
                kf_state = kf_init(_pe0, _pn0, sigma_p0=20.0)
            last_latlon = (gt_lat, gt_lon)
            last_ts_ms = curr_ts_ms
            last_success_ts_ms = curr_ts_ms
            _vio_tx0 = entry.get("vio_tx"); _vio_ty0 = entry.get("vio_ty")
            if (_vio_tx0 is not None and _vio_ty0 is not None and
                    np.isfinite(float(_vio_tx0)) and np.isfinite(float(_vio_ty0))):
                _vio_prev_xy = (float(_vio_tx0), float(_vio_ty0))
            result_dict[entry["filename"]] = {
                "lat": gt_lat, "lon": gt_lon,
                "gt_lat": gt_lat, "gt_lon": gt_lon,
                "gt_yaw": entry.get("gt_yaw"),
                "error_d": 0.0,
                "_seq_order": idx,
            }
            n_success += 1
            continue

        # ── Heading estimation (GPS+ only) ──────────────────────────────────
        # GPS- mode must not use any GPS signal — heading stays None there.
        _t0 = time.perf_counter()
        if mode == "gps_on":
            _gps_lat_raw = entry.get("gps_lat", entry.get("latitude"))
            _gps_lon_raw = entry.get("gps_lon", entry.get("longitude"))
            if _gps_lat_raw is not None and _gps_lon_raw is not None:
                _ge, _gn, _, _ = latlon_to_utm(float(_gps_lat_raw), float(_gps_lon_raw))
                gps_utm_history.append((_ge, _gn))
            if len(gps_utm_history) >= 15:
                _de = gps_utm_history[-1][0] - gps_utm_history[0][0]
                _dn = gps_utm_history[-1][1] - gps_utm_history[0][1]
                _dist = np.hypot(_de, _dn)
                if _dist >= 2.0:
                    running_heading = float(np.degrees(np.arctan2(_de, _dn)) % 360)
        _ta_add("1_heading_ms", (time.perf_counter() - _t0) * 1000)

        # ── VIO odometry: collect GT-VIO pairs, update SVD alignment (GPS- only) ──
        _vio_tx = entry.get("vio_tx"); _vio_ty = entry.get("vio_ty")
        try:
            _vio_ok = (_vio_tx is not None and _vio_ty is not None and
                       np.isfinite(float(_vio_tx)) and np.isfinite(float(_vio_ty)))
        except (TypeError, ValueError):
            _vio_ok = False
        if _vio_ok:
            _vio_tx = float(_vio_tx); _vio_ty = float(_vio_ty)

        # ── KF predict (every frame, before measurement) ────────────────────
        _t0 = time.perf_counter()
        if use_kf and kf_state is not None:
            if curr_ts_ms is not None and last_ts_ms is not None:
                dt_s = max((curr_ts_ms - last_ts_ms) / 1000.0, 0.01)
            else:
                dt_s = 1.0 / 15.0  # fallback: 15fps
            if mode == "gps_off":
                _dt_succ = dt_s
                if curr_ts_ms is not None and last_success_ts_ms is not None:
                    _dt_succ = max((curr_ts_ms - last_success_ts_ms) / 1000.0, dt_s)
                sigma_q = _MAX_WALK_MPS * np.sqrt(_dt_succ * dt_s) * sigma_q_scale
                # Use VIO inter-frame displacement when alignment is ready
                if (_vio_R is not None and _vio_ok and _vio_prev_xy is not None):
                    _dvio = np.array([_vio_tx - _vio_prev_xy[0],
                                      _vio_ty - _vio_prev_xy[1]])
                    _d_utm = _vio_R @ _dvio
                    kf_state = kf_predict_directed(kf_state, 0.5, _d_utm[0], _d_utm[1])
                else:
                    kf_state = kf_predict(kf_state, sigma_q=sigma_q)
            else:
                sigma_q = _MAX_WALK_MPS * dt_s * sigma_q_scale
                if running_heading is not None:
                    # Only GPS+ mode sets running_heading, so gps_speed_mps is valid here.
                    _speed = min(entry.get("gps_speed_mps") or 1.0, _MAX_WALK_MPS)
                    _de_kf = _speed * dt_s * np.sin(np.radians(running_heading))
                    _dn_kf = _speed * dt_s * np.cos(np.radians(running_heading))
                    kf_state = kf_predict_directed(kf_state, sigma_q, _de_kf, _dn_kf)
                else:
                    kf_state = kf_predict(kf_state, sigma_q=sigma_q)
        if _vio_ok:
            _vio_prev_xy = (_vio_tx, _vio_ty)
        _ta_add("2_kf_predict_ms", (time.perf_counter() - _t0) * 1000)

        # ── GPS prior ───────────────────────────────────────────────────────
        if mode == "gps_on":
            if "gps_lat" in entry and "gps_lon" in entry:
                gps_prior = (entry["gps_lat"], entry["gps_lon"])
                _noise = entry.get("gps_accuracy_m", prior_noise_m)
            elif prior_noise_m > 0.0:
                lat_noise = np.random.normal(0, prior_noise_m / 111_320)
                lon_noise = np.random.normal(0, prior_noise_m
                            / (111_320 * np.cos(np.radians(gt_lat))))
                gps_prior = (gt_lat + lat_noise, gt_lon + lon_noise)
                _noise = prior_noise_m
            else:
                gps_prior = (gt_lat, gt_lon)
                _noise = 0.0
        else:  # gps_off: prior comes only from KF or last prediction — never from GPS
            if use_kf and kf_state is not None:
                _kf_lat, _kf_lon = utm_to_latlon(
                    kf_state["x"][0], kf_state["x"][1], kf_zone, kf_northern)
                gps_prior = (_kf_lat, _kf_lon)
            elif last_latlon is not None:
                gps_prior = last_latlon
            else:
                # Lost tracking with no fallback — skip this frame honestly.
                result_dict[entry["filename"]] = {
                    "gt_lat": gt_lat, "gt_lon": gt_lon,
                    "gt_yaw": entry.get("gt_yaw"),
                    "_seq_order": idx,
                }
                last_ts_ms = curr_ts_ms
                continue
            _noise = 0.0

        # ── Retrieve pre-loaded image (prefetch should be done by now) ─────────
        _curr_tensor = None
        if idx in _prefetch_futures:
            try:
                _curr_tensor = _prefetch_futures.pop(idx).result()
            except Exception:
                _curr_tensor = None

        # ── GPS search (always) ─────────────────────────────────────────────
        _t0 = time.perf_counter()
        _seq = (mode == "gps_off") and use_road_graph
        res = spotter_single(
            engine, base_path, entry,
            sequential=_seq,
            prior_location=gps_prior,
            search_radius_meters=search_radius_meters * _radius_scale + _noise,
            expected_advanced_m=0,
            plot=False, verbose=False,
            global_prefilter_k=global_prefilter_k,
            recent_predictions=list(recent_preds) if _seq else None,
            is_in_street=None,
            prior_heading=running_heading,
            query_img_tensor=_curr_tensor,
        )
        _ta_add("3_engine_run_ms", (time.perf_counter() - _t0) * 1000)
        # propagate inner timings from engine.run()
        if timing_analysis and isinstance(res, dict) and "timings_ms" in res:
            for _k, _v in res["timings_ms"].items():
                if isinstance(_v, (int, float)):
                    _ta_add(f"  engine.{_k}", _v)

        # ── Timestamp-based jump limit ───────────────────────────────────────
        # Speed budget: use GPS-measured speed when available, else conservative cap.
        speed_mps = entry.get("gps_speed_mps") or _MAX_WALK_MPS
        speed_mps = min(speed_mps * 1.5, _MAX_WALK_MPS)  # 1.5× safety margin

        if mode == "gps_on":
            # Prior is current GPS position. dt = time since last frame.
            # jump = GPS → prediction, so budget = GPS noise + motion since last frame + PnP error.
            if curr_ts_ms is not None and last_ts_ms is not None:
                dt_s = max((curr_ts_ms - last_ts_ms) / 1000.0, 0.0)
                jump_threshold = _noise + speed_mps * dt_s + _PNP_MARGIN_M
            else:
                jump_threshold = _noise + _PNP_MARGIN_M + 1.0  # ~1m motion fallback
        else:  # gps_off
            # Prior is last accepted prediction. dt = time since that prediction.
            # jump = last_prediction → new_prediction, budget must cover motion + PnP errors of both ends.
            if curr_ts_ms is not None and last_success_ts_ms is not None:
                dt_s = max((curr_ts_ms - last_success_ts_ms) / 1000.0, 0.0)
                jump_threshold = speed_mps * dt_s + _PNP_MARGIN_M
            else:
                jump_threshold = search_radius_meters  # fallback for non-ZED datasets

        pred_lat = res.get("lat", float("nan"))
        pred_lon = res.get("lon", float("nan"))
        jump = (haversine_distance(gps_prior[0], gps_prior[1], pred_lat, pred_lon)
                if np.isfinite(pred_lat) and np.isfinite(pred_lon) else float("inf"))

        # ── Verbose header ──────────────────────────────────────────────────
        if verbose:
            pct = idx / n_total * 100
            filled = int(pct)
            print(f"\n|{'=' * filled}>{'  ' * (50 - filled)}| {pct:.1f}%  "
                  f"Frame {idx + 1}/{n_total}")
            gt_dist = haversine_distance(gps_prior[0], gps_prior[1], gt_lat, gt_lon)
            reachable = gt_dist <= jump_threshold
            tag = "✓ GT reachable" if reachable else "✗ GT OUTSIDE"
            print(f"  [r={jump_threshold:.1f}m]  GT dist from prior: {gt_dist:.1f}m  [{tag}]  jump={jump:.1f}m")

        _t0 = time.perf_counter()
        success, filter_reason = filter_results(
            res,
            {"jump": jump, "jump_threshold": jump_threshold, "max_conf": np.inf},
            verbose=verbose,
        )
        if isinstance(res, dict) and "timings_ms" in res:
            res["timings_ms"]["jump_filter_ms"] = (time.perf_counter() - _t0) * 1000
        _ta_add("4_jump_filter_ms", (time.perf_counter() - _t0) * 1000)

        # ── KF gate (only when KF is on, jump filter passed, and KF is warm) ──
        # _t0 = time.perf_counter()
        # if use_kf and success and kf_state is not None and np.isfinite(pred_lat) and np.isfinite(pred_lon):
        #     _pe, _pn, _, _ = latlon_to_utm(pred_lat, pred_lon)
        #     _sigma_r = kf_pnp_sigma(res)
        #     _gate_sigma = np.sqrt(kf_state["P"][0, 0] + _sigma_r ** 2)
        #     _innovation = np.hypot(_pe - kf_state["x"][0], _pn - kf_state["x"][1])
        #     if _innovation > kf_gate_mult * _gate_sigma:
        #         success = False
        #         filter_reason = f"KF gate ({_innovation:.1f}m > {kf_gate_mult}σ={kf_gate_mult*_gate_sigma:.1f}m)"
        #         if verbose:
        #             print(f"  ✗ KF gate rejected: {filter_reason}")
        # _ta_add("5_kf_gate_ms", (time.perf_counter() - _t0) * 1000)

        # ── Store result ────────────────────────────────────────────────────
        _t0 = time.perf_counter()
        if success:
            _pe, _pn, _zone, _ns = latlon_to_utm(pred_lat, pred_lon)

            if use_kf:
                _sigma_r = kf_pnp_sigma(res)
                if kf_state is None:
                    kf_state    = kf_init(_pe, _pn, sigma_p0=max(_sigma_r * 2, 20.0))
                    kf_zone     = _zone
                    kf_northern = (_ns == "north")
                kf_state = kf_update(kf_state, [_pe, _pn], _sigma_r)
                _se, _sn = kf_state["x"]
                out_lat, out_lon = utm_to_latlon(_se, _sn, kf_zone, kf_northern)
                res["lat"]     = out_lat
                res["lon"]     = out_lon
                res["error_d"] = haversine_distance(out_lat, out_lon, gt_lat, gt_lon)
                if verbose:
                    print(f"  ✓ SUCCESS  error={res['error_d']:.1f}m  "
                          f"(raw={haversine_distance(pred_lat,pred_lon,gt_lat,gt_lon):.1f}m  KF-σ={_sigma_r:.1f}m)")
            else:
                out_lat, out_lon = pred_lat, pred_lon
                if verbose:
                    print(f"  ✓ SUCCESS  error={res.get('error_d', float('nan')):.1f}m  (no KF)")

            res["_seq_order"] = idx
            result_dict[entry["filename"]] = res
            last_latlon = (out_lat, out_lon)
            last_success_ts_ms = curr_ts_ms
            n_success += 1
            _radius_scale = max(0.5, _radius_scale * 0.85)
            # VIO alignment: pair this prediction's UTM position with its VIO position
            if mode == "gps_off" and _vio_ok and _vio_R is None:
                # Only collect pairs while alignment is still unset — freeze after first fit
                _vio_pairs.append(((_vio_tx, _vio_ty), (_pe, _pn)))
                if len(_vio_pairs) >= 5:
                    _vsrc = np.array([p[0] for p in _vio_pairs])
                    _udst = np.array([p[1] for p in _vio_pairs])
                    _motion = float(np.max(np.linalg.norm(_vsrc - _vsrc[0], axis=1)))
                    if _motion >= 5.0:
                        _sc = _vsrc.mean(0); _dc = _udst.mean(0)
                        _H = (_vsrc - _sc).T @ (_udst - _dc)
                        _U2, _, _Vt2 = np.linalg.svd(_H)
                        _Rtmp = _Vt2.T @ _U2.T
                        if np.linalg.det(_Rtmp) < 0:
                            _Vt2[-1] *= -1
                            _Rtmp = _Vt2.T @ _U2.T
                        _vio_R = _Rtmp  # frozen — never updated again
            if _seq and engine._gsv_graph is not None:
                _node_id = engine._compute_node((out_lat, out_lon))
                recent_preds.append((out_lat, out_lon, _node_id))
        else:
            result_dict[entry["filename"]] = {
                "gt_lat": gt_lat, "gt_lon": gt_lon,
                "gt_yaw": entry.get("gt_yaw"),
                "_seq_order": idx,
            }
            _radius_scale = min(2.0, _radius_scale * 1.3)
            if verbose:
                print(f"  ✗ FAILED: {filter_reason}")
        _ta_add("6_kf_update_ms", (time.perf_counter() - _t0) * 1000)

        _ta_add("0_frame_total_ms", (time.perf_counter() - _t_frame) * 1000)
        last_ts_ms = curr_ts_ms  # always update — used for GPS+ inter-frame dt and KF predict dt

    _prefetch_executor.shutdown(wait=False)
    end_time = time.time()
    fps = n_total / (end_time - start_time) if end_time > start_time else 0.0
    rate = n_success / n_total * 100 if n_total > 0 else 0.0

    result_dict.update({
        "fps": fps,
        "frames_total": n_total,
        "frames_localized": n_success,
        "segment_success_rate": rate,
        "model": "Spotter",
        "mode": mode,
    })

    if verbose:
        print(f"\n{'=' * 70}")
        print(f"Summary: {n_success}/{n_total} frames localized")
        print(f"Process rate: {rate:.1f}%   Speed: {fps:.2f} fps")
        print(f"{'=' * 70}\n")

    if timing_analysis and _ta:
        print(f"\n{'─' * 62}")
        print(f"  TIMING ANALYSIS  ({n_total} frames, mode={mode})")
        print(f"{'─' * 62}")
        print(f"  {'Step':<35}  {'mean':>7}  {'std':>7}  {'sum':>8}")
        print(f"  {'':─<35}  {'':─>7}  {'':─>7}  {'':─>8}")
        for step in sorted(_ta):
            vals = _ta[step]
            mean_ms = float(np.mean(vals))
            std_ms  = float(np.std(vals))
            sum_ms  = float(np.sum(vals))
            pct     = sum_ms / (sum_ms + 1e-9)  # placeholder; normalize vs frame_total below
            total_sum = sum(_ta.get("0_frame_total_ms", [1.0]))
            pct = sum_ms / total_sum * 100 if total_sum > 0 else 0.0
            print(f"  {step:<35}  {mean_ms:>6.1f}ms  {std_ms:>6.1f}ms  {sum_ms/1000:>6.2f}s"
                  + (f"  ({pct:.1f}%)" if not step.startswith("  ") else ""))
        print(f"{'─' * 62}\n")

    if eval:
        evaluate(result_dict, base_path / "results" / f"spotter_{mode}")

    if log:
        _tee.close()
    return result_dict

