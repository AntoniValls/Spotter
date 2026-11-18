import contextlib
import io
import numpy as np
import sys
import time
from pathlib import Path

_FEAT = Path(__file__).resolve().parent.parent   # features/
_REPO = _FEAT.parent                              # repo root
_ORIENTERNET = _REPO / "modules" / "OrienterNet"
for _p in [str(_REPO), str(_FEAT), str(_ORIENTERNET)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from utils import haversine_distance
from maploc.demo import Demo
from maploc.osm.tiling import TileManager
from maploc.models.sequential import RigidAligner


def _normalize_entry(entry: dict) -> dict:
    """Ensure Mapillary-style keys are present regardless of dataset origin.
    ORC entries use 'heading' instead of 'compass_angle' and carry an
    absolute 'image_path'; this shim adds the missing keys so the rest of
    the wrapper can work unchanged.
    """
    entry = dict(entry)
    if not entry.get("compass_angle"):
        entry["compass_angle"] = entry.get("heading") or 0.0
    return entry


def _resolve_image_path(base_path: Path, entry: dict) -> Path:
    """Return the image file path regardless of dataset convention."""
    if entry.get("image_path"):
        return Path(entry["image_path"])
    return base_path / "mapillary_images" / entry["filename"]

"""
Functions that allows you to run OrienterNet:
- orienternet_single_seq: runs OrienterNet on a single image with optional sequential belief update
- orienternet_sequential_run: runs OrienterNet sequentially over a trajectory with adaptive thresholds

Two modes are supported (controlled by the `mode` parameter of orienternet_sequential_run):
  - "gps_on": GT coordinates are used as the prior for every frame (tile always centred on GT).
  - "gps_off":   The last accepted prediction is used as the prior for subsequent frames
                   (errors can accumulate; first frame always falls back to GT).
"""

def orienternet_single_seq(
    base_path,
    entry,
    model=None,
    prior_location=None,
    prior_yaw=None,
    aligner=None,
    canvas_global=None,
    canvas_proj=None,    # Projection used to build canvas_global; must be provided with canvas_global
    tiler=None,          # pre-loaded TileManager; if given, skips OSM API download
    tile_size_meters=100,
    gps_sigma=None,      # GPS prior sigma in metres; None → tile_size/2 - 20 (demo default)
    verbose=True):
    """
    Run OrienterNet on a single image.

    Parameters
    ----------
    aligner : RigidAligner | None
        When provided (gps_off mode), the raw model scores are fed into the
        aligner so that belief accumulates across frames.  The predicted
        position is then taken from the sequential posterior rather than the
        per-frame argmax.  The caller owns the aligner object and is
        responsible for creating / resetting it.
    """
    # ------------------------------------------------------------------ model
    if model is None:
        if verbose:
            print("Loading OrienterNet model...")
        try:
            model = Demo(num_rotations=64)
            if verbose:
                print("✓ OrienterNet model loaded successfully\n")
        except Exception as e:
            if verbose:
                print(f"Failed to load OrienterNet: {e}")
            return {"ok": False, "reason": f"Failed to load OrienterNet: {str(e)}"}

    entry = _normalize_entry(entry)

    try:
        # ----------------------------------------------------------- read input
        image_path = _resolve_image_path(base_path, entry)
        with contextlib.redirect_stdout(io.StringIO()):
            image, camera, gravity, proj, bbox = model.read_input_image(
                image_path,
                prior_latlon=prior_location or (entry["latitude"], entry["longitude"]),
                tile_size_meters=tile_size_meters,
            )

        # --------------------------------------------------------- build canvas
        if canvas_global is not None:
            canvas = canvas_global
        elif tiler is not None:
            canvas = tiler.query(bbox)   # reuse pre-loaded TileManager — no API call
        else:
            _local_tiler = TileManager.from_bbox(proj, bbox, model.config.data.pixel_per_meter)
            canvas = _local_tiler.query(bbox)

        # ----------------------------------------------------------- inference
        # Bypass demo.localize: call prepare_data + model directly so we can
        # access pred['scores'] for the aligner.  demo.localize calls fuse_gps
        # internally and returns the GPS-blended distribution — passing that to
        # the aligner makes every observation point at the prior (canvas centre)
        # and collapses the trajectory to a line.
        # The reference notebook (visualize_predictions_sequences.ipynb) uses
        # pred['scores'][0] for update_with_ref, not log_probs.
        import torch
        from maploc.models.voting import fuse_gps as _fuse_gps, argmax_xyr
        from maploc.models.sequential import log_softmax_spatial

        data = model.prepare_data(image, camera, canvas, gravity=gravity)
        data_ = {k: v.to(model.device)[None] for k, v in data.items()}
        with torch.no_grad():
            pred = model.model(data_)

        # Raw voting scores (no GPS bias, no softmax) — what the notebook passes
        # to the aligner via pred['scores'][0].
        scores = pred["scores"].squeeze(0)

        # GPS-fused log-probs for single-frame argmax (mirrors demo.localize)
        # When a shared global canvas is used (gps_off), its coordinate system
        # differs from per-frame `proj` (topocentric, centred at prior_location).
        # Use canvas_proj (the projection used to BUILD the canvas) for:
        #   1. locating the GPS prior UV inside the canvas
        #   2. converting the argmax world_xy back to lat/lon
        _unproj = canvas_proj if canvas_proj is not None else proj
        lp_xyr  = pred["log_probs"].squeeze(0)
        _prior_latlon = prior_location or (entry["latitude"], entry["longitude"])
        if canvas_proj is not None:
            # Project prior into canvas coordinate system to get correct GPS UV
            xy_gps = canvas_proj.project(np.array(_prior_latlon))
        else:
            xy_gps = canvas.bbox.center   # per-frame canvas: centre == prior
        uv_gps = torch.from_numpy(canvas.to_uv(xy_gps)).to(lp_xyr)
        tile_size = canvas.bbox.size.min() / 2
        sigma = gps_sigma if gps_sigma is not None else (tile_size - 20)
        lp_fused = _fuse_gps(
            lp_xyr, uv_gps, model.config.model.pixel_per_meter, sigma=sigma
        )
        xyr_single = argmax_xyr(lp_fused).cpu()

        uv = xyr_single[:2]
        yaw = xyr_single[2]

        # --------------------------------------------- single-frame lat / lon
        pred_lat, pred_lon, pred_yaw = None, None, None

        if uv is not None:
            world_xy = canvas.to_xy(np.array([float(uv[0]), float(uv[1])]))
            pred_lat, pred_lon = _unproj.unproject(world_xy)
        if yaw is not None:
            pred_yaw = float(yaw)

        # ---------------------------------------------- sequential update
        if aligner is not None:
            # Use the GPS position of the current frame as the motion anchor,
            # matching the notebook: data['canvas'].to_xy(batch["uv"]) where
            # uv_gps is the per-frame GPS projected onto the canvas.
            # This lets GPS drive the inter-frame motion model (Δ_xy = GPS_prev - GPS_curr)
            # while the neural scores provide the observation likelihood.
            anchor_latlon = prior_location or (entry["latitude"], entry["longitude"])
            gps_world_xy = proj.project(np.array(anchor_latlon))
            xy_ref = torch.tensor(gps_world_xy, dtype=torch.float64)
            yaw_ref = torch.tensor(float(prior_yaw or entry["compass_angle"]), dtype=torch.float64)

            # update_with_ref clones the observation internally, so no need to
            # clone here.  Do NOT normalize aligner.belief after this call —
            # the notebook never does; only apply log_softmax_spatial at read time.
            aligner.update_with_ref(scores, canvas, xy_ref, yaw_ref)

            log_probs_seq = log_softmax_spatial(aligner.belief).cpu()
            xyr_seq = argmax_xyr(log_probs_seq)

            seq_world_xy = canvas.to_xy(xyr_seq[:2].float())
            pred_lat, pred_lon = proj.unproject(seq_world_xy.numpy())
            pred_lat = float(pred_lat)
            pred_lon = float(pred_lon)
            pred_yaw = float(xyr_seq[2])

            if verbose:
                print(
                    f"  [sequential] updated belief; "
                    f"seq pred=({pred_lat:.5f},{pred_lon:.5f})"
                )

        # --------------------------------------------------- ground truth
        gt_lat = entry["gt_lat"] if "gt_lat" in entry else entry["latitude"]
        gt_lon = entry["gt_lon"] if "gt_lon" in entry else entry["longitude"]
        gt_yaw = (entry.get("gt_yaw")
                  or (float(entry["compass_angle"]) if "compass_angle" in entry else None))

        # --------------------------------------------------- result dict
        result = {
            "ok":     True,
            "lat":    pred_lat,
            "lon":    pred_lon,
            "yaw":    pred_yaw,
            "gt_lat": gt_lat,
            "gt_lon": gt_lon,
            "gt_yaw": gt_yaw,
        }

        if pred_lat is not None and pred_lon is not None:
            result["error_d"] = haversine_distance(
                pred_lat, pred_lon, gt_lat, gt_lon
            )
        else:
            result["ok"]      = False
            result["error_d"] = None
            result["reason"]  = "OrienterNet failed to predict location"

        return result

    except Exception as e:
        import traceback
        traceback.print_exc()
        return {
            "ok":     False,
            "reason": f"OrienterNet error: {str(e)}",
            "gt_lat": entry["gt_lat"] if "gt_lat" in entry else entry["latitude"],
            "gt_lon": entry["gt_lon"] if "gt_lon" in entry else entry["longitude"],
            "gt_yaw": (entry.get("gt_yaw")
                       or (float(entry["compass_angle"]) if "compass_angle" in entry else None)),
        }

def orienternet_sequential_run(
    base_path,
    num_segments=np.inf,
    recovery=False,
    mode="brute",
    prior_noise_m=0.0,
    tile_size_meters=64,
    eval=True,
    log=True,
    verbose=True,
    dataset="Mapillary",
    camera=None,
    seq_id=None,
    tiles_path=None,
    gps_noise_m: float = 0.0):
    """
    Run OrienterNet sequential localization over a trajectory.

    At every successful frame the shared RigidAligner is updated so that
    accumulated belief propagates forward — each frame benefits from all
    prior observations rather than being solved gps_only.

    Parameters
    ----------
    base_path : Path
        Root of the dataset (contains mapillary_images/, metadata.json).
    num_segments : int | np.inf
        Number of equal-distance segments to divide the trajectory into.
        np.inf → one segment per image.
    recovery : bool
        If True, retry additional frames within the same segment on failure.
        If False, skip to the next segment after one failed attempt.
    mode : str
        "gps_on" → GT coordinates are used as the prior for every frame (tile always centred on GT).
        "gps_off" → The last accepted prediction is used as the prior for subsequent frames
        "brute"  →  Every frame is localized independently against a single global canvas.
    prior_noise_m : float
        Standard deviation (metres) of isotropic Gaussian noise added to the GT
        prior in "gps_on" mode.  Ignored in "gps_off" mode.
        0.0 (default) → no noise, exact GT prior.
    eval : bool
        Run evaluate() and save metrics after the run.
    log : bool
        Mirror all stdout output to data/logs/orienternet_sequential.log.
    verbose : bool
        Print per-frame progress.
    """
    from utils import load_sequence, load_sequence_mgl, load_sequence_orc, load_sequence_zed, AdaptiveThresholds, filter_results, evaluate
    from inout.utils import Tee

    if log:
        _log_path = base_path.parent / "logs" / "orienternet_sequential.log"
        _tee = Tee(_log_path)
        print(f"Logging to: {_log_path}\n")

    # ── Load & segment trajectory ────────────────────────────────────────────
    if dataset == "ORC":
        raw_entries = load_sequence_orc(base_path, camera=camera)
    elif dataset == "MGL":
        raw_entries = load_sequence_mgl(base_path, verbose, sequence_id=seq_id)
    elif dataset == "ZED":
        raw_entries = load_sequence_zed(base_path, camera=camera or "left", verbose=verbose)
        if gps_noise_m > 0.0:
            _seed = int(Path(base_path).name) if Path(base_path).name.isdigit() else 0
            _rng  = np.random.default_rng(_seed)
            _M    = 111_320.0
            _raw2 = []
            for _e in raw_entries:
                _e2 = dict(_e)
                if _e2.get("gps_lat") is not None and _e2.get("gps_lon") is not None:
                    _e2["gps_lat"] += _rng.normal(0, gps_noise_m) / _M
                    _e2["gps_lon"] += _rng.normal(0, gps_noise_m) / (_M * np.cos(np.radians(_e2["gps_lat"])))
                    _orig = float(_e2.get("gps_accuracy_m") or 0.0)
                    _e2["gps_accuracy_m"] = float(np.sqrt(_orig**2 + gps_noise_m**2))
                _raw2.append(_e2)
            raw_entries = _raw2
    else:
        raw_entries = load_sequence(base_path, verbose)
    valid_entries = [_normalize_entry(e) for e in raw_entries]

    if num_segments == np.inf or num_segments >= len(valid_entries):
        # One frame per segment — bypass distance bucketing to avoid GPS-rate clustering
        # (ZED at 15fps with 1Hz GPS would map many frames into the same bucket otherwise)
        num_segments = len(valid_entries)
        segments = [[e] for e in valid_entries]
        segment_length = 0
        if verbose:
            print(f"One-per-frame mode: {num_segments} frames\n")
    elif num_segments > 1:
        cumulative_distances = [0]
        for i in range(1, len(valid_entries)):
            cumulative_distances.append(
                cumulative_distances[-1]
                + haversine_distance(
                    valid_entries[i - 1]["latitude"], valid_entries[i - 1]["longitude"],
                    valid_entries[i]["latitude"],     valid_entries[i]["longitude"],
                )
            )

        total_distance = cumulative_distances[-1]
        segment_length = total_distance / num_segments if num_segments > 0 else total_distance
        if verbose:
            print(f"Dividing trajectory into {num_segments} segments (~{segment_length:.2f}m each)\n")

        segments = [[] for _ in range(num_segments)]
        for i, entry in enumerate(valid_entries):
            seg_idx = min(int(cumulative_distances[i] / segment_length), num_segments - 1)
            segments[seg_idx].append(entry)
    else:
        num_segments = 1
        segments = [valid_entries]
        if verbose:
            print(f"Using all {len(valid_entries)} entries as a single segment\n")

    # ── Load model & initialise sequential belief ────────────────────────────
    if verbose:
        print("Loading OrienterNet model...")
    try:
        demo = Demo(num_rotations=64)
        if verbose:
            print("✓ OrienterNet model loaded successfully\n")
    except Exception as e:
        import traceback
        print(f"[OrienterNet] Failed to load model: {e}")
        traceback.print_exc()
        if log:
            _tee.close()
        return {}

    # One aligner lives for the whole run and accumulates cross-frame belief.
    # It is reset whenever consecutive failures suggest the belief is corrupted.
    # In "single" or "brute" mode no aligner is used.
    aligner = None

    # ── Brute mode: build one global canvas covering the full route ──────────
    if mode == "brute":
        lats = [e["latitude"]  for e in valid_entries]
        lons = [e["longitude"] for e in valid_entries]
        route_center = (sum(lats) / len(lats), sum(lons) / len(lons))
        route_radius = max(
            haversine_distance(route_center[0], route_center[1], lat, lon)
            for lat, lon in zip(lats, lons)
        )
        brute_tile_size = route_radius * 2 + 100   # 100 m padding each side
        if verbose:
            print(f"[brute] route center: {route_center[0]:.5f}, {route_center[1]:.5f}")
            print(f"[brute] route radius: {route_radius:.0f} m  →  tile size: {brute_tile_size:.0f} m\n")

        # Load the canvas once for the whole route.
        # Prefer a pre-built tiles.pkl (avoids the 50k-node Overpass limit for
        # large routes).  Fall back to downloading only when unavailable.
        _tiles_pkl = Path(tiles_path) if tiles_path is not None else Path(base_path) / "tiles.pkl"
        if _tiles_pkl.exists():
            from maploc.utils.geo import BoundaryBox
            brute_tiler = TileManager.load(_tiles_pkl)
            center_xy   = brute_tiler.projection.project(
                np.array([[route_center[0], route_center[1]]]))[0]
            half        = brute_tile_size / 2
            brute_bbox  = BoundaryBox(center_xy - half, center_xy + half)
            if verbose:
                print(f"[brute] loaded tiles from {_tiles_pkl}")
        else:
            first_entry  = valid_entries[0]
            first_image  = _resolve_image_path(base_path, _normalize_entry(first_entry))
            with contextlib.redirect_stdout(io.StringIO()):
                _, _, _, brute_proj, brute_bbox = demo.read_input_image(
                    first_image,
                    prior_latlon=route_center,
                    tile_size_meters=brute_tile_size,
                )
            brute_tiler = TileManager.from_bbox(brute_proj, brute_bbox, demo.config.data.pixel_per_meter)
        brute_canvas = brute_tiler.query(brute_bbox)
        if verbose:
            print(f"[brute] canvas loaded ({brute_canvas.raster.shape[-2]}×"
                  f"{brute_canvas.raster.shape[-1]} px)\n")

    # ── Pre-load tiles for GPS-on/GPS-off mode (avoids per-frame API calls) ────
    _seq_tiler = None
    if mode != "brute":
        _tiles_pkl = Path(tiles_path) if tiles_path is not None else Path(base_path) / "tiles.pkl"
        if _tiles_pkl.exists():
            _seq_tiler = TileManager.load(_tiles_pkl)
            if verbose:
                print(f"[tiles] loaded pre-built tiles from {_tiles_pkl}\n")
        else:
            if verbose:
                print(f"[tiles] no tiles.pkl found at {_tiles_pkl} — OSM API will be queried per frame\n")

    # ── GPS-off: build one fixed large canvas covering the full route ────────
    # In GPS-off mode the prior is the last prediction, which can drift — a
    # small per-frame tile would quickly miss the true position.  One canvas
    # that covers the entire route keeps the search area stable regardless of
    # how far the running prediction strays.
    _gps_off_canvas = None
    _gps_off_proj   = None
    _gps_off_tile_size = tile_size_meters
    if mode == "gps_off":
        lats = [e.get("gt_lat", e["latitude"])  for e in valid_entries]
        lons = [e.get("gt_lon", e["longitude"]) for e in valid_entries]
        _off_center = (sum(lats) / len(lats), sum(lons) / len(lons))
        _off_radius  = max(
            haversine_distance(_off_center[0], _off_center[1], la, lo)
            for la, lo in zip(lats, lons)
        )
        _gps_off_tile_size = _off_radius * 2 + 100   # 100 m padding each side
        if verbose:
            print(f"[gps_off] route radius: {_off_radius:.0f} m  →  canvas: {_gps_off_tile_size:.0f} m")

        if _seq_tiler is not None:
            from maploc.utils.geo import BoundaryBox
            _gps_off_proj = _seq_tiler.projection
            _center_xy = _gps_off_proj.project(np.array([[_off_center[0], _off_center[1]]]))[0]
            _half = _gps_off_tile_size / 2
            _off_bbox = BoundaryBox(_center_xy - _half, _center_xy + _half)
            _gps_off_canvas = _seq_tiler.query(_off_bbox)
        else:
            _first_img = _resolve_image_path(base_path, _normalize_entry(valid_entries[0]))
            with contextlib.redirect_stdout(io.StringIO()):
                _, _, _, _gps_off_proj, _off_bbox = demo.read_input_image(
                    _first_img, prior_latlon=_off_center,
                    tile_size_meters=_gps_off_tile_size,
                )
            _off_tiler = TileManager.from_bbox(_gps_off_proj, _off_bbox, demo.config.data.pixel_per_meter)
            _gps_off_canvas = _off_tiler.query(_off_bbox)

        if verbose:
            print(f"[gps_off] canvas loaded "
                  f"({_gps_off_canvas.raster.shape[-2]}×{_gps_off_canvas.raster.shape[-1]} px)\n")

    # ── Tracking state ───────────────────────────────────────────────────────
    thresholds = AdaptiveThresholds(segment_length)
    result_dict = {}
    last_latlon = None
    last_yaw = None
    segment_successes = set()
    start_time = time.time()

    # ── Brute mode: localize every frame against the single global canvas ────
    if mode == "brute":
        for global_idx, entry in enumerate(valid_entries):
            if verbose:
                pct = global_idx / max(len(valid_entries) - 1, 1) * 100
                filled = int(pct)
                print(f"\n|{'=' * filled}>{ ' ' * (100 - filled)}| {pct:.1f}%")
                print(f"  Frame {global_idx + 1}/{len(valid_entries)}")
            res = orienternet_single_seq(
                base_path, entry,
                model=demo,
                prior_location=route_center,
                prior_yaw=None,
                aligner=None,
                canvas_global=brute_canvas,
                tile_size_meters=brute_tile_size,
                verbose=verbose,
            )
            if res["ok"]:
                res["_seq_order"] = global_idx
                result_dict[entry["filename"]] = res
                segment_successes.add(global_idx)
                if verbose:
                    print(f"  ✓ {entry['filename']}  error: {res['error_d']:.1f} m")
            elif verbose:
                print(f"  ✗ {entry['filename']}: {res.get('reason', 'unknown')}")

        end_time = time.time()
        processed_count = len(result_dict)
        if processed_count > 0:
            result_dict["fps"] = processed_count / (end_time - start_time)
            result_dict["segments_attempted"] = len(valid_entries)
            result_dict["segments_succeeded"] = processed_count
            result_dict["segment_success_rate"] = processed_count / len(valid_entries) * 100
            result_dict["model"] = "OrienterNet"
            result_dict["mode"] = "brute"
            result_dict["recovery"] = False
            if verbose:
                print(f"\n[brute] {processed_count}/{len(valid_entries)} frames localized "
                      f"({result_dict['segment_success_rate']:.1f}%)")
        if log:
            _tee.close()
        if eval:
            from utils import evaluate as _evaluate
            _evaluate(result_dict, sequential=False, verbose=verbose)
        return result_dict

    # GPS-on or GPS-off mode: localize each segment sequentially
    else: 
        for segment_idx, segment_frames in enumerate(segments):
            for frame_idx, entry in enumerate(segment_frames):

                gt_lat = entry["gt_lat"] if "gt_lat" in entry else entry["latitude"]
                gt_lon = entry["gt_lon"] if "gt_lon" in entry else entry["longitude"]

                if mode == "gps_on": # Gt position (+ noise) + last predicted orientation
                    if "gps_lat" in entry and "gps_lon" in entry:
                        # Real GPS prior: use accuracy as the tile expansion (same as Spotter)
                        prior = (entry["gps_lat"], entry["gps_lon"])
                        _frame_noise = entry.get("gps_accuracy_m", prior_noise_m)
                        prior_yaw = last_yaw

                    elif prior_noise_m > 0.0:
                        # Synthetic noise (Mapillary / MGL without on-board GPS)
                        lat_noise = np.random.normal(0, prior_noise_m / 111_320)
                        lon_noise = np.random.normal(0, prior_noise_m / (111_320 * np.cos(np.radians(gt_lat))))
                        prior = (gt_lat + lat_noise, gt_lon + lon_noise)
                        _frame_noise = prior_noise_m
                        prior_yaw = last_yaw

                    else:
                        prior = (gt_lat, gt_lon)
                        _frame_noise = 0.0
                        prior_yaw = last_yaw

                    if last_latlon is None:
                        last_latlon = prior
                        prior_yaw = float(entry["compass_angle"])
                        last_yaw = prior_yaw

                else:  # gps_off: prior from last prediction, no noise
                    _frame_noise = 0.0
                    if last_latlon is None:
                        prior = (gt_lat, gt_lon)
                        prior_yaw = float(entry["compass_angle"])
                        last_latlon = prior
                        last_yaw = prior_yaw

                    else:
                        prior = last_latlon
                        prior_yaw = last_yaw

                if verbose:
                    progress = ((segment_idx + frame_idx / max(len(segment_frames), 1)) / num_segments) * 100
                    filled = int(progress)
                    print(f"\n|{'=' * filled}>{ ' ' * (100 - filled)}| {progress:.1f}%")
                    print(f"  Segment {segment_idx + 1}/{num_segments}, Frame {frame_idx + 1}/{len(segment_frames)}")
                    prior_drift = haversine_distance(prior[0], prior[1], gt_lat, gt_lon)
                    print(f"  Prior drift: {prior_drift:.1f}m ")
                    print(f"  Streak: {thresholds.consecutive_successes} success, "
                        f"{thresholds.consecutive_failures} failures")

                # ── Run OrienterNet ──────────────────────────────────────────────
                # gps_off: fixed large canvas — search area never drifts with prior
                # gps_on:  per-frame small tile centred on GPS fix
                _use_global = _gps_off_canvas if mode == "gps_off" else None
                res = orienternet_single_seq(
                    base_path,
                    entry,
                    model=demo,
                    prior_location=prior,
                    prior_yaw=prior_yaw,
                    aligner=aligner,
                    canvas_global=_use_global,
                    canvas_proj=_gps_off_proj if _use_global is not None else None,
                    tiler=_seq_tiler if _use_global is None else None,
                    tile_size_meters=(_gps_off_tile_size if mode == "gps_off"
                                      else tile_size_meters + _frame_noise),
                    gps_sigma=_frame_noise if _frame_noise > 0 else None,
                    verbose=verbose,
                )

                # ── Handle outcome ───────────────────────────────────────────────
                if res['ok']:
                    thresholds.update_success(res, 0)
                    res["_seq_order"] = segment_idx  # equals global frame idx in one-per-frame mode
                    result_dict[entry["filename"]] = res
                    last_latlon = (res["lat"], res["lon"])
                    last_yaw = res["yaw"]
                    segment_successes.add(segment_idx)
                    if verbose:
                        print(f"  ✓ SUCCESS - Segment {segment_idx + 1} localized. Error: {res['error_d']:.1f}m")
                    break

                else:
                    _reason = res.get('reason', 'Unknown error')
                    if verbose or len(result_dict) == 0:
                        print(f"  ✗ FAILED (seg={segment_idx}): {_reason}")
                    thresholds.update_failure()

                    # Reset the aligner after 2 consecutive failures so that a
                    # corrupted belief does not poison subsequent segments.
                    if aligner is not None and thresholds.consecutive_failures >= 2:
                        aligner = RigidAligner()
                        if verbose:
                            print(f"  ↺ RigidAligner reset after "
                                f"{thresholds.consecutive_failures} consecutive failures")

                    if not recovery:
                        if verbose:
                            print("     Skipping to next segment")
                        break
                    else:
                        if verbose:
                            print("     Retrying with next frame (recovery mode)")
                        continue

    # ── Finalise ─────────────────────────────────────────────────────────────
    end_time = time.time()
    processed_count = len(result_dict)

    if processed_count > 0:
        fps = processed_count / (end_time - start_time)
        result_dict["fps"] = fps
        result_dict["segments_attempted"] = num_segments
        result_dict["segments_succeeded"] = len(segment_successes)
        result_dict["segment_success_rate"] = (
            processed_count / len(valid_entries) * 100 if valid_entries else 0
        )
        result_dict["model"] = "OrienterNet"
        result_dict["mode"] = mode
        result_dict["recovery"] = recovery

        if verbose:
            print(f"\n{'=' * 70}")
            print(f"Summary: {processed_count} frames localized from {num_segments} segments")
            print(f"Success rate: {result_dict['segment_success_rate']:.1f}%")
            print(f"Processing speed: {fps:.2f} frames/sec")
            print(f"{'=' * 70}\n")
    else:
        if verbose:
            print("No frames were successfully processed.")

    if eval:
        evaluate(result_dict, base_path / "results" / "orienternet")

    if log:
        _tee.close()
    return result_dict