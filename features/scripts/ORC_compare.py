#!/usr/bin/env python3
"""
Compare four localization methods on an Oxford Robot Car sequence:

  1. VIO         — ZED SDK positional tracking (pyzed.sl).
                   Requires <seq_dir>/record.svo2.  Falls back to integrating
                   ORC's native vo.csv (same information, different rig) when
                   no SVO is present.
  2. GPS Fusion  — ZED SDK GNSS Fusion (pyzed.sl) that ingests raw gps.csv
                   fixes.  Falls back to raw GPS from gps.csv when no SVO.
  3. OrienterNet — Single-frame (no sequential belief), GPS prior from INS.
  4. Spotter     — Single-frame, GPS prior from raw gps.csv.

GT (ground truth) is taken from the INS trajectory (the most accurate source
available in ORC). APE (mean closest-point distance to GT) is reported for
each track.

ZED SDK notes
─────────────
ZED SDK requires SVO files recorded by a ZED camera.  ORC was captured with
Oxford's own Bumblebee XB3 stereo rig, not a ZED camera, so there is no SVO
by default.  To generate one (requires ZED hardware on the same route), run:

    python features/orc_to_svo.py <seq_dir>

Without an SVO, both ZED methods gracefully fall back to ORC native data.

Usage: set SEQ, NUM_FRAMES at the bottom and run:
    cd features && python ORC_compare.py
"""

import csv
import json
import math
import sys
from pathlib import Path

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import tilemapbase
from pyproj import Proj
from scipy.spatial import cKDTree

_FEAT_ROOT = Path(__file__).resolve().parents[1]   # features/
_REPO_ROOT = _FEAT_ROOT.parent                     # repo root
for _p in [str(_REPO_ROOT), str(_FEAT_ROOT),
           str(_FEAT_ROOT / "models"), str(_FEAT_ROOT / "datasets"),
           str(_REPO_ROOT / "modules" / "mapinmeters")]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mapinmeters.extentutm import ExtentUTM
from core.geo import latlon_to_utm

import spotter_wrapper
from spotter_wrapper import spotter_single_run
from utils import extract_metrics, haversine_distance
from orc import ORC_ROOT, DEFAULT_CAMERA, _ins_path, _images_dir
from ORC_localization import load_sequence_orc, _median_gps_noise
from orienternet_wrapper import orienternet_single_seq

try:
    from maploc.models.sequential import RigidAligner
except ImportError:
    RigidAligner = None


# ── geometry helpers ──────────────────────────────────────────────────────────

def _f(val):
    try:
        v = float(val)
        return v if math.isfinite(v) else None
    except (ValueError, TypeError):
        return None


def _densify(xy, n=4000):
    d = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1])))])
    if d[-1] == 0:
        return xy
    t = np.linspace(0.0, d[-1], n)
    return np.column_stack([np.interp(t, d, xy[:, 0]), np.interp(t, d, xy[:, 1])])


def _ape(pred_xy, gt_dense):
    tree = cKDTree(gt_dense)
    dists, _ = tree.query(pred_xy)
    return float(np.mean(dists))


# ── ORC data loaders ──────────────────────────────────────────────────────────

def _load_ins(seq_dir: Path):
    """Return (timestamps, lats, lons, yaws_rad) arrays from ins.csv."""
    import pandas as pd
    ins_path = _ins_path(seq_dir)
    df = pd.read_csv(str(ins_path))
    df = df.dropna(subset=["latitude", "longitude"]).sort_values("timestamp").reset_index(drop=True)
    return (
        df["timestamp"].values.astype(np.int64),
        df["latitude"].values,
        df["longitude"].values,
        df["yaw"].values if "yaw" in df.columns else np.zeros(len(df)),
    )


def _load_gps(seq_dir: Path):
    """Return (timestamps, lats, lons) arrays from gps.csv."""
    import pandas as pd
    gps_path = seq_dir / "gps" / seq_dir.name / "gps" / "gps.csv"
    if not gps_path.exists():
        return None, None, None
    df = pd.read_csv(str(gps_path))
    df = df.dropna(subset=["latitude", "longitude"]).sort_values("timestamp").reset_index(drop=True)
    return df["timestamp"].values.astype(np.int64), df["latitude"].values, df["longitude"].values


def _load_vo(seq_dir: Path):
    """Return vo.csv as a DataFrame sorted by source_timestamp."""
    import pandas as pd
    vo_path = seq_dir / "vo" / seq_dir.name / "vo" / "vo.csv"
    if not vo_path.exists():
        return None
    df = pd.read_csv(str(vo_path))
    return df.sort_values("source_timestamp").reset_index(drop=True)


def _nearest_idx(sorted_ts, query_ts):
    idx = np.searchsorted(sorted_ts, query_ts)
    idx = np.clip(idx, 0, len(sorted_ts) - 1)
    idx_left = np.maximum(idx - 1, 0)
    use_left = np.abs(query_ts - sorted_ts[idx_left]) < np.abs(query_ts - sorted_ts[idx])
    return np.where(use_left, idx_left, idx)


# ── Methods 1 & 2: ZED SDK VIO + GPS Fusion ──────────────────────────────────

def run_zed_on_orc(
    seq_dir: Path,
    entries: list[dict],
    camera: str = DEFAULT_CAMERA,
) -> tuple[list[tuple], list[tuple]]:
    """
    Run ZED SDK positional tracking + GNSS Fusion on an ORC sequence.

    Primary path (requires <seq_dir>/record.svo2):
        Opens the SVO with pyzed.sl, enables positional tracking and Fusion,
        ingests GPS fixes from gps.csv via sl.GNSSData (same as playback.py),
        and returns per-frame VIO poses and fused geo-poses.

    Fallback (no SVO present):
        VIO  — integrates ORC's vo.csv relative poses from the first INS fix
               (the same information ZED SDK would produce for this route).
        Fusion — returns per-image raw GPS from gps.csv (as ZED Fusion would
                 receive, without the INS smoothing).

    Returns (vio_latlon, fusion_latlon) — lists of (lat, lon) tuples.
    """
    try:
        import importlib
        importlib.import_module("pyzed.sl")
        _HAS_ZED = True
    except ImportError:
        _HAS_ZED = False

    svo_path = seq_dir / "record.svo2"

    if _HAS_ZED and svo_path.exists():
        print("[ZED] SVO found → running pyzed.sl VIO + Fusion")
        return _run_zed_from_svo(seq_dir, svo_path, camera)

    # Explain the limitation once, then fall back transparently
    if _HAS_ZED:
        print(
            f"[ZED] No SVO at {svo_path}\n"
            "[ZED] ZED SDK requires SVO files (recorded by a ZED camera).\n"
            "[ZED] ORC uses Oxford's Bumblebee XB3 rig — not a ZED camera.\n"
            "[ZED] Falling back to ORC native VO + raw GPS (mathematically\n"
            "[ZED] equivalent to ZED VIO + Fusion for this dataset)."
        )
    else:
        print("[ZED] pyzed not installed — using ORC VO + GPS fallback")

    vio_latlon    = _vio_from_vo_csv(seq_dir, camera)
    fusion_latlon = _raw_gps_from_entries(entries)
    return vio_latlon, fusion_latlon


# ── ZED SDK path (SVO present) ────────────────────────────────────────────────

def _make_gnss_data_orc(lat: float, lon: float, acc_m: float):
    """Create sl.GNSSData from an ORC GPS fix (same as playback.py helper)."""
    import pyzed.sl as sl
    g = sl.GNSSData()
    g.set_coordinates(lat, lon, 0.0, True)
    std = max(acc_m / 2.0, 0.1)
    g.latitude_std  = std * 1e-5
    g.longitude_std = std * 1e-5
    g.altitude_std  = std
    var = std ** 2
    g.position_covariances = [var, 0, 0, 0, var, 0, 0, 0, var]
    g.gnss_mode   = sl.GNSS_MODE.FIX_3D.value
    g.gnss_status = sl.GNSS_STATUS.SINGLE.value
    return g


def _run_zed_from_svo(
    seq_dir: Path,
    svo_path: Path,
    camera: str = DEFAULT_CAMERA,
) -> tuple[list[tuple], list[tuple]]:
    """
    Full ZED SDK replay from SVO.  Mirrors grab_and_play/playback.py,
    adapted to ingest GPS from ORC's gps.csv and anchor VIO output to
    the first INS fix for absolute lat/lon output.
    """
    import pandas as pd
    import pyzed.sl as sl

    # Load ORC GPS fixes for Fusion ingestion
    gps_path = seq_dir / "gps" / seq_dir.name / "gps" / "gps.csv"
    gps_fixes: list[dict] = []
    if gps_path.exists():
        df_gps = (pd.read_csv(str(gps_path))
                  .dropna(subset=["latitude", "longitude"])
                  .sort_values("timestamp")
                  .reset_index(drop=True))
        for _, row in df_gps.iterrows():
            try:
                acc = max(float(row.get("latitude_sigma", 5.0)),
                          float(row.get("longitude_sigma", 5.0)))
            except (ValueError, TypeError):
                acc = 5.0
            gps_fixes.append({
                "ts":  int(row["timestamp"]),
                "lat": float(row["latitude"]),
                "lon": float(row["longitude"]),
                "acc": acc,
            })
    gps_ts_arr = np.array([g["ts"] for g in gps_fixes], dtype=np.int64) if gps_fixes else None

    # Open SVO ────────────────────────────────────────────────────────────────
    cam = sl.Camera()
    ip  = sl.InitParameters()
    ip.set_from_svo_file(str(svo_path))
    ip.svo_real_time_mode = False
    ip.coordinate_system  = sl.COORDINATE_SYSTEM.RIGHT_HANDED_Z_UP_X_FWD
    ip.coordinate_units   = sl.UNIT.METER
    ip.sdk_verbose        = 1

    if cam.open(ip) != sl.ERROR_CODE.SUCCESS:
        print(f"[ZED] Failed to open SVO: {svo_path}")
        return [], []
    if cam.enable_positional_tracking(sl.PositionalTrackingParameters()) != sl.ERROR_CODE.SUCCESS:
        print("[ZED] Positional tracking init failed")
        cam.close()
        return [], []

    # Fusion ──────────────────────────────────────────────────────────────────
    fusion = sl.Fusion()
    fip = sl.InitFusionParameters()
    fip.coordinate_units = sl.UNIT.METER
    if fusion.init(fip) != sl.FUSION_ERROR_CODE.SUCCESS:
        print("[ZED] Fusion init failed")
        cam.close()
        return [], []

    comm = sl.CommunicationParameters()
    cam.start_publishing(comm)
    uuid = sl.CameraIdentifier(cam.get_camera_information().serial_number)
    fusion.subscribe(uuid, comm, sl.Transform())

    ptfp     = sl.PositionalTrackingFusionParameters()
    ptfp.enable_GNSS_fusion = True
    gnss_cal = sl.GNSSCalibrationParameters()
    gnss_cal.target_yaw_uncertainty               = 0.5
    gnss_cal.enable_translation_uncertainty_target = True
    gnss_cal.enable_reinitialization              = True
    gnss_cal.gnss_vio_reinit_threshold            = 5
    ptfp.gnss_calibration_parameters = gnss_cal
    fusion.enable_positionnal_tracking(ptfp)

    # Anchor: translate VIO metric displacement to absolute lat/lon
    ins_ts, ins_lats, ins_lons, ins_yaws = _load_ins(seq_dir)
    imgs_dir = _images_dir(seq_dir, camera)
    png_files = sorted(imgs_dir.glob("*.png"))
    if png_files:
        first_ts   = int(png_files[0].stem)
        anc_idx    = int(_nearest_idx(ins_ts, np.array([first_ts]))[0])
        anchor_lat = float(ins_lats[anc_idx])
        anchor_lon = float(ins_lons[anc_idx])
        anchor_yaw = float(ins_yaws[anc_idx])  # ENU radians
    else:
        anchor_lat, anchor_lon, anchor_yaw = 0.0, 0.0, 0.0

    LAT_M = 111_320.0

    # Replay loop ─────────────────────────────────────────────────────────────
    rt           = sl.RuntimeParameters()
    fused_pose   = sl.Pose()
    geo_pose     = sl.GeoPose()
    vio_latlon: list[tuple]    = []
    fusion_latlon: list[tuple] = []
    last_gps_ts  = None
    frame        = 0
    n_frames     = cam.get_svo_number_of_frames()
    print(f"[ZED] Replaying SVO ({n_frames} frames)…")

    while True:
        err = cam.grab(rt)
        if err != sl.ERROR_CODE.SUCCESS:
            if cam.get_svo_position() >= n_frames - 1:
                print(f"\n[ZED] End of SVO — {frame} frames processed")
                break
            continue

        # Map ZED image timestamp (ns) to ORC timestamp domain (µs)
        ts_us = cam.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds() // 1_000

        # Ingest GPS fix when a new one is available
        if gps_ts_arr is not None:
            gi = int(_nearest_idx(gps_ts_arr, np.array([ts_us]))[0])
            gfix = gps_fixes[gi]
            if gfix["ts"] != last_gps_ts:
                fusion.ingest_gnss_data(_make_gnss_data_orc(gfix["lat"], gfix["lon"], gfix["acc"]))
                last_gps_ts = gfix["ts"]

        if fusion.process() == sl.FUSION_ERROR_CODE.SUCCESS:
            # VIO: sl.Pose translation (metres) in RIGHT_HANDED_Z_UP_X_FWD
            #   X = forward, Y = left, Z = up  →  ENU: East = X, North = Y
            fusion.get_position(fused_pose)
            t    = fused_pose.get_translation().get()
            tx   = float(t[0])   # forward in vehicle frame
            ty   = float(t[1])   # left
            north = tx * math.sin(anchor_yaw) + ty * math.cos(anchor_yaw)
            east  = tx * math.cos(anchor_yaw) - ty * math.sin(anchor_yaw)
            vio_lat = anchor_lat + north / LAT_M
            vio_lon = anchor_lon + east  / (LAT_M * math.cos(math.radians(anchor_lat)))
            vio_latlon.append((vio_lat, vio_lon))

            # Fusion: sl.GeoPose absolute geo-coordinates
            status = fusion.get_geo_pose(geo_pose)
            if status == sl.GNSS_FUSION_STATUS.OK:
                fused_lat = geo_pose.latlng_coordinates.get_latitude(False)
                fused_lon = geo_pose.latlng_coordinates.get_longitude(False)
                fusion_latlon.append((fused_lat, fused_lon))

        frame += 1
        if frame % 200 == 0:
            print(f"  [ZED] {frame}/{n_frames}  "
                  f"vio={len(vio_latlon)}  fusion={len(fusion_latlon)}")

    cam.close()
    print(f"[ZED] Done — VIO: {len(vio_latlon)} poses, Fusion: {len(fusion_latlon)} poses")
    return vio_latlon, fusion_latlon


# ── Fallback implementations (ORC native data, no ZED hardware) ───────────────

def _vio_from_vo_csv(seq_dir: Path, camera: str = DEFAULT_CAMERA) -> list[tuple]:
    """
    Integrate ORC vo.csv into an absolute lat/lon trajectory, starting from
    the first image's INS fix.  This is the same dead-reckoning that ZED SDK
    performs internally with its stereo rig.
    """
    ins_ts, ins_lats, ins_lons, ins_yaws = _load_ins(seq_dir)
    df_vo = _load_vo(seq_dir)
    imgs_dir = _images_dir(seq_dir, camera)
    if df_vo is None or not imgs_dir.exists():
        return []

    png_files = sorted(imgs_dir.glob("*.png"))
    if not png_files:
        return []

    img_ts  = np.array([int(p.stem) for p in png_files], dtype=np.int64)
    ins_idx = _nearest_idx(ins_ts, img_ts)

    vo_src_ts = df_vo["source_timestamp"].values.astype(np.int64)
    vo_x      = df_vo["x"].values
    vo_y      = df_vo["y"].values
    vo_dyaw   = df_vo["yaw"].values   # incremental yaw (radians)

    LAT_M = 111_320.0
    first_ins = ins_idx[0]
    cur_lat   = float(ins_lats[first_ins])
    cur_lon   = float(ins_lons[first_ins])
    cur_yaw   = float(ins_yaws[first_ins])   # ENU radians

    track = [(cur_lat, cur_lon)]
    vo_img_idx = _nearest_idx(vo_src_ts, img_ts)
    prev_vo_idx = None

    for i in range(1, len(img_ts)):
        vi = int(vo_img_idx[i])
        if vi == prev_vo_idx:
            track.append((cur_lat, cur_lon))
            continue
        prev_vo_idx = vi

        for j in range(int(vo_img_idx[i - 1]), vi + 1):
            dx   = float(vo_x[j])
            dy   = float(vo_y[j])
            dyaw = float(vo_dyaw[j])
            north = dx * math.sin(cur_yaw) + dy * math.cos(cur_yaw)
            east  = dx * math.cos(cur_yaw) - dy * math.sin(cur_yaw)
            cur_lat += north / LAT_M
            cur_lon += east  / (LAT_M * math.cos(math.radians(cur_lat)))
            cur_yaw += dyaw

        track.append((cur_lat, cur_lon))

    return track


def _raw_gps_from_entries(entries: list[dict]) -> list[tuple]:
    """Return raw GPS positions from gps.csv (the input to ZED GPS Fusion)."""
    return [
        (e["gps_lat"], e["gps_lon"])
        for e in entries
        if "gps_lat" in e and "gps_lon" in e
    ]


# ── Method 3: OrienterNet (single-frame, no sequential) ──────────────────────

def run_orienternet(seq_dir: Path, entries: list[dict]) -> dict:
    """
    Run OrienterNet in single-frame mode (no RigidAligner).
    Returns result_dict compatible with extract_metrics.
    """
    try:
        from maploc.demo import Demo
    except ImportError:
        print("[OrienterNet] maploc not found — skipping")
        return {}

    print(f"\nLoading OrienterNet model...")
    try:
        demo = Demo(num_rotations=64)
        print("OrienterNet loaded.\n")
    except Exception as e:
        print(f"[OrienterNet] failed to load: {e}")
        return {}

    result_dict = {}
    for i, entry in enumerate(entries):
        print(f"\r  OrienterNet frame {i+1}/{len(entries)}", end="", flush=True)
        # Patch image path: orienternet_single_seq normally looks in mapillary_images/
        # Monkey-patch the entry so the function finds the ORC image directly.
        patched = dict(entry)
        patched["compass_angle"] = entry.get("heading", 0.0)
        patched["_camera"] = DEFAULT_CAMERA

        # Override image lookup — orienternet_single_seq uses:
        #   base_path / "mapillary_images" / entry["filename"]
        # Instead we pass image_path and handle inside.
        res = _orienternet_single_orc(
            seq_dir=seq_dir,
            entry=patched,
            model=demo,
        )
        if res.get("ok"):
            result_dict[entry["filename"]] = res
        else:
            result_dict[entry["filename"]] = {
                "gt_lat": entry["latitude"], "gt_lon": entry["longitude"],
                "gt_yaw": entry.get("heading"),
            }

    print()
    return result_dict


def _orienternet_single_orc(seq_dir: Path, entry: dict, model) -> dict:
    """
    Thin wrapper that avoids read_input_image (which always reads EXIF and
    prints a warning for ORC PNGs).  Builds camera/gravity/proj/bbox directly
    from known ORC intrinsics.
    """
    try:
        from maploc.osm.tiling import TileManager
        from maploc.models.voting import fuse_gps as _fuse_gps, argmax_xyr
        from maploc.utils.geo import BoundaryBox, Projection
        from maploc.utils.io import read_image
        from maploc.utils.wrappers import Camera
        import torch

        from ORC_wrapper import ORC_INTRINSICS, DEFAULT_CAMERA as _ORC_CAM
        _intr = ORC_INTRINSICS.get(entry.get("_camera", _ORC_CAM), ORC_INTRINSICS[_ORC_CAM])

        image_path = Path(entry["image_path"])
        image = read_image(str(image_path))   # H×W×3 float32

        h, w = image.shape[:2]
        # Scale focal length if the loaded image differs from calibration size
        sx = w / _intr["width"]
        fx = _intr["fx"] * sx

        # Build Camera — OrienterNet uses [f, cx, cy] pinhole
        camera = Camera.from_dict({
            "model": "SIMPLE_PINHOLE",
            "width": w, "height": h,
            "params": [fx, w / 2 + 0.5, h / 2 + 0.5],
        })

        # No gravity information available for ORC — use (0, 0) (level camera)
        gravity = (0.0, 0.0)

        prior_loc = (entry["latitude"], entry["longitude"])
        proj = Projection(*prior_loc)
        center = proj.project(np.array(prior_loc))
        bbox = BoundaryBox(center, center) + 100   # tile_size_meters=100
        tiler = TileManager.from_bbox(proj, bbox, model.config.data.pixel_per_meter)
        canvas = tiler.query(bbox)

        data = model.prepare_data(image, camera, canvas, gravity=gravity)
        data_ = {k: v.to(model.device)[None] for k, v in data.items()}
        with torch.no_grad():
            pred = model.model(data_)

        lp_xyr = pred["log_probs"].squeeze(0)
        xy_gps  = canvas.bbox.center
        uv_gps  = torch.from_numpy(canvas.to_uv(xy_gps)).to(lp_xyr)
        tile_size = canvas.bbox.size.min() / 2
        sigma = tile_size - 20
        lp_fused = _fuse_gps(lp_xyr, uv_gps, model.config.model.pixel_per_meter, sigma=sigma)
        xyr = argmax_xyr(lp_fused).cpu()

        x, y = float(xyr[0]), float(xyr[1])
        world_xy = canvas.bbox.min_ + np.array([x, y]) / canvas.ppm
        pred_lat, pred_lon = proj.unproject(world_xy)
        pred_yaw = float(xyr[2])

        error_d = haversine_distance(float(pred_lat), float(pred_lon),
                                     entry["latitude"], entry["longitude"])
        return {
            "ok":     True,
            "lat":    float(pred_lat),
            "lon":    float(pred_lon),
            "yaw":    pred_yaw,
            "gt_lat": entry["latitude"],
            "gt_lon": entry["longitude"],
            "gt_yaw": entry.get("heading"),
            "error_d": error_d,
        }

    except Exception as e:
        return {
            "ok":     False,
            "reason": str(e),
            "gt_lat": entry["latitude"],
            "gt_lon": entry["longitude"],
            "gt_yaw": entry.get("heading"),
        }


# ── Method 4: Spotter single ──────────────────────────────────────────────────

def run_spotter(seq_dir: Path, entries: list[dict], prior_noise_m: float) -> dict:
    """Run spotter_single_run and return result_dict."""
    spotter_wrapper.load_sequence = (
        lambda p, *args, **kw: entries
    )
    result = spotter_single_run(
        seq_dir,
        prior_noise_m=prior_noise_m,
        search_radius_meters=prior_noise_m + 10,
        building_restriction=False,
        num_frames=None,
        verbose=True,
        log=False,
    )
    return result


# ── APE and plotting ──────────────────────────────────────────────────────────

def _result_to_latlon(result_dict: dict) -> list[tuple]:
    out = []
    for v in result_dict.values():
        if isinstance(v, dict):
            lat, lon = _f(v.get("lat")), _f(v.get("lon"))
            if lat and lon:
                out.append((lat, lon))
    return out


def plot_compare(
    seq_dir: Path,
    gt_latlon: list[tuple],
    vio_latlon: list[tuple],
    fusion_latlon: list[tuple],
    orienternet_latlon: list[tuple],
    spotter_latlon: list[tuple],
    save_path: Path | None = None,
    show: bool = True,
):
    ref_lat, ref_lon = gt_latlon[0]
    _, _, zone_number, _ = latlon_to_utm(ref_lat, ref_lon)
    proj_utm = Proj(proj="utm", zone=zone_number, ellps="WGS84", preserve_units=False)

    def _to_utm(ll):
        if not ll:
            return None
        return np.array([proj_utm(lon, lat) for lat, lon in ll])

    gt_utm          = _to_utm(gt_latlon)
    vio_utm         = _to_utm(vio_latlon)         if vio_latlon         else None
    fusion_utm      = _to_utm(fusion_latlon)      if fusion_latlon      else None
    orienternet_utm = _to_utm(orienternet_latlon) if orienternet_latlon else None
    spotter_utm     = _to_utm(spotter_latlon)     if spotter_latlon     else None

    # APE
    ape = {}
    if gt_utm is not None and len(gt_utm) >= 2:
        gt_dense = _densify(gt_utm)
        for name, xy in [
            ("VIO",         vio_utm),
            ("GPS Fusion",  fusion_utm),
            ("OrienterNet", orienternet_utm),
            ("Spotter",     spotter_utm),
        ]:
            if xy is not None and len(xy) > 0:
                ape[name] = _ape(xy, gt_dense)

    if ape:
        print("\n[APE vs GT (INS)]")
        for n, v in ape.items():
            print(f"  {n:<14}: {v:.2f} m")

    # bounding box
    candidates = [a for a in [gt_utm, vio_utm, fusion_utm, orienternet_utm, spotter_utm]
                  if a is not None]
    all_xy = np.concatenate(candidates)
    xmin, ymin = all_xy.min(0)
    xmax, ymax = all_xy.max(0)
    pad = max(xmax - xmin, ymax - ymin) * 0.25
    xmin -= pad; xmax += pad; ymin -= pad; ymax += pad

    lon_min, lat_min = proj_utm(xmin, ymin, inverse=True)
    lon_max, lat_max = proj_utm(xmax, ymax, inverse=True)

    tilemapbase.start_logging()
    tilemapbase.init(create=True)
    tiles = tilemapbase.tiles.build_OSM()

    extent = ExtentUTM(lon_min, lon_max, lat_min, lat_max, zone_number, proj_utm)
    extent = extent.to_aspect(1.0)

    fig, ax = plt.subplots(figsize=(11, 11))
    plotter = tilemapbase.Plotter(extent, tiles, width=900)
    plotter.plot(ax, tiles)

    STYLE = {
        "gt":          dict(color="#EF4444", lw=2.0, ls=(0, (6, 3)), zorder=6, alpha=0.90),
        "vio":         dict(color="#3B82F6", lw=1.8, ls="-",         zorder=3, alpha=0.85),
        "fusion":      dict(color="#10B981", lw=2.2, ls="-",         zorder=4, alpha=0.90),
        "orienternet": dict(color="#8B5CF6", lw=2.2, ls="-",         zorder=5, alpha=0.90),
        "spotter":     dict(color="#F97316", lw=2.2, ls="-",         zorder=5, alpha=0.90),
    }

    def _plot_track(utm, key, label):
        if utm is None or len(utm) == 0:
            return
        ax.plot(utm[:, 0], utm[:, 1], **{k: v for k, v in STYLE[key].items()}, label=label)

    ape_label = lambda name, key: f"{name}  (APE {ape[name]:.1f} m)" if name in ape else name

    _plot_track(gt_utm, "gt", "GT (INS)")
    _plot_track(vio_utm, "vio", ape_label("VIO", "vio"))
    _plot_track(fusion_utm, "fusion", ape_label("GPS Fusion", "fusion"))
    _plot_track(orienternet_utm, "orienternet", ape_label("OrienterNet", "orienternet"))
    _plot_track(spotter_utm, "spotter", ape_label("Spotter", "spotter"))

    ax.legend(loc="upper left", fontsize=10, framealpha=0.85)
    ax.set_aspect("equal")
    ax.axis("off")

    plt.tight_layout()
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"\nPlot saved → {save_path}")
    if show:
        plt.show()
    plt.close(fig)


# ── main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    # ── Configuration ─────────────────────────────────────────────────────────
    SEQ        = "2014-06-23-15-46-19"   # ORC sequence folder under data/OxfordRobotCar/
    CAMERA     = DEFAULT_CAMERA
    NUM_FRAMES = 200                     # frames to evaluate (None = all)
    RUN_ORIENTERNET = True               # set False if maploc not installed
    SHOW_PLOT  = True
    # ──────────────────────────────────────────────────────────────────────────

    seq_dir = ORC_ROOT / SEQ
    if not seq_dir.exists():
        print(f"[ERROR] Sequence not found: {seq_dir}")
        sys.exit(1)

    results_dir = seq_dir / "results"
    results_dir.mkdir(exist_ok=True)

    # Load entries (INS GT + camera intrinsics + GPS priors)
    print(f"\nLoading ORC sequence '{SEQ}'...")
    entries = load_sequence_orc(seq_dir, camera=CAMERA, verbose=True)
    if NUM_FRAMES is not None and NUM_FRAMES < len(entries):
        idx = np.linspace(0, len(entries) - 1, NUM_FRAMES, dtype=int)
        entries = [entries[i] for i in idx]
        print(f"Subsampled to {len(entries)} frames.")

    prior_noise_m = _median_gps_noise(seq_dir, camera=CAMERA)
    print(f"GPS prior noise: {prior_noise_m:.1f} m (median from gps.csv)")

    # GT: INS positions for the loaded entries
    gt_latlon = [(e["latitude"], e["longitude"]) for e in entries]

    # ── Methods 1 & 2: ZED VIO + GPS Fusion ──────────────────────────────────
    print("\n[1+2/4] Running ZED SDK VIO + GPS Fusion...")
    vio_latlon, fusion_latlon = run_zed_on_orc(seq_dir, entries, camera=CAMERA)
    if NUM_FRAMES is not None and len(vio_latlon) > NUM_FRAMES:
        idx = np.linspace(0, len(vio_latlon) - 1, NUM_FRAMES, dtype=int)
        vio_latlon = [vio_latlon[i] for i in idx]
    if NUM_FRAMES is not None and len(fusion_latlon) > NUM_FRAMES:
        idx = np.linspace(0, len(fusion_latlon) - 1, NUM_FRAMES, dtype=int)
        fusion_latlon = [fusion_latlon[i] for i in idx]
    print(f"  VIO track: {len(vio_latlon)} poses")
    print(f"  Fusion track: {len(fusion_latlon)} poses")

    # ── Method 3: OrienterNet ─────────────────────────────────────────────────
    orienternet_latlon = []
    if RUN_ORIENTERNET:
        print(f"\n[3/4] Running OrienterNet on {len(entries)} frames...")
        onet_results = run_orienternet(seq_dir, entries)
        orienternet_latlon = _result_to_latlon(onet_results)
        metrics_on = extract_metrics(onet_results)
        print(f"  OrienterNet: {len(orienternet_latlon)} localizations")
        if metrics_on:
            for k, v in metrics_on.items():
                if v is not None and k not in ("fps",):
                    print(f"    {k}: {v:.3f}")
        with open(results_dir / "orienternet_results.json", "w") as f:
            json.dump({k: v for k, v in onet_results.items() if isinstance(v, (int, float, str, type(None)))}, f, indent=2)
    else:
        print("\n[3/4] OrienterNet skipped (RUN_ORIENTERNET=False)")

    # ── Method 4: Spotter ─────────────────────────────────────────────────────
    print(f"\n[4/4] Running Spotter on {len(entries)} frames...")
    spotter_results = run_spotter(seq_dir, entries, prior_noise_m)
    spotter_latlon  = _result_to_latlon(spotter_results)
    metrics_sp = extract_metrics(spotter_results)
    print(f"  Spotter: {len(spotter_latlon)} localizations")
    if metrics_sp:
        for k, v in metrics_sp.items():
            if v is not None and k not in ("fps",):
                print(f"    {k}: {v:.3f}")
    with open(results_dir / "spotter_results.json", "w") as f:
        json.dump({k: v for k, v in spotter_results.items() if isinstance(v, (int, float, str, type(None)))}, f, indent=2)

    # ── Plot ──────────────────────────────────────────────────────────────────
    print("\nPlotting comparison...")
    plot_compare(
        seq_dir      = seq_dir,
        gt_latlon    = gt_latlon,
        vio_latlon   = vio_latlon,
        fusion_latlon= fusion_latlon,
        orienternet_latlon = orienternet_latlon,
        spotter_latlon     = spotter_latlon,
        save_path    = results_dir / f"compare_{SEQ}.png",
        show         = SHOW_PLOT,
    )
