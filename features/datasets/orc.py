#!/usr/bin/env python3
"""
Oxford Robot Car (ORC) dataset wrapper for GSV feature database building.

Given an ORC sequence name (e.g. "2014-06-23-15-46-19"), this script:
  1. Reads the ego-vehicle trajectory from gps/ins.csv (INS-fused lat/lon/yaw).
  2. Computes the centre and radius of the area covered.
  3. Runs the requested GSV pipeline phase(s) (download / segment / extract)
     and stores outputs inside the sequence directory:
         data/OxfordRobotCar/<sequence>/

Sequence layout (Oxford Robot Car SDK format)
---------------------------------------------
data/OxfordRobotCar/<sequence>/
    gps/<sequence>/gps/
        ins.csv          — INS-fused lat, lon, yaw (≈100 Hz)
        gps.csv          — raw GPS (~5 Hz)
    stereo_left_01/<sequence>/stereo/
        left/            — left stereo camera images (1280×960 PNG, timestamp filenames)
        stereo.timestamps
    stereo_left_02/...
    stereo_right_01/...
    vo/<sequence>/vo/vo.csv

Camera intrinsics (stereo left, 1280×960)
-----------------------------------------
Published ORC calibration — use these when building K for Spotter:
    fx = fy = 983.044
    cx = 643.646,  cy = 493.327
    k1 = -0.3730,  k2 =  0.1773,  p1 = 0.0,  p2 = 0.0,  k3 = 0.0

Usage examples:
    # Full pipeline for one sequence
    python ORC_wrapper.py --seq 2014-06-23-15-46-19 --download --segment --extract

    # All sequences in the ORC root
    python ORC_wrapper.py --all --download --segment --extract

    # List available sequences
    python ORC_wrapper.py --list

    # Choose a different camera (default: stereo_left_01)
    python ORC_wrapper.py --seq 2014-06-23-15-46-19 --camera stereo_left_02 --download
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]   # repo root (file is at features/datasets/)
_FEAT = ROOT / "features"
for _p in [str(ROOT), str(_FEAT)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

ORC_ROOT = ROOT / "data" / "OxfordRobotCar"

# Default front-facing camera
DEFAULT_CAMERA = "stereo_left_01"

# Published stereo-left intrinsics (1280×960) — from ORC SDK
# Source: robotcar-dataset.robots.ox.ac.uk/documentation
ORC_INTRINSICS = {
    "stereo_left_01":  dict(fx=983.044, fy=983.044, cx=643.646, cy=493.327,
                             k1=-0.373, k2=0.177, p1=0.0, p2=0.0, k3=0.0,
                             width=1280, height=960),
    "stereo_left_02":  dict(fx=983.044, fy=983.044, cx=643.646, cy=493.327,
                             k1=-0.373, k2=0.177, p1=0.0, p2=0.0, k3=0.0,
                             width=1280, height=960),
    "stereo_right_01": dict(fx=983.044, fy=983.044, cx=643.646, cy=493.327,
                             k1=-0.373, k2=0.177, p1=0.0, p2=0.0, k3=0.0,
                             width=1280, height=960),
    "stereo_right_02": dict(fx=983.044, fy=983.044, cx=643.646, cy=493.327,
                             k1=-0.373, k2=0.177, p1=0.0, p2=0.0, k3=0.0,
                             width=1280, height=960),
}


# ── helpers ───────────────────────────────────────────────────────────────────

def _ins_path(seq_dir: Path) -> Path:
    """Return path to ins.csv for the given sequence directory."""
    return seq_dir / "gps" / seq_dir.name / "gps" / "ins.csv"


def _images_dir(seq_dir: Path, camera: str) -> Path:
    """Return path to the image folder for a given camera."""
    # stereo cameras: stereo_left_01/<seq>/stereo/left  or right
    side = "left" if "left" in camera else "right"
    return seq_dir / camera / seq_dir.name / "stereo" / side


def _load_trajectory(seq_dir: Path, subsample_m: float = 5.0):
    """
    Load the INS trajectory, drop duplicate positions, and subsample to
    approximately one pose every `subsample_m` metres.

    Uses ins.csv (lat, lon, yaw) in preference to raw gps.csv because
    INS fuses GPS + IMU and is smoother.

    Returns list of (lat, lon) tuples and the median GPS accuracy (m).
    """
    ins = _ins_path(seq_dir)
    if not ins.exists():
        raise FileNotFoundError(f"ins.csv not found: {ins}")

    df = pd.read_csv(str(ins))
    df = df.dropna(subset=["latitude", "longitude"]).sort_values("timestamp").reset_index(drop=True)

    lat_deg_m = 111_320.0
    positions = []
    last_lat = last_lon = None
    accumulated = 0.0

    for _, row in df.iterrows():
        lat, lon = float(row["latitude"]), float(row["longitude"])
        if not (np.isfinite(lat) and np.isfinite(lon)):
            continue
        if last_lat is None:
            positions.append((lat, lon))
            last_lat, last_lon = lat, lon
            continue
        dlat = (lat - last_lat) * lat_deg_m
        dlon = (lon - last_lon) * lat_deg_m * np.cos(np.radians(lat))
        accumulated += np.hypot(dlat, dlon)
        if accumulated >= subsample_m:
            positions.append((lat, lon))
            last_lat, last_lon = lat, lon
            accumulated = 0.0

    return positions


def _bbox_from_positions(positions, buffer_m: float = 60.0):
    """Return (lon_min, lat_min, lon_max, lat_max) with a metre buffer."""
    lats = np.array([p[0] for p in positions])
    lons = np.array([p[1] for p in positions])
    lat_c = lats.mean()
    buf_lat = buffer_m / 111_320.0
    buf_lon = buffer_m / (111_320.0 * np.cos(np.radians(lat_c)))
    return (
        float(lons.min() - buf_lon), float(lats.min() - buf_lat),
        float(lons.max() + buf_lon), float(lats.max() + buf_lat),
    )


def _list_sequences(root: Path = ORC_ROOT):
    """Return sorted list of valid ORC sequence directories."""
    if not root.exists():
        return []
    return sorted(
        p for p in root.iterdir()
        if p.is_dir() and _ins_path(p).exists()
    )


# ── per-sequence pipeline ─────────────────────────────────────────────────────

def run_sequence(seq_dir: Path, camera: str, args):
    print(f"\n{'='*60}")
    print(f"Sequence : {seq_dir.name}")

    positions = _load_trajectory(seq_dir, subsample_m=5.0)
    if not positions:
        print("  [SKIP] No valid INS positions found.")
        return

    lats = [p[0] for p in positions]
    lons = [p[1] for p in positions]
    lat_c  = np.mean(lats)
    center = (lat_c, float(np.mean(lons)))

    lat_span_m = (max(lats) - min(lats)) * 111_320
    lon_span_m = (max(lons) - min(lons)) * 111_320 * np.cos(np.radians(lat_c))
    half_diag_m = np.hypot(lat_span_m, lon_span_m) / 2
    radius_km = (half_diag_m + 150.0) / 1000.0

    bbox = _bbox_from_positions(positions)
    imgs_dir = _images_dir(seq_dir, camera)
    n_images = len(list(imgs_dir.glob("*.png"))) if imgs_dir.exists() else 0
    intr = ORC_INTRINSICS.get(camera, ORC_INTRINSICS[DEFAULT_CAMERA])

    print(f"Camera   : {camera}  ({intr['width']}×{intr['height']})  "
          f"fx={intr['fx']:.1f}  cx={intr['cx']:.1f}  cy={intr['cy']:.1f}")
    print(f"Poses    : {len(positions)} (subsampled at 5 m intervals from INS)")
    print(f"Images   : {n_images} in {imgs_dir.relative_to(ROOT)}")
    print(f"Span     : {lat_span_m:.0f} m × {lon_span_m:.0f} m")
    print(f"Center   : {center[0]:.5f}, {center[1]:.5f}   radius: {radius_km:.3f} km")
    print(f"Bbox     : lon=[{bbox[0]:.5f}, {bbox[2]:.5f}]  lat=[{bbox[1]:.5f}, {bbox[3]:.5f}]")
    print(f"Output   : {seq_dir}/")

    cache_dir = str(seq_dir) + "/"
    sys.path.insert(0, str(ROOT / "features"))
    from gsv_exploit import GSV_exploitation
    extractor = GSV_exploitation(cache_dir=cache_dir)

    if args.download:
        print("\n" + "─" * 60)
        print("Phase 1 — Downloading GSV images")
        print("─" * 60)
        extractor.get_street_view_images(
            prior_address=center,
            radius_km=radius_km,
            gt_positions=positions,
        )

    if args.segment:
        print("\n" + "─" * 60)
        print("Phase 2 — Building segmentation")
        print("─" * 60)
        extractor.get_building_segmentation(
            model_seg="LangSAM",
            plot_results=False,
            skip_existing=True,
        )

    if args.extract:
        print("\n" + "─" * 60)
        print("Phase 3 — Feature extraction")
        print("─" * 60)
        extractor.feature_extraction_and_location(
            prior_location=None,
            radius_m=None,
            plot_features_on_image=False,
            plot_features_on_map=False,
            skip_existing=False,
            optimize_altitude=False,
            only_index=None,
        )


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Build a GSV feature database for Oxford Robot Car sequences.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--seq",       type=str, default=None,
                        help="Sequence name (folder under data/OxfordRobotCar/)")
    parser.add_argument("--all",       action="store_true",
                        help="Run on all sequences under data/OxfordRobotCar/")
    parser.add_argument("--list",      action="store_true",
                        help="List available sequences and exit")
    parser.add_argument("--data-root", type=str, default=str(ORC_ROOT),
                        help=f"Path to ORC root (default: {ORC_ROOT})")
    parser.add_argument("--camera",    type=str, default=DEFAULT_CAMERA,
                        choices=list(ORC_INTRINSICS.keys()),
                        help=f"Camera to use (default: {DEFAULT_CAMERA})")
    parser.add_argument("--download",  action="store_true", help="Phase 1: download GSV images")
    parser.add_argument("--segment",   action="store_true", help="Phase 2: building segmentation")
    parser.add_argument("--extract",   action="store_true", help="Phase 3: feature extraction")
    args = parser.parse_args()

    root = Path(args.data_root)
    sequences = _list_sequences(root)

    if args.list:
        if not sequences:
            print(f"No sequences found under {root}")
            return
        print(f"{'SEQUENCE':<30} {'POSES':>6}  {'SPAN (m)':>14}  BBOX")
        print("─" * 90)
        for seq_dir in sequences:
            try:
                positions = _load_trajectory(seq_dir, subsample_m=10.0)
                lats = [p[0] for p in positions]
                lons = [p[1] for p in positions]
                lat_span = (max(lats) - min(lats)) * 111_320
                lon_span = (max(lons) - min(lons)) * 111_320 * np.cos(np.radians(np.mean(lats)))
                bbox = _bbox_from_positions(positions)
                print(f"{seq_dir.name:<30} {len(positions):>6}  "
                      f"{lat_span:>6.0f} × {lon_span:<6.0f}  "
                      f"lon=[{bbox[0]:.4f},{bbox[2]:.4f}] lat=[{bbox[1]:.4f},{bbox[3]:.4f}]")
            except Exception as e:
                print(f"{seq_dir.name:<30} ERROR: {e}")
        return

    if not args.seq and not args.all:
        parser.error("Specify --seq <name>, --all, or --list")

    if not any([args.download, args.segment, args.extract]):
        print("No action selected. Use --download, --segment, --extract (or a combination).")
        return

    if args.all:
        if not sequences:
            print(f"No sequences found under {root}")
            return
        print(f"Running on all {len(sequences)} sequences.")
        for seq_dir in sequences:
            try:
                run_sequence(seq_dir, args.camera, args)
            except Exception as e:
                print(f"  [ERROR] {seq_dir.name}: {e}")
    else:
        seq_dir = root / args.seq
        if not seq_dir.exists():
            print(f"[ERROR] Sequence not found: {seq_dir}")
            sys.exit(1)
        run_sequence(seq_dir, args.camera, args)


if __name__ == "__main__":
    main()
