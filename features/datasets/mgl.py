#!/usr/bin/env python3
"""
MGL (Map-Guided Localization) dataset wrapper for GSV feature database building.

Given an MGL location name (e.g. "berlin"), the script:
  1. Looks up the pre-defined bounding box for that location.
  2. Computes the centre and bounding radius for the GSV download.
  3. Runs the requested GSV pipeline phase(s) and saves outputs inside
     data/MGL/<location>/

Usage examples:
    # Full pipeline in one shot
    python MGL_wrapper.py --loc berlin --download --segment --extract

    # Individual phases
    python MGL_wrapper.py --loc berlin --download
    python MGL_wrapper.py --loc berlin --segment
    python MGL_wrapper.py --loc berlin --extract

    # List available locations
    python MGL_wrapper.py --list
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]   # repo root (file is at features/datasets/)
_FEAT = ROOT / "features"
for _p in [str(ROOT), str(_FEAT)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

# ---------------------------------------------------------------------------
# Location bounding boxes (lon_min, lat_min, lon_max, lat_max)
# Mirrored from generate_mgl_splits.py — keep in sync.
# ---------------------------------------------------------------------------
MGL_LOCATIONS = {
    "sanfrancisco_soma":  (-122.410307, 37.770364, -122.388772, 37.795545),
    "sanfrancisco_hayes": (-122.438415, 37.768634, -122.410605, 37.783894),
    "amsterdam":          (4.845284,    52.340679, 4.926147,    52.386299),
    "lemans":             (0.185752,    47.995125, 0.224088,    48.014209),
    "berlin":             (13.416271,   52.459656, 13.469829,   52.499195),
    "montrouge":          (2.298958,    48.80874,  2.332989,    48.825276),
    "nantes":             (-1.585839,   47.198289, -1.51318,    47.236161),
    "toulouse":           (1.429457,    43.591434, 1.456653,    43.61343),
    "vilnius":            (25.258633,   54.672956, 25.296094,   54.696755),
    "helsinki":           (24.8975480117, 60.1449128318, 24.9816543235, 60.1770977471),
    "milan":              (9.1732723899, 45.4810977947, 9.2255987917, 45.5284238563),
    "avignon":            (4.7887045302, 43.9416178156, 4.8227015622, 43.9584848909),
    "paris":              (2.306823,    48.833827, 2.39067,     48.889335),
}


def bbox_to_center_radius(bbox: tuple):
    """
    Return (center_lat, center_lon, radius_km) for a (lon_min, lat_min, lon_max, lat_max) bbox.
    Radius is the half-diagonal of the bbox with a 10% buffer.
    """
    lon_min, lat_min, lon_max, lat_max = bbox
    center_lat = (lat_min + lat_max) / 2.0
    center_lon = (lon_min + lon_max) / 2.0

    # Convert half-extents to metres (approximate)
    lat_deg_m = 111_320.0
    lon_deg_m = 111_320.0 * np.cos(np.radians(center_lat))
    half_lat_m = (lat_max - lat_min) / 2.0 * lat_deg_m
    half_lon_m = (lon_max - lon_min) / 2.0 * lon_deg_m
    radius_m   = np.hypot(half_lat_m, half_lon_m) * 1.10   # 10% buffer

    return center_lat, center_lon, radius_m / 1000.0


def main():
    parser = argparse.ArgumentParser(
        description="Build a GSV feature database for an MGL location.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--loc",      type=str, default=None,
                        help="MGL location name, e.g. 'berlin'")
    parser.add_argument("--list",     action="store_true",
                        help="List available location names and exit")
    parser.add_argument("--data-root", type=str, default="../data/MGL",
                        help="Path to the MGL root directory (default: ../data/MGL)")
    parser.add_argument("--download", action="store_true", help="Phase 1: download GSV images")
    parser.add_argument("--segment",  action="store_true", help="Phase 2: building segmentation")
    parser.add_argument("--extract",  action="store_true", help="Phase 3: feature extraction")
    args = parser.parse_args()

    if args.list:
        print("Available MGL locations:")
        for name in sorted(MGL_LOCATIONS):
            bbox = MGL_LOCATIONS[name]
            clat, clon, r_km = bbox_to_center_radius(bbox)
            print(f"  {name:<24}  center=({clat:.4f}, {clon:.4f})  radius≈{r_km:.2f} km")
        return

    if not args.loc:
        parser.error("--loc is required (or use --list to see available locations)")

    loc = args.loc.lower()
    if loc not in MGL_LOCATIONS:
        print(f"[ERROR] Unknown location '{loc}'.")
        print(f"        Available: {', '.join(sorted(MGL_LOCATIONS))}")
        sys.exit(1)

    bbox = MGL_LOCATIONS[loc]
    center_lat, center_lon, radius_km = bbox_to_center_radius(bbox)
    data_root = Path(args.data_root)
    loc_dir   = data_root / loc
    cache_dir = str(loc_dir) + "/"

    print(f"\nMGL location: {loc}")
    print(f"  Bbox    : lon=[{bbox[0]:.5f}, {bbox[2]:.5f}]  lat=[{bbox[1]:.5f}, {bbox[3]:.5f}]")
    print(f"  Center  : ({center_lat:.5f}, {center_lon:.5f})")
    print(f"  Radius  : {radius_km:.3f} km  (10% buffer on half-diagonal)")
    print(f"  Output  : {loc_dir}/")

    loc_dir.mkdir(parents=True, exist_ok=True)

    if not any([args.download, args.segment, args.extract]):
        print("\nNo action selected.  Use --download, --segment, --extract.")
        print(f"\nFull pipeline example:")
        print(f"  python MGL_wrapper.py --loc {loc} --download --segment --extract")
        return

    sys.path.insert(0, str(ROOT / "features"))
    from gsv_exploit import GSV_exploitation

    extractor = GSV_exploitation(cache_dir=cache_dir)

    if args.download:
        print("\n" + "─" * 60)
        print("Phase 1 — Downloading GSV images (MGL-precise)")
        print("─" * 60)

        dump_path = loc_dir / "dump.json"
        if not dump_path.exists():
            print(f"[ERROR] dump.json not found at {dump_path}.")
            print("        Run the Mapillary preparation pipeline first, or use")
            print("        gsv_exploit.py directly with --radius for a plain radius download.")
            sys.exit(1)

        print(f"Loading MGL positions from {dump_path} …")
        with open(dump_path) as f:
            dump = json.load(f)

        mgl_positions = []
        for seq_data in dump.values():
            for view in seq_data["views"].values():
                lat, lon = view["latlong"]
                mgl_positions.append((lat, lon))

        print(f"  {len(mgl_positions):,} frame positions loaded from {len(dump):,} sequences.")

        extractor.get_street_view_images_for_mgl(
            mgl_positions=mgl_positions,
            buffer_m=40.0,
            intervals_m=10.0,
        )

    if args.segment:
        print("\n" + "─" * 60)
        print("Phase 2 — Building segmentation")
        print("─" * 60)
        extractor.get_building_segmentation(
            model_seg="LangSAM",
            plot_results=False,
            skip_existing=False,
        )

    if args.extract:
        print("\n" + "─" * 60)
        print("Phase 3 — Feature extraction and localization")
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


if __name__ == "__main__":
    main()
