#!/usr/bin/env python3
"""
Plot GT, ZED Fusion, VIO, and Spotter tracks from a captured sequence on OpenStreetMap.

GT comes from GT.txt (tab-separated lat/lon track points).
APE (mean closest-point distance to GT) is reported for each track in the legend.

Usage:
    python watch.py <sequence_dir>
    python watch.py sequences/20260507_172631 --no-show
"""

import argparse
import csv
import math
import sys
from pathlib import Path

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import tilemapbase
from pyproj import Proj
from scipy.spatial import cKDTree

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "modules" / "mapinmeters"))

from mapinmeters.extentutm import ExtentUTM
from core.geo import latlon_to_utm


# ── helpers ───────────────────────────────────────────────────────────────────

def _f(val):
    try:
        v = float(val)
        return v if math.isfinite(v) else None
    except (ValueError, TypeError):
        return None


def _align_vio_to_utm(vio_xy, utm_xy):
    """2-D rigid alignment via SVD. Returns (R 2×2, t shape-2)."""
    src = np.array(vio_xy, dtype=float)
    dst = np.array(utm_xy, dtype=float)
    sc = src.mean(0);  dc = dst.mean(0)
    sn = src - sc;     dn = dst - dc
    H  = sn.T @ dn
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    return R, dc - R @ sc


def _densify(xy, n=4000):
    """Resample a polyline to n equally-spaced points along its arc length."""
    d = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1])))])
    if d[-1] == 0:
        return xy
    t = np.linspace(0.0, d[-1], n)
    return np.column_stack([np.interp(t, d, xy[:, 0]), np.interp(t, d, xy[:, 1])])


def _ape(pred_xy, gt_dense):
    """Mean distance from each predicted point to its nearest GT point."""
    tree = cKDTree(gt_dense)
    dists, _ = tree.query(pred_xy)
    return float(np.mean(dists))


def _load_gt(seq_dir, proj_utm):
    """Load GT.txt (tab-separated) and return UTM array, or None if missing."""
    gt_path = seq_dir / "GT.txt"
    if not gt_path.exists():
        return None
    latlon = []
    with open(gt_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            lat = _f(row.get("latitude"))
            lon = _f(row.get("longitude"))
            if lat is not None and lon is not None:
                latlon.append((lat, lon))
    if not latlon:
        return None
    return np.array([proj_utm(lon, lat) for lat, lon in latlon])


# ── main ──────────────────────────────────────────────────────────────────────

def run(args):
    seq_dir  = Path(args.seq_dir).resolve()
    csv_path = seq_dir / "data.csv"
    if not csv_path.exists():
        raise SystemExit(f"[ERROR] data.csv not found in {seq_dir}")

    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit("[ERROR] data.csv is empty")

    # ── parse tracks ──────────────────────────────────────────────────────────
    gps_latlon   = []   # kept only to determine UTM zone / VIO fallback
    fused_latlon = []
    vio_paired   = []   # (vio_x, vio_y, ref_lat, ref_lon) for georef alignment
    vio_all      = []

    prev_gps = prev_fus = prev_fus_for_vio = prev_gps_for_vio = None

    for row in rows:
        lat  = _f(row.get("gps_lat"));   lon  = _f(row.get("gps_lon"))
        flat = _f(row.get("fused_lat")); flon = _f(row.get("fused_lon"))
        vx   = _f(row.get("vio_tx"));   vy   = _f(row.get("vio_ty"))

        if lat and lon and (lat, lon) != prev_gps:
            gps_latlon.append((lat, lon))
            prev_gps = (lat, lon)
            # GPS fallback for VIO pairing (used only if no fused available)
            if vx is not None and vy is not None and (lat, lon) != prev_gps_for_vio:
                prev_gps_for_vio = (lat, lon)

        if flat and flon and (flat, flon) != prev_fus:
            fused_latlon.append((flat, flon))
            prev_fus = (flat, flon)
            if vx is not None and vy is not None and (flat, flon) != prev_fus_for_vio:
                vio_paired.append((vx, vy, flat, flon))
                prev_fus_for_vio = (flat, flon)

        if vx is not None and vy is not None:
            vio_all.append((vx, vy))

    # If no fused-paired VIO, fall back to GPS
    if not vio_paired:
        prev_gps_for_vio = None
        for row in rows:
            lat = _f(row.get("gps_lat")); lon = _f(row.get("gps_lon"))
            vx  = _f(row.get("vio_tx")); vy  = _f(row.get("vio_ty"))
            if lat and lon and vx is not None and vy is not None and (lat, lon) != prev_gps_for_vio:
                vio_paired.append((vx, vy, lat, lon))
                prev_gps_for_vio = (lat, lon)

    ref_latlon = fused_latlon or gps_latlon
    if not ref_latlon:
        raise SystemExit("[ERROR] no valid coordinates in CSV")

    # ── UTM projection ────────────────────────────────────────────────────────
    ref_lat, ref_lon = ref_latlon[0]
    _, _, zone_number, _ = latlon_to_utm(ref_lat, ref_lon)
    proj_utm = Proj(proj="utm", zone=zone_number, ellps="WGS84", preserve_units=False)

    def _to_utm(latlon_list):
        return np.array([proj_utm(lon, lat) for lat, lon in latlon_list])

    fused_utm   = _to_utm(fused_latlon) if fused_latlon else None
    gt_utm      = _load_gt(seq_dir, proj_utm)

    # ── load Spotter predictions ──────────────────────────────────────────────
    spotter_latlon = []
    spotter_csv = seq_dir / "spotter_results.csv"
    if spotter_csv.exists():
        with open(spotter_csv, newline="") as f:
            for row in csv.DictReader(f):
                slat = _f(row.get("spotter_lat"))
                slon = _f(row.get("spotter_lon"))
                if slat and slon:
                    spotter_latlon.append((slat, slon))
    spotter_utm = _to_utm(spotter_latlon) if spotter_latlon else None

    # ── georeference VIO via rigid alignment ─────────────────────────────────
    vio_utm = None
    if len(vio_paired) >= 3:
        vio_src = [(p[0], p[1]) for p in vio_paired]
        ref_utm = [proj_utm(p[3], p[2]) for p in vio_paired]
        R, t    = _align_vio_to_utm(vio_src, ref_utm)
        # Anchor first paired VIO point to its reference fix
        first_vio_aligned = R @ np.array(vio_src[0]) + t
        t = t + (np.array(ref_utm[0]) - first_vio_aligned)
        vio_pts = np.array([R @ np.array([vx, vy]) + t for vx, vy in vio_all])
        keep    = np.concatenate([[True], np.any(np.diff(vio_pts, axis=0) != 0, axis=1)])
        vio_utm = vio_pts[keep]

    # ── APE against GT ────────────────────────────────────────────────────────
    ape = {}
    if gt_utm is not None and len(gt_utm) >= 2:
        gt_dense = _densify(gt_utm)
        for name, xy in [("VIO", vio_utm), ("Fusion", fused_utm), ("Spotter", spotter_utm)]:
            if xy is not None and len(xy) > 0:
                ape[name] = _ape(xy, gt_dense)

    if ape:
        print("[APE vs GT]  " + "   ".join(f"{n}: {v:.2f} m" for n, v in ape.items()))

    # ── bounding box ─────────────────────────────────────────────────────────
    candidates = [a for a in [gt_utm, fused_utm, vio_utm, spotter_utm] if a is not None]
    if not candidates:
        raise SystemExit("[ERROR] no tracks to plot")
    all_xy = np.concatenate(candidates)
    xmin, ymin = all_xy.min(0)
    xmax, ymax = all_xy.max(0)
    pad = max((xmax - xmin), (ymax - ymin)) * 0.40 
    xmin -= pad;  xmax += pad
    ymin -= pad;  ymax += pad

    lon_min, lat_min = proj_utm(xmin, ymin, inverse=True)
    lon_max, lat_max = proj_utm(xmax, ymax, inverse=True)

    # ── tilemapbase ───────────────────────────────────────────────────────────
    tilemapbase.start_logging()
    tilemapbase.init(create=True)
    tiles = tilemapbase.tiles.build_OSM()

    extent = ExtentUTM(lon_min, lon_max, lat_min, lat_max, zone_number, proj_utm)
    extent = extent.to_aspect(1.0)

    fig, ax = plt.subplots(figsize=(10, 10))
    plotter = tilemapbase.Plotter(extent, tiles, width=800)
    plotter.plot(ax, tiles)

    # ── styles ────────────────────────────────────────────────────────────────
    STYLE = {
        "gt":      dict(color="#EF4444", lw=2.0, ls=(0, (6, 3)), label="Ground Truth",   zorder=6, alpha=0.90),
        "vio":     dict(color="#3B82F6", lw=2.0, ls="-",         label="VIO",            zorder=3, alpha=0.90),
        "fused":   dict(color="#10B981", lw=2.5, ls="-",         label="ZED Fusion",     zorder=4, alpha=0.90),
        "spotter": dict(color="#F97316", lw=2.5, ls="-",         label="Spotter",        zorder=5, alpha=0.90),
    }

    named = [("gt", gt_utm), ("vio", vio_utm), ("fused", fused_utm), ("spotter", spotter_utm)]
    for key, xy in named:
        if xy is None or len(xy) == 0:
            continue
        s = STYLE[key]
        ax.plot(xy[:, 0], xy[:, 1], color=s["color"], lw=s["lw"],
                ls=s["ls"], alpha=s["alpha"], zorder=s["zorder"])

    ax.set_aspect("equal")
    ax.set_axis_off()

    # ── legend ────────────────────────────────────────────────────────────────
    _ape_key = {"vio": "VIO", "fused": "Fusion", "spotter": "Spotter"}
    handles = []
    for key, xy in named:
        if xy is None or len(xy) == 0:
            continue
        s     = STYLE[key]
        label = s["label"]
        model = _ape_key.get(key)
        if model and model in ape:
            label += f"   APE {ape[model]:.1f} m"
        handles.append(
            mlines.Line2D([], [], color=s["color"], lw=2.0, ls=s["ls"], label=label)
        )
    ax.legend(handles=handles, loc="upper right", fontsize=9,
              framealpha=0.92, edgecolor="#D1D5DB", fancybox=False)

    plt.tight_layout()

    out_png = seq_dir / "watch.png"
    fig.savefig(str(out_png), dpi=200, bbox_inches="tight")
    print(f"[INFO] saved → {out_png}")

    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Plot sequence tracks on OpenStreetMap")
    ap.add_argument("seq_dir",   help="Sequence directory (must contain data.csv)")
    ap.add_argument("--no-show", action="store_true",
                    help="Save PNG without opening the plot window")
    run(ap.parse_args())
