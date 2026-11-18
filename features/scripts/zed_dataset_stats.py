"""
zed_dataset_stats.py — Comprehensive statistics for the ZED wearable dataset.

Prints a structured report suitable for writing the Dataset Construction section.

Usage:
    python features/scripts/zed_dataset_stats.py
"""

import sys
import json
import math
from pathlib import Path
from collections import defaultdict

_HERE = Path(__file__).resolve().parent   # features/scripts/
_FEAT = _HERE.parent                       # features/
_REPO = _FEAT.parent                       # repo root
for _p in [str(_REPO), str(_FEAT), str(_FEAT / "datasets")]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import pandas as pd
from PIL import Image

ZED_ROOT = _REPO / "data" / "zed"
SEQ2ZONE = json.loads((ZED_ROOT / "seq2zone.json").read_text())


# ── Haversine ────────────────────────────────────────────────────────────────
def _haversine(lat1, lon1, lat2, lon2):
    R = 6_371_000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlam/2)**2
    return 2 * R * math.asin(math.sqrt(a))


def _path_length_m(lats, lons):
    """Cumulative GPS path length in metres."""
    total = 0.0
    for i in range(1, len(lats)):
        if np.isfinite(lats[i]) and np.isfinite(lats[i-1]):
            total += _haversine(lats[i-1], lons[i-1], lats[i], lons[i])
    return total


# ── Camera config ─────────────────────────────────────────────────────────────
def _parse_zed_conf(conf_path: Path) -> dict:
    import configparser
    cfg = configparser.ConfigParser()
    cfg.read(str(conf_path))
    info = {}
    # Stereo baseline (mm)
    if cfg.has_option("STEREO", "Baseline"):
        info["baseline_mm"] = float(cfg["STEREO"]["Baseline"])
    # Left camera intrinsics at HD resolution (1280×720)
    if cfg.has_section("LEFT_CAM_HD"):
        s = cfg["LEFT_CAM_HD"]
        info["fx_hd"] = float(s.get("fx", "nan"))
        info["fy_hd"] = float(s.get("fy", "nan"))
        info["cx_hd"] = float(s.get("cx", "nan"))
        info["cy_hd"] = float(s.get("cy", "nan"))
    return info


# ── Per-sequence stats ────────────────────────────────────────────────────────
def _seq_stats(seq: str) -> dict | None:
    seq_dir = ZED_ROOT / seq
    csv_path = seq_dir / "data.csv"
    if not csv_path.exists():
        return None

    df = pd.read_csv(csv_path)
    zone = SEQ2ZONE.get(seq, "unknown")

    # Timestamps → FPS + duration
    ts_ns = df["zed_timestamp_ns"].dropna().astype(float)
    n_frames = len(df)
    duration_s = (ts_ns.iloc[-1] - ts_ns.iloc[0]) / 1e9 if len(ts_ns) > 1 else 0.0
    dt_ns = ts_ns.diff().dropna()
    fps_vals = 1e9 / dt_ns[dt_ns > 0]
    fps_mean = float(fps_vals.mean()) if len(fps_vals) else float("nan")
    fps_median = float(fps_vals.median()) if len(fps_vals) else float("nan")

    # GPS accuracy
    gps_acc = df["gps_accuracy_m"].dropna()
    gps_stats = dict(
        mean=float(gps_acc.mean()),
        median=float(gps_acc.median()),
        min=float(gps_acc.min()),
        max=float(gps_acc.max()),
        std=float(gps_acc.std()),
    ) if len(gps_acc) else {}

    # GPS path length (using raw GPS positions)
    gps_lats = df["gps_lat"].values
    gps_lons = df["gps_lon"].values
    gps_path_m = _path_length_m(gps_lats, gps_lons)

    # GT path length (manually annotated positions)
    gt_path_m = float("nan")
    gt_csv = seq_dir / "gt_manual.csv"
    if gt_csv.exists():
        gt = pd.read_csv(gt_csv).dropna(subset=["gt_lat", "gt_lon"])
        gt_path_m = _path_length_m(gt["gt_lat"].values, gt["gt_lon"].values)

    # Image resolution (sample first image)
    img_w = img_h = None
    left_dir = seq_dir / "images" / "left"
    imgs = sorted(left_dir.glob("*.png")) if left_dir.exists() else []
    if imgs:
        try:
            w, h = Image.open(imgs[0]).size
            img_w, img_h = w, h
        except Exception:
            pass

    # VIO availability
    has_vio = df["vio_tx"].notna().sum() > 10
    # Fused GPS availability
    has_fused = df["fused_lat"].notna().sum() > 10 if "fused_lat" in df.columns else False

    # IMU
    has_imu = df["imu_acc_x"].notna().sum() > 10

    return dict(
        seq=seq,
        zone=zone,
        n_frames=n_frames,
        n_images=len(imgs),
        duration_s=duration_s,
        fps_mean=fps_mean,
        fps_median=fps_median,
        gps_stats=gps_stats,
        gps_path_m=gps_path_m,
        gt_path_m=gt_path_m,
        img_w=img_w,
        img_h=img_h,
        has_vio=has_vio,
        has_fused=has_fused,
        has_imu=has_imu,
    )


# ─────────────────────────────────────────────────────────────────────────────

def main():
    seqs = sorted(SEQ2ZONE.keys())

    # ── Camera hardware ───────────────────────────────────────────────────────
    conf_files = list(ZED_ROOT.glob("01/*.conf"))
    cam_info = {}
    if conf_files:
        cam_info = _parse_zed_conf(conf_files[0])
        serial = conf_files[0].stem
    else:
        serial = "unknown"

    # ── Collect per-sequence stats ────────────────────────────────────────────
    all_stats = []
    for seq in seqs:
        s = _seq_stats(seq)
        if s:
            all_stats.append(s)

    zones = defaultdict(list)
    for s in all_stats:
        zones[s["zone"]].append(s)

    # ── Print report ──────────────────────────────────────────────────────────
    SEP = "=" * 70
    sep = "-" * 70

    print(SEP)
    print("  ZED WEARABLE DATASET — STATISTICS REPORT")
    print(SEP)

    # --- Camera ---
    print("\n── Camera & Hardware ──────────────────────────────────────────────")
    print(f"  Model          : ZED 2i (Stereolabs)")
    print(f"  Serial number  : {serial}")
    if cam_info.get("baseline_mm"):
        print(f"  Stereo baseline: {cam_info['baseline_mm']:.1f} mm")
    if cam_info.get("fx_hd"):
        print(f"  Focal length   : fx={cam_info['fx_hd']:.1f}  fy={cam_info['fy_hd']:.1f}  px")
        print(f"  Principal point: cx={cam_info['cx_hd']:.1f}  cy={cam_info['cy_hd']:.1f}  px")

    # --- Image resolution ---
    res_set = {(s["img_w"], s["img_h"]) for s in all_stats if s["img_w"]}
    if res_set:
        for w, h in sorted(res_set):
            print(f"  Image resolution: {w} × {h}  px  (HD mode)")

    # --- Sensors ---
    n_imu    = sum(1 for s in all_stats if s["has_imu"])
    n_vio    = sum(1 for s in all_stats if s["has_vio"])
    n_fused  = sum(1 for s in all_stats if s["has_fused"])
    print(f"  IMU            : {n_imu}/{len(all_stats)} sequences have IMU data")
    print(f"  VIO odometry   : {n_vio}/{len(all_stats)} sequences have VIO data")
    print(f"  GNSS-fused pos : {n_fused}/{len(all_stats)} sequences have fused GPS+VIO")

    # --- FPS ---
    fps_all = [s["fps_mean"] for s in all_stats if np.isfinite(s["fps_mean"])]
    print(f"\n  Frame rate     : mean={np.mean(fps_all):.2f} fps  "
          f"median={np.median(fps_all):.2f} fps  "
          f"range=[{np.min(fps_all):.1f}, {np.max(fps_all):.1f}]")
    print(f"  (ZED SDK captures at up to ~15 fps; effective rate depends on host load)")

    # --- GPS accuracy ---
    print("\n── GPS Accuracy ───────────────────────────────────────────────────")
    all_gps_mean  = [s["gps_stats"]["mean"]   for s in all_stats if s["gps_stats"]]
    all_gps_med   = [s["gps_stats"]["median"] for s in all_stats if s["gps_stats"]]
    all_gps_min   = [s["gps_stats"]["min"]    for s in all_stats if s["gps_stats"]]
    all_gps_max   = [s["gps_stats"]["max"]    for s in all_stats if s["gps_stats"]]
    print(f"  {'Seq':<5} {'Zone':<12} {'Mean':>7} {'Median':>8} {'Min':>6} {'Max':>6}")
    print(f"  {sep[:66]}")
    for s in all_stats:
        g = s["gps_stats"]
        if g:
            print(f"  {s['seq']:<5} {s['zone']:<12} "
                  f"{g['mean']:>6.1f}m {g['median']:>7.1f}m "
                  f"{g['min']:>5.1f}m {g['max']:>5.1f}m")
    print(f"  {sep[:66]}")
    print(f"  {'ALL':<5} {'':12} "
          f"{np.mean(all_gps_mean):>6.1f}m {np.mean(all_gps_med):>7.1f}m "
          f"{np.min(all_gps_min):>5.1f}m {np.max(all_gps_max):>5.1f}m")

    # --- Per-sequence summary ---
    print("\n── Per-Sequence Summary ───────────────────────────────────────────")
    print(f"  {'Seq':<5} {'Zone':<12} {'Frames':>7} {'Duration':>10} "
          f"{'GT dist':>9} {'GPS dist':>9} {'FPS':>6}")
    print(f"  {sep[:66]}")
    total_frames = total_dur = total_gt = total_gps = 0
    for s in all_stats:
        dur_str = f"{s['duration_s']:.0f}s" if np.isfinite(s["duration_s"]) else "—"
        gt_str  = f"{s['gt_path_m']:.0f}m" if np.isfinite(s["gt_path_m"]) else "—"
        gps_str = f"{s['gps_path_m']:.0f}m" if np.isfinite(s["gps_path_m"]) else "—"
        print(f"  {s['seq']:<5} {s['zone']:<12} {s['n_frames']:>7} "
              f"{dur_str:>10} {gt_str:>9} {gps_str:>9} "
              f"{s['fps_mean']:>5.1f}f")
        total_frames += s["n_frames"]
        if np.isfinite(s["duration_s"]):  total_dur += s["duration_s"]
        if np.isfinite(s["gt_path_m"]):   total_gt  += s["gt_path_m"]
        if np.isfinite(s["gps_path_m"]): total_gps += s["gps_path_m"]
    print(f"  {sep[:66]}")
    print(f"  {'TOTAL':<5} {'':12} {total_frames:>7} "
          f"{total_dur/60:.1f}min{' ':>5} "
          f"{total_gt:.0f}m{' ':>4} {total_gps:.0f}m")

    # --- Per-zone summary ---
    print("\n── Per-Zone Summary ───────────────────────────────────────────────")
    for zone, zone_seqs in sorted(zones.items()):
        n_seqs  = len(zone_seqs)
        n_fr    = sum(s["n_frames"] for s in zone_seqs)
        dur_s   = sum(s["duration_s"] for s in zone_seqs if np.isfinite(s["duration_s"]))
        gt_m    = sum(s["gt_path_m"] for s in zone_seqs if np.isfinite(s["gt_path_m"]))
        gps_acc = [s["gps_stats"]["mean"] for s in zone_seqs if s["gps_stats"]]
        print(f"\n  Zone: {zone.upper()}")
        print(f"    Sequences     : {n_seqs}  ({', '.join(s['seq'] for s in zone_seqs)})")
        print(f"    Total frames  : {n_fr}")
        print(f"    Total duration: {dur_s/60:.1f} min")
        print(f"    GT path length: {gt_m:.0f} m  ({gt_m/1000:.2f} km)")
        if gps_acc:
            print(f"    GPS accuracy  : mean={np.mean(gps_acc):.1f} m")

    # --- Overall totals ---
    print(f"\n── Overall Dataset ────────────────────────────────────────────────")
    print(f"  Sequences          : {len(all_stats)}")
    print(f"  Zones              : {len(zones)}  ({', '.join(sorted(zones.keys()))})")
    print(f"  Total frames       : {total_frames:,}")
    print(f"  Total duration     : {total_dur/60:.1f} min  ({total_dur:.0f} s)")
    print(f"  Total GT path      : {total_gt:.0f} m  ({total_gt/1000:.2f} km)")
    print(f"  Total GPS path     : {total_gps:.0f} m  ({total_gps/1000:.2f} km)")
    print(f"  Mean FPS           : {np.mean(fps_all):.2f}")
    print(f"  Mean GPS accuracy  : {np.mean(all_gps_mean):.1f} m")

    # --- Ground-truth annotation note ---
    gt_seqs = [s["seq"] for s in all_stats
               if (ZED_ROOT / s["seq"] / "gt_manual.csv").exists()]
    print(f"\n  Manual GT annotation: {len(gt_seqs)}/{len(all_stats)} sequences  "
          f"({', '.join(gt_seqs)})")
    print(f"  GT source: gt_manual.csv (manually annotated GPS positions)")

    print(f"\n{SEP}")
    print("  END OF REPORT")
    print(SEP)


if __name__ == "__main__":
    main()
