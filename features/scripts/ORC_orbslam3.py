#!/usr/bin/env python3
"""
Run ORB-SLAM3 stereo on an Oxford Robot Car sequence.

stereo_euroc expects:
    <seq_folder>/mav0/cam0/data/<timestamp>.png   (left)
    <seq_folder>/mav0/cam1/data/<timestamp>.png   (right)
    <timestamps_file>                              one timestamp per line

ORC layout:
    stereo_left_01/<seq>/stereo/left/<timestamp_us>.png
    stereo_right_01/<seq>/stereo/right/<timestamp_us>.png
    stereo_left_01/<seq>/stereo.timestamps          (cols: timestamp_us  valid)

This script:
  1. Creates a staging dir with two symlinks that satisfy the EuRoC layout.
  2. Writes a clean timestamps file (one µs value per line — these also become
     the image filename stems expected by the LoadImages function).
  3. Runs stereo_euroc and saves the trajectory to <seq_dir>/results/.

Outputs
-------
  CameraTrajectory_orc.txt    — per-frame TUM-format trajectory
  KeyFrameTrajectory_orc.txt  — key-frame subset

Usage:
    cd features && python orc_orbslam3.py               # uses SEQ below
    python orc_orbslam3.py --seq 2014-06-23-15-46-19
"""

import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import tilemapbase
from pyproj import Proj
from scipy.spatial import cKDTree

_FEAT_ROOT = Path(__file__).resolve().parents[1]   # features/
_REPO_ROOT = _FEAT_ROOT.parent                     # repo root
for _p in [str(_REPO_ROOT), str(_FEAT_ROOT), str(_FEAT_ROOT / "datasets")]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pandas as pd

from orc import ORC_ROOT, DEFAULT_CAMERA, _images_dir, _ins_path
from core.geo import latlon_to_utm

# ── Paths ─────────────────────────────────────────────────────────────────────

ORBSLAM3_DIR = _REPO_ROOT / "modules" / "ORB_SLAM3"
VOCABULARY   = ORBSLAM3_DIR / "Vocabulary" / "ORBvoc.txt"

# Monocular (default) — stereo_left_01 is forward-facing; no rectification needed
MONO_EXECUTABLE = ORBSLAM3_DIR / "Examples" / "Monocular" / "mono_euroc"
MONO_YAML       = ORBSLAM3_DIR / "Examples" / "Monocular" / "Oxford_RobotCar.yaml"

# Stereo — kept for reference but stereo_left_01/right_01 are side-facing cameras,
# not a rectified stereo pair; use only after proper stereo rectification.
STEREO_EXECUTABLE = ORBSLAM3_DIR / "Examples" / "Stereo" / "stereo_euroc"
STEREO_YAML       = ORBSLAM3_DIR / "Examples" / "Stereo" / "Oxford_RobotCar.yaml"

CAMERA_LEFT  = "stereo_left_01"
CAMERA_RIGHT = "stereo_right_01"

# ── Helpers ───────────────────────────────────────────────────────────────────

def _left_dir(seq_dir: Path) -> Path:
    return _images_dir(seq_dir, CAMERA_LEFT)


def _right_dir(seq_dir: Path) -> Path:
    """Right-side images live under stereo/right/ not stereo/left/."""
    return (seq_dir / CAMERA_RIGHT / seq_dir.name / "stereo" / "right")


def _timestamps_src(seq_dir: Path) -> Path:
    return seq_dir / CAMERA_LEFT / seq_dir.name / "stereo.timestamps"


def prepare_staging(seq_dir: Path, stereo: bool = False) -> tuple[Path, Path]:
    """
    Create <seq_dir>/orbslam3_staging/ with an EuRoC-compatible layout.

    cam0/data/ is a real directory populated with per-frame symlinks named in
    nanoseconds (<ts_us> × 1000).  The timestamps file also contains nanosecond
    values so that ORB-SLAM3's t/1e9 division yields correct seconds (ORC
    timestamps are in µs; using µs directly would give dt = 6.25e-5 s instead
    of 0.0625 s, stalling the RECENTLY_LOST recovery).

    cam1/data/ is a directory-level symlink to the right-camera folder (only
    created in stereo mode).

    Returns (staging_dir, timestamps_file).
    """
    staging = seq_dir / "orbslam3_staging"

    left_src  = _left_dir(seq_dir).resolve()
    right_src = _right_dir(seq_dir).resolve()

    # ── cam0: real directory with ns-named per-frame symlinks ─────────────────
    # For stereo: cam0 = stereo_right_01 (physically the left/reference camera,
    # features appear further right → positive horizontal disparity in cam1).
    # For mono:   cam0 = stereo_left_01 (forward-facing).
    cam0_src = right_src if stereo else left_src

    ns_dir = staging / "mav0" / "cam0" / "data"
    # Remove a stale directory-level symlink left by an older version of this script
    if ns_dir.is_symlink():
        ns_dir.unlink()
    ns_dir.mkdir(parents=True, exist_ok=True)

    ts_file = staging / "timestamps.txt"
    raw_ts  = _timestamps_src(seq_dir)
    timestamps_ns = []

    with open(raw_ts) as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            ts_us = parts[0]
            flag  = int(parts[1]) if len(parts) > 1 else 1
            img   = cam0_src / f"{ts_us}.png"
            if flag == 1 and img.exists():
                # Skip overexposed frames (camera warming up at sequence start)
                frame = cv2.imread(str(img), cv2.IMREAD_GRAYSCALE)
                if frame is not None and float(frame.mean()) > 200:
                    continue
                ts_ns = str(int(ts_us) * 1000)
                link  = ns_dir / f"{ts_ns}.png"
                if link.is_symlink():
                    link.unlink()
                link.symlink_to(img)
                timestamps_ns.append(ts_ns)

    with open(ts_file, "w") as f:
        f.write("\n".join(timestamps_ns) + "\n")
    print(f"  cam0: {len(timestamps_ns)} ns-named symlinks → {ns_dir}")
    print(f"  timestamps: {ts_file}")

    # ── cam1: vertically-corrected images (stereo only) ──────────────────────
    # Geometry note: right_01 and left_01 have a 22-pixel constant vertical
    # disparity (calibration error in the manufacturer's rectification).
    # ORB-SLAM3 stereo requires zero vertical disparity.
    #
    # Additionally, left_01 appears 11px to the LEFT of right_01 for the same
    # feature, so right_01 is physically the left camera (cam0/camera-1) and
    # left_01 is the right camera (cam1/camera-2).  Putting left_01 in cam1
    # gives positive horizontal disparity as expected by ORB-SLAM3.
    #
    # Fix: shift left_01 images UP by STEREO_DY_FIX=22 pixels so that
    # corresponding rows are aligned across the stereo pair.  Written as real
    # PNG files (not symlinks) because the pixel content is modified.
    STEREO_DY_FIX = 22
    if stereo:
        cam1_dir = staging / "mav0" / "cam1" / "data"
        if cam1_dir.is_symlink():
            cam1_dir.unlink()
        cam1_dir.mkdir(parents=True, exist_ok=True)
        n_cam1 = 0
        for ts_ns in timestamps_ns:
            ts_us = str(int(ts_ns) // 1000)
            src   = left_src / f"{ts_us}.png"
            dst   = cam1_dir / f"{ts_ns}.png"
            if not src.exists() or dst.exists():
                continue
            img = cv2.imread(str(src), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            shifted = np.zeros_like(img)
            shifted[:-STEREO_DY_FIX, :] = img[STEREO_DY_FIX:, :]
            cv2.imwrite(str(dst), shifted)
            n_cam1 += 1
        print(f"  cam1: {n_cam1} vertically-shifted PNGs (dy=-{STEREO_DY_FIX}px) → {cam1_dir}")

    return staging, ts_file


# ── Runner ────────────────────────────────────────────────────────────────────

def run_orbslam3(seq_dir: Path, stereo: bool = False) -> int:
    """
    Run ORB-SLAM3 on the given ORC sequence.
    Default: monocular mode on stereo_left_01 (forward-facing, no rectification needed).
    stereo=True: stereo mode — only valid if images have been pre-rectified.
    Returns subprocess return code.
    """
    executable = STEREO_EXECUTABLE if stereo else MONO_EXECUTABLE
    yaml_path  = STEREO_YAML       if stereo else MONO_YAML
    mode_label = "STEREO" if stereo else "MONO"

    for p in [executable, VOCABULARY, yaml_path]:
        if not p.exists():
            print(f"[ERROR] Not found: {p}")
            return 1

    left_src = _left_dir(seq_dir)
    if not left_src.exists():
        print(f"[ERROR] Images not found: {left_src}")
        return 1

    print(f"\nPreparing EuRoC-compatible staging for '{seq_dir.name}' [{mode_label}]...")
    staging, ts_file = prepare_staging(seq_dir, stereo=stereo)

    results_dir = seq_dir / "results"
    results_dir.mkdir(exist_ok=True)

    traj_name = f"orbslam3_{seq_dir.name}"

    # Both mono_euroc and stereo_euroc accept the same argument layout
    cmd = [
        str(executable),
        str(VOCABULARY),
        str(yaml_path),
        str(staging),
        str(ts_file),
        traj_name,           # trajectory file stem saved in cwd
    ]

    print(f"\n[ORB-SLAM3 {mode_label}] Command:")
    print("  " + " ".join(cmd))
    print(f"\n[ORB-SLAM3] Output trajectories → {results_dir}/\n")

    ret = subprocess.run(cmd, cwd=str(results_dir)).returncode

    for name in [f"f_{traj_name}.txt", f"kf_{traj_name}.txt",
                 "CameraTrajectory.txt", "KeyFrameTrajectory.txt"]:
        p = results_dir / name
        if p.exists():
            print(f"  Saved: {p}")

    return ret


# ── Trajectory loading ────────────────────────────────────────────────────────

def find_trajectory(seq_dir: Path) -> Path | None:
    """Return the per-frame TUM trajectory saved by run_orbslam3, or None."""
    results = seq_dir / "results"
    # prefer the named file, fall back to generic
    for name in [f"f_orbslam3_{seq_dir.name}.txt", "CameraTrajectory.txt"]:
        p = results / name
        if p.exists():
            return p
    return None


def load_tum(path: Path) -> np.ndarray:
    """Load a TUM trajectory file → Nx8 array [t, tx, ty, tz, qx, qy, qz, qw].

    Duplicate timestamps (ORB-SLAM3 repeats the last pose when tracking is lost)
    are removed, keeping the first occurrence.
    """
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            rows.append([float(v) for v in line.split()])
    data = np.array(rows)
    # Remove duplicate timestamps – ORB-SLAM3 pads the output with the last
    # known pose when it permanently loses tracking at the end of a sequence.
    _, first_occ = np.unique(data[:, 0], return_index=True)
    return data[np.sort(first_occ)]


def _umeyama(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """
    Umeyama similarity alignment: find R, s, t such that dst ≈ s·R·src + t.
    src, dst: Nx2 or Nx3 arrays.
    Returns (R, s, t).
    """
    n, m = src.shape
    mu_s = src.mean(0)
    mu_d = dst.mean(0)
    s_c  = src - mu_s
    d_c  = dst - mu_d
    var_s = (s_c ** 2).sum() / n
    cov   = d_c.T @ s_c / n
    U, S, Vt = np.linalg.svd(cov)
    det_sign = np.linalg.det(U @ Vt)
    D = np.diag([1.0] * (m - 1) + [det_sign])
    R = U @ D @ Vt
    s = S @ D.diagonal() / var_s
    t = mu_d - s * R @ mu_s
    return R, float(s), t


def _split_segments(tum: np.ndarray, max_jump_m: float = 2.0) -> list[np.ndarray]:
    """Split a TUM array into per-map segments.

    Each new ORB-SLAM3 map starts with a fresh origin (0,0,0), causing a sudden
    large position jump in the raw trajectory.  Any consecutive-frame displacement
    above max_jump_m is treated as a segment boundary.
    Returns a list of sub-arrays, each at least 5 rows long.
    """
    xy = tum[:, [1, 3]]  # tx, tz
    dists = np.hypot(*np.diff(xy, axis=0).T)
    breaks = np.where(dists > max_jump_m)[0] + 1   # indices of segment starts
    cuts = [0, *breaks.tolist(), len(tum)]
    return [tum[cuts[i]:cuts[i + 1]] for i in range(len(cuts) - 1)
            if cuts[i + 1] - cuts[i] >= 5]


def load_orbslam3_track(seq_dir: Path,
                        camera: str = CAMERA_LEFT,
                        max_jump_m: float = 2.0,
                        ) -> list[list[tuple[float, float]]]:
    """Read the ORB-SLAM3 trajectory, split at map-boundary jumps, align each
    segment to INS GT via Umeyama in UTM, and return a list of segments where
    each segment is a list of (lat, lon) pairs in WGS84.

    Multiple segments arise when ORB-SLAM3 loses tracking and creates a new map
    (each map has its own coordinate frame that starts at the origin).

    Returns [[]] if no trajectory file exists yet.
    """
    traj_path = find_trajectory(seq_dir)
    if traj_path is None:
        return []

    tum = load_tum(traj_path)
    if len(tum) < 3:
        return []

    ins_csv = _ins_path(seq_dir)
    if not ins_csv.exists():
        return []
    df = (pd.read_csv(ins_csv)
            .dropna(subset=["latitude", "longitude"])
            .sort_values("timestamp")
            .reset_index(drop=True))
    if df.empty:
        return []

    ins_ts  = df["timestamp"].values.astype(np.int64)
    ins_lat = df["latitude"].values
    ins_lon = df["longitude"].values

    # Build UTM projection once, anchored to the first INS point in the file
    ref_lat, ref_lon = ins_lat[0], ins_lon[0]
    _, _, zone, _ = latlon_to_utm(ref_lat, ref_lon)
    proj = Proj(proj="utm", zone=zone, ellps="WGS84", preserve_units=False)

    segments = _split_segments(tum, max_jump_m)
    result: list[list[tuple[float, float]]] = []

    for seg in segments:
        # TUM timestamps: ORB-SLAM3 SaveTrajectoryEuRoC writes ts_ns, so /1000 → µs
        slam_ts_us = (seg[:, 0] / 1000.0).astype(np.int64)
        slam_xy    = seg[:, [1, 3]]   # tx, tz  (horizontal ground plane)

        # Match each SLAM pose to the nearest INS timestamp
        idx      = np.searchsorted(ins_ts, slam_ts_us)
        idx      = np.clip(idx, 0, len(ins_ts) - 1)
        idx_prev = np.maximum(idx - 1, 0)
        closer   = np.abs(ins_ts[idx_prev] - slam_ts_us) < np.abs(ins_ts[idx] - slam_ts_us)
        idx      = np.where(closer, idx_prev, idx)

        gt_latlon_matched = np.column_stack([ins_lat[idx], ins_lon[idx]])
        gt_utm_matched    = np.array([proj(lon, lat) for lat, lon in gt_latlon_matched])

        # Umeyama: scale + rotation + translation mapping SLAM → UTM
        R, s, t      = _umeyama(slam_xy, gt_utm_matched)
        aligned_utm  = (s * (R @ slam_xy.T).T) + t

        track = []
        for e, n_coord in aligned_utm:
            lon, lat = proj(e, n_coord, inverse=True)
            track.append((float(lat), float(lon)))
        result.append(track)

    return result


# ── Visualization ─────────────────────────────────────────────────────────────

def _densify(xy: np.ndarray, n: int = 4000) -> np.ndarray:
    d = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1])))])
    if d[-1] == 0:
        return xy
    t = np.linspace(0.0, d[-1], n)
    return np.column_stack([np.interp(t, d, xy[:, 0]), np.interp(t, d, xy[:, 1])])


def _ape(pred: np.ndarray, gt_dense: np.ndarray) -> float:
    dists, _ = cKDTree(gt_dense).query(pred)
    return float(np.mean(dists))


def visualize(seq_dir: Path, show: bool = True, save: bool = True) -> None:
    """
    Plot ORB-SLAM3 trajectory against INS GT on an OSM basemap.
    Prints APE and saves <seq_dir>/results/orbslam3_viz.png.
    """
    traj_path = find_trajectory(seq_dir)
    if traj_path is None:
        print(f"[VIZ] No trajectory found. Run orc_orbslam3.py first.")
        return

    print(f"[VIZ] Loading trajectory: {traj_path}")
    slam_segments = load_orbslam3_track(seq_dir)
    if not slam_segments:
        print("[VIZ] Trajectory is empty or alignment failed.")
        return
    print(f"[VIZ] Map segments: {len(slam_segments)} "
          f"(poses: {[len(s) for s in slam_segments]})")

    # Flatten all segments for extent / APE calculations
    slam_latlon = [pt for seg in slam_segments for pt in seg]

    # SLAM timestamps (µs) for GT time-window filtering
    tum = load_tum(traj_path)
    slam_ts_us = (tum[:, 0] / 1000.0).astype(np.int64)
    t_lo, t_hi = int(slam_ts_us.min()), int(slam_ts_us.max())

    ins_csv = _ins_path(seq_dir)
    df = (pd.read_csv(ins_csv)
            .dropna(subset=["latitude", "longitude"])
            .sort_values("timestamp")
            .reset_index(drop=True))
    gt_latlon = list(zip(df["latitude"], df["longitude"]))

    # GT subset matched to the SLAM time window (for the zoom panel)
    mask_win = (df["timestamp"] >= t_lo) & (df["timestamp"] <= t_hi)
    df_win   = df[mask_win]
    gt_win_latlon = list(zip(df_win["latitude"], df_win["longitude"]))
    print(f"[VIZ] GT window: {len(gt_win_latlon)} INS rows during SLAM recording")

    ref_lat, ref_lon = gt_latlon[0]
    _, _, zone, _ = latlon_to_utm(ref_lat, ref_lon)
    proj = Proj(proj="utm", zone=zone, ellps="WGS84", preserve_units=False)

    def _to_utm(ll):
        return np.array([proj(lon, lat) for lat, lon in ll])

    gt_utm     = _to_utm(gt_latlon)
    gt_win_utm = _to_utm(gt_win_latlon) if gt_win_latlon else np.empty((0, 2))
    slam_utm   = _to_utm(slam_latlon)

    # APE against the windowed GT (densified), not the full 12-min route
    gt_eval = gt_win_utm if len(gt_win_utm) >= 2 else gt_utm
    gt_dense = _densify(gt_eval)
    ape_val  = _ape(slam_utm, gt_dense)
    coverage_pct = 100.0 * len(slam_latlon) / max(len(gt_latlon), 1)
    print(f"[VIZ] APE (mean): {ape_val:.3f} m  ({len(slam_latlon)} poses, {coverage_pct:.1f}% of route)")

    # bounding box helpers
    def _padded(xy, frac=0.10):
        mn, mx = xy.min(0), xy.max(0)
        p = (mx - mn).max() * frac
        return mn - p, mx + p

    tilemapbase.start_logging()
    tilemapbase.init(create=True)
    tiles = tilemapbase.tiles.build_OSM()

    # build one extent that covers the full GT route
    gt_mn, gt_mx = _padded(gt_utm, 0.08)
    lo_sw, la_sw = proj(gt_mn[0], gt_mn[1], inverse=True)
    lo_ne, la_ne = proj(gt_mx[0], gt_mx[1], inverse=True)
    extent_full = tilemapbase.Extent.from_lonlat(lo_sw, lo_ne, la_sw, la_ne).to_aspect(1.0)

    # convert UTM → tile coordinates under the full extent
    def _to_tile(utm):
        lons, lats = proj(utm[:, 0], utm[:, 1], inverse=True)
        xs = np.array([tilemapbase.project(lo, la)[0] for lo, la in zip(lons, lats)])
        ys = np.array([tilemapbase.project(lo, la)[1] for lo, la in zip(lons, lats)])
        return xs, ys

    gx, gy = _to_tile(gt_utm)
    if len(gt_win_utm) >= 2:
        gwx, gwy = _to_tile(gt_win_utm)
    else:
        gwx, gwy = gx, gy

    # Tile coordinates per segment
    seg_tile = [_to_tile(_to_utm(seg)) for seg in slam_segments]
    seg_colors = plt.cm.tab10(np.linspace(0.05, 0.95, len(slam_segments)))

    fig, axes = plt.subplots(1, 2, figsize=(20, 10))

    # ── Left panel: full route overview ───────────────────────────────────────
    tilemapbase.Plotter(extent_full, tiles, width=600).plot(axes[0], tiles)
    axes[0].plot(gx, gy, color="#EF4444", lw=1.5, ls=(0, (6, 3)), label="GT (INS)", zorder=5)
    for i, ((ex, ey), c) in enumerate(zip(seg_tile, seg_colors)):
        lbl = f"Seg {i+1}/{len(slam_segments)}" if len(slam_segments) > 1 else f"ORB-SLAM3 ({coverage_pct:.0f}% route)"
        axes[0].plot(ex, ey, color=c, lw=2.0, label=lbl, zorder=4)
        axes[0].plot(ex[0], ey[0], "o", color=c, ms=7, zorder=6)
    axes[0].legend(loc="upper left", fontsize=10, framealpha=0.85)
    axes[0].set_title("Full route", fontsize=12)
    axes[0].set_aspect("equal"); axes[0].axis("off")

    # ── Right panel: zoom into the tracked region ─────────────────────────────
    # GT is filtered to the SLAM time window so only the concurrent ground truth
    # is shown (not the full 12-min route whose segments would cross the zoom area
    # multiple times from different directions, creating a false "fan" pattern).
    tilemapbase.Plotter(extent_full, tiles, width=600).plot(axes[1], tiles)
    axes[1].plot(gwx, gwy, color="#EF4444", lw=1.5, ls=(0, (6, 3)),
                 label="GT (INS, SLAM window)", zorder=5)
    for i, ((ex, ey), c) in enumerate(zip(seg_tile, seg_colors)):
        lbl = f"Seg {i+1}  APE {ape_val:.2f} m" if i == 0 and len(slam_segments) == 1 \
              else f"Seg {i+1}/{len(slam_segments)}"
        axes[1].plot(ex, ey, color=c, lw=2.5, label=lbl, zorder=4)
        axes[1].plot(ex[0], ey[0], "o", color=c, ms=9, zorder=6)
    axes[1].legend(loc="upper left", fontsize=10, framealpha=0.85)
    axes[1].set_title(f"Tracked region (zoom) — {len(slam_segments)} segment(s)", fontsize=12)
    axes[1].set_aspect("equal"); axes[1].axis("off")

    # clip zoom panel to the union of all segment bounding boxes + 25% padding
    all_sx = np.concatenate([ex for ex, _ in seg_tile])
    all_sy = np.concatenate([ey for _, ey in seg_tile])
    sx_pad = (all_sx.max() - all_sx.min()) * 0.25
    sy_pad = (all_sy.max() - all_sy.min()) * 0.25
    pad = max(sx_pad, sy_pad, 1e-6)
    axes[1].set_xlim(all_sx.min() - pad, all_sx.max() + pad)
    # tilemapbase y increases downward, so ymin_tile > ymax_tile for north>south
    axes[1].set_ylim(all_sy.max() + pad, all_sy.min() - pad)

    plt.tight_layout()

    if save:
        out = seq_dir / "results" / "orbslam3_viz.png"
        out.parent.mkdir(exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
        print(f"[VIZ] Saved → {out}")
    if show:
        plt.show()
    plt.close(fig)


# ── main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    # ── Configuration ─────────────────────────────────────────────────────────
    SEQ = "2014-06-23-15-46-19"
    # ──────────────────────────────────────────────────────────────────────────

    ap = argparse.ArgumentParser(description="Run ORB-SLAM3 stereo on an ORC sequence")
    ap.add_argument("--seq",    default=SEQ,         help="Sequence folder under data/OxfordRobotCar/")
    ap.add_argument("--viz",    action="store_true", help="Visualize existing trajectory (skip SLAM run)")
    ap.add_argument("--stereo", action="store_true", help="Use stereo mode (requires pre-rectified images)")
    args = ap.parse_args()

    seq_dir = ORC_ROOT / args.seq
    if not seq_dir.exists():
        print(f"[ERROR] Sequence not found: {seq_dir}")
        sys.exit(1)

    if args.viz:
        visualize(seq_dir)
    else:
        ret = run_orbslam3(seq_dir, stereo=args.stereo)
        if ret == 0:
            visualize(seq_dir)
        sys.exit(ret)
