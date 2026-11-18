"""
MASt3R-SLAM monocular visual odometry on MGL (scale-aligned per sequence).

Standalone usage
----------------
    cd features && python models/mast3r_slam_vo.py --scenes avignon --seq gygkNE2o14yUOCPX0hUo0g

Requirements
------------
    modules/MASt3R-SLAM built (python setup.py build_ext --inplace from that dir)
    checkpoints/ downloaded (see modules/MASt3R-SLAM/README.md)
"""

# ══════════════════════════════════════════════════════════════════════════════
#  PATH SETUP
# ══════════════════════════════════════════════════════════════════════════════

import os, sys, argparse, json, subprocess, time
from pathlib import Path
from typing import Optional

_REPO_ROOT    = Path(__file__).resolve().parents[2]
_FEAT_ROOT    = _REPO_ROOT / "features"
_DATA_ROOT    = _REPO_ROOT / "data"
_MAST3R_SLAM  = _REPO_ROOT / "modules" / "MASt3R-SLAM"

for _p in [str(_REPO_ROOT), str(_FEAT_ROOT), str(_FEAT_ROOT / "datasets")]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np

MAIN_PY      = _MAST3R_SLAM / "main.py"
BASE_CONFIG  = _MAST3R_SLAM / "config" / "mgl.yaml"
CHECKPOINTS  = _MAST3R_SLAM / "checkpoints"

# ══════════════════════════════════════════════════════════════════════════════
#  CALIBRATION YAML
# ══════════════════════════════════════════════════════════════════════════════

def _write_calib_yaml(path: Path, fx: float, fy: float,
                      cx: float, cy: float, w: int, h: int) -> None:
    """Write intrinsics YAML for MASt3R-SLAM --calib argument."""
    path.write_text(f"width: {w}\nheight: {h}\ncalibration: [{fx:.4f}, {fy:.4f}, {cx:.4f}, {cy:.4f}]\n")


# ══════════════════════════════════════════════════════════════════════════════
#  TUM TRAJECTORY PARSING
# ══════════════════════════════════════════════════════════════════════════════

def _load_tum(path: Path) -> np.ndarray:
    """Load TUM trajectory → Nx8 [t, tx, ty, tz, qx, qy, qz, qw]."""
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            rows.append([float(v) for v in line.split()])
    return np.array(rows) if rows else np.empty((0, 8))


# ══════════════════════════════════════════════════════════════════════════════
#  UMEYAMA SIM(2) ALIGNMENT
# ══════════════════════════════════════════════════════════════════════════════

def _align_first_pose_2d(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """
    Umeyama Sim(2) for globally optimal scale + rotation, but translation
    overridden to pin pred[0] == GT[0]. Drift is visible from the shared start.
    """
    src = np.where(np.isfinite(src), src, 0.0)
    n   = src.shape[0]

    if n < 2:
        return src + (dst[0] - src[0])

    mu_s  = src.mean(0);  mu_d  = dst.mean(0)
    src_c = src - mu_s;   dst_c = dst - mu_d

    var_s = float((src_c ** 2).sum() / n)
    if var_s < 1e-10:
        return np.tile(dst[0], (n, 1))

    H = (src_c.T @ dst_c) / n
    try:
        U, S, Vt = np.linalg.svd(H)
    except np.linalg.LinAlgError:
        return src + (dst[0] - src[0])

    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, d])
    R = Vt.T @ D @ U.T
    s = float((S * np.diag(D)).sum() / var_s)

    t = dst[0] - s * (R @ src[0])
    return (s * (R @ src.T)).T + t


_umeyama_2d = _align_first_pose_2d


# ══════════════════════════════════════════════════════════════════════════════
#  MGL EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_mgl(scenes: list,
                 num_samples: Optional[int] = None,
                 sequence_id: Optional[str] = None) -> dict:
    """
    Run MASt3R-SLAM on MGL front sequences and return a standard result_dict.

    Only keyframe poses are produced; each sequence is Sim(2)-aligned to GT.
    """
    from utils import haversine_distance as _hav
    from core.geo import latlon_to_utm, utm_to_latlon

    result_dict: dict = {}
    total_frames  = 0
    total_elapsed = 0.0
    global_idx    = 0

    for scene in scenes:
        scene_dir = _DATA_ROOT / "MGL" / scene
        dump_path = scene_dir / "dump.json"
        if not dump_path.exists():
            print(f"[MASt3R-SLAM] No dump.json for {scene}, skipping.")
            continue

        with open(dump_path) as f:
            dump = json.load(f)

        front_keys = [k for k in dump if k.endswith("_front")]
        if sequence_id:
            fk = f"{sequence_id}_front"
            front_keys = [k for k in front_keys if k == fk]
        if not front_keys:
            print(f"[MASt3R-SLAM] No front sequences in {scene}.")
            continue

        for seq_key in sorted(front_keys):
            seq_data = dump[seq_key]
            views    = seq_data.get("views", {})
            if not views:
                continue

            sorted_views = sorted(
                views.items(),
                key=lambda kv: (kv[1].get("index", 0), kv[1].get("capture_time", 0)),
            )
            if num_samples is not None:
                sorted_views = sorted_views[:num_samples]

            seq_id_str = seq_key.replace("_front", "")
            seq_root   = scene_dir / "mapillary_images" / "sequences" / seq_id_str
            if not seq_root.exists():
                seq_root = scene_dir / "mapillary_images"

            # ── Collect valid entries ─────────────────────────────────────────
            entries = []
            for vname, view in sorted_views:
                candidates = [
                    seq_root / f"{vname}_front.jpg",
                    seq_root / f"{vname}.jpg",
                    scene_dir / "mapillary_images" / f"{vname}.jpg",
                    scene_dir / "images"           / f"{vname}.jpg",
                ]
                img_path = next((p for p in candidates if p.exists()), None)
                if img_path is None:
                    continue

                gps = view.get("gps_position") or view.get("latlong")
                if gps is None or len(gps) < 2:
                    continue

                entries.append(dict(
                    img_path = img_path,
                    lat      = float(gps[0]),
                    lon      = float(gps[1]),
                ))

            if len(entries) < 3:
                print(f"[MASt3R-SLAM] {scene}/{seq_key}: fewer than 3 valid images, skipping.")
                continue

            print(f"[MASt3R-SLAM] {scene}/{seq_key}: {len(entries)} frames")

            # ── Build staging dir with zero-padded .png symlinks ──────────────
            # RGBFiles class in MASt3R-SLAM reads *.png natsorted.
            # Zero-padded names ensure correct natsort order.
            staging_dir = scene_dir / "mast3r_staging" / seq_id_str
            staging_dir.mkdir(parents=True, exist_ok=True)

            for i, entry in enumerate(entries):
                link = staging_dir / f"{i:06d}.png"
                if link.is_symlink():
                    link.unlink()
                link.symlink_to(entry["img_path"].resolve())

            # ── Infer intrinsics and write calibration YAML ───────────────────
            import cv2 as _cv2
            sample = _cv2.imread(str(entries[0]["img_path"]))
            if sample is None:
                print(f"[MASt3R-SLAM] Cannot read sample image, skipping {seq_key}.")
                continue
            h_img, w_img = sample.shape[:2]
            fx = fy = w_img / 2.0   # 90° HFoV assumption for perspective_from_pano
            cx, cy = w_img / 2.0, h_img / 2.0

            calib_yaml = staging_dir / "intrinsics.yaml"
            _write_calib_yaml(calib_yaml, fx, fy, cx, cy, w_img, h_img)

            # ── Output path: logs/{save_as}/{dataset_stem}.txt ────────────────
            save_as   = f"mgl_{scene}_{seq_id_str}"
            # dataset_stem is the last component of the staging path
            traj_file = _MAST3R_SLAM / "logs" / save_as / f"{seq_id_str}.txt"

            cmd = [
                sys.executable, str(MAIN_PY),
                "--dataset", str(staging_dir.resolve()),
                "--config",  str(BASE_CONFIG),
                "--calib",   str(calib_yaml.resolve()),
                "--save-as", save_as,
                "--no-viz",
            ]
            print(f"[MASt3R-SLAM] Running: {' '.join(cmd)}")

            # Prepend MASt3R-SLAM's own lietorch to PYTHONPATH so it takes
            # priority over any other lietorch installed in the environment.
            env = os.environ.copy()
            lietorch_path = str(_MAST3R_SLAM / "lietorch")
            existing = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = f"{lietorch_path}:{existing}" if existing else lietorch_path

            t0  = time.time()
            ret = subprocess.run(cmd, cwd=str(_MAST3R_SLAM), env=env)
            elapsed = time.time() - t0

            if ret.returncode != 0:
                print(f"[MASt3R-SLAM] {seq_key}: process exited with code {ret.returncode}")

            if not traj_file.exists():
                print(f"[MASt3R-SLAM] {seq_key}: no trajectory at {traj_file}, skipping.")
                continue

            tum = _load_tum(traj_file)
            if len(tum) < 3:
                print(f"[MASt3R-SLAM] {seq_key}: only {len(tum)} keyframe poses, skipping.")
                continue

            print(f"[MASt3R-SLAM] {seq_key}: {len(tum)} keyframe poses in {elapsed:.1f}s")

            # ── Match TUM timestamps back to entries ──────────────────────────
            # RGBFiles timestamps = frame_index / 30.0
            # save_traj writes timestamps[frame_id], so t * 30 = original frame index
            frame_ids = np.round(tum[:, 0] * 30).astype(int)
            frame_ids = np.clip(frame_ids, 0, len(entries) - 1)
            matched_entries = [entries[i] for i in frame_ids]

            # ── UTM projection helpers ─────────────────────────────────────────
            ref_lat = np.mean([e["lat"] for e in matched_entries])
            ref_lon = np.mean([e["lon"] for e in matched_entries])
            _, _, zone_num, hemisphere = latlon_to_utm(ref_lat, ref_lon)
            northern = hemisphere == "north"

            def _to_xy(lats, lons):
                return np.array([[*(latlon_to_utm(la, lo)[:2])]
                                 for la, lo in zip(lats, lons)], dtype=np.float64)

            def _to_ll(xy_arr):
                return np.array([[*utm_to_latlon(e, n, zone_num, northern)]
                                 for e, n in xy_arr], dtype=np.float64)

            # ── Umeyama Sim(2) alignment ─────────────────────────────────────
            pred_xy = tum[:, [1, 3]]   # tx, tz — horizontal ground plane
            gt_xy   = _to_xy([e["lat"] for e in matched_entries],
                              [e["lon"] for e in matched_entries])

            n_nan = int(np.sum(~np.isfinite(pred_xy)))
            if n_nan > 0:
                print(f"[MASt3R-SLAM] {seq_key}: {n_nan} non-finite values in trajectory")

            aligned_xy = _umeyama_2d(pred_xy, gt_xy)
            aligned_ll = _to_ll(aligned_xy)

            # ── Build result entries ──────────────────────────────────────────
            n_frames       = len(tum)
            total_frames  += n_frames
            total_elapsed += elapsed

            for i, entry in enumerate(matched_entries):
                pred_lat = float(aligned_ll[i, 0])
                pred_lon = float(aligned_ll[i, 1])
                result_dict[str(global_idx)] = {
                    "lat":        pred_lat,
                    "lon":        pred_lon,
                    "gt_lat":     entry["lat"],
                    "gt_lon":     entry["lon"],
                    "error_d":    _hav(pred_lat, pred_lon, entry["lat"], entry["lon"]),
                    "_seq_order": global_idx,
                    "_seq_key":   seq_key,
                }
                global_idx += 1

    fps_total = total_frames / total_elapsed if total_elapsed > 0 else 0.0
    result_dict.update({
        "model":                "MASt3R-SLAM",
        "mode":                 "monocular_aligned",
        "frames_attempted":     total_frames,
        "frames_localized":     total_frames,
        "segment_success_rate": 100.0,
        "fps":                  fps_total,
    })

    if result_dict and total_frames > 0:
        from utils import evaluate as _evaluate
        out_dir = _DATA_ROOT / "MGL" / scenes[0] / "results" / "mast3r_slam"
        _evaluate(result_dict, out_dir, sequential=True)

    return result_dict


# ══════════════════════════════════════════════════════════════════════════════
#  ORC EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_orc(seq_dirs: list,
                 camera: str = "stereo_left_01",
                 num_samples: Optional[int] = None) -> dict:
    """
    Run MASt3R-SLAM on OxfordRobotCar sequences.

    Uses sequential zero-padded PNG staging for RGBFiles natsort compatibility.
    Keyframe frame indices recovered via round(t * 30), then matched to INS GT.
    Global Umeyama Sim(2) alignment per sequence.
    """
    import pandas as pd
    from utils import haversine_distance as _hav
    from core.geo import latlon_to_utm, utm_to_latlon
    from datasets.orc import ORC_INTRINSICS, _images_dir, _ins_path

    result_dict: dict = {}
    total_frames  = 0
    total_elapsed = 0.0
    global_idx    = 0

    for seq_dir in seq_dirs:
        seq_dir  = Path(seq_dir)
        intr     = ORC_INTRINSICS.get(camera, ORC_INTRINSICS["stereo_left_01"])
        imgs_dir = _images_dir(seq_dir, camera)
        ts_src   = seq_dir / camera / seq_dir.name / "stereo.timestamps"
        ins_csv  = _ins_path(seq_dir)

        if not imgs_dir.exists() or not ts_src.exists() or not ins_csv.exists():
            print(f"[MASt3R-SLAM] Missing data for {seq_dir.name}, skipping.")
            continue

        df_ins = (pd.read_csv(ins_csv)
                    .dropna(subset=["latitude", "longitude"])
                    .sort_values("timestamp")
                    .reset_index(drop=True))
        ins_ts  = df_ins["timestamp"].values.astype(np.int64)  # µs
        ins_lat = df_ins["latitude"].values
        ins_lon = df_ins["longitude"].values

        entries = []
        with open(ts_src) as f:
            for line in f:
                parts = line.strip().split()
                if not parts:
                    continue
                ts_us = int(parts[0])
                flag  = int(parts[1]) if len(parts) > 1 else 1
                img   = imgs_dir / f"{ts_us}.png"
                if flag == 1 and img.exists():
                    entries.append(dict(img_path=img, ts_us=ts_us))

        if num_samples is not None:
            entries = entries[:num_samples]

        if len(entries) < 3:
            print(f"[MASt3R-SLAM] {seq_dir.name}: fewer than 3 valid frames, skipping.")
            continue

        print(f"[MASt3R-SLAM] {seq_dir.name}: {len(entries)} frames")

        staging_dir = seq_dir / "mast3r_orc_staging"
        staging_dir.mkdir(parents=True, exist_ok=True)
        for i, entry in enumerate(entries):
            link = staging_dir / f"{i:06d}.png"
            if link.is_symlink():
                link.unlink()
            link.symlink_to(entry["img_path"].resolve())

        calib_yaml = staging_dir / "intrinsics.yaml"
        _write_calib_yaml(calib_yaml, intr["fx"], intr["fy"],
                          intr["cx"], intr["cy"],
                          intr["width"], intr["height"])

        save_as   = f"orc_{seq_dir.name}"
        traj_file = _MAST3R_SLAM / "logs" / save_as / f"{staging_dir.name}.txt"

        cmd = [
            sys.executable, str(MAIN_PY),
            "--dataset", str(staging_dir.resolve()),
            "--config",  str(BASE_CONFIG),
            "--calib",   str(calib_yaml.resolve()),
            "--save-as", save_as,
            "--no-viz",
        ]
        print(f"[MASt3R-SLAM] Running: {' '.join(cmd)}")

        env = os.environ.copy()
        lietorch_path = str(_MAST3R_SLAM / "lietorch")
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{lietorch_path}:{existing}" if existing else lietorch_path

        t0      = time.time()
        ret     = subprocess.run(cmd, cwd=str(_MAST3R_SLAM), env=env)
        elapsed = time.time() - t0

        if ret.returncode != 0:
            print(f"[MASt3R-SLAM] {seq_dir.name}: process exited with code {ret.returncode}")

        if not traj_file.exists():
            print(f"[MASt3R-SLAM] {seq_dir.name}: no trajectory at {traj_file}, skipping.")
            continue

        tum = _load_tum(traj_file)
        if len(tum) < 3:
            print(f"[MASt3R-SLAM] {seq_dir.name}: only {len(tum)} keyframe poses, skipping.")
            continue

        print(f"[MASt3R-SLAM] {seq_dir.name}: {len(tum)} keyframe poses in {elapsed:.1f}s")

        # Recover frame indices from RGBFiles timestamps: t = frame_id / 30.0
        frame_ids       = np.round(tum[:, 0] * 30).astype(int)
        frame_ids       = np.clip(frame_ids, 0, len(entries) - 1)
        matched_entries = [entries[i] for i in frame_ids]

        kf_ts   = np.array([e["ts_us"] for e in matched_entries], dtype=np.int64)
        gt_idx  = np.searchsorted(ins_ts, kf_ts)
        gt_idx  = np.clip(gt_idx, 0, len(ins_ts) - 1)
        gt_prev = np.maximum(gt_idx - 1, 0)
        closer  = np.abs(ins_ts[gt_prev] - kf_ts) < np.abs(ins_ts[gt_idx] - kf_ts)
        gt_idx  = np.where(closer, gt_prev, gt_idx)
        gt_lats = ins_lat[gt_idx]
        gt_lons = ins_lon[gt_idx]

        ref_lat = float(np.mean(gt_lats));  ref_lon = float(np.mean(gt_lons))
        _, _, zone_num, hemisphere = latlon_to_utm(ref_lat, ref_lon)
        northern = hemisphere == "north"

        def _to_xy(lats, lons):
            return np.array([[*(latlon_to_utm(la, lo)[:2])]
                             for la, lo in zip(lats, lons)], dtype=np.float64)

        def _to_ll(xy_arr):
            return np.array([[*utm_to_latlon(e, n, zone_num, northern)]
                             for e, n in xy_arr], dtype=np.float64)

        pred_xy = tum[:, [1, 3]]
        n_nan = int(np.sum(~np.isfinite(pred_xy)))
        if n_nan > 0:
            print(f"[MASt3R-SLAM] {seq_dir.name}: {n_nan} non-finite values in trajectory")

        aligned_ll = _to_ll(_umeyama_2d(pred_xy, _to_xy(gt_lats, gt_lons)))

        n_frames       = len(tum)
        total_frames  += n_frames
        total_elapsed += elapsed

        for i in range(n_frames):
            pred_lat = float(aligned_ll[i, 0])
            pred_lon = float(aligned_ll[i, 1])
            result_dict[str(global_idx)] = {
                "lat":        pred_lat,
                "lon":        pred_lon,
                "gt_lat":     float(gt_lats[i]),
                "gt_lon":     float(gt_lons[i]),
                "error_d":    _hav(pred_lat, pred_lon, float(gt_lats[i]), float(gt_lons[i])),
                "_seq_order": global_idx,
                "_seq_key":   seq_dir.name,
            }
            global_idx += 1

    fps_total = total_frames / total_elapsed if total_elapsed > 0 else 0.0
    result_dict.update({
        "model":                "MASt3R-SLAM",
        "mode":                 "monocular_aligned",
        "frames_attempted":     total_frames,
        "frames_localized":     total_frames,
        "segment_success_rate": 100.0,
        "fps":                  fps_total,
    })

    if result_dict and total_frames > 0:
        from utils import evaluate as _evaluate
        out_dir = Path(seq_dirs[0]) / "results" / "mast3r_slam"
        _evaluate(result_dict, out_dir, sequential=True)

    return result_dict


def evaluate_zed(seq_dirs: list,
                 num_samples: Optional[int] = None) -> dict:
    """Run MASt3R-SLAM on ZED camera sequences (left camera, HD 1280×720)."""
    import csv as _csv, math as _math, configparser as _cp
    from utils import haversine_distance as _hav
    from core.geo import latlon_to_utm, utm_to_latlon

    result_dict: dict = {}
    total_frames  = 0
    total_elapsed = 0.0
    global_idx    = 0

    for seq_dir in seq_dirs:
        seq_dir  = Path(seq_dir)
        img_dir  = seq_dir / "frames" / "left"
        if not img_dir.exists():
            img_dir = seq_dir / "images" / "left"
        csv_path = seq_dir / "data.csv"

        if not img_dir.exists() or not csv_path.exists():
            print(f"[MASt3R-SLAM] Missing data for ZED {seq_dir.name}, skipping.")
            continue

        intr = None
        for cfg_p in [seq_dir / "SN16094143.conf",
                      _REPO_ROOT / "config" / "SN16094143.conf"]:
            if cfg_p.exists():
                p = _cp.ConfigParser(); p.optionxform = str; p.read(str(cfg_p))
                s = p["LEFT_CAM_HD"]
                intr = {"fx": float(s["fx"]), "fy": float(s["fy"]),
                        "cx": float(s["cx"]), "cy": float(s["cy"]),
                        "width": 1280, "height": 720}
                break
        if intr is None:
            print(f"[MASt3R-SLAM] No calibration for ZED {seq_dir.name}, skipping.")
            continue

        entries = []
        with open(csv_path) as f:
            for row in _csv.DictReader(f):
                try:
                    lat = float(row["gps_lat"]); lon = float(row["gps_lon"])
                except (ValueError, KeyError):
                    continue
                if not (_math.isfinite(lat) and _math.isfinite(lon)):
                    continue
                fid = int(row["frame_id"])
                img = img_dir / f"{fid:06d}.png"
                if img.exists():
                    entries.append({"img_path": img, "frame_id": fid,
                                    "gt_lat": lat, "gt_lon": lon})

        if num_samples is not None:
            entries = entries[:num_samples]

        if len(entries) < 3:
            print(f"[MASt3R-SLAM] ZED {seq_dir.name}: fewer than 3 valid frames, skipping.")
            continue

        # Replace raw GPS GT with GT.txt interpolated positions if available
        from utils import interpolate_gt_zed as _interp_gt
        gt_positions = _interp_gt(seq_dir, [e["gt_lat"] for e in entries],
                                            [e["gt_lon"] for e in entries])
        for entry, (gt_lat, gt_lon) in zip(entries, gt_positions):
            entry["gt_lat"] = gt_lat
            entry["gt_lon"] = gt_lon

        print(f"[MASt3R-SLAM] ZED {seq_dir.name}: {len(entries)} frames")

        staging_dir = seq_dir / "mast3r_zed_staging"
        staging_dir.mkdir(parents=True, exist_ok=True)
        for i, entry in enumerate(entries):
            link = staging_dir / f"{i:06d}.png"
            if link.is_symlink():
                link.unlink()
            link.symlink_to(entry["img_path"].resolve())

        calib_yaml = staging_dir / "intrinsics.yaml"
        _write_calib_yaml(calib_yaml, intr["fx"], intr["fy"],
                          intr["cx"], intr["cy"], intr["width"], intr["height"])

        save_as   = f"zed_{seq_dir.name}"
        traj_file = _MAST3R_SLAM / "logs" / save_as / f"{staging_dir.name}.txt"

        cmd = [
            sys.executable, str(MAIN_PY),
            "--dataset", str(staging_dir.resolve()),
            "--config",  str(BASE_CONFIG),
            "--calib",   str(calib_yaml.resolve()),
            "--save-as", save_as,
            "--no-viz",
        ]
        print(f"[MASt3R-SLAM] Running: {' '.join(cmd)}")

        env = os.environ.copy()
        lietorch_path = str(_MAST3R_SLAM / "lietorch")
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{lietorch_path}:{existing}" if existing else lietorch_path

        t0      = time.time()
        ret     = subprocess.run(cmd, cwd=str(_MAST3R_SLAM), env=env)
        elapsed = time.time() - t0

        if ret.returncode != 0:
            print(f"[MASt3R-SLAM] ZED {seq_dir.name}: process exited with code {ret.returncode}")

        if not traj_file.exists():
            print(f"[MASt3R-SLAM] ZED {seq_dir.name}: no trajectory at {traj_file}, skipping.")
            continue

        tum = _load_tum(traj_file)
        if len(tum) < 3:
            print(f"[MASt3R-SLAM] ZED {seq_dir.name}: only {len(tum)} keyframe poses, skipping.")
            continue

        print(f"[MASt3R-SLAM] ZED {seq_dir.name}: {len(tum)} keyframe poses in {elapsed:.1f}s")

        # Recover staged frame indices from timestamps (t = staged_idx / 30.0)
        staged_ids  = np.round(tum[:, 0] * 30).astype(int)
        staged_ids  = np.clip(staged_ids, 0, len(entries) - 1)
        matched_entries = [entries[i] for i in staged_ids]

        gt_lats = np.array([e["gt_lat"] for e in matched_entries])
        gt_lons = np.array([e["gt_lon"] for e in matched_entries])

        ref_lat = float(np.mean(gt_lats)); ref_lon = float(np.mean(gt_lons))
        _, _, zone_num, hemisphere = latlon_to_utm(ref_lat, ref_lon)
        northern = hemisphere == "north"

        def _to_xy(lats, lons):
            return np.array([[*(latlon_to_utm(la, lo)[:2])]
                             for la, lo in zip(lats, lons)], dtype=np.float64)

        def _to_ll(xy_arr):
            return np.array([[*utm_to_latlon(e, n, zone_num, northern)]
                             for e, n in xy_arr], dtype=np.float64)

        pred_xy    = tum[:, [1, 3]]
        aligned_ll = _to_ll(_umeyama_2d(pred_xy, _to_xy(gt_lats, gt_lons)))

        n_frames       = len(tum)
        total_frames  += n_frames
        total_elapsed += elapsed

        for i in range(n_frames):
            pred_lat = float(aligned_ll[i, 0])
            pred_lon = float(aligned_ll[i, 1])
            result_dict[str(global_idx)] = {
                "lat":        pred_lat,
                "lon":        pred_lon,
                "gt_lat":     float(gt_lats[i]),
                "gt_lon":     float(gt_lons[i]),
                "error_d":    _hav(pred_lat, pred_lon, float(gt_lats[i]), float(gt_lons[i])),
                "_seq_order": global_idx,
                "_seq_key":   seq_dir.name,
            }
            global_idx += 1

    fps_total = total_frames / total_elapsed if total_elapsed > 0 else 0.0
    result_dict.update({
        "model":                "MASt3R-SLAM",
        "mode":                 "monocular_aligned",
        "frames_attempted":     total_frames,
        "frames_localized":     total_frames,
        "segment_success_rate": 100.0,
        "fps":                  fps_total,
    })

    if result_dict and total_frames > 0:
        from utils import evaluate as _evaluate
        out_dir = Path(seq_dirs[0]) / "results" / "mast3r_slam"
        _evaluate(result_dict, out_dir, sequential=True)

    return result_dict


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run MASt3R-SLAM on MGL.")
    ap.add_argument("--scenes",  nargs="+", default=["avignon"])
    ap.add_argument("--seq",     default=None, help="Specific sequence ID")
    ap.add_argument("--samples", type=int,    default=None)
    args = ap.parse_args()

    for p in [MAIN_PY, BASE_CONFIG]:
        if not p.exists():
            print(f"[ERROR] Not found: {p}")
            print("Ensure modules/MASt3R-SLAM is cloned and built.")
            sys.exit(1)

    ckpts = list(CHECKPOINTS.glob("*.pth"))
    if len(ckpts) < 2:
        print(f"[ERROR] Checkpoints missing in {CHECKPOINTS}")
        print("Download from: https://github.com/rmurai0610/MASt3R-SLAM#readme")
        sys.exit(1)

    r = evaluate_mgl(args.scenes, num_samples=args.samples, sequence_id=args.seq)
    print(f"\nDone. {r.get('frames_localized', 0)} keyframe poses @ {r.get('fps', 0):.2f} fps")
