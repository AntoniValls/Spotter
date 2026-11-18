"""
ORB-SLAM3 monocular visual odometry on MGL (scale-aligned per segment).

Standalone usage
----------------
    cd features && python models/orbslam3_vo.py --scenes avignon --seq gygkNE2o14yUOCPX0hUo0g

Requirements
------------
    modules/ORB_SLAM3 must be built (lib/libORB_SLAM3.so + Examples/Monocular/mono_euroc)
    Vocabulary/ORBvoc.txt must exist (included in repo or downloaded)
"""

# ══════════════════════════════════════════════════════════════════════════════
#  PATH SETUP
# ══════════════════════════════════════════════════════════════════════════════

import os, sys, argparse, json, subprocess, tempfile, time
from pathlib import Path
from typing import Optional

_REPO_ROOT  = Path(__file__).resolve().parents[2]
_FEAT_ROOT  = _REPO_ROOT / "features"
_DATA_ROOT  = _REPO_ROOT / "data"
_ORBSLAM3   = _REPO_ROOT / "modules" / "ORB_SLAM3"

for _p in [str(_REPO_ROOT), str(_FEAT_ROOT), str(_FEAT_ROOT / "datasets")]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np

VOCABULARY       = _ORBSLAM3 / "Vocabulary" / "ORBvoc.txt"
MONO_EXECUTABLE  = _ORBSLAM3 / "Examples" / "Monocular" / "mono_euroc"

# ══════════════════════════════════════════════════════════════════════════════
#  CAMERA YAML GENERATION
# ══════════════════════════════════════════════════════════════════════════════

def _write_camera_yaml(path: Path, fx: float, fy: float,
                       cx: float, cy: float, w: int, h: int, fps: float = 1.0) -> None:
    """Write a minimal PinHole camera YAML for ORB-SLAM3 mono_euroc."""
    content = f"""%YAML:1.0
File.version: "1.0"

Camera.type: "PinHole"
Camera1.fx: {fx:.6f}
Camera1.fy: {fy:.6f}
Camera1.cx: {cx:.6f}
Camera1.cy: {cy:.6f}
Camera1.k1: 0.0
Camera1.k2: 0.0
Camera1.p1: 0.0
Camera1.p2: 0.0

Camera.width: {w}
Camera.height: {h}
Camera.fps: {max(1, round(fps))}
Camera.RGB: 1

ORBextractor.nFeatures: 2000
ORBextractor.scaleFactor: 1.2
ORBextractor.nLevels: 8
ORBextractor.iniThFAST: 20
ORBextractor.minThFAST: 3

Viewer.KeyFrameSize: 0.05
Viewer.KeyFrameLineWidth: 1.0
Viewer.GraphLineWidth: 0.9
Viewer.PointSize: 2.0
Viewer.CameraSize: 0.08
Viewer.CameraLineWidth: 3.0
Viewer.ViewpointX: 0.0
Viewer.ViewpointY: -0.7
Viewer.ViewpointZ: -1.8
Viewer.ViewpointF: 500.0
"""
    path.write_text(content)


# ══════════════════════════════════════════════════════════════════════════════
#  EUROC STAGING
# ══════════════════════════════════════════════════════════════════════════════

def _prepare_staging(staging: Path, entries: list[dict]) -> Path:
    """
    Build an EuRoC-compatible staging directory from MGL entries.

    Each entry must have keys: img_path (Path), ts_ns (int).
    Creates: staging/mav0/cam0/data/<ts_ns>.png  (symlinks to .jpg source)
             staging/timestamps.txt
    Returns timestamps_file path.
    """
    cam0_dir = staging / "mav0" / "cam0" / "data"
    cam0_dir.mkdir(parents=True, exist_ok=True)

    ts_lines = []
    for e in entries:
        ts_ns = e["ts_ns"]
        link  = cam0_dir / f"{ts_ns}.png"
        if link.is_symlink():
            link.unlink()
        link.symlink_to(e["img_path"].resolve())
        ts_lines.append(str(ts_ns))

    ts_file = staging / "timestamps.txt"
    ts_file.write_text("\n".join(ts_lines) + "\n")
    return ts_file


# ══════════════════════════════════════════════════════════════════════════════
#  TUM TRAJECTORY PARSING
# ══════════════════════════════════════════════════════════════════════════════

def _load_tum(path: Path) -> np.ndarray:
    """Load TUM trajectory → Nx8 [t, tx, ty, tz, qx, qy, qz, qw].
    Deduplicates repeated timestamps (ORB-SLAM3 pads with last pose on tracking loss).
    """
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            rows.append([float(v) for v in line.split()])
    if not rows:
        return np.empty((0, 8))
    data = np.array(rows)
    _, first = np.unique(data[:, 0], return_index=True)
    return data[np.sort(first)]

def _split_segments(tum: np.ndarray, max_jump_m: float = 5.0,
                    min_size: int = 3) -> list[np.ndarray]:
    """Split TUM array at map-boundary jumps (each new ORB-SLAM3 map starts at origin)."""
    if len(tum) < 2:
        return [tum] if len(tum) > 0 else []
    xy = tum[:, [1, 3]]
    dists = np.hypot(*np.diff(xy, axis=0).T)
    breaks = np.where(dists > max_jump_m)[0] + 1
    cuts = [0, *breaks.tolist(), len(tum)]
    return [tum[cuts[i]:cuts[i+1]] for i in range(len(cuts)-1)
            if cuts[i+1] - cuts[i] >= min_size]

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
    Run ORB-SLAM3 monocular on MGL front sequences and return a standard result_dict.

    Each ORB-SLAM3 map segment is independently scale-aligned to GT via Umeyama Sim(2).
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
            print(f"[ORBSLAM3] No dump.json for {scene}, skipping.")
            continue

        with open(dump_path) as f:
            dump = json.load(f)

        front_keys = [k for k in dump if k.endswith("_front")]
        if sequence_id:
            fk = f"{sequence_id}_front"
            front_keys = [k for k in front_keys if k == fk]
        if not front_keys:
            print(f"[ORBSLAM3] No front sequences in {scene}.")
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

                # capture_time is Unix ms; convert to ns for EuRoC naming
                ct = view.get("capture_time")
                if ct is not None:
                    ts_ns = int(ct) * 1_000_000
                else:
                    ts_ns = len(entries) * 1_000_000_000  # 1s spacing fallback

                entries.append(dict(
                    img_path = img_path,
                    lat      = float(gps[0]),
                    lon      = float(gps[1]),
                    ts_ns    = ts_ns,
                ))

            if len(entries) < 3:
                print(f"[ORBSLAM3] {scene}/{seq_key}: fewer than 3 valid images, skipping.")
                continue

            print(f"[ORBSLAM3] {scene}/{seq_key}: {len(entries)} frames")

            # ── Infer image dimensions and intrinsics ─────────────────────────
            import cv2 as _cv2
            sample_img = _cv2.imread(str(entries[0]["img_path"]))
            if sample_img is None:
                print(f"[ORBSLAM3] Cannot read sample image, skipping {seq_key}.")
                continue
            h_img, w_img = sample_img.shape[:2]
            # Mapillary perspective_from_pano: assume 90° HFoV → fx = W/2
            fx = fy = w_img / 2.0
            cx, cy = w_img / 2.0, h_img / 2.0

            # FPS from capture_time differences (median inter-frame interval)
            if len(entries) >= 2:
                dts = np.diff([e["ts_ns"] for e in entries]) / 1e9  # seconds
                median_dt = float(np.median(dts[dts > 0])) if (dts > 0).any() else 8.0
                fps = 1.0 / median_dt
            else:
                fps = 0.125  # 8s default

            # ── Build EuRoC staging in a temp dir ─────────────────────────────
            staging_dir = scene_dir / "orbslam3_staging" / seq_id_str
            staging_dir.mkdir(parents=True, exist_ok=True)
            ts_file = _prepare_staging(staging_dir, entries)

            # ── Write camera YAML ─────────────────────────────────────────────
            yaml_path = staging_dir / "camera.yaml"
            _write_camera_yaml(yaml_path, fx, fy, cx, cy, w_img, h_img, fps=fps)

            # ── Set up results dir and trajectory stem ────────────────────────
            results_dir = scene_dir / "results" / "orbslam3" / seq_id_str
            results_dir.mkdir(parents=True, exist_ok=True)
            traj_stem = f"orbslam3_{seq_id_str}"

            cmd = [
                str(MONO_EXECUTABLE),
                str(VOCABULARY),
                str(yaml_path),
                str(staging_dir),
                str(ts_file),
                traj_stem,
            ]
            import shutil as _shutil
            if _shutil.which("stdbuf"):
                cmd = ["stdbuf", "-oL", "-eL"] + cmd
            print(f"[ORBSLAM3] Running: {' '.join(str(c) for c in cmd)}")
            print(f"[ORBSLAM3] Loading vocabulary + tracking — this may take several minutes …",
                  flush=True)

            t0  = time.time()
            ret = subprocess.run(cmd, cwd=str(results_dir))
            elapsed = time.time() - t0
            print(f"[ORBSLAM3] {seq_key}: finished in {elapsed:.0f}s")

            if ret.returncode != 0:
                print(f"[ORBSLAM3] {seq_key}: process exited with code {ret.returncode}")

            # ORB-SLAM3 writes f_<stem>.txt and kf_<stem>.txt in cwd
            traj_file = results_dir / f"f_{traj_stem}.txt"
            if not traj_file.exists():
                # fallback: generic name
                traj_file = results_dir / "CameraTrajectory.txt"
            if not traj_file.exists():
                print(f"[ORBSLAM3] {seq_key}: no trajectory file found, skipping.")
                continue

            tum = _load_tum(traj_file)
            if len(tum) < 3:
                print(f"[ORBSLAM3] {seq_key}: trajectory has {len(tum)} poses, skipping.")
                continue

            print(f"[ORBSLAM3] {seq_key}: {len(tum)} poses in trajectory")

            # ── Match TUM timestamps back to entries ──────────────────────────
            entry_ts = np.array([e["ts_ns"] for e in entries], dtype=np.float64)
            tum_ts   = tum[:, 0]  # ORB-SLAM3 EuRoC writes ns timestamps

            # nearest-neighbour match
            idx = np.searchsorted(entry_ts, tum_ts)
            idx = np.clip(idx, 0, len(entries) - 1)
            idx_prev = np.maximum(idx - 1, 0)
            closer   = np.abs(entry_ts[idx_prev] - tum_ts) < np.abs(entry_ts[idx] - tum_ts)
            idx      = np.where(closer, idx_prev, idx)

            matched_entries = [entries[i] for i in idx]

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

            gt_xy = _to_xy([e["lat"] for e in matched_entries],
                           [e["lon"] for e in matched_entries])

            # ── Per-segment Umeyama alignment ─────────────────────────────────
            segments = _split_segments(tum)
            if not segments:
                print(f"[ORBSLAM3] {seq_key}: no valid segments, skipping.")
                continue

            print(f"[ORBSLAM3] {seq_key}: {len(segments)} map segment(s), "
                  f"sizes {[len(s) for s in segments]}")

            n_frames       = len(tum)
            fps_seq        = n_frames / elapsed if elapsed > 0 else 0.0
            total_frames  += n_frames
            total_elapsed += elapsed

            # Build a global (tum_row → entry_index) map for result writing
            # Already computed above via idx array
            tum_row_to_entry = idx  # shape (N_tum,)

            # For per-segment alignment, build a mapping from tum row to segment index
            all_tum_rows = np.arange(len(tum))
            seg_aligned_xy = np.full((len(tum), 2), np.nan)

            row_offset = 0
            for seg in segments:
                n_seg = len(seg)
                seg_tum_ts   = seg[:, 0]
                seg_tum_idx  = np.searchsorted(tum_ts, seg_tum_ts)
                seg_tum_idx  = np.clip(seg_tum_idx, 0, len(tum) - 1)

                seg_pred_xy  = seg[:, [1, 3]]  # tx, tz  (horizontal ground plane)
                seg_gt_xy    = gt_xy[tum_row_to_entry[seg_tum_idx]]

                aligned = _umeyama_2d(seg_pred_xy, seg_gt_xy)
                for si, ri in enumerate(seg_tum_idx):
                    seg_aligned_xy[ri] = aligned[si]

            # ── Build result entries ──────────────────────────────────────────
            for row_i in range(len(tum)):
                axy = seg_aligned_xy[row_i]
                if not np.all(np.isfinite(axy)):
                    continue
                ent_i = tum_row_to_entry[row_i]
                entry = matched_entries[ent_i]

                aligned_ll = _to_ll(axy.reshape(1, 2))[0]
                pred_lat   = float(aligned_ll[0])
                pred_lon   = float(aligned_ll[1])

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
        "model":                "ORBSLAM3",
        "mode":                 "monocular_aligned",
        "frames_attempted":     total_frames,
        "frames_localized":     total_frames,
        "segment_success_rate": 100.0,
        "fps":                  fps_total,
    })

    if result_dict and total_frames > 0:
        from utils import evaluate as _evaluate
        out_dir = _DATA_ROOT / "MGL" / scenes[0] / "results" / "orbslam3"
        _evaluate(result_dict, out_dir, sequential=True)

    return result_dict


# ══════════════════════════════════════════════════════════════════════════════
#  ORC EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_orc(seq_dirs: list,
                 camera: str = "stereo_left_01",
                 num_samples: Optional[int] = None) -> dict:
    """
    Run ORB-SLAM3 monocular on OxfordRobotCar sequences.

    Uses ns-named EuRoC staging (ts_us × 1000) for correct timing.
    Per-segment Umeyama alignment to INS GT.
    """
    import cv2 as _cv2
    import pandas as pd
    from utils import haversine_distance as _hav
    from core.geo import latlon_to_utm, utm_to_latlon
    from datasets.orc import ORC_INTRINSICS, _images_dir, _ins_path

    OXFORD_YAML = _ORBSLAM3 / "Examples" / "Monocular" / "Oxford_RobotCar.yaml"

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
            print(f"[ORBSLAM3] Missing data for {seq_dir.name}, skipping.")
            continue

        df_ins = (pd.read_csv(ins_csv)
                    .dropna(subset=["latitude", "longitude"])
                    .sort_values("timestamp")
                    .reset_index(drop=True))
        ins_ts  = df_ins["timestamp"].values.astype(np.int64)  # µs
        ins_lat = df_ins["latitude"].values
        ins_lon = df_ins["longitude"].values

        # Build EuRoC staging with ns-named symlinks (ts_us * 1000)
        staging_dir = seq_dir / "orbslam3_orc_staging"
        cam0_dir    = staging_dir / "mav0" / "cam0" / "data"
        if cam0_dir.is_symlink():
            cam0_dir.unlink()
        cam0_dir.mkdir(parents=True, exist_ok=True)

        ns_names = []
        entries  = []
        with open(ts_src) as f:
            for line in f:
                parts = line.strip().split()
                if not parts:
                    continue
                ts_us = int(parts[0])
                flag  = int(parts[1]) if len(parts) > 1 else 1
                img   = imgs_dir / f"{ts_us}.png"
                if flag != 1 or not img.exists():
                    continue
                # Skip overexposed frames (camera warm-up at sequence start)
                frame = _cv2.imread(str(img), _cv2.IMREAD_GRAYSCALE)
                if frame is not None and float(frame.mean()) > 200:
                    continue
                ts_ns = str(ts_us * 1000)
                link  = cam0_dir / f"{ts_ns}.png"
                if link.is_symlink():
                    link.unlink()
                link.symlink_to(img.resolve())
                ns_names.append(ts_ns)
                entries.append(dict(ts_us=ts_us))

        if num_samples is not None:
            ns_names = ns_names[:num_samples]
            entries  = entries[:num_samples]

        if len(entries) < 3:
            print(f"[ORBSLAM3] {seq_dir.name}: fewer than 3 valid frames, skipping.")
            continue

        ts_file = staging_dir / "timestamps.txt"
        ts_file.write_text("\n".join(ns_names) + "\n")
        print(f"[ORBSLAM3] {seq_dir.name}: {len(entries)} frames staged")

        if OXFORD_YAML.exists():
            yaml_path = OXFORD_YAML
        else:
            yaml_path = staging_dir / "camera.yaml"
            _write_camera_yaml(yaml_path, intr["fx"], intr["fy"],
                               intr["cx"], intr["cy"],
                               intr["width"], intr["height"], fps=16)

        results_dir = seq_dir / "results" / "orbslam3"
        results_dir.mkdir(parents=True, exist_ok=True)
        traj_stem = f"orbslam3_{seq_dir.name}"

        cmd = [
            str(MONO_EXECUTABLE), str(VOCABULARY), str(yaml_path),
            str(staging_dir), str(ts_file), traj_stem,
        ]
        import shutil as _shutil
        if _shutil.which("stdbuf"):
            cmd = ["stdbuf", "-oL", "-eL"] + cmd
        print(f"[ORBSLAM3] Running: {' '.join(str(c) for c in cmd)}")
        print(f"[ORBSLAM3] Loading vocabulary + tracking — this may take several minutes …",
              flush=True)

        t0  = time.time()
        ret = subprocess.run(cmd, cwd=str(results_dir))
        elapsed = time.time() - t0
        print(f"[ORBSLAM3] {seq_dir.name}: finished in {elapsed:.0f}s")

        if ret.returncode != 0:
            print(f"[ORBSLAM3] {seq_dir.name}: process exited with code {ret.returncode}")

        traj_file = results_dir / f"f_{traj_stem}.txt"
        if not traj_file.exists():
            traj_file = results_dir / "CameraTrajectory.txt"
        if not traj_file.exists():
            print(f"[ORBSLAM3] {seq_dir.name}: no trajectory file found, skipping.")
            continue

        tum = _load_tum(traj_file)
        if len(tum) < 3:
            print(f"[ORBSLAM3] {seq_dir.name}: only {len(tum)} poses, skipping.")
            continue

        print(f"[ORBSLAM3] {seq_dir.name}: {len(tum)} poses in {elapsed:.1f}s")

        # TUM timestamps are ns (from ns-named staging); /1000 → µs for INS matching
        tum_ts_us = (tum[:, 0] / 1000.0).astype(np.int64)
        gt_idx    = np.searchsorted(ins_ts, tum_ts_us)
        gt_idx    = np.clip(gt_idx, 0, len(ins_ts) - 1)
        gt_prev   = np.maximum(gt_idx - 1, 0)
        closer    = np.abs(ins_ts[gt_prev] - tum_ts_us) < np.abs(ins_ts[gt_idx] - tum_ts_us)
        gt_idx    = np.where(closer, gt_prev, gt_idx)

        matched_lats = ins_lat[gt_idx]
        matched_lons = ins_lon[gt_idx]

        ref_lat = float(np.mean(matched_lats));  ref_lon = float(np.mean(matched_lons))
        _, _, zone_num, hemisphere = latlon_to_utm(ref_lat, ref_lon)
        northern = hemisphere == "north"

        def _to_xy(lats, lons):
            return np.array([[*(latlon_to_utm(la, lo)[:2])]
                             for la, lo in zip(lats, lons)], dtype=np.float64)

        def _to_ll(xy_arr):
            return np.array([[*utm_to_latlon(e, n, zone_num, northern)]
                             for e, n in xy_arr], dtype=np.float64)

        gt_xy    = _to_xy(matched_lats, matched_lons)
        segments = _split_segments(tum)
        if not segments:
            print(f"[ORBSLAM3] {seq_dir.name}: no valid segments, skipping.")
            continue

        print(f"[ORBSLAM3] {seq_dir.name}: {len(segments)} segment(s), sizes {[len(s) for s in segments]}")

        n_frames       = len(tum)
        total_frames  += n_frames
        total_elapsed += elapsed

        tum_ts_full    = tum[:, 0]
        seg_aligned_xy = np.full((len(tum), 2), np.nan)

        for seg in segments:
            seg_idx     = np.searchsorted(tum_ts_full, seg[:, 0])
            seg_idx     = np.clip(seg_idx, 0, len(tum) - 1)
            aligned     = _umeyama_2d(seg[:, [1, 3]], gt_xy[seg_idx])
            for si, ri in enumerate(seg_idx):
                seg_aligned_xy[ri] = aligned[si]

        for row_i in range(len(tum)):
            axy = seg_aligned_xy[row_i]
            if not np.all(np.isfinite(axy)):
                continue
            ins_i    = gt_idx[row_i]
            ll_pt    = _to_ll(axy.reshape(1, 2))[0]
            pred_lat = float(ll_pt[0])
            pred_lon = float(ll_pt[1])
            result_dict[str(global_idx)] = {
                "lat":        pred_lat,
                "lon":        pred_lon,
                "gt_lat":     float(ins_lat[ins_i]),
                "gt_lon":     float(ins_lon[ins_i]),
                "error_d":    _hav(pred_lat, pred_lon, float(ins_lat[ins_i]), float(ins_lon[ins_i])),
                "_seq_order": global_idx,
                "_seq_key":   seq_dir.name,
            }
            global_idx += 1

    fps_total = total_frames / total_elapsed if total_elapsed > 0 else 0.0
    result_dict.update({
        "model":                "ORBSLAM3",
        "mode":                 "monocular_aligned",
        "frames_attempted":     total_frames,
        "frames_localized":     total_frames,
        "segment_success_rate": 100.0,
        "fps":                  fps_total,
    })

    if result_dict and total_frames > 0:
        from utils import evaluate as _evaluate
        out_dir = Path(seq_dirs[0]) / "results" / "orbslam3"
        _evaluate(result_dict, out_dir, sequential=True)

    return result_dict


def evaluate_zed(seq_dirs: list,
                 num_samples: Optional[int] = None) -> dict:
    """Run ORB-SLAM3 monocular on ZED camera sequences (left camera, HD 1280×720)."""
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
            print(f"[ORBSLAM3] Missing data for ZED {seq_dir.name}, skipping.")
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
            print(f"[ORBSLAM3] No calibration for ZED {seq_dir.name}, skipping.")
            continue

        # Load entries from data.csv (frame_id, gps_lat/lon, zed_timestamp_ns)
        entries = []
        with open(csv_path) as f:
            for row in _csv.DictReader(f):
                try:
                    lat = float(row["gps_lat"]); lon = float(row["gps_lon"])
                    ts_ns = int(row["zed_timestamp_ns"])
                except (ValueError, KeyError):
                    continue
                if not (_math.isfinite(lat) and _math.isfinite(lon)):
                    continue
                fid = int(row["frame_id"])
                img = img_dir / f"{fid:06d}.png"
                if img.exists():
                    entries.append({"img_path": img, "ts_ns": ts_ns,
                                    "gt_lat": lat, "gt_lon": lon})

        if num_samples is not None:
            entries = entries[:num_samples]

        if len(entries) < 3:
            print(f"[ORBSLAM3] ZED {seq_dir.name}: fewer than 3 valid frames, skipping.")
            continue

        # GT priority: gt_manual.csv > interpolate_gt_zed (GT.txt projection)
        _manual_csv = seq_dir / "gt_manual.csv"
        if _manual_csv.exists():
            import csv as _csv2
            _manual_gt = {}
            with open(_manual_csv, newline="") as _mf:
                for _mrow in _csv2.DictReader(_mf):
                    _manual_gt[int(_mrow["frame_id"])] = (
                        float(_mrow["gt_lat"]), float(_mrow["gt_lon"]))
            for entry in entries:
                _fid = int(entry["img_path"].stem)
                if _fid in _manual_gt:
                    entry["gt_lat"], entry["gt_lon"] = _manual_gt[_fid]
        else:
            from utils import interpolate_gt_zed as _interp_gt
            gt_positions = _interp_gt(seq_dir, [e["gt_lat"] for e in entries],
                                                [e["gt_lon"] for e in entries])
            for entry, (gt_lat, gt_lon) in zip(entries, gt_positions):
                entry["gt_lat"] = gt_lat
                entry["gt_lon"] = gt_lon

        # Build EuRoC staging with ns-named symlinks
        staging_dir = seq_dir / "orbslam3_zed_staging"
        cam0_dir    = staging_dir / "mav0" / "cam0" / "data"
        cam0_dir.mkdir(parents=True, exist_ok=True)

        ns_names = []
        for entry in entries:
            ts_ns = str(entry["ts_ns"])
            link  = cam0_dir / f"{ts_ns}.png"
            if link.is_symlink():
                link.unlink()
            link.symlink_to(entry["img_path"].resolve())
            ns_names.append(ts_ns)

        ts_file = staging_dir / "timestamps.txt"
        ts_file.write_text("\n".join(ns_names) + "\n")
        print(f"[ORBSLAM3] ZED {seq_dir.name}: {len(entries)} frames staged")

        yaml_path = staging_dir / "camera.yaml"
        _write_camera_yaml(yaml_path, intr["fx"], intr["fy"],
                           intr["cx"], intr["cy"],
                           intr["width"], intr["height"], fps=30)

        results_dir = seq_dir / "results" / "orbslam3"
        results_dir.mkdir(parents=True, exist_ok=True)
        traj_stem = f"orbslam3_zed_{seq_dir.name}"

        cmd = [
            str(MONO_EXECUTABLE), str(VOCABULARY), str(yaml_path.resolve()),
            str(staging_dir.resolve()), str(ts_file.resolve()), traj_stem,
        ]
        # stdbuf -oL forces line-buffered stdout on the C++ binary so output
        # appears immediately instead of being held until process exit.
        import shutil as _shutil
        if _shutil.which("stdbuf"):
            cmd = ["stdbuf", "-oL", "-eL"] + cmd
        print(f"[ORBSLAM3] Running: {' '.join(str(c) for c in cmd)}")
        print(f"[ORBSLAM3] Loading vocabulary + tracking {len(entries)} frames "
              f"— this may take several minutes …", flush=True)

        t0  = time.time()
        ret = subprocess.run(cmd, cwd=str(results_dir))
        elapsed = time.time() - t0
        print(f"[ORBSLAM3] ZED {seq_dir.name}: finished in {elapsed:.0f}s")

        if ret.returncode != 0:
            print(f"[ORBSLAM3] ZED {seq_dir.name}: process exited with code {ret.returncode}")

        traj_file = results_dir / f"f_{traj_stem}.txt"
        if not traj_file.exists():
            traj_file = results_dir / "CameraTrajectory.txt"
        if not traj_file.exists():
            print(f"[ORBSLAM3] ZED {seq_dir.name}: no trajectory file found, skipping.")
            continue

        tum = _load_tum(traj_file)
        if len(tum) < 3:
            print(f"[ORBSLAM3] ZED {seq_dir.name}: only {len(tum)} poses, skipping.")
            continue

        print(f"[ORBSLAM3] ZED {seq_dir.name}: {len(tum)} poses in {elapsed:.1f}s")

        # TUM timestamps are ns-based; match to GT via nearest ns timestamp
        all_ts_ns  = np.array([e["ts_ns"] for e in entries], dtype=np.int64)
        all_gt_lat = np.array([e["gt_lat"] for e in entries])
        all_gt_lon = np.array([e["gt_lon"] for e in entries])

        tum_ts_ns = tum[:, 0].astype(np.int64)
        gt_idx    = np.searchsorted(all_ts_ns, tum_ts_ns)
        gt_idx    = np.clip(gt_idx, 0, len(all_ts_ns) - 1)
        gt_prev   = np.maximum(gt_idx - 1, 0)
        closer    = (np.abs(all_ts_ns[gt_prev] - tum_ts_ns) <
                     np.abs(all_ts_ns[gt_idx] - tum_ts_ns))
        gt_idx    = np.where(closer, gt_prev, gt_idx)

        matched_lats = all_gt_lat[gt_idx]
        matched_lons = all_gt_lon[gt_idx]

        ref_lat = float(np.mean(matched_lats)); ref_lon = float(np.mean(matched_lons))
        _, _, zone_num, hemisphere = latlon_to_utm(ref_lat, ref_lon)
        northern = hemisphere == "north"

        def _to_xy(lats, lons):
            return np.array([[*(latlon_to_utm(la, lo)[:2])]
                             for la, lo in zip(lats, lons)], dtype=np.float64)

        def _to_ll(xy_arr):
            return np.array([[*utm_to_latlon(e, n, zone_num, northern)]
                             for e, n in xy_arr], dtype=np.float64)

        gt_xy    = _to_xy(matched_lats, matched_lons)
        segments = _split_segments(tum, min_size=1)
        if not segments:
            print(f"[ORBSLAM3] ZED {seq_dir.name}: no valid segments, skipping.")
            continue

        n_input        = len(entries)
        n_frames       = len(tum)
        total_frames  += n_input
        total_elapsed += elapsed
        tracked_pct    = n_frames / n_input * 100 if n_input else 0.0
        print(f"[ORBSLAM3] ZED {seq_dir.name}: tracked {n_frames}/{n_input} frames "
              f"({tracked_pct:.1f}%)")

        tum_ts_full    = tum[:, 0]
        seg_aligned_xy = np.full((n_frames, 2), np.nan)

        for seg in segments:
            seg_idx = np.searchsorted(tum_ts_full, seg[:, 0])
            seg_idx = np.clip(seg_idx, 0, n_frames - 1)
            aligned = _umeyama_2d(seg[:, [1, 3]], gt_xy[seg_idx])
            for si, ri in enumerate(seg_idx):
                seg_aligned_xy[ri] = aligned[si]

        for row_i in range(n_frames):
            axy = seg_aligned_xy[row_i]
            if not np.all(np.isfinite(axy)):
                continue
            ll_pt    = _to_ll(axy.reshape(1, 2))[0]
            pred_lat = float(ll_pt[0])
            pred_lon = float(ll_pt[1])
            gt_i     = gt_idx[row_i]
            result_dict[str(global_idx)] = {
                "lat":        pred_lat,
                "lon":        pred_lon,
                "gt_lat":     float(all_gt_lat[gt_i]),
                "gt_lon":     float(all_gt_lon[gt_i]),
                "error_d":    _hav(pred_lat, pred_lon,
                                   float(all_gt_lat[gt_i]), float(all_gt_lon[gt_i])),
                "_seq_order": global_idx,
                "_seq_key":   seq_dir.name,
            }
            global_idx += 1

    fps_total      = total_frames / total_elapsed if total_elapsed > 0 else 0.0
    n_localized    = sum(1 for k, v in result_dict.items()
                        if isinstance(v, dict) and v.get("lat") is not None)
    success_rate   = n_localized / total_frames * 100 if total_frames else 0.0
    result_dict.update({
        "model":                "ORBSLAM3",
        "mode":                 "monocular_aligned",
        "frames_attempted":     total_frames,
        "frames_localized":     n_localized,
        "segment_success_rate": success_rate,
        "fps":                  fps_total,
    })

    if result_dict and total_frames > 0:
        from utils import evaluate as _evaluate
        out_dir = Path(seq_dirs[0]) / "results" / "orbslam3"
        _evaluate(result_dict, out_dir, sequential=True)

    return result_dict


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run ORB-SLAM3 monocular on MGL.")
    ap.add_argument("--scenes",  nargs="+", default=["avignon"])
    ap.add_argument("--seq",     default=None, help="Specific sequence ID")
    ap.add_argument("--samples", type=int,    default=None)
    args = ap.parse_args()

    for p in [MONO_EXECUTABLE, VOCABULARY]:
        if not p.exists():
            print(f"[ERROR] Not found: {p}")
            print("Build ORB-SLAM3: cd modules/ORB_SLAM3 && bash build.sh")
            sys.exit(1)

    r = evaluate_mgl(args.scenes, num_samples=args.samples, sequence_id=args.seq)
    print(f"\nDone. {r.get('frames_localized', 0)} frames @ {r.get('fps', 0):.1f} fps")
