"""
DPVO visual odometry on MGL (monocular, scale-aligned per sequence).

Standalone usage
----------------
    cd features && python models/dpvo_vo.py --scenes paris --seq gygkNE2o14yUOCPX0hUo0g

Download the pretrained checkpoint:
    cd modules/DPVO && bash download_models_and_data.sh
    (or just wget https://www.dropbox.com/s/nap0u8zslspdwm4/models.zip)

Requirements
------------
    cd modules/DPVO && pip install -e .
"""

# ══════════════════════════════════════════════════════════════════════════════
#  CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

CHECKPOINT = "modules/DPVO/dpvo.pth"

# ══════════════════════════════════════════════════════════════════════════════
#  PATH SETUP
# ══════════════════════════════════════════════════════════════════════════════

import os, sys, argparse, json, time
from pathlib import Path
from typing import Optional

_REPO_ROOT  = Path(__file__).resolve().parents[2]
_FEAT_ROOT  = _REPO_ROOT / "features"
_DPVO_PATH  = _REPO_ROOT / "modules" / "DPVO"
_DATA_ROOT  = _REPO_ROOT / "data"

for _p in [str(_DPVO_PATH), str(_REPO_ROOT), str(_FEAT_ROOT),
           str(_FEAT_ROOT / "datasets")]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import cv2
import torch


# ══════════════════════════════════════════════════════════════════════════════
#  UMEYAMA SIM(2) ALIGNMENT  (shared with tartanvo, reproduced here)
# ══════════════════════════════════════════════════════════════════════════════

def _align_first_pose_2d(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """
    Umeyama Sim(2): globally optimal scale + rotation, translation anchors
    pred[0] to GT[0].  Scale alignment from GT is required for monocular VO.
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
                 checkpoint: Path,
                 num_samples: Optional[int] = None,
                 sequence_id: Optional[str] = None) -> dict:
    """
    Run DPVO on front-view MGL sequences and return a standard result_dict.

    Scale is ambiguous (monocular); the predicted XY trajectory is aligned to
    GT per sequence via a Sim(2) transform before computing positional errors.
    """
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    from dpvo.config import cfg
    from dpvo.dpvo import DPVO

    cfg.merge_from_file(str(_DPVO_PATH / "config" / "default.yaml"))
    cfg.merge_from_list(["PATCHES_PER_FRAME", 32, "BUFFER_SIZE", 2048])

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
            print(f"[DPVO] No dump.json for {scene}, skipping.")
            continue

        with open(dump_path) as f:
            dump = json.load(f)

        front_keys = [k for k in dump if k.endswith("_front")]
        if sequence_id:
            fk = f"{sequence_id}_front"
            front_keys = [k for k in front_keys if k == fk]
        if not front_keys:
            print(f"[DPVO] No front sequences found in {scene}.")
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

            seq_root = scene_dir / "mapillary_images" / "sequences" / seq_key.replace("_front", "")
            if not seq_root.exists():
                seq_root = scene_dir / "mapillary_images"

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
                lat, lon = float(gps[0]), float(gps[1])

                fx = fy = cx = cy = None
                if "camera_parameters" in view:
                    params = view["camera_parameters"]
                    w  = view.get("width",  640)
                    h  = view.get("height", view.get("heigh", 480))
                    fl = params[0] * max(w, h)
                    fx, fy, cx, cy = fl, fl, w / 2.0, h / 2.0
                elif "K" in view:
                    Km = np.array(view["K"])
                    fx, fy = float(Km[0, 0]), float(Km[1, 1])
                    cx, cy = float(Km[0, 2]), float(Km[1, 2])

                entries.append(dict(img_path=img_path, lat=lat, lon=lon,
                                    fx=fx, fy=fy, cx=cx, cy=cy))

            if len(entries) < 2:
                print(f"[DPVO] {scene}/{seq_key}: fewer than 2 valid images, skipping.")
                continue

            print(f"[DPVO] {scene}/{seq_key}: {len(entries)} frames")

            # ── Read first image; downscale so fmap1_ fits in VRAM ───────────────
            first_bgr = cv2.imread(str(entries[0]["img_path"]))
            if first_bgr is None:
                print(f"[DPVO] Cannot read first image, skipping {seq_key}.")
                continue
            h_orig, w_orig = first_bgr.shape[:2]

            # fmap1_ allocates (mem=36, 128, H, W) float16 ≈ 9216*H*W bytes.
            # Cap at 640×480 so that buffer stays under ~3 GB.
            MAX_W, MAX_H = 640, 480
            scale = min(MAX_W / w_orig, MAX_H / h_orig, 1.0)
            ht = int(h_orig * scale) // 16 * 16
            wd = int(w_orig * scale) // 16 * 16
            sx = wd / w_orig
            sy = ht / h_orig
            print(f"[DPVO] resizing images to {wd}×{ht} (scale {scale:.2f})")

            # ── Run DPVO ──────────────────────────────────────────────────────
            torch.cuda.empty_cache()
            slam = DPVO(cfg, str(checkpoint), ht=ht, wd=wd, viz=False)
            t0 = time.time()

            valid_indices = []
            t_stamp = 0
            for i, entry in enumerate(entries):
                bgr = cv2.imread(str(entry["img_path"]))
                if bgr is None:
                    continue

                bgr_resized = cv2.resize(bgr, (wd, ht), interpolation=cv2.INTER_LINEAR)
                rgb = cv2.cvtColor(bgr_resized, cv2.COLOR_BGR2RGB)
                img_t = torch.from_numpy(rgb).permute(2, 0, 1).cuda()  # (3,H,W) uint8

                if entry["fx"] is not None:
                    intr = np.array([entry["fx"] * sx, entry["fy"] * sy,
                                     entry["cx"] * sx, entry["cy"] * sy], dtype=np.float32)
                else:
                    intr = np.array([wd * 0.5, ht * 0.5, wd / 2.0, ht / 2.0],
                                    dtype=np.float32)
                intr_t = torch.from_numpy(intr).cuda()

                slam(t_stamp, img_t, intr_t)
                valid_indices.append(i)
                t_stamp += 1

            poses, tstamps = slam.terminate()   # (N, 7): [x,y,z, qx,qy,qz,qw]
            elapsed = time.time() - t0

            if len(poses) < 2:
                print(f"[DPVO] {seq_key}: insufficient poses returned, skipping.")
                continue

            # ── Align to valid entries ─────────────────────────────────────────
            # DPVO may interpolate/drop frames; align by timestamp index
            n_valid = min(len(valid_indices), len(poses))
            valid_entries = [entries[i] for i in valid_indices[:n_valid]]
            pred_xyz = poses[:n_valid, :3]             # (N, 3)
            pred_xy  = pred_xyz[:, [0, 2]]

            # ── GT in UTM ─────────────────────────────────────────────────────
            ref_lat  = np.mean([e["lat"] for e in valid_entries])
            ref_lon  = np.mean([e["lon"] for e in valid_entries])
            _, _, zone_num, hemisphere = latlon_to_utm(ref_lat, ref_lon)
            northern = hemisphere == "north"

            def _to_xy(lats, lons):
                return np.array([[*(latlon_to_utm(la, lo)[:2])]
                                 for la, lo in zip(lats, lons)], dtype=np.float64)

            def _to_ll(xy):
                return np.array([[*utm_to_latlon(e, n, zone_num, northern)]
                                 for e, n in xy], dtype=np.float64)

            gt_xy = _to_xy([e["lat"] for e in valid_entries],
                           [e["lon"] for e in valid_entries])

            n_nan = int(np.sum(~np.isfinite(pred_xy)))
            if n_nan > 0:
                print(f"[DPVO] {seq_key}: {n_nan} non-finite pred values — trajectory may be degenerate")

            aligned_xy = _umeyama_2d(pred_xy, gt_xy)
            aligned_ll = _to_ll(aligned_xy)

            # ── Build result entries ──────────────────────────────────────────
            n_frames       = len(valid_entries)
            fps_seq        = (n_frames - 1) / elapsed if elapsed > 0 else 0.0
            total_frames  += n_frames
            total_elapsed += elapsed

            for i, entry in enumerate(valid_entries):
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
        "model":                "DPVO",
        "mode":                 "monocular_aligned",
        "frames_attempted":     total_frames,
        "frames_localized":     total_frames,
        "segment_success_rate": 100.0,
        "fps":                  fps_total,
    })

    if result_dict and total_frames > 0:
        from utils import evaluate as _evaluate
        out_dir = _DATA_ROOT / "MGL" / scenes[0] / "results" / "dpvo"
        _evaluate(result_dict, out_dir, sequential=True)

    return result_dict


# ══════════════════════════════════════════════════════════════════════════════
#  ORC EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_orc(seq_dirs: list,
                 checkpoint: Path,
                 camera: str = "stereo_left_01",
                 subsample: int = 8,
                 num_samples: Optional[int] = None) -> dict:
    """
    Run DPVO on OxfordRobotCar sequences.

    Images are subsampled every `subsample` frames (~16fps → 2fps at default 8).
    Scale-ambiguous trajectory aligned per sequence via Sim(2) Umeyama.
    """
    import pandas as pd
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    from dpvo.config import cfg
    from dpvo.dpvo import DPVO
    cfg.merge_from_file(str(_DPVO_PATH / "config" / "default.yaml"))
    cfg.merge_from_list(["PATCHES_PER_FRAME", 32, "BUFFER_SIZE", 2048])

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
            print(f"[DPVO] Missing data for {seq_dir.name}, skipping.")
            continue

        df_ins = (pd.read_csv(ins_csv)
                    .dropna(subset=["latitude", "longitude"])
                    .sort_values("timestamp")
                    .reset_index(drop=True))
        ins_ts  = df_ins["timestamp"].values.astype(np.int64)  # µs
        ins_lat = df_ins["latitude"].values
        ins_lon = df_ins["longitude"].values

        raw_entries = []
        with open(ts_src) as f:
            for line in f:
                parts = line.strip().split()
                if not parts:
                    continue
                ts_us = int(parts[0])
                flag  = int(parts[1]) if len(parts) > 1 else 1
                img   = imgs_dir / f"{ts_us}.png"
                if flag == 1 and img.exists():
                    raw_entries.append(dict(img_path=img, ts_us=ts_us))

        entries = raw_entries[::subsample]
        if num_samples is not None:
            entries = entries[:num_samples]

        if len(entries) < 2:
            print(f"[DPVO] {seq_dir.name}: fewer than 2 valid frames, skipping.")
            continue

        print(f"[DPVO] {seq_dir.name}/{camera}: {len(entries)} frames (subsample={subsample})")

        MAX_W, MAX_H = 640, 480
        w_orig, h_orig = intr["width"], intr["height"]
        scale = min(MAX_W / w_orig, MAX_H / h_orig, 1.0)
        ht = int(h_orig * scale) // 16 * 16
        wd = int(w_orig * scale) // 16 * 16
        sx = wd / w_orig;  sy = ht / h_orig
        print(f"[DPVO] resizing to {wd}×{ht} (scale {scale:.2f})")

        torch.cuda.empty_cache()
        slam = DPVO(cfg, str(checkpoint), ht=ht, wd=wd, viz=False)
        t0 = time.time()

        valid_indices = []
        t_stamp = 0
        for i, entry in enumerate(entries):
            bgr = cv2.imread(str(entry["img_path"]))
            if bgr is None:
                continue
            rgb   = cv2.cvtColor(cv2.resize(bgr, (wd, ht)), cv2.COLOR_BGR2RGB)
            img_t = torch.from_numpy(rgb).permute(2, 0, 1).cuda()
            intr_t = torch.tensor([
                intr["fx"] * sx, intr["fy"] * sy,
                intr["cx"] * sx, intr["cy"] * sy,
            ], dtype=torch.float32).cuda()
            slam(t_stamp, img_t, intr_t)
            valid_indices.append(i)
            t_stamp += 1

        poses, _ = slam.terminate()
        elapsed = time.time() - t0

        if len(poses) < 2:
            print(f"[DPVO] {seq_dir.name}: insufficient poses returned, skipping.")
            continue

        n_valid       = min(len(valid_indices), len(poses))
        valid_entries = [entries[i] for i in valid_indices[:n_valid]]
        pred_xy       = poses[:n_valid, [0, 2]]
        ve_ts   = np.array([e["ts_us"] for e in valid_entries], dtype=np.int64)
        gt_idx  = np.searchsorted(ins_ts, ve_ts)
        gt_idx  = np.clip(gt_idx, 0, len(ins_ts) - 1)
        gt_prev = np.maximum(gt_idx - 1, 0)
        closer  = np.abs(ins_ts[gt_prev] - ve_ts) < np.abs(ins_ts[gt_idx] - ve_ts)
        gt_idx  = np.where(closer, gt_prev, gt_idx)
        gt_lats = ins_lat[gt_idx]
        gt_lons = ins_lon[gt_idx]

        ref_lat = float(np.mean(gt_lats));  ref_lon = float(np.mean(gt_lons))
        _, _, zone_num, hemisphere = latlon_to_utm(ref_lat, ref_lon)
        northern = hemisphere == "north"

        def _to_xy(lats, lons):
            return np.array([[*(latlon_to_utm(la, lo)[:2])]
                             for la, lo in zip(lats, lons)], dtype=np.float64)

        def _to_ll(xy):
            return np.array([[*utm_to_latlon(e, n, zone_num, northern)]
                             for e, n in xy], dtype=np.float64)

        n_nan = int(np.sum(~np.isfinite(pred_xy)))
        if n_nan > 0:
            print(f"[DPVO] {seq_dir.name}: {n_nan} non-finite pred values")

        aligned_ll = _to_ll(_umeyama_2d(pred_xy, _to_xy(gt_lats, gt_lons)))

        n_frames       = len(valid_entries)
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
        "model":                "DPVO",
        "mode":                 "monocular_aligned",
        "frames_attempted":     total_frames,
        "frames_localized":     total_frames,
        "segment_success_rate": 100.0,
        "fps":                  fps_total,
    })

    if result_dict and total_frames > 0:
        from utils import evaluate as _evaluate
        out_dir = Path(seq_dirs[0]) / "results" / "dpvo"
        _evaluate(result_dict, out_dir, sequential=True)

    return result_dict


def evaluate_zed(seq_dirs: list,
                 checkpoint: Path,
                 num_samples: Optional[int] = None) -> dict:
    """Run DPVO on ZED camera sequences (left camera, HD 1280×720)."""
    import csv as _csv, math as _math, configparser as _cp
    import torch
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    from dpvo.config import cfg
    from dpvo.dpvo import DPVO
    cfg.merge_from_file(str(_DPVO_PATH / "config" / "default.yaml"))
    cfg.merge_from_list(["PATCHES_PER_FRAME", 32, "BUFFER_SIZE", 2048])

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
            print(f"[DPVO] Missing data for ZED {seq_dir.name}, skipping.")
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
            print(f"[DPVO] No calibration for ZED {seq_dir.name}, skipping.")
            continue

        gt_lats, gt_lons, img_paths = [], [], []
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
                    gt_lats.append(lat); gt_lons.append(lon); img_paths.append(img)

        if num_samples is not None:
            gt_lats   = gt_lats[:num_samples]
            gt_lons   = gt_lons[:num_samples]
            img_paths = img_paths[:num_samples]

        if len(img_paths) < 2:
            print(f"[DPVO] ZED {seq_dir.name}: fewer than 2 valid frames, skipping.")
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
            _new_lats, _new_lons = [], []
            for _img, _lat, _lon in zip(img_paths, gt_lats, gt_lons):
                _fid = int(_img.stem)
                if _fid in _manual_gt:
                    _new_lats.append(_manual_gt[_fid][0])
                    _new_lons.append(_manual_gt[_fid][1])
                else:
                    _new_lats.append(_lat)
                    _new_lons.append(_lon)
            gt_lats, gt_lons = _new_lats, _new_lons
        else:
            from utils import interpolate_gt_zed as _interp_gt
            gt_positions = _interp_gt(seq_dir, gt_lats, gt_lons)
            gt_lats = [p[0] for p in gt_positions]
            gt_lons = [p[1] for p in gt_positions]

        w_orig, h_orig = intr["width"], intr["height"]
        scale = min(640 / w_orig, 480 / h_orig, 1.0)
        ht = int(h_orig * scale) // 16 * 16
        wd = int(w_orig * scale) // 16 * 16
        sx = wd / w_orig; sy = ht / h_orig
        print(f"[DPVO] ZED {seq_dir.name}: {len(img_paths)} frames, resizing to {wd}×{ht}")

        import cv2
        torch.cuda.empty_cache()
        slam = DPVO(cfg, str(checkpoint), ht=ht, wd=wd, viz=False)
        t0 = time.time()

        valid_indices = []
        t_stamp = 0
        for i, img_path in enumerate(img_paths):
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                continue
            rgb   = cv2.cvtColor(cv2.resize(bgr, (wd, ht)), cv2.COLOR_BGR2RGB)
            img_t = torch.from_numpy(rgb).permute(2, 0, 1).cuda()
            intr_t = torch.tensor([
                intr["fx"] * sx, intr["fy"] * sy,
                intr["cx"] * sx, intr["cy"] * sy,
            ], dtype=torch.float32).cuda()
            slam(t_stamp, img_t, intr_t)
            valid_indices.append(i)
            t_stamp += 1

        poses, _ = slam.terminate()
        elapsed = time.time() - t0

        if len(poses) < 2:
            print(f"[DPVO] ZED {seq_dir.name}: insufficient poses returned, skipping.")
            continue

        n_valid       = min(len(valid_indices), len(poses))
        valid_gt_lats = [gt_lats[i] for i in valid_indices[:n_valid]]
        valid_gt_lons = [gt_lons[i] for i in valid_indices[:n_valid]]
        pred_xy       = poses[:n_valid, [0, 2]]
        gt_lats_a = np.array(valid_gt_lats); gt_lons_a = np.array(valid_gt_lons)
        ref_lat   = float(np.mean(gt_lats_a)); ref_lon = float(np.mean(gt_lons_a))
        _, _, zone_num, hemisphere = latlon_to_utm(ref_lat, ref_lon)
        northern  = hemisphere == "north"

        def _to_xy(lats, lons):
            return np.array([[*(latlon_to_utm(la, lo)[:2])]
                             for la, lo in zip(lats, lons)], dtype=np.float64)

        def _to_ll(xy):
            return np.array([[*utm_to_latlon(e, n, zone_num, northern)]
                             for e, n in xy], dtype=np.float64)

        n_nan = int(np.sum(~np.isfinite(pred_xy)))
        if n_nan > 0:
            print(f"[DPVO] ZED {seq_dir.name}: {n_nan} non-finite pred values")

        aligned_ll = _to_ll(_umeyama_2d(pred_xy, _to_xy(gt_lats_a, gt_lons_a)))

        n_frames       = n_valid
        total_frames  += n_frames
        total_elapsed += elapsed

        for i in range(n_frames):
            pred_lat = float(aligned_ll[i, 0])
            pred_lon = float(aligned_ll[i, 1])
            result_dict[str(global_idx)] = {
                "lat":        pred_lat,
                "lon":        pred_lon,
                "gt_lat":     float(gt_lats_a[i]),
                "gt_lon":     float(gt_lons_a[i]),
                "error_d":    _hav(pred_lat, pred_lon, float(gt_lats_a[i]), float(gt_lons_a[i])),
                "_seq_order": global_idx,
                "_seq_key":   seq_dir.name,
            }
            global_idx += 1

    fps_total = total_frames / total_elapsed if total_elapsed > 0 else 0.0
    result_dict.update({
        "model":                "DPVO",
        "mode":                 "monocular_aligned",
        "frames_attempted":     total_frames,
        "frames_localized":     total_frames,
        "segment_success_rate": 100.0,
        "fps":                  fps_total,
    })

    if result_dict and total_frames > 0:
        from utils import evaluate as _evaluate
        out_dir = Path(seq_dirs[0]) / "results" / "dpvo"
        _evaluate(result_dict, out_dir, sequential=True)

    return result_dict


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run DPVO on MGL.")
    ap.add_argument("--scenes",  nargs="+", default=["paris"])
    ap.add_argument("--seq",     default=None, help="Specific sequence ID")
    ap.add_argument("--samples", type=int, default=None)
    args = ap.parse_args()

    ckpt = (_REPO_ROOT / CHECKPOINT).resolve()
    if not ckpt.exists():
        print(f"Checkpoint not found: {ckpt}")
        print("Run: cd modules/DPVO && bash download_models_and_data.sh")
        sys.exit(1)

    r = evaluate_mgl(args.scenes, ckpt,
                     num_samples=args.samples,
                     sequence_id=args.seq)
    print(f"\nDone. {r.get('frames_localized', 0)} frames @ {r.get('fps', 0):.1f} fps")
