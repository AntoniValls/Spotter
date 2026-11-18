"""
TartanVO visual odometry on MGL (monocular, scale-aligned per sequence).

Standalone usage
----------------
    cd features && python models/tartanvo.py --scenes paris --seq gygkNE2o14yUOCPX0hUo0g

Download the pretrained checkpoint:
    wget https://cmu.box.com/shared/static/t1rlv22q7hn77lxi8bqtchhi9yzqjlxd.pkl \
         -O modules/TartanVO/models/tartanvo_1914.pkl

Requirements
------------
    pip install scipy
"""

# ══════════════════════════════════════════════════════════════════════════════
#  CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

CHECKPOINT   = "modules/TartanVO/models/tartanvo_1914.pkl"
IMG_H        = 448   # TartanVO input height
IMG_W        = 640   # TartanVO input width
POSE_STD     = [0.13, 0.13, 0.13, 0.013, 0.013, 0.013]  # output de-normalisation

# ══════════════════════════════════════════════════════════════════════════════
#  PATH SETUP
# ══════════════════════════════════════════════════════════════════════════════

import os, sys, argparse, json, time
from pathlib import Path
from typing import Optional

_REPO_ROOT    = Path(__file__).resolve().parents[2]
_FEAT_ROOT    = _REPO_ROOT / "features"
_TARTANVO_PATH = _REPO_ROOT / "modules" / "TartanVO"
_DATA_ROOT    = _REPO_ROOT / "data"

os.environ["TARTANVO_DATASETS_PATH"] = str(_DATA_ROOT)
for _p in [str(_TARTANVO_PATH), str(_REPO_ROOT), str(_FEAT_ROOT),
           str(_FEAT_ROOT / "datasets")]:
    if _p not in sys.path:
        sys.path.insert(0, _p)


import numpy as np
import cv2
import torch

# ══════════════════════════════════════════════════════════════════════════════
#  TARTANVO WRAPPER
# ══════════════════════════════════════════════════════════════════════════════

class _TartanVOEngine:
    """
    Thin device-aware wrapper around VONet.
    Does not call .cuda() unconditionally like the upstream TartanVO class.
    """

    def __init__(self, checkpoint: Path, device: torch.device):
        from Network.VONet import VONet
        self.device    = device
        self.pose_std  = np.array(POSE_STD, dtype=np.float32)
        self.vonet     = VONet().to(device).eval()
        self._load(checkpoint)

    def _load(self, ckpt: Path):
        state = torch.load(str(ckpt), map_location=self.device)
        model_dict = self.vonet.state_dict()
        matched = {k: v for k, v in state.items() if k in model_dict}
        if not matched:                # DataParallel checkpoint → strip "module."
            matched = {k[7:]: v for k, v in state.items() if k[7:] in model_dict}
        if not matched:
            raise RuntimeError(f"No matching weights found in {ckpt}")
        model_dict.update(matched)
        self.vonet.load_state_dict(model_dict)
        print(f"[TartanVO] Loaded checkpoint {ckpt.name}")

    @torch.no_grad()
    def infer(self, img1_np: np.ndarray, img2_np: np.ndarray,
              fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
        """
        Run one image pair through TartanVO.

        Parameters
        ----------
        img1_np, img2_np : (H, W, 3) uint8 BGR images (already resized to IMG_H×IMG_W)
        fx, fy, cx, cy   : intrinsics scaled to IMG_H×IMG_W

        Returns
        -------
        pose : (6,) float32  [tx, ty, tz, rx, ry, rz]  (un-normalised)
        """
        from Datasets.utils import make_intrinsics_layer

        def _prep_img(bgr):
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            return torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0)  # [1,3,H,W]

        # Build the intrinsic map at full res, then downscale by 4 (DownscaleFlow)
        intr_layer = make_intrinsics_layer(IMG_W, IMG_H, fx, fy, cx, cy)  # (H,W,2)
        intr_small = cv2.resize(intr_layer, (IMG_W // 4, IMG_H // 4),
                                interpolation=cv2.INTER_LINEAR)             # (H/4,W/4,2)
        intr_t = torch.from_numpy(
            intr_small.transpose(2, 0, 1).astype(np.float32)
        ).unsqueeze(0)                                                       # [1,2,H/4,W/4]

        img1_t = _prep_img(img1_np).to(self.device)
        img2_t = _prep_img(img2_np).to(self.device)
        intr_t = intr_t.to(self.device)

        _, pose_t = self.vonet([img1_t, img2_t, intr_t])
        pose_np = pose_t.cpu().numpy().squeeze() * self.pose_std            # (6,)
        return pose_np.astype(np.float32)


# ══════════════════════════════════════════════════════════════════════════════
#  UMEYAMA SIM(2) ALIGNMENT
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
                 sequence_id: Optional[str] = None,
                 device: Optional[torch.device] = None) -> dict:
    """
    Run TartanVO on front-view MGL sequences and return a standard result_dict.

    Scale is ambiguous (monocular); the predicted XY trajectory is aligned to
    GT per sequence via a Sim(2) (scale + rotation + translation) transform
    before computing positional errors.
    """
    from Datasets.transformation import ses2poses_quat
    from utils import haversine_distance as _hav
    from core.geo import latlon_to_utm, utm_to_latlon

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    engine = _TartanVOEngine(checkpoint, device)

    result_dict: dict = {}
    total_frames  = 0
    total_elapsed = 0.0
    global_idx    = 0

    for scene in scenes:
        scene_dir = _DATA_ROOT / "MGL" / scene
        dump_path = scene_dir / "dump.json"
        if not dump_path.exists():
            print(f"[TartanVO] No dump.json for {scene}, skipping.")
            continue

        with open(dump_path) as f:
            dump = json.load(f)

        # Collect front sequences
        front_keys = [k for k in dump if k.endswith("_front")]
        if sequence_id:
            fk = f"{sequence_id}_front"
            front_keys = [k for k in front_keys if k == fk]
        if not front_keys:
            print(f"[TartanVO] No front sequences found in {scene}.")
            continue

        for seq_key in sorted(front_keys):
            seq_data = dump[seq_key]
            views    = seq_data.get("views", {})
            if not views:
                continue

            # Sort views chronologically
            sorted_views = sorted(
                views.items(),
                key=lambda kv: (kv[1].get("index", 0), kv[1].get("capture_time", 0)),
            )
            if num_samples is not None:
                sorted_views = sorted_views[:num_samples + 1]

            # Resolve image paths and build lists of (img_path, lat, lon, K)
            seq_root = scene_dir / "mapillary_images" / "sequences" / seq_key.replace("_front", "")
            if not seq_root.exists():
                seq_root = scene_dir / "mapillary_images"

            entries = []
            for vname, view in sorted_views:
                # Find image file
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

                # Camera intrinsics
                K_raw = view.get("camera", {})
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

                entries.append(dict(
                    img_path=img_path, lat=lat, lon=lon,
                    fx=fx, fy=fy, cx=cx, cy=cy,
                ))

            if len(entries) < 2:
                print(f"[TartanVO] {scene}/{seq_key}: fewer than 2 valid images, skipping.")
                continue

            print(f"[TartanVO] {scene}/{seq_key}: {len(entries)} frames")

            # ── Run TartanVO on consecutive pairs ─────────────────────────────
            motions = []
            t0 = time.time()

            for i in range(len(entries) - 1):
                e1, e2 = entries[i], entries[i + 1]

                bgr1 = cv2.imread(str(e1["img_path"]))
                bgr2 = cv2.imread(str(e2["img_path"]))
                if bgr1 is None or bgr2 is None:
                    motions.append(np.zeros(6, dtype=np.float32))
                    continue

                h_orig, w_orig = bgr1.shape[:2]
                bgr1_r = cv2.resize(bgr1, (IMG_W, IMG_H))
                bgr2_r = cv2.resize(bgr2, (IMG_W, IMG_H))

                # Scale intrinsics to TartanVO input size
                if e1["fx"] is not None:
                    fx = e1["fx"] * (IMG_W / w_orig)
                    fy = e1["fy"] * (IMG_H / h_orig)
                    cx = e1["cx"] * (IMG_W / w_orig)
                    cy = e1["cy"] * (IMG_H / h_orig)
                else:
                    # Fallback: assume ~90° horizontal FoV
                    fx = fy = IMG_W * 0.5
                    cx, cy = IMG_W / 2.0, IMG_H / 2.0

                motion = engine.infer(bgr1_r, bgr2_r, fx, fy, cx, cy)
                motions.append(motion)

            elapsed = time.time() - t0

            # ── Integrate relative poses → global trajectory ───────────────────
            # ses2poses_quat returns (N+1, 7): [x, y, z, qx, qy, qz, qw]
            poses_quat = ses2poses_quat(np.array(motions, dtype=np.float32))
            pred_xyz   = poses_quat[:, :3]                       # (N+1, 3)
            pred_xy    = pred_xyz[:, [0, 2]] * np.array([[-1.0, 1.0]])  # flip X: TartanVO X is east-west mirrored vs UTM

            # GT trajectory in local UTM metres (zone fixed to centroid)
            ref_lat = np.mean([e["lat"] for e in entries])
            ref_lon = np.mean([e["lon"] for e in entries])
            _, _, zone_num, hemisphere = latlon_to_utm(ref_lat, ref_lon)
            northern = hemisphere == "north"

            def _to_xy(lats, lons):
                pts = []
                for la, lo in zip(lats, lons):
                    e, n, _, _ = latlon_to_utm(la, lo)
                    pts.append([e, n])
                return np.array(pts, dtype=np.float64)

            def _to_ll(xy):
                pts = []
                for e, n in xy:
                    la, lo = utm_to_latlon(e, n, zone_num, northern)
                    pts.append([la, lo])
                return np.array(pts, dtype=np.float64)

            gt_lats = [e["lat"] for e in entries]
            gt_lons = [e["lon"] for e in entries]
            gt_xy   = _to_xy(gt_lats, gt_lons)                   # (N+1, 2) metres

            # ── Per-sequence Sim(2) alignment ─────────────────────────────────
            aligned_xy = _umeyama_2d(pred_xy, gt_xy)             # (N+1, 2)
            aligned_ll = _to_ll(aligned_xy)                      # (N+1, 2) [lat, lon]

            # ── Build result entries ──────────────────────────────────────────
            n_frames   = len(entries)
            fps_seq    = (n_frames - 1) / elapsed if elapsed > 0 else 0.0
            total_frames  += n_frames
            total_elapsed += elapsed

            for i, entry in enumerate(entries):
                pred_lat = float(aligned_ll[i, 0])
                pred_lon = float(aligned_ll[i, 1])
                gt_lat   = entry["lat"]
                gt_lon   = entry["lon"]
                result_dict[str(global_idx)] = {
                    "lat":      pred_lat,
                    "lon":      pred_lon,
                    "gt_lat":   gt_lat,
                    "gt_lon":   gt_lon,
                    "error_d":  _hav(pred_lat, pred_lon, gt_lat, gt_lon),
                    "_seq_order": global_idx,
                    "_seq_key":   seq_key,
                }
                global_idx += 1

    fps_total = total_frames / total_elapsed if total_elapsed > 0 else 0.0
    result_dict.update({
        "model":                "TartanVO",
        "mode":                 "monocular_aligned",
        "frames_attempted":     total_frames,
        "frames_localized":     total_frames,
        "segment_success_rate": 100.0,
        "fps":                  fps_total,
    })

    if result_dict and total_frames > 0:
        from utils import evaluate as _evaluate
        out_dir = _DATA_ROOT / "MGL" / scenes[0] / "results" / "tartanvo"
        _evaluate(result_dict, out_dir, sequential=True)

    return result_dict


# ══════════════════════════════════════════════════════════════════════════════
#  ORC EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_orc(seq_dirs: list,
                 checkpoint: Path,
                 camera: str = "stereo_left_01",
                 subsample: int = 8,
                 num_samples: Optional[int] = None,
                 device: Optional[torch.device] = None) -> dict:
    """
    Run TartanVO on OxfordRobotCar sequences.

    Images are subsampled every `subsample` frames (~16fps → 2fps at default 8).
    Scale-ambiguous trajectory aligned per sequence via Sim(2) Umeyama.
    """
    import pandas as pd
    from Datasets.transformation import ses2poses_quat
    from utils import haversine_distance as _hav
    from core.geo import latlon_to_utm, utm_to_latlon
    from datasets.orc import ORC_INTRINSICS, _images_dir, _ins_path

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    engine = _TartanVOEngine(checkpoint, device)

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
            print(f"[TartanVO] Missing data for {seq_dir.name}, skipping.")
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
            entries = entries[:num_samples + 1]

        if len(entries) < 2:
            print(f"[TartanVO] {seq_dir.name}: fewer than 2 valid frames, skipping.")
            continue

        entry_ts = np.array([e["ts_us"] for e in entries], dtype=np.int64)
        idx      = np.searchsorted(ins_ts, entry_ts)
        idx      = np.clip(idx, 0, len(ins_ts) - 1)
        idx_prev = np.maximum(idx - 1, 0)
        closer   = np.abs(ins_ts[idx_prev] - entry_ts) < np.abs(ins_ts[idx] - entry_ts)
        idx      = np.where(closer, idx_prev, idx)
        gt_lats  = ins_lat[idx]
        gt_lons  = ins_lon[idx]

        print(f"[TartanVO] {seq_dir.name}/{camera}: {len(entries)} frames (subsample={subsample})")

        orig_w = intr["width"];  orig_h = intr["height"]
        fx = intr["fx"] * (IMG_W / orig_w);  cx = intr["cx"] * (IMG_W / orig_w)
        fy = intr["fy"] * (IMG_H / orig_h);  cy = intr["cy"] * (IMG_H / orig_h)

        motions = []
        t0 = time.time()
        for i in range(len(entries) - 1):
            bgr1 = cv2.imread(str(entries[i]["img_path"]))
            bgr2 = cv2.imread(str(entries[i + 1]["img_path"]))
            if bgr1 is None or bgr2 is None:
                motions.append(np.zeros(6, dtype=np.float32))
                continue
            motions.append(engine.infer(
                cv2.resize(bgr1, (IMG_W, IMG_H)),
                cv2.resize(bgr2, (IMG_W, IMG_H)),
                fx, fy, cx, cy,
            ))
        elapsed = time.time() - t0

        poses_quat = ses2poses_quat(np.array(motions, dtype=np.float32))
        pred_xy    = poses_quat[:, [0, 2]] * np.array([[-1.0, 1.0]])

        ref_lat = float(np.mean(gt_lats));  ref_lon = float(np.mean(gt_lons))
        _, _, zone_num, hemisphere = latlon_to_utm(ref_lat, ref_lon)
        northern = hemisphere == "north"

        def _to_xy(lats, lons):
            return np.array([[*(latlon_to_utm(la, lo)[:2])]
                             for la, lo in zip(lats, lons)], dtype=np.float64)

        def _to_ll(xy):
            return np.array([[*utm_to_latlon(e, n, zone_num, northern)]
                             for e, n in xy], dtype=np.float64)

        aligned_ll = _to_ll(_umeyama_2d(pred_xy, _to_xy(gt_lats, gt_lons)))

        n_frames       = len(entries)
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
        "model":                "TartanVO",
        "mode":                 "monocular_aligned",
        "frames_attempted":     total_frames,
        "frames_localized":     total_frames,
        "segment_success_rate": 100.0,
        "fps":                  fps_total,
    })

    if result_dict and total_frames > 0:
        from utils import evaluate as _evaluate
        out_dir = Path(seq_dirs[0]) / "results" / "tartanvo"
        _evaluate(result_dict, out_dir, sequential=True)

    return result_dict


def evaluate_zed(seq_dirs: list,
                 checkpoint: Path,
                 num_samples: Optional[int] = None,
                 device: Optional[torch.device] = None) -> dict:
    """Run TartanVO on ZED camera sequences (left camera, HD 1280×720)."""
    import csv as _csv, math as _math, configparser as _cp
    from Datasets.transformation import ses2poses_quat
    from utils import haversine_distance as _hav
    from core.geo import latlon_to_utm, utm_to_latlon

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    engine = _TartanVOEngine(checkpoint, device)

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
            print(f"[TartanVO] Missing data for ZED {seq_dir.name}, skipping.")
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
            print(f"[TartanVO] No calibration for ZED {seq_dir.name}, skipping.")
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
            print(f"[TartanVO] ZED {seq_dir.name}: fewer than 2 valid frames, skipping.")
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

        print(f"[TartanVO] ZED {seq_dir.name}: {len(img_paths)} frames")

        orig_w, orig_h = intr["width"], intr["height"]
        fx = intr["fx"] * (IMG_W / orig_w);  cx = intr["cx"] * (IMG_W / orig_w)
        fy = intr["fy"] * (IMG_H / orig_h);  cy = intr["cy"] * (IMG_H / orig_h)

        motions = []
        t0 = time.time()
        for i in range(len(img_paths) - 1):
            bgr1 = cv2.imread(str(img_paths[i]))
            bgr2 = cv2.imread(str(img_paths[i + 1]))
            if bgr1 is None or bgr2 is None:
                motions.append(np.zeros(6, dtype=np.float32))
                continue
            motions.append(engine.infer(
                cv2.resize(bgr1, (IMG_W, IMG_H)),
                cv2.resize(bgr2, (IMG_W, IMG_H)),
                fx, fy, cx, cy))
        elapsed = time.time() - t0

        poses_quat = ses2poses_quat(np.array(motions, dtype=np.float32))
        pred_xy    = poses_quat[:, [0, 2]] * np.array([[-1.0, 1.0]])

        gt_lats_a = np.array(gt_lats); gt_lons_a = np.array(gt_lons)
        ref_lat = float(np.mean(gt_lats_a)); ref_lon = float(np.mean(gt_lons_a))
        _, _, zone_num, hemisphere = latlon_to_utm(ref_lat, ref_lon)
        northern = hemisphere == "north"

        def _to_xy(lats, lons):
            return np.array([[*(latlon_to_utm(la, lo)[:2])]
                             for la, lo in zip(lats, lons)], dtype=np.float64)

        def _to_ll(xy):
            return np.array([[*utm_to_latlon(e, n, zone_num, northern)]
                             for e, n in xy], dtype=np.float64)

        aligned_ll = _to_ll(_umeyama_2d(pred_xy, _to_xy(gt_lats_a, gt_lons_a)))

        n_frames       = len(img_paths)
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
        "model":                "TartanVO",
        "mode":                 "monocular_aligned",
        "frames_attempted":     total_frames,
        "frames_localized":     total_frames,
        "segment_success_rate": 100.0,
        "fps":                  fps_total,
    })

    if result_dict and total_frames > 0:
        from utils import evaluate as _evaluate
        out_dir = Path(seq_dirs[0]) / "results" / "tartanvo"
        _evaluate(result_dict, out_dir, sequential=True)

    return result_dict


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run TartanVO on MGL.")
    ap.add_argument("--scenes",  nargs="+", default=["paris"],
                    help="MGL scene names")
    ap.add_argument("--seq",     default=None, help="Specific sequence ID")
    ap.add_argument("--samples", type=int, default=None,
                    help="Limit frames per sequence (for testing)")
    ap.add_argument("--cpu",     action="store_true", help="Force CPU")
    args = ap.parse_args()

    ckpt = (_REPO_ROOT / CHECKPOINT).resolve()
    if not ckpt.exists():
        print(f"Checkpoint not found: {ckpt}")
        print("Download with:")
        print("  wget https://cmu.box.com/shared/static/t1rlv22q7hn77lxi8bqtchhi9yzqjlxd.pkl"
              f" -O {ckpt}")
        sys.exit(1)

    dev = torch.device("cpu") if args.cpu else None
    r   = evaluate_mgl(args.scenes, ckpt,
                       num_samples=args.samples,
                       sequence_id=args.seq,
                       device=dev)
    print(f"\nDone. {r.get('frames_localized', 0)} frames @ {r.get('fps', 0):.1f} fps")
