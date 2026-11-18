"""
Unified localization entry point for all datasets and models.
Set DATASET, MODEL, MODE and the dataset-specific block below, then:
"""
import numpy as np

# ══════════════════════════════════════════════════════════════════════════════
#  CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

DATASET = "ZED"       # "Mapillary" | "MGL" | "ORC" | "ZED"
MODEL   = "AnyLocGPS+"
NUM_FRAMES = None  # None → all frames

# ── Mapillary ─────────────────────────────────────────────────────────────────
CITY = "Barcelona"    # folder under data/Mapillary/

# ── MGL ───────────────────────────────────────────────────────────────────────
LOC      = "avignon"                   # folder under data/MGL/
SEQUENCE = "gygkNE2o14yUOCPX0hUo0g"    # Mapillary sequence ID
    
# ── ORC ───────────────────────────────────────────────────────────────────────
SEQ        = "2014-05-19-13-20-57"   # folder under data/OxfordRobotCar/
CAMERA     = None                    # None → uses DEFAULT_CAMERA from ORC_wrapper

# ── ZED ───────────────────────────────────────────────────────────────────────
ZED_SEQ    = "all"  # all gracia sequences
ZED_CAMERA = "left"  # "left" | "right"

# ── SPOTTER, ORIENTERNET, OSMLoc ────────────────────────────────────────────────────────
MODE = "gps_on"   # "single" | "gps_on" | "gps_off" | "brute"
USE_KF = True     # Spotter only: True → Kalman filter on  |  False → raw PnP output
RECOVERY = False
VERBOSE = False
LOG = False
TIMING_ANALYSIS       = False # True → print per-step timing breakdown after Spotter sequential run
INTERPOLATE           = True  # True → fill failed-frame predictions via linear interpolation (post-processing)
BUILDING_RESTRICTION  = False # True → restrict Spotter candidates to building-facing references

# ── OSMLoc ────────────────────────────────────────────────────────────────────
OSMLOC_CHECKPOINT      = "modules/OSMLoc/checkpoints/osmloc_small.ckpt"
OSMLOC_NUM_ROTATIONS   = 64
OSMLOC_MAX_INIT_ERROR  = 32    # GPS search window radius in metres
OSMLOC_SKIP_FRAMES     = 16    # ORC only: subsample factor (16 fps → 1 fps)
OSMLOC_BRUTE_CROP_CAP  = None  # brute mode: max crop radius in metres (None = full route, raises OOM if too large)

# ── TartanVO ──────────────────────────────────────────────────────────────────
TARTANVO_CHECKPOINT = "modules/TartanVO/models/tartanvo_1914.pkl"

# ── DPVO ──────────────────────────────────────────────────────────────────────
DPVO_CHECKPOINT = "modules/DPVO/dpvo.pth"

# ── ORC VO subsampling (TartanVO / DPVO) ─────────────────────────────────────
ORC_VO_SUBSAMPLE = 1   # 16fps → ~2fps; increase for faster / less accurate runs

# ── AnyLoc ────────────────────────────────────────────────────────────────────
ANYLOC_DOMAIN       = "urban"   # "aerial" | "indoor" | "urban"
ANYLOC_NUM_CLUSTERS   = 32        # must match the downloaded cache vocabulary
ANYLOC_SEARCH_RADIUS_M = 32.0    # GPS constraint radius — matches OSMLOC_MAX_INIT_ERROR
ANYLOC_PREPARE        = False     # set True once to build the VLAD reference DB

# ── Prior noise (Mapillary / MGL — datasets without on-board GPS) ─────────────
PRIOR_NOISE_M = 10   # Gaussian σ (m) added to GT position as the localization prior

# ── GPS noise ablation ────────────────────────────────────────────────────────
# List of (noise_σ_m, output_subdir) pairs — all levels run sequentially in one invocation.
# Set to [(0, "results")] for a normal (no noise) run.
NOISE_ABLATION_LEVELS = [(0, "results")
    # (5, "results_noise_5"),
    # (10, "results_noise"),
    # (15, "results_noise_15"),
    # (20, "results_noise_20"),
    # (25, "results_noise_25"),
    # (30, "results_noise_30")
]

# ── All-models comparison ──────────────────────────────────────────────────────
REPLOT_ALL       = False # True → skip re-running, load saved JSONs and regenerate HTML
SAVE_TRAJECTORY  = True   # True → single-model runs also write results/<label>_trajectory.json

# ══════════════════════════════════════════════════════════════════════════════
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent        # features/
_REPO = _HERE.parent                           # repo root
for _p in [str(_REPO), str(_HERE),
           str(_HERE / "models"), str(_HERE / "datasets")]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import spotter_wrapper
from spotter_wrapper import spotter_sequential_run, spotter_single_run
from utils import (
    extract_metrics,
    haversine_distance as _hav_top,
    load_sequence as _load_seq_mapillary,
    load_sequence_mgl,
    load_sequence_orc, median_gps_noise_orc,
    load_sequence_zed,
    get_zed_zone, get_zed_gsv_dir,
)


# ══════════════════════════════════════════════════════════════════════════════
#  LOADER PATCH + GPS NOISE
# ══════════════════════════════════════════════════════════════════════════════

def _add_gps_noise_to_entries(entries: list, noise_m: float, seed: int = 0) -> list:
    """Return entries with gps_lat/gps_lon displaced by Gaussian noise (σ=noise_m metres).

    Also updates gps_accuracy_m to the combined (RSS) accuracy so downstream
    models size their search windows correctly.  A fixed per-call seed keeps
    runs reproducible.
    """
    rng = np.random.default_rng(seed)
    M = 111_320.0
    out = []
    for e in entries:
        e2 = dict(e)
        if e2.get("gps_lat") is not None and e2.get("gps_lon") is not None:
            e2["gps_lat"] += rng.normal(0, noise_m) / M
            e2["gps_lon"] += rng.normal(0, noise_m) / (M * np.cos(np.radians(e2["gps_lat"])))
            orig_acc = float(e2.get("gps_accuracy_m") or 0.0)
            e2["gps_accuracy_m"] = float(np.sqrt(orig_acc**2 + noise_m**2))
        out.append(e2)
    return out


def _patch_loader(dataset, base_path, seq_id=None, camera=None, noise_m: float = 0.0):
    """Rebind spotter_wrapper.load_sequence for the active dataset/sequence."""
    if dataset == "Mapillary":
        spotter_wrapper.load_sequence = lambda p, *a, **k: _load_seq_mapillary(p, *a, **k)
    elif dataset == "MGL":
        spotter_wrapper.load_sequence = (
            lambda p, *a, **k: load_sequence_mgl(p, *a, sequence_id=seq_id, **k)
        )
    elif dataset == "ORC":
        _sd, _cam = base_path, camera
        spotter_wrapper.load_sequence = (
            lambda p, *a, **k: load_sequence_orc(_sd, camera=_cam, **k)
        )
    elif dataset == "ZED":
        _sd, _cam, _noise = base_path, camera or "left", noise_m
        if _noise > 0.0:
            _seed = int(Path(_sd).name) if Path(_sd).name.isdigit() else 0
            spotter_wrapper.load_sequence = (
                lambda p, *a, _s=_sd, _c=_cam, _n=_noise, _k=_seed, **kw:
                    _add_gps_noise_to_entries(load_sequence_zed(_s, camera=_c, **kw), _n, seed=_k)
            )
        else:
            spotter_wrapper.load_sequence = (
                lambda p, *a, _s=_sd, _c=_cam, **kw: load_sequence_zed(_s, camera=_c, **kw)
            )

# ══════════════════════════════════════════════════════════════════════════════
#  OSMLOC RUNNER
# ══════════════════════════════════════════════════════════════════════════════
def _run_osmloc(dataset, base_path, camera=None, num_frames=None, seq_id=None,
                prior_noise_m=None, mode=None, brute_crop_cap=None, noise_m: float = 0.0):
    """Dispatch OSMLoc evaluation to models/osmloc.py."""
    import os as _os
    import sys as _sys
    _ckpt = (_REPO / OSMLOC_CHECKPOINT).resolve()
    _os.environ["OSMLOC_DATASETS_PATH"] = str(_REPO / "data")
    if not _ckpt.exists():
        raise FileNotFoundError(
            f"OSMLoc checkpoint not found: {_ckpt}\n"
            "Download osmloc_small.ckpt from:\n"
            "  https://drive.google.com/drive/folders/142HxByjjPwY9Cbwyj6kEiut_sHxs9GSD\n"
            f"and place it at: {_ckpt}"
        )

    # OSMLoc and OrienterNet both ship a 'maploc' package with different APIs.
    # Save OrienterNet's maploc module objects so class identity is preserved
    # (issubclass checks inside OrienterNet's get_class depend on object identity).
    # Evict them, let OSMLoc import its own version, then restore on exit.
    _osmloc_sys_path = str(_REPO / "modules" / "OSMLoc")
    _saved_maploc = {k: v for k, v in _sys.modules.items()
                     if k == "maploc" or k.startswith("maploc.")}
    for _k in list(_sys.modules):
        if _k == "maploc" or _k.startswith("maploc.") or _k.startswith("models.osmloc"):
            del _sys.modules[_k]
    if _osmloc_sys_path in _sys.path:
        _sys.path.remove(_osmloc_sys_path)
    _sys.path.insert(0, _osmloc_sys_path)

    from models.osmloc import (
        evaluate_orc, prepare_orc,
        evaluate_mapillary, prepare_mapillary,
        evaluate_mgl,
        prepare_zed, evaluate_zed as _osmloc_eval_zed,
    )

    _noise = prior_noise_m if prior_noise_m is not None else OSMLOC_MAX_INIT_ERROR

    try:
        if dataset == "MGL":
            return evaluate_mgl(
                scenes=[Path(base_path).name], checkpoint=_ckpt,
                num_rotations=OSMLOC_NUM_ROTATIONS,
                max_init_error=OSMLOC_MAX_INIT_ERROR,
                prior_noise_m=float(prior_noise_m) if prior_noise_m is not None else 0.0,
                num_samples=num_frames,
                sequence_id=seq_id,
                mode=mode,
                brute_crop_cap=brute_crop_cap,
            )

        elif dataset == "ORC":
            from datasets.orc import DEFAULT_CAMERA as _DEF_CAM
            cam = camera or _DEF_CAM
            if not (Path(base_path) / "tiles.pkl").exists():
                print(f"[OSMLoc] preparing tiles for {Path(base_path).name} …")
                prepare_orc(Path(base_path), camera=cam)
            return evaluate_orc(
                Path(base_path), _ckpt, camera=cam,
                skip_frames=OSMLOC_SKIP_FRAMES,
                num_rotations=OSMLOC_NUM_ROTATIONS,
                max_init_error=_noise,
                num_samples=num_frames,
                mode=mode,
                brute_crop_cap=brute_crop_cap,
            )

        elif dataset == "Mapillary":
            city_dir = Path(base_path)
            if not (city_dir / "tiles.pkl").exists():
                print(f"[OSMLoc] preparing tiles for {city_dir.name} …")
                prepare_mapillary(city_dir)
            return evaluate_mapillary(
                city_dir, _ckpt,
                num_rotations=OSMLOC_NUM_ROTATIONS,
                max_init_error=_noise,
                num_samples=num_frames,
                mode=mode,
                brute_crop_cap=brute_crop_cap,
            )

        elif dataset == "ZED":
            seq_dir = Path(base_path)
            gsv_dir = get_zed_gsv_dir(seq_dir)
            if not (seq_dir / "tiles.pkl").exists():
                print(f"[OSMLoc] preparing tiles for ZED {seq_dir.name} …")
                prepare_zed(seq_dir, gsv_dir=gsv_dir)
            return _osmloc_eval_zed(
                seq_dir, _ckpt,
                num_rotations=OSMLOC_NUM_ROTATIONS,
                max_init_error=_noise,
                num_samples=num_frames,
                mode=mode,
                gsv_dir=gsv_dir,
                brute_crop_cap=brute_crop_cap,
                gps_noise_m=noise_m,
            )

        raise ValueError(
            f"OSMLoc is not supported for dataset '{dataset}'. "
            "Choose: Mapillary | MGL | ORC | ZED"
        )

    finally:
        # Restore OrienterNet's maploc modules (exact same objects, so class
        # identity used by issubclass inside OrienterNet's get_class is preserved).
        for _k in list(_sys.modules):
            if _k == "maploc" or _k.startswith("maploc."):
                del _sys.modules[_k]
        _sys.modules.update(_saved_maploc)
        if _osmloc_sys_path in _sys.path:
            _sys.path.remove(_osmloc_sys_path)


# ══════════════════════════════════════════════════════════════════════════════
#  ANYLOC RUNNER
# ══════════════════════════════════════════════════════════════════════════════
def _run_anyloc(dataset, base_path, camera=None, seq_id=None, num_frames=None,
                use_gps_prior: bool = False, search_radius_m: float = 32.0):
    """Dispatch AnyLoc evaluation to models/anyloc.py."""
    import models.anyloc as _al
    _al.DOMAIN       = ANYLOC_DOMAIN
    _al.NUM_CLUSTERS = ANYLOC_NUM_CLUSTERS

    if dataset == "ORC":
        from datasets.orc import DEFAULT_CAMERA as _DEF_CAM
        cam = camera or _DEF_CAM
        if ANYLOC_PREPARE:
            _al.prepare_orc(Path(base_path), force=False)
        return _al.evaluate_orc(Path(base_path), camera=cam,
                                num_samples=num_frames)

    elif dataset == "Mapillary":
        if ANYLOC_PREPARE:
            _al.prepare_mapillary(Path(base_path), force=False)
        return _al.evaluate_mapillary(Path(base_path),
                                      num_samples=num_frames)

    elif dataset == "MGL":
        if ANYLOC_PREPARE:
            _al.prepare_mgl(Path(base_path), force=False, sequence_id=seq_id)
        return _al.evaluate_mgl(Path(base_path),
                                sequence_id=seq_id,
                                num_samples=num_frames)

    elif dataset == "ZED":
        gsv_dir = get_zed_gsv_dir(Path(base_path))
        if ANYLOC_PREPARE:
            _al.prepare_zed(Path(base_path), gsv_dir=gsv_dir, force=False)
        return _al.evaluate_zed(Path(base_path), gsv_dir=gsv_dir,
                                num_samples=num_frames,
                                use_gps_prior=use_gps_prior,
                                search_radius_m=search_radius_m)

    raise ValueError(
        f"AnyLoc is not supported for dataset '{dataset}'. "
        "Choose: Mapillary | MGL | ORC | ZED"
    )

# ══════════════════════════════════════════════════════════════════════════════
#  TARTANVO RUNNER
# ══════════════════════════════════════════════════════════════════════════════
def _run_tartanvo(dataset, base_path, seq_id=None, num_frames=None, camera=None):
    """Dispatch TartanVO evaluation (MGL or ORC)."""
    import torch
    from pathlib import Path as _Path

    ckpt = (_REPO / TARTANVO_CHECKPOINT).resolve()
    if not ckpt.exists():
        raise FileNotFoundError(
            f"TartanVO checkpoint not found: {ckpt}\n"
            "Download with:\n"
            "  wget https://cmu.box.com/shared/static/t1a5u4x6dxohl89104dyrsiz42mvq2sz.pkl"
            f" -O {ckpt}"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if dataset == "MGL":
        from models.tartanvo import evaluate_mgl
        return evaluate_mgl(scenes=[_Path(base_path).name], checkpoint=ckpt,
                            num_samples=num_frames, sequence_id=seq_id, device=device)

    if dataset == "ORC":
        from models.tartanvo import evaluate_orc
        from datasets.orc import DEFAULT_CAMERA as _DEF_CAM
        return evaluate_orc(seq_dirs=[_Path(base_path)], checkpoint=ckpt,
                            camera=camera or _DEF_CAM,
                            subsample=ORC_VO_SUBSAMPLE,
                            num_samples=num_frames, device=device)

    if dataset == "ZED":
        from models.tartanvo import evaluate_zed
        return evaluate_zed(seq_dirs=[_Path(base_path)], checkpoint=ckpt,
                            num_samples=num_frames, device=device)

    raise ValueError(f"TartanVO is not supported for dataset '{dataset}'. "
                     "Choose: MGL | ORC | ZED")


def _run_dpvo(dataset, base_path, seq_id=None, num_frames=None, camera=None):
    """Dispatch DPVO evaluation (MGL or ORC)."""
    from pathlib import Path as _Path

    ckpt = (_REPO / DPVO_CHECKPOINT).resolve()
    if not ckpt.exists():
        raise FileNotFoundError(
            f"DPVO checkpoint not found: {ckpt}\n"
            "Run: cd modules/DPVO && bash download_models_and_data.sh"
        )

    if dataset == "MGL":
        from models.dpvo_vo import evaluate_mgl
        return evaluate_mgl(scenes=[_Path(base_path).name], checkpoint=ckpt,
                            num_samples=num_frames, sequence_id=seq_id)

    if dataset == "ORC":
        from models.dpvo_vo import evaluate_orc
        from datasets.orc import DEFAULT_CAMERA as _DEF_CAM
        return evaluate_orc(seq_dirs=[_Path(base_path)], checkpoint=ckpt,
                            camera=camera or _DEF_CAM,
                            subsample=ORC_VO_SUBSAMPLE,
                            num_samples=num_frames)

    if dataset == "ZED":
        from models.dpvo_vo import evaluate_zed
        return evaluate_zed(seq_dirs=[_Path(base_path)], checkpoint=ckpt,
                            num_samples=num_frames)

    raise ValueError(f"DPVO is not supported for dataset '{dataset}'. "
                     "Choose: MGL | ORC | ZED")


def _run_mast3r_slam(dataset, base_path, seq_id=None, num_frames=None, camera=None):
    """Dispatch MASt3R-SLAM evaluation (MGL or ORC)."""
    from models.mast3r_slam_vo import MAIN_PY, BASE_CONFIG, CHECKPOINTS
    from pathlib import Path as _Path

    for p in [MAIN_PY, BASE_CONFIG]:
        if not p.exists():
            raise FileNotFoundError(
                f"MASt3R-SLAM file not found: {p}\n"
                "Build with: cd modules/MASt3R-SLAM && python setup.py build_ext --inplace"
            )

    if len(list(CHECKPOINTS.glob("*.pth"))) < 2:
        raise FileNotFoundError(
            f"MASt3R-SLAM checkpoints missing in {CHECKPOINTS}\n"
            "See modules/MASt3R-SLAM/README.md for download instructions."
        )

    if dataset == "MGL":
        from models.mast3r_slam_vo import evaluate_mgl
        return evaluate_mgl(scenes=[_Path(base_path).name],
                            num_samples=num_frames, sequence_id=seq_id)

    if dataset == "ORC":
        from models.mast3r_slam_vo import evaluate_orc
        from datasets.orc import DEFAULT_CAMERA as _DEF_CAM
        return evaluate_orc(seq_dirs=[_Path(base_path)],
                            camera=camera or _DEF_CAM,
                            num_samples=num_frames)

    if dataset == "ZED":
        from models.mast3r_slam_vo import evaluate_zed
        return evaluate_zed(seq_dirs=[_Path(base_path)], num_samples=num_frames)

    raise ValueError(f"MASt3R-SLAM is not supported for dataset '{dataset}'. "
                     "Choose: MGL | ORC | ZED")


def _run_orbslam3(dataset, base_path, seq_id=None, num_frames=None, camera=None):
    """Dispatch ORB-SLAM3 monocular evaluation (MGL or ORC)."""
    from models.orbslam3_vo import MONO_EXECUTABLE, VOCABULARY
    from pathlib import Path as _Path

    for p in [MONO_EXECUTABLE, VOCABULARY]:
        if not p.exists():
            raise FileNotFoundError(
                f"ORB-SLAM3 file not found: {p}\n"
                "Build with: cd modules/ORB_SLAM3 && bash build.sh"
            )

    if dataset == "MGL":
        from models.orbslam3_vo import evaluate_mgl
        return evaluate_mgl(scenes=[_Path(base_path).name],
                            num_samples=num_frames, sequence_id=seq_id)

    if dataset == "ORC":
        from models.orbslam3_vo import evaluate_orc
        from datasets.orc import DEFAULT_CAMERA as _DEF_CAM
        return evaluate_orc(seq_dirs=[_Path(base_path)],
                            camera=camera or _DEF_CAM,
                            num_samples=num_frames)

    if dataset == "ZED":
        from models.orbslam3_vo import evaluate_zed
        return evaluate_zed(seq_dirs=[_Path(base_path)], num_samples=num_frames)

    raise ValueError(f"ORBSLAM3 is not supported for dataset '{dataset}'. "
                     "Choose: MGL | ORC | ZED")


def _run_zed_fused(base_path, num_frames=None, noise_m: float = 0.0):
    """GPS+VIO fused trajectory from the ZED SDK (fused_lat/lon columns in data.csv)."""
    import pandas as pd
    from utils import load_sequence_zed, haversine_distance as _hav

    seq_dir = Path(base_path)
    entries = load_sequence_zed(seq_dir, verbose=False)
    df = pd.read_csv(seq_dir / "data.csv")

    if num_frames is not None:
        entries = entries[:num_frames]
        df = df.iloc[:num_frames]

    _rng = np.random.default_rng(int(seq_dir.name) if seq_dir.name.isdigit() else 0)
    M = 111_320.0

    result_dict: dict = {}
    for i, (entry, (_, row)) in enumerate(zip(entries, df.iterrows())):
        if pd.isna(row.get("fused_lat")) or pd.isna(row.get("fused_lon")):
            continue
        gt_lat = entry.get("gt_lat", entry["latitude"])
        gt_lon = entry.get("gt_lon", entry["longitude"])
        pred_lat = float(row["fused_lat"])
        pred_lon = float(row["fused_lon"])
        if noise_m > 0.0:
            pred_lat += _rng.normal(0, noise_m) / M
            pred_lon += _rng.normal(0, noise_m) / (M * np.cos(np.radians(pred_lat)))
        result_dict[str(i)] = {
            "lat":        pred_lat,
            "lon":        pred_lon,
            "gt_lat":     gt_lat,
            "gt_lon":     gt_lon,
            "error_d":    _hav(pred_lat, pred_lon, gt_lat, gt_lon),
            "_seq_order": i,
        }

    _ts = df["host_timestamp_ms"].dropna()
    _duration_s = ((_ts.iloc[-1] - _ts.iloc[0]) / 1000.0) if len(_ts) >= 2 else 0.0
    _fps = len(_ts) / _duration_s if _duration_s > 0 else 0.0

    result_dict.update({"model": "ZEDFused", "mode": "fused_gps_vio",
                        "fps": _fps, "segment_success_rate": None})
    return result_dict if result_dict else None


def _run_zed_vio(base_path, num_frames=None):
    """ZED VIO-only trajectory (vio_tx/ty/tz columns), aligned to GT via Umeyama."""
    import pandas as pd
    import numpy as np
    from pyproj import Proj
    from utils import load_sequence_zed, haversine_distance as _hav, latlon_to_utm

    seq_dir = Path(base_path)
    entries = load_sequence_zed(seq_dir, verbose=False)
    df = pd.read_csv(seq_dir / "data.csv")

    if num_frames is not None:
        entries = entries[:num_frames]
        df = df.iloc[:num_frames]

    vio_mask = df["vio_tx"].notna()
    vio_df   = df[vio_mask].reset_index(drop=True)
    vio_idx  = df.index[vio_mask].tolist()

    if len(vio_df) < 4:
        print("[ZED VIO] Not enough VIO data to align.")
        return None

    # VIO positions: use TX (lateral) and TY (forward) as horizontal plane
    vio_xy = vio_df[["vio_tx", "vio_ty"]].values.astype(float)

    # GT positions in UTM for alignment
    ref_lat  = entries[0].get("gt_lat", entries[0]["latitude"])
    ref_lon  = entries[0].get("gt_lon", entries[0]["longitude"])
    _, _, zone_num, northern = latlon_to_utm(ref_lat, ref_lon)
    proj = Proj(proj="utm", zone=zone_num, ellps="WGS84",
                south=(not northern), preserve_units=False)

    gt_entries_for_vio = [entries[i] for i in vio_idx if i < len(entries)]
    gt_xy = np.array([
        proj(e.get("gt_lon", e["longitude"]), e.get("gt_lat", e["latitude"]))
        for e in gt_entries_for_vio
    ])

    # Honest VIO initialisation: scale=1 (stereo metric), rotation from initial
    # heading only, translation pins VIO[0] to GT[0].  No GT used beyond the
    # first pose — the rest of the trajectory is purely the VIO dead-reckoning.
    #
    # Heading: find the first VIO frame where cumulative displacement >= 1 m
    # to get a stable initial direction estimate.
    heading_k = 1
    for k in range(1, len(vio_xy)):
        if np.linalg.norm(vio_xy[k] - vio_xy[0]) >= 1.0:
            heading_k = k
            break
    d_vio = vio_xy[heading_k] - vio_xy[0]
    d_gt  = gt_xy[heading_k]  - gt_xy[0]
    angle_vio = np.arctan2(d_vio[1], d_vio[0])
    angle_gt  = np.arctan2(d_gt[1],  d_gt[0])
    theta = angle_gt - angle_vio
    c, sr = np.cos(theta), np.sin(theta)
    R = np.array([[c, -sr], [sr, c]])
    t = gt_xy[0] - R @ vio_xy[0]
    aligned_xy = (R @ vio_xy.T).T + t

    result_dict: dict = {}
    for global_i, axy in zip(vio_idx, aligned_xy):
        if global_i >= len(entries):
            continue
        entry = entries[global_i]
        lon_pt, lat_pt = proj(float(axy[0]), float(axy[1]), inverse=True)
        gt_lat = entry.get("gt_lat", entry["latitude"])
        gt_lon = entry.get("gt_lon", entry["longitude"])
        result_dict[str(global_i)] = {
            "lat":        lat_pt,
            "lon":        lon_pt,
            "gt_lat":     gt_lat,
            "gt_lon":     gt_lon,
            "error_d":    _hav(lat_pt, lon_pt, gt_lat, gt_lon),
            "_seq_order": global_i,
        }
    _ts = df["host_timestamp_ms"].dropna()
    _duration_s = ((_ts.iloc[-1] - _ts.iloc[0]) / 1000.0) if len(_ts) >= 2 else 0.0
    _fps = len(_ts) / _duration_s if _duration_s > 0 else 0.0

    result_dict.update({"model": "ZEDVIO", "mode": "vio_deadreckoning",
                        "fps": _fps, "segment_success_rate": None})
    return result_dict if result_dict else None

# ══════════════════════════════════════════════════════════════════════════════
#  POST-PROCESSING
# ══════════════════════════════════════════════════════════════════════════════

def _enrich_orientations(result_dict: dict, dataset: str, base_path) -> None:
    """
    Post-process result_dict in-place to add orientation data:
    - Sets gt_yaw for each frame from dataset entries (ZED: from _attach_gt_yaw).
    - If no frame has a predicted yaw, computes yaw from the predicted lat/lon
      trajectory using _heading_from_trajectory (covers VO/SLAM/VIO/Fused models).
    No-op for non-ZED datasets.
    """
    if dataset != "ZED":
        return

    from utils import load_sequence_zed, _heading_from_trajectory

    frame_items = sorted(
        [(k, v) for k, v in result_dict.items()
         if isinstance(v, dict) and "_seq_order" in v],
        key=lambda x: x[1]["_seq_order"],
    )
    if not frame_items:
        # Fallback: numeric string keys (stale OSMLoc ZED JSONs without _seq_order)
        candidates = [(k, v) for k, v in result_dict.items()
                      if isinstance(v, dict) and k.isdigit()]
        if not candidates:
            return
        frame_items = sorted(candidates, key=lambda x: int(x[0]))
        for k, v in frame_items:
            v["_seq_order"] = int(k)

    try:
        entries = load_sequence_zed(Path(base_path), verbose=False)
    except Exception:
        entries = []

    # 1. Set gt_yaw from entries (authoritative source for ZED), overwriting
    #    any model-internal value so all models use the same canonical GT heading.
    for k, v in frame_items:
        seq_ord = v.get("_seq_order")
        if seq_ord is not None and seq_ord < len(entries):
            gt_y = entries[seq_ord].get("gt_yaw")
            if gt_y is not None:
                result_dict[k]["gt_yaw"] = gt_y

    # 1b. Fallback for models whose _seq_order is a local counter (VO/SLAM models):
    #     compute gt_yaw from the GT track stored in the result_dict itself.
    missing_gt = [(k, v) for k, v in frame_items
                  if v.get("gt_lat") is not None and v.get("gt_yaw") is None]
    if missing_gt:
        fb_lats = [v["gt_lat"] for _, v in missing_gt]
        fb_lons = [v["gt_lon"] for _, v in missing_gt]
        fb_hdgs = _heading_from_trajectory(fb_lats, fb_lons)
        for (k, _), gh in zip(missing_gt, fb_hdgs):
            if gh is not None:
                result_dict[k]["gt_yaw"] = gh

    # 2. If no frame carries a predicted yaw, derive it from the trajectory
    has_yaw = any(
        v.get("yaw") is not None
        for _, v in frame_items
        if v.get("lat") is not None
    )
    if not has_yaw:
        valid_items = [(k, v) for k, v in frame_items if v.get("lat") is not None]
        if len(valid_items) >= 2:
            lats = [v["lat"] for _, v in valid_items]
            lons = [v["lon"] for _, v in valid_items]
            headings = _heading_from_trajectory(lats, lons)
            for (k, _), h in zip(valid_items, headings):
                if h is not None:
                    result_dict[k]["yaw"] = h


def _pre_interp_metrics(result_dict: dict) -> dict:
    """Compute metrics only on frames that already have a predicted position."""
    pred_frames = [
        v for v in result_dict.values()
        if isinstance(v, dict) and v.get("lat") is not None and v.get("error_d") is not None
    ]
    return extract_metrics({i: f for i, f in enumerate(pred_frames)}) if pred_frames else {}


def _interpolate_failed_frames(result_dict: dict) -> dict:
    """
    Fill failed-frame predictions (no lat/lon) by linearly interpolating
    between the surrounding successful predictions.  Frames before the first
    success are clamped to the first success; frames after the last are clamped
    to the last.  Updates frames_localized / segment_success_rate in-place.
    """
    frame_items = sorted(
        [(k, v) for k, v in result_dict.items()
         if isinstance(v, dict) and "_seq_order" in v],
        key=lambda x: x[1]["_seq_order"],
    )
    if not frame_items:
        return result_dict

    orders = np.array([v["_seq_order"] for _, v in frame_items], dtype=float)
    lats   = np.array([v.get("lat", np.nan) for _, v in frame_items], dtype=float)
    lons   = np.array([v.get("lon", np.nan) for _, v in frame_items], dtype=float)
    valid  = np.isfinite(lats) & np.isfinite(lons)

    if valid.sum() < 2:
        return result_dict  # need at least two anchors

    v_orders = orders[valid]
    interp_lats = np.interp(orders, v_orders, lats[valid])
    interp_lons = np.interp(orders, v_orders, lons[valid])

    # Yaw interpolation (circular degrees) for frames missing yaw
    yaws      = np.array([v.get("yaw", np.nan) for _, v in frame_items], dtype=float)
    yaw_valid = np.isfinite(yaws)
    interp_yaws = None
    if yaw_valid.sum() >= 2:
        yaws_unwrapped   = np.unwrap(np.deg2rad(yaws[yaw_valid]))
        interp_yaws_rad  = np.interp(orders, orders[yaw_valid], yaws_unwrapped)
        interp_yaws      = np.rad2deg(interp_yaws_rad) % 360.0

    n_filled = 0
    for i, (k, v) in enumerate(frame_items):
        if not valid[i]:
            lat_i = float(interp_lats[i])
            lon_i = float(interp_lons[i])
            result_dict[k]["lat"]          = lat_i
            result_dict[k]["lon"]          = lon_i
            result_dict[k]["interpolated"] = True
            gt_lat = v.get("gt_lat")
            gt_lon = v.get("gt_lon")
            if gt_lat is not None and gt_lon is not None:
                result_dict[k]["error_d"] = _hav_top(lat_i, lon_i, gt_lat, gt_lon)
            n_filled += 1
        # Fill missing yaw (whether or not the position was also missing)
        if interp_yaws is not None and not yaw_valid[i]:
            result_dict[k]["yaw"] = float(interp_yaws[i])

    n_total = len(frame_items)
    n_success = int(valid.sum()) + n_filled
    result_dict["frames_localized"]     = n_success
    result_dict["segment_success_rate"] = n_success / n_total * 100 if n_total else 0.0
    return result_dict


# ══════════════════════════════════════════════════════════════════════════════
#  RUNNER
# ══════════════════════════════════════════════════════════════════════════════
def _run(dataset, base_path, model, mode, prior_noise_m=10.0,
         seq_id=None, camera=None, use_kf=True, noise_m: float = 0.0,
         use_gps_prior: bool = False,
         search_radius_m: float = ANYLOC_SEARCH_RADIUS_M):
    """Patch the loader then run model/mode. Returns result dict or None."""
    if model == "OSMLoc":
        return _run_osmloc(dataset, base_path, camera=camera, num_frames=NUM_FRAMES,
                           seq_id=seq_id, prior_noise_m=prior_noise_m, mode=mode,
                           brute_crop_cap=OSMLOC_BRUTE_CROP_CAP, noise_m=noise_m)

    if model == "AnyLoc":
        return _run_anyloc(dataset, base_path, camera=camera, seq_id=seq_id,
                           num_frames=NUM_FRAMES, use_gps_prior=use_gps_prior,
                           search_radius_m=search_radius_m)

    if model == "TartanVO":
        return _run_tartanvo(dataset, base_path, seq_id=seq_id, num_frames=NUM_FRAMES,
                             camera=camera)

    if model == "DPVO":
        return _run_dpvo(dataset, base_path, seq_id=seq_id, num_frames=NUM_FRAMES,
                         camera=camera)

    if model == "ORBSLAM3":
        return _run_orbslam3(dataset, base_path, seq_id=seq_id, num_frames=NUM_FRAMES,
                             camera=camera)

    if model == "MASt3R-SLAM":
        return _run_mast3r_slam(dataset, base_path, seq_id=seq_id, num_frames=NUM_FRAMES,
                                camera=camera)

    if model == "ZEDFused":
        if dataset != "ZED":
            raise ValueError("ZEDFused is only supported for ZED dataset")
        return _run_zed_fused(base_path, num_frames=NUM_FRAMES, noise_m=noise_m)

    if model == "ZEDVIO":
        if dataset != "ZED":
            raise ValueError("ZEDVIO is only supported for ZED dataset")
        return _run_zed_vio(base_path, num_frames=NUM_FRAMES)

    _patch_loader(dataset, base_path, seq_id=seq_id, camera=camera, noise_m=noise_m)

    if model == "Spotter":
        _spotter_feats = (
            str(get_zed_gsv_dir(Path(base_path)) / "features")
            if dataset == "ZED" else None
        )
        # max_conf: ZED→GSV cross-domain matching yields fewer inliers so conf is naturally higher
        _max_conf = 0.20 if dataset == "ZED" else 0.12

        # Per-mode/KF best hyperparameters from grid search (ZED seq 10, left camera)
        # All share: pexit=70, eec=3, max_conf=0.20, pnp=22m
        _SR = {"gps_on": 15.0, "gps_off": 38.0, "single": 15.0}
        _GPK = {
            ("single",  False): 5,
            ("gps_on",  True):  20,
            ("gps_on",  False): 5,
            ("gps_off", True):  40,
            ("gps_off", False): None,
        }
        _gpk = _GPK.get((mode, use_kf), None)

        if mode == "single":
            _res = spotter_single_run(
                base_path,
                prior_noise_m=prior_noise_m,
                search_radius_meters=_SR[mode],
                building_restriction=BUILDING_RESTRICTION,
                num_frames=NUM_FRAMES,
                global_prefilter_k=_gpk,
                percentile_exit=70,
                early_exit_candidates=3,
                eval=False,
                verbose=VERBOSE,
                log=LOG,
                features_folder=_spotter_feats)
        else:
            _res = spotter_sequential_run(
                base_path,
                num_frames=NUM_FRAMES,
                mode=mode,
                prior_noise_m=prior_noise_m,
                building_restriction=BUILDING_RESTRICTION,
                plot=False,
                eval=False,
                verbose=VERBOSE,
                log=LOG,
                features_folder=_spotter_feats,
                max_conf=_max_conf,
                search_radius_meters=_SR[mode],
                global_prefilter_k=_gpk,
                percentile_exit=70,
                early_exit_candidates=3,
                pnp_margin_m=22.0,
                use_kf=use_kf,
                timing_analysis=TIMING_ANALYSIS)
        if INTERPOLATE and isinstance(_res, dict):
            _n_total_pre = sum(1 for v in _res.values() if isinstance(v, dict) and "_seq_order" in v)
            _n_pred_pre  = sum(1 for v in _res.values() if isinstance(v, dict) and v.get("lat") is not None)
            _res["_pre_interp_n_pred"]  = _n_pred_pre
            _res["_pre_interp_n_total"] = _n_total_pre
            _res["_pre_interp_metrics"] = _pre_interp_metrics(_res)
            _interpolate_failed_frames(_res)
            _n_filled = _n_total_pre - _n_pred_pre
            print(f"[Interpolate] filled {_n_filled} failed frames → "
                  f"Loc% = {_res['segment_success_rate']:.1f}%")
        return _res

    elif model == "OrienterNet":
        from orienternet_wrapper import orienternet_sequential_run
        return orienternet_sequential_run(
            base_path, num_segments=NUM_FRAMES or np.inf,
            recovery=RECOVERY, mode=mode, prior_noise_m=prior_noise_m,
            dataset=dataset, camera=camera, seq_id=seq_id, verbose=False, log=False,
            tiles_path=Path(base_path) / "tiles.pkl", gps_noise_m=noise_m)

    raise ValueError(f"Unknown MODEL '{model}'. "
                     "Choose: Spotter | OrienterNet | OSMLoc"
                     " (grid search → run features/spotter_grid_search.py)")


def _model_label(model: str, mode, **extra_kw) -> str:
    """Return the display label for a model/mode/kwargs combination."""
    # Exact match (model + mode + extra kwargs)
    for label, m, mo, _, kw in _ALL_SCHEDULE:
        if m == model and mo == mode and all(kw.get(k) == v for k, v in extra_kw.items()):
            return label
    # Fallback: match model + mode only
    for label, m, mo, _, _ in _ALL_SCHEDULE:
        if m == model and mo == mode:
            return label
    # Last resort
    for label, m, _, _, _ in _ALL_SCHEDULE:
        if m == model:
            return label
    return model


# ══════════════════════════════════════════════════════════════════════════════
#  ALL-MODELS COMPARISON
# ══════════════════════════════════════════════════════════════════════════════

_ALL_SCHEDULE = [
    # (label,               MODEL,         MODE,       datasets,                          extra kwargs for _run)
    ("SpotterGPS+",       "Spotter",     "gps_on",  {"Mapillary","MGL","ORC","ZED"}, {"use_kf": True}),
    ("SpotterGPS-",       "Spotter",     "gps_off", {"Mapillary","MGL","ORC","ZED"}, {"use_kf": True}),
    ("SpotterGPS+NoKF",   "Spotter",     "gps_on",  {"Mapillary","MGL","ORC","ZED"}, {"use_kf": False}),
    ("SpotterGPS-NoKF",   "Spotter",     "gps_off", {"Mapillary","MGL","ORC","ZED"}, {"use_kf": False}),
    ("OrienterNetGPS+",   "OrienterNet", "gps_on",  {"Mapillary","MGL","ORC","ZED"}, {}),
    ("OrienterNetGPS-",   "OrienterNet", "gps_off", {"Mapillary","MGL","ORC","ZED"}, {}),
    ("OSMLocGPS+",        "OSMLoc",      "gps_on",  {"Mapillary","MGL","ORC","ZED"}, {}),
    ("OSMLocGPS-",        "OSMLoc",      "gps_off", {"Mapillary","MGL","ORC","ZED"}, {}),
    ("AnyLoc",            "AnyLoc",      None,      {"Mapillary","MGL","ORC","ZED"}, {}),
    ("AnyLocGPS+",        "AnyLoc",      "gps_on",  {"ZED"},                         {"use_gps_prior": True}),
    ("TartanVO",          "TartanVO",    None,      {"MGL","ORC","ZED"},             {}),
    ("DPVO",              "DPVO",        None,      {"MGL","ORC","ZED"},             {}),
    ("ORBSLAM3",          "ORBSLAM3",    None,      {"MGL","ORC","ZED"},             {}),
    ("MASt3R-SLAM",       "MASt3R-SLAM", None,      {"MGL","ORC","ZED"},             {}),
    ("ZEDFused",          "ZEDFused",    None,      {"ZED"},                         {}),
    ("ZEDVIO",            "ZEDVIO",      None,      {"ZED"},                         {}),
]

_ALL_COLORS = {
    "SpotterGPS+":       "#17becf",
    "SpotterGPS-":       "#ff7f0e",
    "SpotterGPS+NoKF":   "#aec7e8",
    "SpotterGPS-NoKF":   "#ffbb78",
    "OrienterNetGPS+":   "#74c476",
    "OrienterNetGPS-":   "#006d2c",
    "OSMLocGPS+":        "#ff6b6b",
    "OSMLocGPS-":        "#b22222",
    "AnyLoc":            "#9467bd",
    "AnyLocGPS+":        "#c5b0d5",
    "TartanVO":          "#8c564b",
    "DPVO":              "#e377c2",
    "ORBSLAM3":          "#7f7f7f",
    "MASt3R-SLAM":       "#bcbd22",
    "ZEDFused":          "#2ca02c",
    "ZEDVIO":            "#d62728",
}


def _integrate_vo_orc(seq_dir: Path, anchor_lat: float, anchor_lon: float,
                      anchor_heading_deg: float):
    """
    Integrate ORC VO increments starting from the given GPS anchor point.
    Returns list of (lat, lon) or None if vo.csv not found.
    """
    import math as _math
    import pandas as pd
    from pyproj import Proj
    from utils import latlon_to_utm

    vo_csv = seq_dir / "vo" / seq_dir.name / "vo" / "vo.csv"
    if not vo_csv.exists():
        print(f"[ALL] VO CSV not found at {vo_csv}")
        return None

    _, _, zone_num, is_northern = latlon_to_utm(anchor_lat, anchor_lon)
    proj = Proj(proj="utm", zone=zone_num, ellps="WGS84",
                south=(is_northern != "north"), preserve_units=False)

    x, y = proj(anchor_lon, anchor_lat)
    hdg  = _math.radians(anchor_heading_deg)

    df = pd.read_csv(vo_csv).sort_values("source_timestamp")
    pts: list[tuple[float, float]] = []
    for _, row in df.iterrows():
        dx, dy, dh = float(row["x"]), float(row["y"]), float(row["yaw"])
        # body frame: x=forward, y=left; heading H clockwise from North
        # East  = dx·sin(H) - dy·cos(H)
        # North = dx·cos(H) + dy·sin(H)
        x  += dx * _math.sin(hdg) - dy * _math.cos(hdg)
        y  += dx * _math.cos(hdg) + dy * _math.sin(hdg)
        hdg += dh
        lon_pt, lat_pt = proj(x, y, inverse=True)
        pts.append((lat_pt, lon_pt))
    return pts


def _save_traj_json(label: str, result_dict: dict, out_dir: Path):
    """Persist per-frame trajectory + scalar metadata to JSON."""
    import json
    _FRAME_FIELDS = ("lat", "lon", "gt_lat", "gt_lon", "yaw", "gt_yaw", "error_d", "_seq_order", "interpolated")
    frames = {}
    for k, v in result_dict.items():
        if not isinstance(v, dict):
            continue
        row = {f: v[f] for f in _FRAME_FIELDS if v.get(f) is not None}
        if row:
            row["frame_name"] = str(k)
            frames[str(k)] = row
    data = {
        "model":                result_dict.get("model", label),
        "mode":                 result_dict.get("mode", ""),
        "fps":                  result_dict.get("fps"),
        "segment_success_rate": result_dict.get("segment_success_rate"),
        "frames":               frames,
    }
    path = out_dir / f"{label}_trajectory.json"
    with open(path, "w") as f:
        json.dump(data, f)
    print(f"[ALL] Trajectory saved → {path}")


def _load_traj_json(label: str, out_dir: Path):
    """Reload a previously saved trajectory JSON as a result_dict."""
    import json
    path = out_dir / f"{label}_trajectory.json"
    if not path.exists():
        return None
    with open(path) as f:
        data = json.load(f)
    rd: dict = dict(data["frames"])
    rd.update({
        "model":                data.get("model", label),
        "mode":                 data.get("mode", ""),
        "fps":                  data.get("fps") or 0.0,
        "segment_success_rate": data.get("segment_success_rate") or 0.0,
    })
    return rd


def _add_heading_markers(fg, latlon_list, headings_list, color, every_n=20):
    """Add small CSS-triangle heading arrows to a Folium FeatureGroup."""
    import folium
    n_h = len(headings_list) if headings_list else 0
    for i in range(0, len(latlon_list), every_n):
        lat, lon = latlon_list[i]
        hdg = headings_list[i] if i < n_h and headings_list[i] is not None else 0.0
        html = (
            f'<div style="width:0;height:0;'
            f'border-left:5px solid transparent;'
            f'border-right:5px solid transparent;'
            f'border-bottom:13px solid {color};'
            f'transform:rotate({hdg:.0f}deg);'
            f'opacity:0.8;margin:-6px -5px;"></div>'
        )
        folium.Marker(
            location=[lat, lon],
            icon=folium.DivIcon(html=html, icon_size=(10, 13), icon_anchor=(5, 6)),
            tooltip=f"{hdg:.0f}°",
        ).add_to(fg)


def _metrics_panel_html(metrics_dict, colors_dict):
    """Return an HTML string for the floating metrics table overlay."""
    if not metrics_dict:
        return ""
    header = (
        '<tr style="border-bottom:1px solid #bbb">'
        '<th style="text-align:left;padding:2px 8px">Model</th>'
        '<th style="padding:2px 8px">APE(m)</th>'
        '<th style="padding:2px 8px">R@5m%</th>'
        '<th style="padding:2px 8px">R@10m%</th>'
        '<th style="padding:2px 8px">Loc%</th>'
        '<th style="padding:2px 8px">FPS</th>'
        '</tr>'
    )
    rows = ""
    for label, m in metrics_dict.items():
        color = colors_dict.get(label, "#888")
        med   = m.get("APE_mean_m")
        r5    = m.get("R@5m")
        r10   = m.get("R@10m")
        loc   = m.get("success_rate")
        fps   = m.get("fps")
        rows += (
            f'<tr>'
            f'<td><span style="color:{color};font-size:15px">■</span>&nbsp;{label}</td>'
            f'<td style="text-align:right;padding:2px 8px">{f"{med:.1f}" if med is not None else "–"}</td>'
            f'<td style="text-align:right;padding:2px 8px">{f"{r5:.0f}" if r5 is not None else "–"}</td>'
            f'<td style="text-align:right;padding:2px 8px">{f"{r10:.0f}" if r10 is not None else "–"}</td>'
            f'<td style="text-align:right;padding:2px 8px">{f"{loc:.0f}" if loc is not None else "–"}</td>'
            f'<td style="text-align:right;padding:2px 8px">{f"{fps:.1f}" if fps is not None else "–"}</td>'
            f'</tr>'
        )
    return (
        '<div style="position:fixed;top:10px;left:10px;z-index:9999;'
        'background:rgba(255,255,255,0.94);padding:8px 12px;'
        'border-radius:7px;box-shadow:0 2px 10px rgba(0,0,0,0.25);'
        'font-family:monospace;font-size:11px;min-width:340px;'
        'max-height:90vh;overflow-y:auto;">'
        '<b style="font-size:12px">Metrics summary</b>'
        '<table style="border-collapse:collapse;margin-top:5px;width:100%">'
        f'{header}{rows}'
        '</table></div>'
    )


def _plot_single_model_folium(
    result_dict: dict,
    dataset: str,
    base_path,
    out_path: Path,
) -> None:
    """
    Save a Folium interactive HTML map for a single-model run showing:
      • Raw GPS track (blue, hidden by default)
      • GT trajectory with heading arrows (black dashed)
      • Predicted trajectory with error-coloured dots + heading arrows
    Heading arrows are drawn every ~N frames so the map stays readable.
    """
    try:
        import folium
        from folium import FeatureGroup, LayerControl, Element
        import math as _math
        import matplotlib.cm as _cm
        import matplotlib.colors as _mcolors
    except ImportError:
        print("[plot] folium/matplotlib not available — skipping map")
        return

    # ── Collect frame data ────────────────────────────────────────────────
    frame_items = sorted(
        [(k, v) for k, v in result_dict.items()
         if isinstance(v, dict) and "_seq_order" in v],
        key=lambda x: x[1]["_seq_order"],
    )
    if not frame_items:
        return

    gt_ll    = [(v["gt_lat"], v["gt_lon"]) for _, v in frame_items if v.get("gt_lat") is not None]
    gt_yaws  = [v.get("gt_yaw")            for _, v in frame_items if v.get("gt_lat") is not None]
    pred_items = [(k, v) for k, v in frame_items if v.get("lat") is not None]
    pred_ll  = [(v["lat"],     v["lon"])    for _, v in pred_items]
    pred_yaws= [v.get("yaw")               for _, v in pred_items]
    pred_errs= [v.get("error_d")           for _, v in pred_items]

    if not gt_ll:
        return

    ref_lat = float(np.mean([p[0] for p in gt_ll]))
    ref_lon = float(np.mean([p[1] for p in gt_ll]))
    model_lbl = f"{result_dict.get('model','?')} {result_dict.get('mode','')}".strip()
    _m_name = result_dict.get("model", "model")

    # ── GPS track (ZED only) ──────────────────────────────────────────────
    import math as _math
    gps_ll: list[tuple] = []
    try:
        if dataset == "ZED":
            _ents = load_sequence_zed(Path(base_path), verbose=False)
            gps_ll = [
                (e["gps_lat"], e["gps_lon"]) for e in _ents
                if e.get("gps_lat") is not None and e.get("gps_lon") is not None
                and _math.isfinite(e["gps_lat"]) and _math.isfinite(e["gps_lon"])
                and abs(e["gps_lat"]) > 0.1
            ]
    except Exception:
        pass

    # ── Map ───────────────────────────────────────────────────────────────
    fmap = folium.Map(location=[ref_lat, ref_lon], zoom_start=17,
                      tiles="CartoDB positron")
    folium.TileLayer("OpenStreetMap",    name="OpenStreetMap").add_to(fmap)
    folium.TileLayer("CartoDB dark_matter", name="CartoDB (dark)").add_to(fmap)

    ARROW_N  = max(1, len(frame_items) // 30)   # ~30 arrows total
    GT_COLOR = "#111111"
    PRED_COLOR = _ALL_COLORS.get(model_lbl, _ALL_COLORS.get(_m_name, "#e63946"))

    # Error colormap for predicted dots / arrows
    valid_errs = [e for e in pred_errs if e is not None]
    err_norm = _mcolors.Normalize(vmin=0, vmax=min(max(valid_errs, default=50.0), 50.0))
    err_cmap = _cm.get_cmap("RdYlGn_r")

    # ── GPS track ─────────────────────────────────────────────────────────
    if gps_ll:
        fg_gps = FeatureGroup(name="GPS Track", show=False)
        folium.PolyLine(gps_ll, color="#1565C0", weight=1.5, opacity=0.55,
                        dash_array="4 6", tooltip="Raw GPS").add_to(fg_gps)
        fg_gps.add_to(fmap)

    # ── GT trajectory + heading arrows ────────────────────────────────────
    fg_gt = FeatureGroup(name="Ground Truth", show=True)
    if gt_ll:
        folium.PolyLine(gt_ll, color=GT_COLOR, weight=2.5, opacity=0.9,
                        dash_array="8 4", tooltip="Ground Truth").add_to(fg_gt)
        _add_heading_markers(fg_gt, gt_ll, gt_yaws, GT_COLOR, every_n=ARROW_N)
    fg_gt.add_to(fmap)

    # ── Predicted trajectory: polyline ────────────────────────────────────
    fg_pred = FeatureGroup(name=model_lbl, show=True)
    if pred_ll:
        folium.PolyLine(pred_ll, color=PRED_COLOR, weight=2.0, opacity=0.7,
                        tooltip=model_lbl).add_to(fg_pred)
        # Error-coloured dots
        for i, (lat, lon) in enumerate(pred_ll):
            e = pred_errs[i]
            dot_color = _mcolors.to_hex(err_cmap(err_norm(e))) if e is not None else PRED_COLOR
            yaw_v = pred_yaws[i]
            tip = ((f"err={e:.1f}m" + (f"  yaw={yaw_v:.0f}°" if yaw_v is not None else ""))
                   if e is not None else "no GT")
            folium.CircleMarker(
                location=[lat, lon], radius=3,
                color=dot_color, fill=True, fill_color=dot_color,
                fill_opacity=0.85, weight=0, tooltip=tip,
            ).add_to(fg_pred)
        # Predicted heading arrows (error-coloured)
        _add_heading_markers(fg_pred, pred_ll, pred_yaws, PRED_COLOR, every_n=ARROW_N)
    fg_pred.add_to(fmap)

    # ── Metrics overlay ───────────────────────────────────────────────────
    _metrics = extract_metrics(result_dict)
    if _metrics:
        rows_html = ""
        for key, label_h, fmt in [
            ("APE_mean_m",   "APE (m)",   ".2f"),
            ("APE_median_m", "MedAPE(m)", ".2f"),
            ("R@5m",         "R@5m (%)",  ".1f"),
            ("R@10m",        "R@10m (%)", ".1f"),
            ("AOE_mean_deg", "AOE (°)",   ".1f"),
            ("R@5deg",       "R@5° (%)",  ".1f"),
            ("R@10deg",      "R@10° (%)", ".1f"),
            ("success_rate", "Loc (%)",   ".1f"),
        ]:
            v = _metrics.get(key)
            v_s = format(v, fmt) if v is not None else "–"
            rows_html += f'<tr><td style="padding:1px 8px">{label_h}</td><td style="text-align:right;padding:1px 8px"><b>{v_s}</b></td></tr>'
        panel_html = (
            '<div style="position:fixed;bottom:24px;right:12px;z-index:9999;'
            'background:rgba(255,255,255,0.95);padding:8px 12px;border-radius:7px;'
            'box-shadow:0 2px 10px rgba(0,0,0,0.25);font-family:monospace;font-size:11px;">'
            f'<b>{model_lbl}</b>'
            '<table style="border-collapse:collapse;margin-top:5px">'
            f'{rows_html}</table></div>'
        )
        fmap.get_root().html.add_child(Element(panel_html))

    LayerControl(collapsed=False).add_to(fmap)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fmap.save(str(out_path))
    print(f"[plot] Map saved → {out_path}")


def _load_gt_trajectory(dataset, base_path, seq_id=None):
    """Load GT (lat, lon), headings, and frame order from dataset metadata.

    Returns:
        gt_latlon   – list of (lat, lon) in chronological order
        gt_headings – list of compass angles (or None) in the same order
        frame_order – dict mapping filename/key → chronological index
    """
    try:
        if dataset == "MGL":
            entries = load_sequence_mgl(Path(base_path), sequence_id=seq_id,
                                        direction="front", verbose=False)
        elif dataset == "Mapillary":
            entries = _load_seq_mapillary(Path(base_path), verbose=False)
        elif dataset == "ORC":
            entries = load_sequence_orc(Path(base_path))
        elif dataset == "ZED":
            entries = load_sequence_zed(Path(base_path), verbose=False)
        else:
            return [], [], {}
        gt_latlon = [
            (e.get("gt_lat", e["latitude"]), e.get("gt_lon", e["longitude"]))
            for e in entries
        ]
        gt_headings = [e.get("heading") or e.get("compass_angle") for e in entries]
        frame_order = {e["filename"]: i for i, e in enumerate(entries)}
        return gt_latlon, gt_headings, frame_order
    except Exception as exc:
        print(f"[ALL] Could not load GT trajectory from metadata: {exc}")
        return [], [], {}


def _run_all(dataset, base_path, prior_noise_m=10.0,
             seq_id=None, camera=None, num_frames=None, model_filter=None,
             out_dir_name: str = "results", noise_m: float = 0.0):
    """
    Run (or reload) every model, save per-model trajectory JSONs,
    generate an interactive Folium HTML map + a metrics PNG.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import folium
    from folium import FeatureGroup, LayerControl, Element

    base_path = Path(base_path)
    out_dir   = base_path / out_dir_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. Load saved JSONs or run models ────────────────────────────────
    results: dict[str, dict] = {}

    def _keep(label, model):
        if model_filter is None:
            return True
        if isinstance(model_filter, list):
            # list of labels (e.g. ["SpotterGPS+BR", ...]) → match by label
            # list of model keys (e.g. ["Spotter", "OSMLoc"]) → match by model key
            return label in model_filter or model in model_filter
        return model == model_filter

    if REPLOT_ALL:
        print("[ALL] REPLOT_ALL=True — loading saved trajectories …")
        for label, _m, _, supported, _ in _ALL_SCHEDULE:
            if dataset not in supported or not _keep(label, _m):
                continue
            rd = _load_traj_json(label, out_dir)
            if rd is not None:
                _enrich_orientations(rd, dataset, base_path)
                _save_traj_json(label, rd, out_dir)
                results[label] = rd
                print(f"[ALL]   Loaded {label}")
            else:
                print(f"[ALL]   No saved data for {label} — skipping")
        if not results:
            print("[ALL] No saved trajectories found. Run with REPLOT_ALL=False first.")
            return None
    else:
        for label, model, mode, supported, extra_kw in _ALL_SCHEDULE:
            if dataset not in supported or not _keep(label, model):
                print(f"[ALL] Skipping {label} — not supported for {dataset}")
                continue
            print(f"\n{'='*60}\n  Running {label} …\n{'='*60}")
            try:
                effective_mode = mode if (model in ("OSMLoc", "AnyLoc") or mode is not None) else "single"
                r = _run(dataset, base_path, model, effective_mode,
                         prior_noise_m=prior_noise_m, seq_id=seq_id,
                         camera=camera, noise_m=noise_m, **extra_kw)
                if r is not None:
                    _enrich_orientations(r, dataset, base_path)
                    import math as _math
                    def _vf(x, fmt): return f"{x:{fmt}}" if x is not None and not _math.isnan(x) else "–"
                    if INTERPOLATE:
                        if "_pre_interp_metrics" in r:
                            _mp     = r["_pre_interp_metrics"]
                            _n_pred = r["_pre_interp_n_pred"]
                            _n_total = r["_pre_interp_n_total"]
                        else:
                            _n_total = sum(1 for v in r.values() if isinstance(v, dict) and "_seq_order" in v)
                            _n_pred  = sum(1 for v in r.values()
                                           if isinstance(v, dict) and v.get("lat") is not None)
                            _mp = _pre_interp_metrics(r)
                            _interpolate_failed_frames(r)
                        if _mp:
                            _pre_loc = f"{_n_pred / _n_total * 100:.1f}%" if _n_total else "–"
                            print(f"  [{label}] PRE-interp ({_n_pred} frames):"
                                  f"  APE={_vf(_mp.get('APE_mean_m'),'.2f')}m"
                                  f"  R@5m={_vf(_mp.get('R@5m'),'.1f')}%"
                                  f"  R@10m={_vf(_mp.get('R@10m'),'.1f')}%"
                                  f"  Loc={_pre_loc}")
                    _m = extract_metrics(r)
                    if _m:
                        _loc = r.get("segment_success_rate")
                        _loc_s = f"Loc={_loc:.1f}%" if _loc is not None else ""
                        _aoe_s = (f"  AOE={_vf(_m.get('AOE_mean_deg'),'.1f')}°"
                                  f"  R@3°={_vf(_m.get('R@3deg'),'.1f')}%"
                                  f"  R@5°={_vf(_m.get('R@5deg'),'.1f')}%"
                                  f"  R@10°={_vf(_m.get('R@10deg'),'.1f')}%"
                                  if _m.get('AOE_mean_deg') is not None else "  AOE=–")
                        print(f"  [{label}] POST-interp:            "
                              f"  APE={_vf(_m.get('APE_mean_m'),'.2f')}m"
                              f"  R@5m={_vf(_m.get('R@5m'),'.1f')}%"
                              f"  R@10m={_vf(_m.get('R@10m'),'.1f')}%"
                              f"{_aoe_s}  {_loc_s}")
                    results[label] = r
                    _save_traj_json(label, r, out_dir)
            except Exception as exc:
                print(f"[ALL] {label} failed: {exc}")

    if not results:
        print("[ALL] No results available.")
        return None

    # ── 2. GT trajectory — load directly from dataset metadata ───────────────
    gt_latlon, gt_headings, frame_order = _load_gt_trajectory(dataset, base_path, seq_id)

    if not gt_latlon:
        print("[ALL] No GT positions found.")
        return results

    ref_lat = sum(p[0] for p in gt_latlon) / len(gt_latlon)
    ref_lon = sum(p[1] for p in gt_latlon) / len(gt_latlon)

    # ── 3. VO trajectory (ORC only) ───────────────────────────────────────
    vo_latlon = None
    if dataset == "ORC":
        anc_lat, anc_lon = gt_latlon[0]
        anc_hdg = gt_headings[0] or 0.0
        try:
            vo_latlon = _integrate_vo_orc(base_path, anc_lat, anc_lon, anc_hdg)
        except Exception as exc:
            print(f"[ALL] VO integration failed: {exc}")

    # ── 4. Per-model predicted trajectories + headings ────────────────────
    # Sort by: (1) frame_order from GT metadata if key matches, (2) _seq_order
    # field, (3) numeric part of key as last resort. This handles old JSONs
    # that were saved without _seq_order and ensures chronological order.
    def _frame_sort_key(kv, _fo=frame_order):
        k, v = kv
        if k in _fo:
            return _fo[k]
        seq_order = v.get("_seq_order")
        if seq_order is not None:
            return seq_order
        # try to parse a leading integer from the key (e.g. "12345_front.jpg")
        try:
            return int(str(k).split("_")[0])
        except (ValueError, IndexError):
            return 0

    pred_data: dict[str, dict] = {}
    for label, rd in results.items():
        all_frame_items = [(k, v) for k, v in rd.items() if isinstance(v, dict)]
        # When frame_order is available (filename-keyed JSONs), restrict to
        # matched keys only — this drops back/left/right direction frames that
        # would otherwise scramble the trajectory line.
        if frame_order:
            frame_items = [(k, v) for k, v in all_frame_items if k in frame_order]
            if not frame_items:
                # OSMLoc / integer-keyed JSONs — keep all, sort by _seq_order / index
                frame_items = all_frame_items
        else:
            frame_items = all_frame_items
        fis = sorted(frame_items, key=_frame_sort_key)
        ll  = [(v["lat"], v["lon"]) for _, v in fis if v.get("lat") is not None]
        hd  = [v.get("yaw")        for _, v in fis if v.get("lat") is not None]
        err = [v.get("error_d")    for _, v in fis if v.get("lat") is not None]
        if ll:
            pred_data[label] = {"latlon": ll, "headings": hd, "errors": err}

    # ── 5. Metrics ────────────────────────────────────────────────────────
    metrics: dict[str, dict] = {}
    for label, rd in results.items():
        m = extract_metrics(rd)
        if m:
            metrics[label] = m

    # ── 6. Print summary table ────────────────────────────────────────────
    _W = 100
    print("\n" + "="*_W)
    print(f"{'Model':<18}  {'APE(m)':>8}  {'R@5m%':>7}  {'R@10m%':>7}"
          f"  {'AOE(°)':>7}  {'R@3°%':>6}  {'R@5°%':>6}  {'R@10°%':>7}  {'Loc%':>5}  {'FPS':>5}")
    print("-"*_W)
    import math as _math
    def _valid(x): return x is not None and isinstance(x, (int, float)) and not _math.isnan(x)
    for lbl, m in metrics.items():
        ape  = m.get("APE_mean_m")
        r5   = m.get("R@5m")
        r10  = m.get("R@10m")
        aoe  = m.get("AOE_mean_deg")
        r3d  = m.get("R@3deg")
        r5d  = m.get("R@5deg")
        r10d = m.get("R@10deg")
        loc  = m.get("success_rate")
        fps  = m.get("fps")
        loc_s  = f"{loc:>5.1f}"  if _valid(loc)  else f"{'–':>5}"
        fps_s  = f"{fps:>5.1f}"  if _valid(fps)  else "  N/A"
        aoe_s  = f"{aoe:>7.1f}" if _valid(aoe)  else f"{'–':>7}"
        r3d_s  = f"{r3d:>6.1f}" if _valid(r3d)  else f"{'–':>6}"
        r5d_s  = f"{r5d:>6.1f}" if _valid(r5d)  else f"{'–':>6}"
        r10d_s = f"{r10d:>7.1f}" if _valid(r10d) else f"{'–':>7}"
        if _valid(ape) and _valid(r5) and _valid(r10):
            print(f"  {lbl:<16}  {ape:>8.2f}  {r5:>7.1f}  {r10:>7.1f}"
                  f"  {aoe_s}  {r3d_s}  {r5d_s}  {r10d_s}  {loc_s}  {fps_s}")
        else:
            print(f"  {lbl:<16}  {'N/A':>8}  {'N/A':>7}  {'N/A':>7}"
                  f"  {aoe_s}  {r3d_s}  {r5d_s}  {r10d_s}  {loc_s}  {fps_s}")
    print("="*_W)

    # ── 7. Folium interactive HTML ────────────────────────────────────────
    fmap = folium.Map(location=[ref_lat, ref_lon], zoom_start=15,
                      tiles="CartoDB positron")
    folium.TileLayer("OpenStreetMap", name="OpenStreetMap").add_to(fmap)
    folium.TileLayer("CartoDB dark_matter", name="CartoDB (dark)").add_to(fmap)

    GT_COLOR  = "#111111"
    VO_COLOR  = "#777777"
    GPS_COLOR = "#1565C0"

    # GT
    fg_gt = FeatureGroup(name="Ground Truth", show=True)
    if gt_latlon:
        folium.PolyLine(gt_latlon, color=GT_COLOR, weight=2.5, opacity=0.9,
                        dash_array="8 5", tooltip="Ground Truth").add_to(fg_gt)
    fg_gt.add_to(fmap)

    # GPS track (raw sensor GPS, ZED only)
    import math as _math
    gps_latlon = []
    try:
        if dataset == "ZED":
            _gps_entries = load_sequence_zed(base_path, verbose=False)
            gps_latlon = [
                (e["gps_lat"], e["gps_lon"]) for e in _gps_entries
                if e.get("gps_lat") is not None and e.get("gps_lon") is not None
                and _math.isfinite(e["gps_lat"]) and _math.isfinite(e["gps_lon"])
                and abs(e["gps_lat"]) > 0.1
            ]
    except Exception as _exc:
        print(f"[ALL] Could not load GPS track: {_exc}")
    if gps_latlon:
        fg_gps = FeatureGroup(name="GPS Track", show=False)
        folium.PolyLine(gps_latlon, color=GPS_COLOR, weight=2.0, opacity=0.75,
                        dash_array="4 6", tooltip="GPS Track").add_to(fg_gps)
        fg_gps.add_to(fmap)

    # VO (ORC only)
    if vo_latlon:
        fg_vo = FeatureGroup(name="Visual Odometry (VO)", show=False)
        folium.PolyLine(vo_latlon, color=VO_COLOR, weight=1.5, opacity=0.65,
                        dash_array="3 8", tooltip="VO (integrated)").add_to(fg_vo)
        fg_vo.add_to(fmap)

    # Models — dots colored by distance error (green=good, red=bad)
    import matplotlib.cm as _cm
    import matplotlib.colors as _mcolors
    _err_cmap = _cm.get_cmap("RdYlGn_r")

    for label, data in pred_data.items():
        color  = _ALL_COLORS.get(label, "#aaaaaa")
        errors = data.get("errors", [])
        valid_errs = [e for e in errors if e is not None]
        err_max = max(valid_errs) if valid_errs else 50.0
        err_norm = _mcolors.Normalize(vmin=0, vmax=min(err_max, 50.0))

        fg = FeatureGroup(name=label, show=False)
        for i, (lat, lon) in enumerate(data["latlon"]):
            err = errors[i] if i < len(errors) else None
            if err is not None:
                dot_color = _mcolors.to_hex(_err_cmap(err_norm(err)))
                tooltip = f"{label}: {err:.1f} m"
            else:
                dot_color = color
                tooltip = f"{label}: no GT"
            folium.CircleMarker(
                location=[lat, lon],
                radius=4,
                color=dot_color,
                fill=True,
                fill_color=dot_color,
                fill_opacity=0.85,
                weight=0,
                tooltip=tooltip,
            ).add_to(fg)
        fg.add_to(fmap)

    LayerControl(collapsed=False).add_to(fmap)
    fmap.get_root().html.add_child(Element(_metrics_panel_html(metrics, _ALL_COLORS)))

    html_path = out_dir / "comparison.html"
    fmap.save(str(html_path))
    print(f"\n[ALL] Interactive map saved → {html_path}")

    # ── 8. Metrics PNG (bar chart) ────────────────────────────────────────
    if metrics:
        labels_m   = list(metrics.keys())
        bar_colors = [_ALL_COLORS.get(l, "#aaaaaa") for l in labels_m]
        fig, (ax_err, ax_recall) = plt.subplots(1, 2, figsize=(12, max(3, len(labels_m))))
        fig.suptitle(f"Metrics — {base_path.name}", fontsize=12)

        ax_err.barh(labels_m,
                    [metrics[l].get("APE_mean_m") or 0.0 for l in labels_m],
                    color=bar_colors, alpha=0.85, edgecolor="white")
        ax_err.set_xlabel("APE (m)")
        ax_err.set_title("Average Position Error")
        ax_err.grid(True, axis="x", alpha=0.3)
        ax_err.invert_yaxis()

        y = np.arange(len(labels_m))
        h = 0.35
        ax_recall.barh(y - h/2, [metrics[l].get("R@5m")  or 0.0 for l in labels_m], h,
                       label="R@5m",  color=bar_colors, alpha=0.85, edgecolor="white")
        ax_recall.barh(y + h/2, [metrics[l].get("R@10m") or 0.0 for l in labels_m], h,
                       label="R@10m", color=bar_colors, alpha=0.45, edgecolor="white")
        ax_recall.set_yticks(y)
        ax_recall.set_yticklabels(labels_m)
        ax_recall.set_xlabel("Recall (%)")
        ax_recall.set_xlim(0, 105)
        ax_recall.set_title("Position recall")
        ax_recall.legend(fontsize=8)
        ax_recall.grid(True, axis="x", alpha=0.3)
        ax_recall.invert_yaxis()

        fig.tight_layout()
        png_path = out_dir / "comparison.png"
        fig.savefig(png_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"[ALL] Metrics PNG saved → {png_path}")

    return results


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":

    # Extra kwargs forwarded to _run for the active single-model configuration.
    # Resolve label-based aliases (e.g. "AnyLocGPS+") to their schedule entry.
    _sched_entry = next((e for e in _ALL_SCHEDULE if e[0] == MODEL), None)
    if _sched_entry:
        _resolved_model = _sched_entry[1]
        _resolved_mode  = _sched_entry[2] if _sched_entry[2] is not None else MODE
        _extra          = dict(_sched_entry[4])  # copy extra_kw from schedule
        if _resolved_model == "Spotter" and MODE != "single":
            _extra.setdefault("use_kf", USE_KF)
    else:
        _resolved_model = MODEL
        _resolved_mode  = MODE
        _extra = {"use_kf": USE_KF} if MODEL == "Spotter" and MODE != "single" else {}

    def _maybe_save(result, base, model, mode, dataset="ZED", out_dir_name="results"):
        if result is None or not isinstance(result, dict):
            return
        _enrich_orientations(result, dataset, base)
        import math as _math
        def _vf(x, fmt): return f"{x:{fmt}}" if x is not None and not _math.isnan(x) else "–"
        _lbl = _model_label(model, mode, **_extra)
        if INTERPOLATE:
            if "_pre_interp_metrics" in result:
                # Already interpolated by _run (Spotter path) — reuse stashed values
                _mp     = result["_pre_interp_metrics"]
                _n_pred = result["_pre_interp_n_pred"]
                _n_total = result["_pre_interp_n_total"]
            else:
                _n_total = sum(1 for v in result.values() if isinstance(v, dict) and "_seq_order" in v)
                _n_pred  = sum(1 for v in result.values()
                               if isinstance(v, dict) and v.get("lat") is not None)
                _mp = _pre_interp_metrics(result)
                _interpolate_failed_frames(result)
            if _mp:
                _pre_loc = f"{_n_pred / _n_total * 100:.1f}%" if _n_total else "–"
                print(f"\n  [{_lbl}] PRE-interp ({_n_pred} frames):"
                      f"  APE={_vf(_mp.get('APE_mean_m'),'.2f')}m"
                      f"  R@5m={_vf(_mp.get('R@5m'),'.1f')}%"
                      f"  R@10m={_vf(_mp.get('R@10m'),'.1f')}%"
                      f"  Loc={_pre_loc}")
        # Print post-interpolation metrics including orientation
        _m = extract_metrics(result)
        if _m:
            _loc = result.get("segment_success_rate")
            _loc_s = f"  Loc={_loc:.1f}%" if _loc is not None else ""
            _aoe_s = (f"  AOE={_vf(_m.get('AOE_mean_deg'),'.1f')}°"
                      f"  R@3°={_vf(_m.get('R@3deg'),'.1f')}%"
                      f"  R@5°={_vf(_m.get('R@5deg'),'.1f')}%"
                      f"  R@10°={_vf(_m.get('R@10deg'),'.1f')}%"
                      if _m.get('AOE_mean_deg') is not None else "  AOE=–")
            print(f"  [{_lbl}] POST-interp:            "
                  f"  APE={_vf(_m.get('APE_mean_m'),'.2f')}m"
                  f"  R@5m={_vf(_m.get('R@5m'),'.1f')}%"
                  f"  R@10m={_vf(_m.get('R@10m'),'.1f')}%"
                  f"{_aoe_s}{_loc_s}")
        label   = _model_label(model, mode, **_extra)
        out_dir = Path(base) / out_dir_name
        out_dir.mkdir(parents=True, exist_ok=True)
        if SAVE_TRAJECTORY:
            _save_traj_json(label, result, out_dir)
        _plot_single_model_folium(result, dataset, base, out_dir / f"{label}_map.html")

    # Resolve multi-model mode and filter.
    # MODEL can be: a single string, "all", "Spotter_all", or a list e.g. ["Spotter", "OSMLoc"].
    _is_multi = MODEL in ("all", "Spotter_all") or isinstance(MODEL, list)
    if MODEL == "Spotter_all":
        _model_filter = [lbl for lbl, mdl, _, _, _ in _ALL_SCHEDULE
                         if mdl == "Spotter"]
    elif isinstance(MODEL, list):
        _model_filter = MODEL          # _keep() checks membership
    else:
        _model_filter = None

    if DATASET == "Mapillary":
        _base = Path(f"../data/Mapillary/{CITY}")
        if _is_multi:
            _run_all("Mapillary", _base, prior_noise_m=PRIOR_NOISE_M,
                     num_frames=NUM_FRAMES, model_filter=_model_filter)
        else:
            _r = _run("Mapillary", _base, _resolved_model, _resolved_mode,
                      prior_noise_m=PRIOR_NOISE_M, **_extra)
            _maybe_save(_r, _base, _resolved_model, _resolved_mode, dataset="Mapillary")

    elif DATASET == "MGL":
        _base = Path(f"../data/MGL/{LOC}")
        if _is_multi:
            _run_all("MGL", _base, prior_noise_m=PRIOR_NOISE_M,
                     seq_id=SEQUENCE, num_frames=NUM_FRAMES, model_filter=_model_filter)
        else:
            _r = _run("MGL", _base, _resolved_model, _resolved_mode,
                      prior_noise_m=PRIOR_NOISE_M, seq_id=SEQUENCE, **_extra)
            _maybe_save(_r, _base, _resolved_model, _resolved_mode, dataset="MGL")

    elif DATASET == "ORC":
        from datasets.orc import ORC_ROOT, DEFAULT_CAMERA as _DEF_CAM
        camera  = CAMERA or _DEF_CAM
        seq_dir = ORC_ROOT / SEQ
        noise   = median_gps_noise_orc(seq_dir, camera)
        print(f"Sequence '{SEQ}'  camera={camera}  GPS noise={noise:.1f} m")
        if _is_multi:
            _run_all("ORC", seq_dir, prior_noise_m=noise,
                     camera=camera, num_frames=NUM_FRAMES, model_filter=_model_filter)
        else:
            _r = _run("ORC", seq_dir, _resolved_model, _resolved_mode,
                      prior_noise_m=noise, camera=camera, **_extra)
            _maybe_save(_r, seq_dir, _resolved_model, _resolved_mode, dataset="ORC")

    elif DATASET == "ZED":
        _zed_root = Path("../data/zed")
        if ZED_SEQ == "all":
            import json as _json
            _seq2zone = _json.loads((_zed_root / "seq2zone.json").read_text())
            _zed_seqs = list(_seq2zone.keys())
        elif isinstance(ZED_SEQ, list):
            _zed_seqs = ZED_SEQ
        else:
            _zed_seqs = [ZED_SEQ]

        for _seq in _zed_seqs:
            _base    = _zed_root / _seq
            _entries = load_sequence_zed(_base, camera=ZED_CAMERA, verbose=False)
            _real_noise = float(np.median([e["gps_accuracy_m"] for e in _entries]))

            for _noise_m, _subdir in NOISE_ABLATION_LEVELS:
                _prior = float(np.sqrt(_real_noise**2 + _noise_m**2)) if _noise_m > 0.0 else _real_noise
                print(f"\nZED sequence '{_seq}'  camera={ZED_CAMERA}  "
                      f"GPS noise={_real_noise:.1f} m  injected={_noise_m:.1f} m  "
                      f"combined prior={_prior:.1f} m  → {_subdir}")
                if _is_multi:
                    _run_all("ZED", _base, prior_noise_m=_prior,
                             camera=ZED_CAMERA, num_frames=NUM_FRAMES, model_filter=_model_filter,
                             out_dir_name=_subdir, noise_m=_noise_m)
                else:
                    _r = _run("ZED", _base, _resolved_model, _resolved_mode,
                              prior_noise_m=_prior, camera=ZED_CAMERA,
                              noise_m=_noise_m, **_extra)
                    _maybe_save(_r, _base, _resolved_model, _resolved_mode, dataset="ZED",
                                out_dir_name=_subdir)

    else:
        raise ValueError(f"Unknown DATASET '{DATASET}'. "
                         "Choose: Mapillary | MGL | ORC | ZED")
