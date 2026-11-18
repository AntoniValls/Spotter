"""
OSMLoc localization on MGL, ORC, and Mapillary (Spotter-format) datasets.

Standalone usage
----------------
MGL (all configured scenes):
    cd features && python models/osmloc.py --dataset mgl

ORC (prepare then evaluate):
    cd features && python models/osmloc.py --dataset orc --prepare
    cd features && python models/osmloc.py --dataset orc

Mapillary (prepare then evaluate):
    cd features && python models/osmloc.py --dataset mapillary --prepare
    cd features && python models/osmloc.py --dataset mapillary

Requirements
------------
Download osmloc_small.ckpt from Google Drive and place it at:
  modules/OSMLoc/checkpoints/osmloc_small.ckpt
  https://drive.google.com/drive/folders/142HxByjjPwY9Cbwyj6kEiut_sHxs9GSD
"""

# ══════════════════════════════════════════════════════════════════════════════
#  CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

CHECKPOINT     = "modules/OSMLoc/checkpoints/osmloc_small.ckpt"
NUM_ROTATIONS  = 256    # paper default; reduce (e.g. 64) for faster testing
NUM_SAMPLES    = None   # None = all; int for quick test

# ── ORC defaults ──────────────────────────────────────────────────────────────
ORC_SEQ          = "2014-06-23-15-46-19"
ORC_CAMERA       = "stereo_left_01"
ORC_SKIP_FRAMES  = 16     # subsample factor (16 fps → 1 fps)
ORC_MAX_INIT_ERR = 30     # GPS search-window radius in metres

# ── Mapillary defaults ─────────────────────────────────────────────────────────
MAP_CITY        = "Barcelona"
MAP_MAX_INIT_ERR = 32

# ── MGL defaults ──────────────────────────────────────────────────────────────
# avignon is excluded: images/ uses coordinate-based names (Spotter format)
# instead of Mapillary IDs.  All other 12 MGL cities work.
MGL_SCENES = [
    "berlin", "helsinki", "lemans", "milan", "montrouge",
    "nantes", "paris", "sanfrancisco_hayes", "sanfrancisco_soma",
    "toulouse", "vilnius",
]
MGL_MAX_INIT_ERR = 32

# ══════════════════════════════════════════════════════════════════════════════
#  PATH SETUP  (file lives at features/models/osmloc.py → repo root is parents[2])
# ══════════════════════════════════════════════════════════════════════════════

import os, sys, argparse, json, time
from pathlib import Path
from typing import Optional

_REPO_ROOT   = Path(__file__).resolve().parents[2]
_FEAT_ROOT   = _REPO_ROOT / "features"
_OSMLOC_PATH = _REPO_ROOT / "modules" / "OSMLoc"
_DATA_ROOT   = _REPO_ROOT / "data"

os.environ["OSMLOC_DATASETS_PATH"] = str(_DATA_ROOT)
for _p in [str(_OSMLOC_PATH), str(_REPO_ROOT), str(_FEAT_ROOT),
           str(_FEAT_ROOT / "datasets")]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch
import pytorch_lightning as pl
import torch.utils.data as torchdata
from omegaconf import OmegaConf

from maploc.osm.tiling import TileManager
from maploc.utils.geo import BoundaryBox, Projection
from maploc.data.dataset import MapLocDataset
from maploc.data.torch import collate, worker_init_fn


# ══════════════════════════════════════════════════════════════════════════════
#  ORC — Oxford RobotCar
# ══════════════════════════════════════════════════════════════════════════════

def _orc_camera(camera: str) -> dict:
    """Return an OSMLoc PINHOLE camera dict for the given ORC camera."""
    from orc import ORC_INTRINSICS, DEFAULT_CAMERA
    intr = ORC_INTRINSICS.get(camera, ORC_INTRINSICS[DEFAULT_CAMERA])
    return {
        "model": "PINHOLE",
        "width":  intr["width"],
        "height": intr["height"],
        "params": np.array([intr["fx"], intr["fy"], intr["cx"], intr["cy"]], np.float32),
    }


def _load_ins(seq_dir: Path, camera: str, skip: int = 1,
              only_good: bool = False, tol_us: int = 50_000):
    """
    Match camera images (16-digit µs filenames) to the nearest INS rows.
    INS runs at ~100 Hz, images at ~16 Hz — timestamps never align exactly.
    Returns a DataFrame with one row per image, subsampled by `skip`.
    """
    import pandas as pd
    from orc import _ins_path, _images_dir
    df = (pd.read_csv(_ins_path(seq_dir))
            .dropna(subset=["latitude", "longitude", "roll", "pitch", "yaw"])
            .sort_values("timestamp")
            .reset_index(drop=True))
    if only_good:
        df = df[df["ins_status"] == "INS_SOLUTION_GOOD"].reset_index(drop=True)

    img_dir = _images_dir(seq_dir, camera)
    img_ts  = np.array(
        sorted(int(p.stem) for p in img_dir.glob("*.png") if len(p.stem) == 16),
        dtype=np.int64,
    )[::skip]

    ins_ts    = df["timestamp"].values.astype(np.int64)
    idxs      = np.searchsorted(ins_ts, img_ts).clip(0, len(ins_ts) - 1)
    idxs_prev = np.maximum(idxs - 1, 0)
    closer    = np.abs(img_ts - ins_ts[idxs_prev]) < np.abs(img_ts - ins_ts[idxs])
    idxs      = np.where(closer, idxs_prev, idxs)

    valid  = np.abs(img_ts - ins_ts[idxs]) <= tol_us
    img_ts, idxs = img_ts[valid], idxs[valid]

    result = df.iloc[idxs].copy().reset_index(drop=True)
    result["timestamp"] = img_ts
    return result


def _ins_to_pose(row, projection: Projection):
    """
    Convert one INS row → (t_c2w, roll_pitch_yaw).
    ORC yaw is a compass heading (0=north, CW+); OSMLoc expects the same convention.
    Roll/pitch are negated to match KITTI convention.
    """
    t_c2w = projection.project(np.array([[row["latitude"], row["longitude"]]]))[0]
    roll_pitch_yaw = np.array([
        -np.degrees(row["roll"]),
        -np.degrees(row["pitch"]),
         np.degrees(row["yaw"]),
    ], np.float32)
    return t_c2w.astype(np.float32), roll_pitch_yaw


class ORCDataModule(pl.LightningDataModule):
    """OSMLoc DataModule for one Oxford RobotCar sequence."""

    _DUMMY_SCENE = "orc"
    _DUMMY_SEQ   = "orc_seq"

    default_cfg = {
        **MapLocDataset.default_cfg,
        "name": "orc",
        "seed": 0,
        "crop_size_meters":        64,
        "max_init_error":          ORC_MAX_INIT_ERR,
        "max_init_error_rotation": 180,
        "add_map_mask":            True,
        "mask_pad":                2,
        "target_focal_length":     256,
        "resize_image":            512,
        "pad_to_square":           True,
        "rectify_pitch":           True,
        "loading": {"val": {"batch_size": 1, "num_workers": 0}},
        "num_classes": {"areas": 7, "ways": 10, "nodes": 33},
        "pixel_per_meter": 2,
    }

    def __init__(self, seq_dir: Path, camera: str = ORC_CAMERA,
                 skip_frames: int = ORC_SKIP_FRAMES,
                 tile_manager: Optional[TileManager] = None,
                 cfg: Optional[dict] = None,
                 max_init_error: Optional[int] = None):
        super().__init__()
        base_cfg = dict(self.default_cfg)
        if max_init_error is not None:
            base_cfg["max_init_error"] = max_init_error
        self.cfg     = OmegaConf.merge(OmegaConf.create(base_cfg),
                                       OmegaConf.create(cfg or {}))
        self.seq_dir = seq_dir
        self.camera  = camera
        self.skip    = skip_frames
        self._tm     = tile_manager
        self.datasets = {}

    def prepare_data(self):
        if not (self.seq_dir / "tiles.pkl").exists():
            raise FileNotFoundError(
                f"tiles.pkl not found at {self.seq_dir / 'tiles.pkl'}. "
                "Run with --prepare first.")

    def setup(self, stage=None):
        from orc import _images_dir
        if self._tm is None:
            self._tm = TileManager.load(self.seq_dir / "tiles.pkl")

        df       = _load_ins(self.seq_dir, self.camera, skip=self.skip)
        img_dir  = _images_dir(self.seq_dir, self.camera)
        cam_dict = _orc_camera(self.camera)

        names, t_c2w_list, rpy_list = [], [], []
        for _, row in df.iterrows():
            t_c2w, rpy = _ins_to_pose(row, self._tm.projection)
            names.append((self._DUMMY_SCENE, self._DUMMY_SEQ, str(row["timestamp"])))
            t_c2w_list.append(t_c2w)
            rpy_list.append(rpy)

        data = {
            "t_c2w":          torch.from_numpy(np.stack(t_c2w_list)),
            "roll_pitch_yaw": torch.from_numpy(np.stack(rpy_list)),
            "camera_id":      np.zeros(len(names), dtype=int),
            "cameras": {self._DUMMY_SCENE: {self._DUMMY_SEQ: {0: cam_dict}}},
        }
        self.datasets["val"] = MapLocDataset(
            stage="test", cfg=self.cfg, names=names, data=data,
            image_dirs={self._DUMMY_SCENE: img_dir},
            tile_managers={self._DUMMY_SCENE: self._tm},
            image_ext=".png",
        )
        print(f"[ORCDataModule] {len(names)} frames ready "
              f"(seq={self.seq_dir.name}, camera={self.camera}, skip={self.skip})")

    def dataloader(self, split, shuffle=False, num_workers=None):
        cfg = self.cfg.loading["val"]
        return torchdata.DataLoader(
            self.datasets["val"],
            batch_size=cfg["batch_size"],
            num_workers=cfg["num_workers"] if num_workers is None else num_workers,
            shuffle=shuffle, collate_fn=collate, worker_init_fn=worker_init_fn,
        )

    def val_dataloader(self):
        return self.dataloader("val")


def _plot_orc_trajectory(seq_dir: Path, tile_manager,
                          gt_xy: np.ndarray, pred_xy: np.ndarray) -> None:
    import matplotlib.pyplot as plt
    import tilemapbase

    proj    = tile_manager.projection
    gt_ll   = proj.unproject(gt_xy)
    pred_ll = proj.unproject(pred_xy)

    tilemapbase.init(create=True)
    tiles  = tilemapbase.tiles.build_OSM()
    pad    = 0.0008
    extent = tilemapbase.Extent.from_lonlat(
        gt_ll[:, 1].min() - pad, gt_ll[:, 1].max() + pad,
        gt_ll[:, 0].min() - pad, gt_ll[:, 0].max() + pad,
    )

    fig, ax = plt.subplots(figsize=(10, 8))
    tilemapbase.Plotter(extent, tiles, width=800).plot(ax, tiles)

    def _proj(ll):
        return np.array([tilemapbase.project(lon, lat) for lat, lon in ll])

    gt_t, pred_t = _proj(gt_ll), _proj(pred_ll)
    ax.plot(gt_t[:, 0],   gt_t[:, 1],   "b-", linewidth=1.5, label="GT (INS)")
    ax.plot(pred_t[:, 0], pred_t[:, 1], "r-", linewidth=1.5, label="OSMLoc")
    ax.legend(loc="upper right")
    ax.set_title(f"OSMLoc — ORC  |  {seq_dir.name}")
    ax.axis("off")

    out = seq_dir / "results" / "osmloc" / "osmloc_trajectory.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[OSMLoc-ORC] trajectory → {out}")


def prepare_orc(seq_dir: Path, camera: str = ORC_CAMERA,
                tile_margin: int = 512, ppm: int = 2,
                osm_path: Optional[Path] = None) -> Path:
    """Download OSM tiles for an ORC sequence and save tiles.pkl."""
    tiles_path = seq_dir / "tiles.pkl"
    if tiles_path.exists():
        print(f"[prepare] tiles.pkl already exists: {tiles_path}")
        return tiles_path

    print(f"[prepare] Reading INS for {seq_dir.name} …")
    df = _load_ins(seq_dir, camera, skip=1)
    if df.empty:
        raise RuntimeError(f"No INS data with matching images in {seq_dir}")

    all_latlon = df[["latitude", "longitude"]].values
    print(f"[prepare] {len(all_latlon)} rows — "
          f"lat [{all_latlon[:,0].min():.5f}, {all_latlon[:,0].max():.5f}]  "
          f"lon [{all_latlon[:,1].min():.5f}, {all_latlon[:,1].max():.5f}]")

    projection  = Projection.from_points(all_latlon)
    all_xy      = projection.project(all_latlon)
    bbox_map    = BoundaryBox(all_xy.min(0), all_xy.max(0)) + tile_margin
    print("[prepare] Downloading OSM data …")
    tile_manager = TileManager.from_bbox(projection, bbox_map, ppm, path=osm_path)
    tile_manager.save(tiles_path)
    print(f"[prepare] Saved → {tiles_path}")
    return tiles_path


def evaluate_orc(seq_dir: Path, checkpoint: Path,
                 camera: str = ORC_CAMERA,
                 skip_frames: int = ORC_SKIP_FRAMES,
                 num_rotations: int = NUM_ROTATIONS,
                 num_samples: Optional[int] = None,
                 max_init_error: int = ORC_MAX_INIT_ERR,
                 mode: Optional[str] = None,
                 brute_crop_cap: Optional[int] = None):
    """Run OSMLoc on one ORC sequence and return metrics.

    mode=None / "single": per-frame GPS prior from INS, no sequential propagation.
    mode="gps_on":  GPS position from INS (GT), orientation from previous prediction.
    mode="gps_off": both position and orientation from previous prediction.
    mode="brute":   fixed route-centre prior, large search window, no propagation.
    """
    from maploc.evaluation.run import evaluate as _eval

    if not (seq_dir / "tiles.pkl").exists():
        raise FileNotFoundError(
            f"tiles.pkl not found. Run:  python models/osmloc.py --dataset orc --prepare")

    cfg = OmegaConf.from_dotlist([
        f"model.num_rotations={num_rotations}",
        "model.image_encoder.val=True",
    ])
    dm = ORCDataModule(seq_dir, camera=camera, skip_frames=skip_frames,
                       max_init_error=max_init_error)
    dm.setup()

    # Brute mode: override every frame's prior to the route centre and widen
    # the search window to cover the full route extent.
    if mode == "brute":
        t = dm.datasets["val"].data["t_c2w"]          # (N, 2) canvas XY
        center = t.float().mean(0)
        route_radius = float((t.float() - center).norm(dim=1).max().item())
        brute_init_error = max(max_init_error, int(route_radius) + 1)
        brute_init_error = ((brute_init_error + 3) // 4) * 4  # align for U-Net
        brute_crop = ((brute_init_error * 2 + 3) // 4) * 4
        if brute_crop_cap:
            brute_crop = min(brute_crop, ((brute_crop_cap + 3) // 4) * 4)
        dm.datasets["val"].data["t_c2w"] = center.unsqueeze(0).expand_as(t).clone()
        dm.cfg.max_init_error   = brute_init_error
        dm.cfg.crop_size_meters = brute_crop
        print(f"[OSMLoc brute] route radius {route_radius:.0f} m  "
              f"→ max_init_error={brute_init_error} m  crop={brute_crop} m")

    # Prevent _eval from calling setup() again (which would undo our overrides).
    dm.setup = lambda stage=None: None  # type: ignore[method-assign]

    # For propagation modes the callback must update t_c2w[i+1] before it is
    # fetched.  _eval uses shuffle=True and num_workers=1 by default which
    # breaks ordering; force sequential, single-threaded loading here.
    if mode in ("gps_on", "gps_off"):
        _orig_dl = dm.dataloader
        dm.dataloader = lambda split, shuffle=False, num_workers=None: \
            _orig_dl(split, shuffle=False, num_workers=0)

    frames = []

    def _collect(_i, _model, pred, batch, _results):
        canvas = batch["canvas"]
        if isinstance(canvas, list):
            canvas = canvas[0]
        uv_gt   = batch["uv"]
        uv_pred = pred["uv_max"]
        if isinstance(uv_gt,   torch.Tensor): uv_gt   = uv_gt.cpu().numpy()
        if isinstance(uv_pred, torch.Tensor): uv_pred = uv_pred.cpu().numpy()
        idx = int(batch["index"]) if not isinstance(batch["index"], int) else batch["index"]
        xy_gt   = np.asarray(canvas.to_xy(uv_gt),   dtype=float).flatten()[:2]
        xy_pred = np.asarray(canvas.to_xy(uv_pred), dtype=float).flatten()[:2]
        frames.append((idx, xy_gt, xy_pred))

        if mode in ("gps_on", "gps_off") and "yaw_max" in pred:
            rpy = dm.datasets["val"].data.get("roll_pitch_yaw")
            if rpy is not None and _i + 1 < len(rpy):
                rpy[_i + 1, 2] = float(pred["yaw_max"].item())
                print(f"[OSMLoc {mode}] ORC frame {_i}: "
                      f"yaw {float(rpy[_i, 2]):.1f}° → "
                      f"writing {float(pred['yaw_max'].item()):.1f}° to [{_i+1}]")

        if mode == "gps_off":
            t = dm.datasets["val"].data.get("t_c2w")
            if t is not None and _i + 1 < len(t):
                t[_i + 1] = torch.tensor(xy_pred, dtype=t.dtype)
                print(f"[OSMLoc {mode}] ORC frame {_i}: "
                      f"pos → writing predicted xy to [{_i+1}]")

    thresholds = [1, 3, 5]
    metrics = _eval(
        checkpoint=str(checkpoint), cfg=cfg, dataset=dm, split="val",
        sequential=False, particle=False, ekf=False,
        output_dir=None, callback=_collect,
        experiment=None, num=num_samples,
    )
    for k in ["xy_max_error", "yaw_max_error"]:
        if k in metrics:
            rec = metrics[k].recall(thresholds).double().numpy().round(2).tolist()
            print(f"  {k}: {rec} at {thresholds} m/°")

    frames.sort(key=lambda x: x[0])
    if not frames:
        return {}

    _plot_orc_trajectory(
        seq_dir, dm._tm,
        np.array([f[1] for f in frames]),
        np.array([f[2] for f in frames]),
    )

    # Convert canvas XY → lat/lon and build a standard result_dict
    from utils import haversine_distance as _hav
    proj      = dm._tm.projection
    gt_ll_arr = proj.unproject(np.array([f[1] for f in frames]))    # (N, 2)
    pr_ll_arr = proj.unproject(np.array([f[2] for f in frames]))    # (N, 2)

    result_dict: dict = {}
    for i, (idx, _, _) in enumerate(frames):
        gt_lat, gt_lon   = float(gt_ll_arr[i, 0]), float(gt_ll_arr[i, 1])
        pred_lat, pred_lon = float(pr_ll_arr[i, 0]), float(pr_ll_arr[i, 1])
        result_dict[str(idx)] = {
            "lat":     pred_lat,
            "lon":     pred_lon,
            "gt_lat":  gt_lat,
            "gt_lon":  gt_lon,
            "error_d": _hav(pred_lat, pred_lon, gt_lat, gt_lon),
        }
    result_dict.update({
        "model":                "OSMLoc",
        "mode":                 mode or "single",
        "frames_attempted":     len(frames),
        "frames_localized":     len(frames),
        "segment_success_rate": 100.0,
        "fps":                  0.0,
    })
    return result_dict


# ══════════════════════════════════════════════════════════════════════════════
#  MAPILLARY — Spotter-format cities (Barcelona, London, …)
# ══════════════════════════════════════════════════════════════════════════════

def _load_mapillary_metadata(city_dir: Path) -> list:
    """Load perspective entries from metadata.json."""
    meta_path = city_dir / "metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"metadata.json not found in {city_dir}")
    with open(meta_path) as f:
        metadata = json.load(f)
    entries = [m for m in metadata if m.get("camera_type") == "perspective"]
    if not entries:
        raise RuntimeError(f"No perspective images in {city_dir}")
    return entries


def _mapillary_camera(entry: dict) -> dict:
    """Build an OSMLoc PINHOLE camera dict from a Mapillary metadata entry."""
    fl_norm = entry["camera_parameters"][0]
    w = entry["width"]
    h = entry.get("height", entry.get("heigh", 3072))  # metadata has typo "heigh"
    fl_px = fl_norm * max(w, h)
    return {
        "model": "PINHOLE",
        "width": w, "height": h,
        "params": np.array([fl_px, fl_px, w / 2.0, h / 2.0], dtype=np.float32),
    }


def _mapillary_pose(entry: dict, projection: Projection):
    """Return (t_c2w, roll_pitch_yaw) from a Mapillary metadata entry."""
    t_c2w = projection.project(
        np.array([[entry["latitude"], entry["longitude"]]])
    )[0].astype(np.float32)
    # compass_angle: 0=north, CW+  — same convention as OSMLoc yaw.
    # No roll/pitch available; assume level camera.
    roll_pitch_yaw = np.array([0.0, 0.0, entry["compass_angle"]], np.float32)
    return t_c2w, roll_pitch_yaw


class MapillarySpotterDataModule(pl.LightningDataModule):
    """OSMLoc DataModule for our Mapillary (Spotter-format) city data."""

    _DUMMY_SCENE = "mapillary"
    _DUMMY_SEQ   = "mapillary_seq"

    default_cfg = {
        **MapLocDataset.default_cfg,
        "name": "mapillary",
        "seed": 0,
        "crop_size_meters":        64,
        "max_init_error":          MAP_MAX_INIT_ERR,
        "max_init_error_rotation": 180,
        "add_map_mask":            True,
        "mask_pad":                2,
        "target_focal_length":     256,
        "resize_image":            512,
        "pad_to_square":           True,
        "rectify_pitch":           True,
        "loading": {"val": {"batch_size": 1, "num_workers": 0}},
        "num_classes": {"areas": 7, "ways": 10, "nodes": 33},
        "pixel_per_meter": 2,
    }

    def __init__(self, city_dir: Path,
                 max_init_error: int = MAP_MAX_INIT_ERR,
                 tile_manager: Optional[TileManager] = None,
                 cfg: Optional[dict] = None):
        super().__init__()
        merged = OmegaConf.merge(OmegaConf.create(self.default_cfg),
                                 OmegaConf.create(cfg or {}))
        if max_init_error != MAP_MAX_INIT_ERR:
            merged = OmegaConf.merge(merged, {"max_init_error": max_init_error})
        self.cfg      = merged
        self.city_dir = city_dir
        self._tm      = tile_manager
        self.datasets = {}

    def prepare_data(self):
        if not (self.city_dir / "tiles.pkl").exists():
            raise FileNotFoundError(
                f"tiles.pkl not found at {self.city_dir / 'tiles.pkl'}. "
                "Run with --prepare first.")

    def setup(self, stage=None):
        if self._tm is None:
            self._tm = TileManager.load(self.city_dir / "tiles.pkl")

        entries = _load_mapillary_metadata(self.city_dir)
        img_dir = self.city_dir / "mapillary_images"
        if not img_dir.exists():
            img_dir = self.city_dir / "images"

        names, t_c2w_list, rpy_list, cam_ids = [], [], [], []
        cam_dict_map = {}

        for entry in entries:
            fname = entry["filename"]
            if not (img_dir / fname).exists():
                continue
            t_c2w, rpy = _mapillary_pose(entry, self._tm.projection)
            cam_key    = entry.get("image_id", fname)
            names.append((self._DUMMY_SCENE, self._DUMMY_SEQ, Path(fname).stem))
            t_c2w_list.append(t_c2w)
            rpy_list.append(rpy)
            cam_ids.append(cam_key)
            cam_dict_map[cam_key] = _mapillary_camera(entry)

        if not names:
            raise RuntimeError(
                f"No valid images found in {img_dir}. "
                "Check mapillary_images/ exists and metadata filenames match.")

        key_to_int = {k: i for i, k in enumerate(cam_dict_map)}
        data = {
            "t_c2w":          torch.from_numpy(np.stack(t_c2w_list)),
            "roll_pitch_yaw": torch.from_numpy(np.stack(rpy_list)),
            "camera_id":      np.array([key_to_int[k] for k in cam_ids], dtype=int),
            "cameras": {
                self._DUMMY_SCENE: {
                    self._DUMMY_SEQ: {key_to_int[k]: v for k, v in cam_dict_map.items()}
                }
            },
        }
        self.datasets["val"] = MapLocDataset(
            stage="test", cfg=self.cfg, names=names, data=data,
            image_dirs={self._DUMMY_SCENE: img_dir},
            tile_managers={self._DUMMY_SCENE: self._tm},
            image_ext=".jpg",
        )
        print(f"[MapillarySpotterDataModule] {len(names)} frames ready "
              f"(city={self.city_dir.name})")

    def dataloader(self, split, shuffle=False, num_workers=None):
        cfg = self.cfg.loading["val"]
        return torchdata.DataLoader(
            self.datasets["val"],
            batch_size=cfg["batch_size"],
            num_workers=cfg["num_workers"] if num_workers is None else num_workers,
            shuffle=shuffle, collate_fn=collate, worker_init_fn=worker_init_fn,
        )

    def val_dataloader(self):
        return self.dataloader("val")


def prepare_mapillary(city_dir: Path, tile_margin: int = 512, ppm: int = 2,
                      osm_path: Optional[Path] = None) -> Path:
    """Download OSM tiles for a Mapillary city and save tiles.pkl."""
    tiles_path = city_dir / "tiles.pkl"
    if tiles_path.exists():
        print(f"[prepare] tiles.pkl already exists: {tiles_path}")
        return tiles_path

    print(f"[prepare] Reading metadata for {city_dir.name} …")
    entries    = _load_mapillary_metadata(city_dir)
    all_latlon = np.array([[e["latitude"], e["longitude"]] for e in entries])
    print(f"[prepare] {len(all_latlon)} images — "
          f"lat [{all_latlon[:,0].min():.5f}, {all_latlon[:,0].max():.5f}]  "
          f"lon [{all_latlon[:,1].min():.5f}, {all_latlon[:,1].max():.5f}]")

    projection   = Projection.from_points(all_latlon)
    all_xy       = projection.project(all_latlon)
    bbox_map     = BoundaryBox(all_xy.min(0), all_xy.max(0)) + tile_margin
    print("[prepare] Downloading OSM data …")
    tile_manager = TileManager.from_bbox(projection, bbox_map, ppm, path=osm_path)
    tile_manager.save(tiles_path)
    print(f"[prepare] Saved → {tiles_path}")
    return tiles_path


def evaluate_mapillary(city_dir: Path, checkpoint: Path,
                       num_rotations: int = NUM_ROTATIONS,
                       max_init_error: int = MAP_MAX_INIT_ERR,
                       num_samples: Optional[int] = None,
                       mode: Optional[str] = None,
                       brute_crop_cap: Optional[int] = None):
    """Run OSMLoc on a Mapillary city and return metrics.

    mode=None / "single": per-frame GPS prior from metadata, no propagation.
    mode="gps_on":  GPS position from metadata (GT), orientation from previous prediction.
    mode="gps_off": both position and orientation from previous prediction.
    mode="brute":   fixed city-centre prior, large search window, no propagation.
    """
    from maploc.evaluation.run import evaluate as _eval

    if not (city_dir / "tiles.pkl").exists():
        raise FileNotFoundError(
            "tiles.pkl not found. Run:  python models/osmloc.py --dataset mapillary --prepare")

    cfg = OmegaConf.from_dotlist([
        f"model.num_rotations={num_rotations}",
        "model.image_encoder.val=True",
    ])
    dm = MapillarySpotterDataModule(city_dir, max_init_error=max_init_error)
    dm.setup()

    if mode == "brute":
        t = dm.datasets["val"].data["t_c2w"]
        center = t.float().mean(0)
        route_radius = float((t.float() - center).norm(dim=1).max().item())
        brute_init_error = max(max_init_error, int(route_radius) + 1)
        brute_init_error = ((brute_init_error + 3) // 4) * 4
        brute_crop = ((brute_init_error * 2 + 3) // 4) * 4
        if brute_crop_cap:
            brute_crop = min(brute_crop, ((brute_crop_cap + 3) // 4) * 4)
        dm.datasets["val"].data["t_c2w"] = center.unsqueeze(0).expand_as(t).clone()
        dm.cfg.max_init_error   = brute_init_error
        dm.cfg.crop_size_meters = brute_crop
        print(f"[OSMLoc brute] Mapillary {city_dir.name}: route radius {route_radius:.0f} m  "
              f"→ max_init_error={brute_init_error} m  crop={brute_crop} m")

    dm.setup = lambda stage=None: None  # type: ignore[method-assign]

    if mode in ("gps_on", "gps_off"):
        _orig_dl = dm.dataloader
        dm.dataloader = lambda split, shuffle=False, num_workers=None: \
            _orig_dl(split, shuffle=False, num_workers=0)

    frames = []

    def _collect_map(_i, _model, pred, batch, _results):
        canvas = batch["canvas"]
        if isinstance(canvas, list):
            canvas = canvas[0]
        uv_gt   = batch["uv"]
        uv_pred = pred["uv_max"]
        if isinstance(uv_gt,   torch.Tensor): uv_gt   = uv_gt.cpu().numpy()
        if isinstance(uv_pred, torch.Tensor): uv_pred = uv_pred.cpu().numpy()
        idx = int(batch["index"]) if not isinstance(batch["index"], int) else batch["index"]
        xy_gt   = np.asarray(canvas.to_xy(uv_gt),   dtype=float).flatten()[:2]
        xy_pred = np.asarray(canvas.to_xy(uv_pred), dtype=float).flatten()[:2]
        frames.append((idx, xy_gt, xy_pred))

        if mode in ("gps_on", "gps_off") and "yaw_max" in pred:
            rpy = dm.datasets["val"].data.get("roll_pitch_yaw")
            if rpy is not None and _i + 1 < len(rpy):
                rpy[_i + 1, 2] = float(pred["yaw_max"].item())
                print(f"[OSMLoc {mode}] Mapillary frame {_i}: "
                      f"yaw {float(rpy[_i, 2]):.1f}° → "
                      f"writing {float(pred['yaw_max'].item()):.1f}° to [{_i+1}]")

        if mode == "gps_off":
            t = dm.datasets["val"].data.get("t_c2w")
            if t is not None and _i + 1 < len(t):
                t[_i + 1] = torch.tensor(xy_pred, dtype=t.dtype)
                print(f"[OSMLoc {mode}] Mapillary frame {_i}: "
                      f"pos → writing predicted xy to [{_i+1}]")

    thresholds = [1, 3, 5]
    metrics = _eval(
        checkpoint=str(checkpoint), cfg=cfg, dataset=dm, split="val",
        sequential=False, particle=False, ekf=False,
        output_dir=None, experiment=None, callback=_collect_map, num=num_samples,
    )
    for k in ["xy_max_error", "yaw_max_error"]:
        if k in metrics:
            rec = metrics[k].recall(thresholds).double().numpy().round(2).tolist()
            print(f"  {k}: {rec} at {thresholds} m/°")

    if not frames:
        return {}

    from utils import haversine_distance as _hav
    proj      = dm._tm.projection
    gt_ll_arr = proj.unproject(np.array([f[1] for f in frames]))
    pr_ll_arr = proj.unproject(np.array([f[2] for f in frames]))

    result_dict: dict = {}
    for i, (idx, _, _) in enumerate(frames):
        gt_lat, gt_lon     = float(gt_ll_arr[i, 0]), float(gt_ll_arr[i, 1])
        pred_lat, pred_lon = float(pr_ll_arr[i, 0]), float(pr_ll_arr[i, 1])
        result_dict[str(idx)] = {
            "lat":     pred_lat,
            "lon":     pred_lon,
            "gt_lat":  gt_lat,
            "gt_lon":  gt_lon,
            "error_d": _hav(pred_lat, pred_lon, gt_lat, gt_lon),
        }
    result_dict.update({
        "model":                "OSMLoc",
        "mode":                 mode or "single",
        "frames_attempted":     len(frames),
        "frames_localized":     len(frames),
        "segment_success_rate": 100.0,
        "fps":                  0.0,
    })
    return result_dict


# ══════════════════════════════════════════════════════════════════════════════
#  ZED — custom ZED camera sequences
# ══════════════════════════════════════════════════════════════════════════════

class ZEDDataModule(pl.LightningDataModule):
    """OSMLoc DataModule for a ZED camera sequence read from data.csv."""

    _DUMMY_SCENE = "zed"
    _DUMMY_SEQ   = "zed_seq"

    default_cfg = {
        **MapLocDataset.default_cfg,
        "name": "zed",
        "seed": 0,
        "crop_size_meters":        64,
        "max_init_error":          32,
        "max_init_error_rotation": 180,
        "add_map_mask":            True,
        "mask_pad":                2,
        "target_focal_length":     256,
        "resize_image":            512,
        "pad_to_square":           True,
        "rectify_pitch":           True,
        "loading": {"val": {"batch_size": 1, "num_workers": 0}},
        "num_classes": {"areas": 7, "ways": 10, "nodes": 33},
        "pixel_per_meter": 2,
    }

    def __init__(self, seq_dir: Path,
                 tile_manager: Optional[TileManager] = None,
                 cfg: Optional[dict] = None,
                 max_init_error: Optional[int] = None):
        super().__init__()
        base_cfg = dict(self.default_cfg)
        if max_init_error is not None:
            base_cfg["max_init_error"] = max_init_error
        self.cfg     = OmegaConf.merge(OmegaConf.create(base_cfg),
                                       OmegaConf.create(cfg or {}))
        self.seq_dir = Path(seq_dir)
        self._tm     = tile_manager
        self.datasets = {}

    def prepare_data(self):
        if not (self.seq_dir / "tiles.pkl").exists():
            raise FileNotFoundError(
                f"tiles.pkl not found at {self.seq_dir / 'tiles.pkl'}. "
                "Run prepare_zed() first.")

    def setup(self, stage=None):
        import csv as _csv
        import math as _math
        import configparser as _cp

        if self._tm is None:
            self._tm = TileManager.load(self.seq_dir / "tiles.pkl")

        # Camera intrinsics
        intr = None
        for cfg_p in [self.seq_dir / "SN16094143.conf",
                      _REPO_ROOT / "config" / "SN16094143.conf"]:
            if cfg_p.exists():
                p = _cp.ConfigParser(); p.optionxform = str; p.read(str(cfg_p))
                s = p["LEFT_CAM_HD"]
                intr = {"fx": float(s["fx"]), "fy": float(s["fy"]),
                        "cx": float(s["cx"]), "cy": float(s["cy"])}
                break
        if intr is None:
            raise FileNotFoundError("SN16094143.conf not found for ZED sequence")

        cam_dict = {
            "model":  "PINHOLE",
            "width":  1280, "height": 720,
            "params": np.array([intr["fx"], intr["fy"],
                                intr["cx"], intr["cy"]], np.float32),
        }

        img_dir  = self.seq_dir / "frames" / "left"
        if not img_dir.exists():
            img_dir = self.seq_dir / "images" / "left"
        csv_path = self.seq_dir / "data.csv"

        names, t_c2w_list, rpy_list = [], [], []
        with open(csv_path) as f:
            for row in _csv.DictReader(f):
                try:
                    lat = float(row["gps_lat"])
                    lon = float(row["gps_lon"])
                except (ValueError, KeyError):
                    continue
                if not (_math.isfinite(lat) and _math.isfinite(lon)):
                    continue
                fid = int(row["frame_id"])
                img_path = img_dir / f"{fid:06d}.png"
                if not img_path.exists():
                    continue
                t_c2w = self._tm.projection.project(
                    np.array([[lat, lon]]))[0].astype(np.float32)
                names.append((self._DUMMY_SCENE, self._DUMMY_SEQ, f"{fid:06d}"))
                t_c2w_list.append(t_c2w)
                rpy_list.append(np.array([0.0, 0.0, 0.0], np.float32))

        # Derive heading from bearing between consecutive XY positions
        for i in range(len(t_c2w_list) - 1):
            dx = float(t_c2w_list[i + 1][0] - t_c2w_list[i][0])
            dy = float(t_c2w_list[i + 1][1] - t_c2w_list[i][1])
            if abs(dx) + abs(dy) > 0.1:
                heading = (_math.degrees(_math.atan2(dx, dy)) + 360) % 360
                rpy_list[i][2] = heading
        if len(rpy_list) >= 2 and rpy_list[-1][2] == 0.0:
            rpy_list[-1][2] = rpy_list[-2][2]

        data = {
            "t_c2w":          torch.from_numpy(np.stack(t_c2w_list)),
            "roll_pitch_yaw": torch.from_numpy(np.stack(rpy_list)),
            "camera_id":      np.zeros(len(names), dtype=int),
            "cameras": {self._DUMMY_SCENE: {self._DUMMY_SEQ: {0: cam_dict}}},
        }
        self.datasets["val"] = MapLocDataset(
            stage="test", cfg=self.cfg, names=names, data=data,
            image_dirs={self._DUMMY_SCENE: img_dir},
            tile_managers={self._DUMMY_SCENE: self._tm},
            image_ext=".png",
        )
        print(f"[ZEDDataModule] {len(names)} frames ready (seq={self.seq_dir.name})")

    def dataloader(self, split, shuffle=False, num_workers=None):
        cfg = self.cfg.loading["val"]
        return torchdata.DataLoader(
            self.datasets["val"],
            batch_size=cfg["batch_size"],
            num_workers=cfg["num_workers"] if num_workers is None else num_workers,
            shuffle=shuffle, collate_fn=collate, worker_init_fn=worker_init_fn,
        )

    def val_dataloader(self):
        return self.dataloader("val")


def prepare_zed(seq_dir: Path, tile_margin: int = 512, ppm: int = 2,
                osm_path: Optional[Path] = None,
                gsv_dir: Optional[Path] = None) -> Path:
    """Download OSM tiles for a ZED sequence and save tiles.pkl."""
    import csv as _csv
    import math as _math

    seq_dir    = Path(seq_dir)
    tiles_path = seq_dir / "tiles.pkl"
    if tiles_path.exists():
        print(f"[prepare] tiles.pkl already exists: {tiles_path}")
        return tiles_path

    latlon = []
    with open(seq_dir / "data.csv") as f:
        for row in _csv.DictReader(f):
            try:
                lat = float(row["gps_lat"]); lon = float(row["gps_lon"])
            except (ValueError, KeyError):
                continue
            if _math.isfinite(lat) and _math.isfinite(lon):
                latlon.append([lat, lon])

    if not latlon:
        raise RuntimeError(f"No valid GPS data in {seq_dir}/data.csv")

    all_latlon  = np.array(latlon)
    print(f"[prepare] {len(all_latlon)} rows — "
          f"lat [{all_latlon[:,0].min():.5f}, {all_latlon[:,0].max():.5f}]  "
          f"lon [{all_latlon[:,1].min():.5f}, {all_latlon[:,1].max():.5f}]")
    projection  = Projection.from_points(all_latlon)
    all_xy      = projection.project(all_latlon)
    bbox_map    = BoundaryBox(all_xy.min(0), all_xy.max(0)) + tile_margin
    print("[prepare] Downloading OSM data …")
    tile_manager = TileManager.from_bbox(projection, bbox_map, ppm, path=osm_path)
    tile_manager.save(tiles_path)
    print(f"[prepare] Saved → {tiles_path}")
    return tiles_path


def evaluate_zed(seq_dir: Path, checkpoint: Path,
                 num_rotations: int = NUM_ROTATIONS,
                 num_samples: Optional[int] = None,
                 max_init_error: int = 32,
                 mode: Optional[str] = None,
                 gsv_dir: Optional[Path] = None,
                 brute_crop_cap: Optional[int] = None,
                 gps_noise_m: float = 0.0) -> dict:
    """Run OSMLoc on a ZED camera sequence and return a result_dict.

    mode=None / "single": per-frame GPS prior, no propagation.
    mode="gps_on":  GPS position from data.csv (GT), orientation propagated.
    mode="gps_off": both position and orientation from previous prediction.
    mode="brute":   fixed route-centre prior, large search window.
    """
    from maploc.evaluation.run import evaluate as _eval

    seq_dir = Path(seq_dir)
    if not (seq_dir / "tiles.pkl").exists():
        raise FileNotFoundError(
            f"tiles.pkl not found. Run:  prepare_zed('{seq_dir}')")

    cfg = OmegaConf.from_dotlist([
        f"model.num_rotations={num_rotations}",
        "model.image_encoder.val=True",
    ])
    dm = ZEDDataModule(seq_dir, max_init_error=max_init_error)
    dm.setup()

    if gps_noise_m > 0.0 and mode != "brute":
        _t = dm.datasets["val"].data["t_c2w"].float()   # (N, 2) canvas XY metres
        _seed = int(seq_dir.name) if seq_dir.name.isdigit() else 0
        _rng  = np.random.default_rng(_seed)
        _noise_xy = torch.from_numpy(
            _rng.normal(0, gps_noise_m, _t.shape).astype(np.float32)
        )
        dm.datasets["val"].data["t_c2w"] = (_t + _noise_xy).to(dm.datasets["val"].data["t_c2w"].dtype)
        print(f"[OSMLoc] Injected {gps_noise_m:.1f} m GPS noise into t_c2w priors")

    if mode == "brute":
        t = dm.datasets["val"].data["t_c2w"]
        center = t.float().mean(0)
        route_radius = float((t.float() - center).norm(dim=1).max().item())
        brute_init_error = max(max_init_error, int(route_radius) + 1)
        brute_init_error = ((brute_init_error + 3) // 4) * 4
        brute_crop = ((brute_init_error * 2 + 3) // 4) * 4
        if brute_crop_cap:
            brute_crop = min(brute_crop, ((brute_crop_cap + 3) // 4) * 4)
        dm.datasets["val"].data["t_c2w"] = center.unsqueeze(0).expand_as(t).clone()
        dm.cfg.max_init_error   = brute_init_error
        dm.cfg.crop_size_meters = brute_crop
        print(f"[OSMLoc brute] ZED {seq_dir.name}: route radius {route_radius:.0f} m  "
              f"→ max_init_error={brute_init_error} m  crop={brute_crop} m")

    dm.setup = lambda stage=None: None  # type: ignore[method-assign]

    if mode in ("gps_on", "gps_off"):
        _orig_dl = dm.dataloader
        dm.dataloader = lambda split, shuffle=False, num_workers=None: \
            _orig_dl(split, shuffle=False, num_workers=0)

    frames = []

    def _collect(_i, _model, pred, batch, _results):
        canvas = batch["canvas"]
        if isinstance(canvas, list):
            canvas = canvas[0]
        uv_gt   = batch["uv"]
        uv_pred = pred["uv_max"]
        if isinstance(uv_gt,   torch.Tensor): uv_gt   = uv_gt.cpu().numpy()
        if isinstance(uv_pred, torch.Tensor): uv_pred = uv_pred.cpu().numpy()
        idx     = int(batch["index"]) if not isinstance(batch["index"], int) else batch["index"]
        xy_gt   = np.asarray(canvas.to_xy(uv_gt),   dtype=float).flatten()[:2]
        xy_pred = np.asarray(canvas.to_xy(uv_pred), dtype=float).flatten()[:2]
        yaw_pred = float(pred["yaw_max"].item()) if "yaw_max" in pred else None
        frames.append((idx, xy_gt, xy_pred, yaw_pred))

        if mode in ("gps_on", "gps_off") and "yaw_max" in pred:
            rpy = dm.datasets["val"].data.get("roll_pitch_yaw")
            if rpy is not None and _i + 1 < len(rpy):
                rpy[_i + 1, 2] = float(pred["yaw_max"].item())

        if mode == "gps_off":
            t = dm.datasets["val"].data.get("t_c2w")
            if t is not None and _i + 1 < len(t):
                t[_i + 1] = torch.tensor(xy_pred, dtype=t.dtype)

    thresholds = [1, 3, 5]
    _t0 = time.time()
    metrics = _eval(
        checkpoint=str(checkpoint), cfg=cfg, dataset=dm, split="val",
        sequential=False, particle=False, ekf=False,
        output_dir=None, callback=_collect,
        experiment=None, num=num_samples,
    )
    _elapsed = time.time() - _t0
    for k in ["xy_max_error", "yaw_max_error"]:
        if k in metrics:
            rec = metrics[k].recall(thresholds).double().numpy().round(2).tolist()
            print(f"  {k}: {rec} at {thresholds} m/°")

    if not frames:
        return {}

    from utils import haversine_distance as _hav, interpolate_gt_zed
    proj      = dm._tm.projection
    gt_ll_arr = proj.unproject(np.array([f[1] for f in frames]))
    pr_ll_arr = proj.unproject(np.array([f[2] for f in frames]))

    # Replace GPS-derived GT positions with GT.txt interpolated positions
    raw_gt_lats = [float(gt_ll_arr[i, 0]) for i in range(len(frames))]
    raw_gt_lons = [float(gt_ll_arr[i, 1]) for i in range(len(frames))]
    gt_interp = interpolate_gt_zed(seq_dir, raw_gt_lats, raw_gt_lons)

    result_dict: dict = {}
    for i, (idx, _, _, yaw_pred) in enumerate(frames):
        gt_lat, gt_lon     = gt_interp[i]
        pred_lat, pred_lon = float(pr_ll_arr[i, 0]), float(pr_ll_arr[i, 1])
        frame = {
            "lat":        pred_lat,
            "lon":        pred_lon,
            "gt_lat":     gt_lat,
            "gt_lon":     gt_lon,
            "error_d":    _hav(pred_lat, pred_lon, gt_lat, gt_lon),
            "_seq_order": idx,
        }
        if yaw_pred is not None:
            frame["yaw"] = yaw_pred
        result_dict[str(idx)] = frame
    result_dict.update({
        "model":                "OSMLoc",
        "mode":                 mode or "single",
        "frames_attempted":     len(frames),
        "frames_localized":     len(frames),
        "segment_success_rate": 100.0,
        "fps":                  len(frames) / _elapsed if _elapsed > 0 else 0.0,
    })
    return result_dict


# ══════════════════════════════════════════════════════════════════════════════
#  MGL — Map-Guided Localization dataset
# ══════════════════════════════════════════════════════════════════════════════

def _build_sequences_split_sorted(scenes: list, split_path: Path,
                                   dumps: dict,
                                   sequence_id: Optional[str] = None) -> int:
    """Like _build_sequences_split but sorts each scene's IDs by capture_time.

    This is required for gps_on/gps_off propagation so that dataset index i+1
    corresponds to the temporally next frame within the same scene.
    """
    split: dict = {"val": {}}
    total = 0
    for scene in scenes:
        front_dump = {k: v for k, v in dumps.get(scene, {}).items()
                      if k.endswith("_front")}
        if sequence_id:
            front_dump = {k: v for k, v in front_dump.items()
                          if k == f"{sequence_id}_front"}

        id_time: list = []
        for seq_data in front_dump.values():
            for vname, view in seq_data.get("views", {}).items():
                try:
                    img_id = int(vname)
                except (ValueError, TypeError):
                    continue
                ct = view.get("capture_time", 0)
                id_time.append((ct, img_id))

        label = sequence_id or "all sequences"
        if id_time:
            id_time.sort()
            ids = [p[1] for p in id_time]
            print(f"[OSMLoc] {scene} ({label}): {len(ids)} front frames "
                  f"(sorted by capture_time)")
        else:
            # Fallback: filesystem scan when dump has no integer-ID _front sequences
            # (e.g. avignon uses Spotter coordinate-based names).
            # Temporal order is not guaranteed in this case.
            seq_root = _DATA_ROOT / "MGL" / scene / "mapillary_images" / "sequences"
            ids = []
            if seq_root.exists():
                folders = ([seq_root / sequence_id] if sequence_id
                           else list(seq_root.iterdir()))
                for _seq_dir in folders:
                    if not _seq_dir.is_dir():
                        continue
                    for img in _seq_dir.iterdir():
                        if img.suffix == ".jpg" and img.stem.endswith("_front"):
                            try:
                                ids.append(int(img.stem.rsplit("_", 1)[0]))
                            except (ValueError, TypeError):
                                pass
            if ids:
                print(f"[OSMLoc] {scene} ({label}): {len(ids)} front frames "
                      f"(filesystem scan; capture_time unavailable — "
                      f"gps propagation order may not be temporal)")
            else:
                print(f"[OSMLoc] {scene} ({label}): 0 front frames — "
                      f"scene skipped (no integer-ID _front images found)")

        split["val"][scene] = ids
        total += len(ids)
    split_path.write_text(json.dumps(split))
    return total


def _build_sequences_split(scenes: list, split_path: Path,
                           sequence_id: Optional[str] = None) -> int:
    """Scan mapillary_images/sequences/ per scene, collect front image IDs,
    and write a val-only split JSON at split_path. Returns total frame count.
    If sequence_id is given, only that one sequence folder is scanned."""
    split: dict = {"val": {}}
    total = 0
    for scene in scenes:
        seq_root = _DATA_ROOT / "MGL" / scene / "mapillary_images" / "sequences"
        ids = []
        if seq_root.exists():
            folders = [seq_root / sequence_id] if sequence_id else list(seq_root.iterdir())
            for seq_dir in folders:
                if not seq_dir.is_dir():
                    continue
                for img in seq_dir.iterdir():
                    if img.suffix == ".jpg" and img.stem.endswith("_front"):
                        ids.append(int(img.stem.rsplit("_", 1)[0]))
        split["val"][scene] = ids
        total += len(ids)
        label = sequence_id or "all sequences"
        print(f"[OSMLoc] {scene} ({label}): {len(ids)} front frames")
    split_path.write_text(json.dumps(split))
    return total


def evaluate_mgl(scenes: list, checkpoint: Path,
                 num_rotations: int = NUM_ROTATIONS,
                 max_init_error: int = MGL_MAX_INIT_ERR,
                 prior_noise_m: float = 0.0,
                 seed: int = 42,
                 num_samples: Optional[int] = None,
                 sequence_id: Optional[str] = None,
                 mode: Optional[str] = None,
                 brute_crop_cap: Optional[int] = None):
    """Run OSMLoc on front images from mapillary_images/sequences/ and return
    a standard result_dict.

    mode="brute": the route is divided into spatial sub-regions (k-means clusters),
    each covered by its own fixed prior. Each region is evaluated independently and
    results are merged. This avoids GPU OOM for long routes while still covering
    the full route without a capped search area.
    """
    from maploc.evaluation.mapillary import run
    from maploc.data.mapillary.dataset import MapillaryDataModule
    from utils import haversine_distance as _hav

    missing = [s for s in scenes
               if not (_DATA_ROOT / "MGL" / s / "dump.json").exists()
               or not (_DATA_ROOT / "MGL" / s / "tiles.pkl").exists()]
    if missing:
        print(f"[warn] Missing data for scenes: {missing} — skipping.")
        scenes = [s for s in scenes if s not in missing]
    if not scenes:
        raise RuntimeError("No valid MGL scenes to evaluate.")

    # Load tile managers and full dumps once (used for unprojection + capture_time)
    tile_managers = {
        s: TileManager.load(_DATA_ROOT / "MGL" / s / "tiles.pkl")
        for s in scenes
    }
    dumps = {}
    for s in scenes:
        with open(_DATA_ROOT / "MGL" / s / "dump.json") as f:
            dumps[s] = json.load(f)

    # ── Shared OSMLoc runner ──────────────────────────────────────────────────
    def _run_osmloc(dump_fname: str, split_fname: str, cfg, frames_out: list,
                    propagate_mode: Optional[str] = None):
        """Patch MapillaryDataModule, call run(), restore, append to frames_out.

        propagate_mode="gps_on":  after each frame, write predicted yaw into
            the next dataset entry's roll_pitch_yaw tensor.
        propagate_mode="gps_off": same, plus write predicted XY into t_c2w.
        Requires frames to be in temporal order within each scene (sorted split).
        """
        _dm_ref: list = [None]

        def _collect(_i, _model, pred, batch, _results):
            seq_key = batch.get("sequence", "")
            if not seq_key.endswith("_front"):
                return
            canvas = batch["canvas"]
            if isinstance(canvas, list):
                canvas = canvas[0]
            uv_gt   = batch["uv"]
            uv_pred = pred["uv_max"]
            if isinstance(uv_gt,   torch.Tensor): uv_gt   = uv_gt.cpu().numpy()
            if isinstance(uv_pred, torch.Tensor): uv_pred = uv_pred.cpu().numpy()
            xy_gt   = np.asarray(canvas.to_xy(uv_gt),   dtype=float).flatten()[:2]
            xy_pred = np.asarray(canvas.to_xy(uv_pred), dtype=float).flatten()[:2]
            rpy      = batch.get("roll_pitch_yaw")
            yaw_gt   = float(rpy[..., -1].item()) if rpy is not None else None
            yaw_pred = float(pred["yaw_max"].item()) if "yaw_max" in pred else None
            scene_   = batch.get("scene", scenes[0])
            name     = batch.get("name", "")
            try:
                capture_time = dumps[scene_][seq_key]["views"][name]["capture_time"]
            except (KeyError, TypeError):
                capture_time = len(frames_out)
            frames_out.append((capture_time, scene_, xy_gt, xy_pred, yaw_pred, yaw_gt))

            # Propagate prediction into next frame's prior tensors.
            # Relies on the split being in temporal order and num_workers=0.
            # _i is the evaluation-loop counter (0, 1, 2, …); batch["index"] is
            # often a large image ID and must NOT be used as the tensor index.
            if propagate_mode in ("gps_on", "gps_off") and "yaw_max" in pred:
                dm = _dm_ref[0]
                if dm is None:
                    print(f"[OSMLoc {propagate_mode}] frame {_i}: "
                          "WARNING dm_ref is None — setup not captured")
                else:
                    # MapillaryDataModule stores packed tensors in dm.data["val"]
                    val_data = (dm.data.get("val")
                                if hasattr(dm, "data") and isinstance(dm.data, dict)
                                else None)
                    if val_data is None:
                        print(f"[OSMLoc {propagate_mode}] frame {_i}: "
                              "WARNING dm.data['val'] not found — no propagation")
                    else:
                        rpy_t = val_data.get("roll_pitch_yaw")
                        if rpy_t is None:
                            print(f"[OSMLoc {propagate_mode}] frame {_i}: "
                                  f"WARNING roll_pitch_yaw missing; "
                                  f"val_data keys: {list(val_data.keys())}")
                        elif _i + 1 < len(rpy_t):
                            old_yaw = float(rpy_t[_i, 2])
                            new_yaw = float(pred["yaw_max"].item())
                            rpy_t[_i + 1, 2] = new_yaw
                            print(f"[OSMLoc {propagate_mode}] MGL frame {_i}: "
                                  f"yaw {old_yaw:.1f}° → writing {new_yaw:.1f}° "
                                  f"to [{_i+1}]")

                        if propagate_mode == "gps_off":
                            # gps_position is used as init when init_from_gps=True
                            # (set in cfg below). t_c2w is GT — do not overwrite it.
                            gps_t = val_data.get("gps_position")
                            if gps_t is not None and _i + 1 < len(gps_t):
                                scene_ = batch.get("scene", scenes[0] if scenes else "")
                                if scene_ and scene_ in dm.tile_managers:
                                    pred_ll = dm.tile_managers[scene_].projection.unproject(
                                        xy_pred.reshape(1, 2))[0]
                                    gps_t[_i + 1, 0] = float(pred_ll[0])
                                    gps_t[_i + 1, 1] = float(pred_ll[1])
                                    print(f"[OSMLoc {propagate_mode}] MGL frame {_i}: "
                                          f"gps → writing ({pred_ll[0]:.5f}, "
                                          f"{pred_ll[1]:.5f}) to [{_i+1}]")

        _orig_dirname = MapillaryDataModule.images_dirname
        _orig_dump    = MapillaryDataModule.dump_filename
        _orig_setup   = MapillaryDataModule.setup
        MapillaryDataModule.images_dirname = "mapillary_images/"
        MapillaryDataModule.dump_filename  = dump_fname

        if propagate_mode:
            def _capturing_setup(self, stage=None):
                _orig_setup(self, stage)
                _dm_ref[0] = self
                val_data = self.data.get("val") if hasattr(self, "data") else None
                print(f"[OSMLoc {propagate_mode}] setup captured dm; "
                      f"val frames={len(val_data.get('roll_pitch_yaw', [])) if val_data else '?'}; "
                      f"keys={list(val_data.keys()) if val_data else '?'}")
            MapillaryDataModule.setup = _capturing_setup

        try:
            run(
                checkpoint=str(checkpoint), dataset="mgl", split="val",
                experiment=None, cfg=cfg,
                sequential=False, particle=False, ekf=False,
                num=num_samples, callback=_collect,
            )
        finally:
            MapillaryDataModule.images_dirname = _orig_dirname
            MapillaryDataModule.dump_filename  = _orig_dump
            MapillaryDataModule.setup          = _orig_setup
            _dm_ref[0] = None

    frames: list = []
    t0 = time.time()
    print(f"[OSMLoc] dataset=MGL  scenes={scenes}  rotations={num_rotations}")

    # ══════════════════════════════════════════════════════════════════════════
    # BRUTE MODE — spatial clustering into sub-regions
    # ══════════════════════════════════════════════════════════════════════════
    if mode == "brute":
        # Collect all GPS entries: (lat, lon, scene, seq_key, view_name)
        all_entries = []
        for s in scenes:
            front_dump_s = {k: v for k, v in dumps[s].items() if k.endswith("_front")}
            if sequence_id:
                seq_key_f = f"{sequence_id}_front"
                front_dump_s = {k: v for k, v in front_dump_s.items()
                                if k == seq_key_f}
            for sk, seq_data in front_dump_s.items():
                for vname, view in seq_data.get("views", {}).items():
                    gps = view.get("gps_position")
                    if gps and len(gps) >= 2:
                        all_entries.append(
                            (float(gps[0]), float(gps[1]), s, sk, vname))

        if not all_entries:
            raise RuntimeError("[OSMLoc brute] No GPS-tagged front views found.")

        lats_all = [e[0] for e in all_entries]
        lons_all = [e[1] for e in all_entries]
        ctr_lat  = sum(lats_all) / len(lats_all)
        ctr_lon  = sum(lons_all) / len(lons_all)
        route_radius = max(
            _hav(ctr_lat, ctr_lon, lat, lon)
            for lat, lon in zip(lats_all, lons_all)
        )

        BRUTE_CROP_CAP = brute_crop_cap or 256
        k = max(1, int(np.ceil(route_radius / BRUTE_CROP_CAP)))
        print(f"[OSMLoc brute] route centre ({ctr_lat:.5f}, {ctr_lon:.5f})  "
              f"radius {route_radius:.0f} m  →  {k} sub-region(s) "
              f"of ≤{BRUTE_CROP_CAP} m each")

        # Cluster frames spatially
        coords_arr = np.array([[e[0], e[1]] for e in all_entries])
        if k == 1:
            labels = np.zeros(len(all_entries), dtype=int)
        else:
            try:
                from sklearn.cluster import KMeans
                labels = KMeans(
                    n_clusters=k, random_state=0, n_init=10
                ).fit_predict(coords_arr)
            except ImportError:
                # Fallback: sort by latitude, split evenly
                sorted_idx = np.argsort(coords_arr[:, 0])
                labels = np.zeros(len(all_entries), dtype=int)
                for cid, idxs in enumerate(np.array_split(sorted_idx, k)):
                    labels[idxs] = cid

        # Build full split once — the filtered dump per region acts as the frame
        # filter, so OSMLoc simply skips split IDs absent from the dump.
        # This avoids any ID-format mismatch between split integers and dump keys.
        full_split_file = _DATA_ROOT / "MGL" / "split_sequences_front.json"
        _build_sequences_split(scenes, full_split_file, sequence_id=sequence_id)

        # ── Pass 1: compute all region geometries ─────────────────────────────
        regions = []  # list of dicts: ctr_lat, ctr_lon, sub_radius, sub_init_error, sub_crop_size, entries
        for region_id in range(k):
            region_entries = [e for e, l in zip(all_entries, labels)
                              if l == region_id]
            if not region_entries:
                continue
            r_lats = [e[0] for e in region_entries]
            r_lons = [e[1] for e in region_entries]
            r_ctr_lat = sum(r_lats) / len(r_lats)
            r_ctr_lon = sum(r_lons) / len(r_lons)
            sub_radius = max(
                _hav(r_ctr_lat, r_ctr_lon, lat, lon)
                for lat, lon in zip(r_lats, r_lons)
            )
            sub_init_error = max(int(sub_radius) + 1, 1)
            # The map encoder is a U-Net with 4 stride-2 stages.  When the map
            # tile size (4 × crop_size at ppm=2) is not divisible by 16, floor
            # division at odd intermediate sizes causes the decoder to lose 1px
            # per affected stage, so f_map is smaller than the raster and
            # map_mask.masked_fill_ fails.  Round up to the next multiple of 4.
            sub_crop_size = ((sub_init_error + 3) // 4) * 4
            regions.append(dict(
                region_id=region_id,
                ctr_lat=r_ctr_lat, ctr_lon=r_ctr_lon,
                sub_radius=sub_radius,
                sub_init_error=sub_init_error,
                sub_crop_size=sub_crop_size,
                entries=region_entries,
            ))
            print(f"[OSMLoc brute] region {len(regions)}/{k}: "
                  f"centre ({r_ctr_lat:.5f}, {r_ctr_lon:.5f})  "
                  f"radius {sub_radius:.0f} m  crop {sub_crop_size} m  "
                  f"frames: {len(region_entries)}")

        # ── Prior map: GT + all region centres + search circles (before inference) ─
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            import matplotlib.patches as mpatches

            fig, ax = plt.subplots(figsize=(7, 7))
            ax.scatter(lons_all, lats_all, s=12, c="steelblue", alpha=0.7,
                       zorder=3, label=f"GT frames ({len(lats_all)})")

            colors = plt.cm.Set1.colors
            for i, reg in enumerate(regions):
                c = colors[i % len(colors)]
                ax.scatter([reg["ctr_lon"]], [reg["ctr_lat"]], s=250,
                           marker="*", color=c, zorder=5,
                           label=f"Prior {i + 1}  ({reg['sub_radius']:.0f} m)")
                r_deg_lat = reg["sub_crop_size"] / 111_320
                r_deg_lon = reg["sub_crop_size"] / (
                    111_320 * np.cos(np.radians(reg["ctr_lat"])))
                circ = mpatches.Ellipse(
                    (reg["ctr_lon"], reg["ctr_lat"]),
                    width=2 * r_deg_lon, height=2 * r_deg_lat,
                    fill=True, facecolor=c, alpha=0.08,
                    edgecolor=c, linestyle="--", linewidth=1.5, zorder=2,
                )
                ax.add_patch(circ)

            ax.set_xlabel("Longitude")
            ax.set_ylabel("Latitude")
            ax.set_title(
                f"OSMLoc brute — {', '.join(scenes)}\n"
                f"{k} region(s)  route radius: {route_radius:.0f} m  "
                f"cap: {BRUTE_CROP_CAP} m"
            )
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3)
            ax.set_aspect("equal")
            ax.autoscale()

            out_dir = _DATA_ROOT / "MGL" / scenes[0] / "results"
            out_dir.mkdir(parents=True, exist_ok=True)
            plot_path = out_dir / "brute_prior_map.png"
            fig.savefig(plot_path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            print(f"[OSMLoc brute] prior map saved → {plot_path}")
        except Exception as _e:
            print(f"[OSMLoc brute] could not save prior map: {_e}")

        # ── Pass 2: run inference per region ──────────────────────────────────
        for reg in regions:
            region_id    = reg["region_id"]
            r_ctr_lat    = reg["ctr_lat"]
            r_ctr_lon    = reg["ctr_lon"]
            sub_init_error = reg["sub_init_error"]
            sub_crop_size  = reg["sub_crop_size"]
            region_entries = reg["entries"]

            region_view_set = {(e[2], e[3], e[4]) for e in region_entries}

            # Write per-scene filtered dumps (GPS overridden to region centre).
            rdump_paths = []
            for s in scenes:
                front_s = {k: v for k, v in dumps[s].items()
                           if k.endswith("_front")}
                if sequence_id:
                    seq_key_f = f"{sequence_id}_front"
                    front_s = {k: v for k, v in front_s.items()
                               if k == seq_key_f}
                filtered = {}
                for sk, seq_data in front_s.items():
                    fviews = {}
                    for vname, view in seq_data.get("views", {}).items():
                        if (s, sk, vname) in region_view_set:
                            view_copy = dict(view)
                            view_copy["gps_position"] = [r_ctr_lat, r_ctr_lon, 0.0]
                            fviews[vname] = view_copy
                    if fviews:
                        filtered[sk] = {**seq_data, "views": fviews}
                rdump_path = (_DATA_ROOT / "MGL" / s
                              / f"_region_{region_id}_dump.json")
                with open(rdump_path, "w") as f:
                    json.dump(filtered, f)
                rdump_paths.append(rdump_path)

            region_cfg = OmegaConf.from_dotlist([
                f"model.num_rotations={num_rotations}",
                "model.image_encoder.val=True",
                f"data.scenes={scenes}",
                f"data.max_init_error={sub_init_error}",
                f"data.crop_size_meters={sub_crop_size}",
                "data.init_from_gps=True",
                "data.split=split_sequences_front.json",
            ])

            region_frames: list = []
            try:
                _run_osmloc(
                    f"_region_{region_id}_dump.json",
                    "split_sequences_front.json",
                    region_cfg,
                    region_frames,
                )
            finally:
                for p in rdump_paths:
                    p.unlink(missing_ok=True)

            frames.extend(region_frames)

    # ══════════════════════════════════════════════════════════════════════════
    # NORMAL / GPS+ / GPS- MODE — single run with per-frame GPS priors
    # ══════════════════════════════════════════════════════════════════════════
    else:
        propagate_mode = mode if mode in ("gps_on", "gps_off") else None
        split_file = _DATA_ROOT / "MGL" / "split_sequences_front.json"

        print("Mode:", propagate_mode)
        # gps_on/gps_off require temporal ordering so idx+1 is the next frame
        # in time.  Use the capture_time-sorted split builder.
        if propagate_mode:
            n_frames = _build_sequences_split_sorted(
                scenes, split_file, dumps, sequence_id=sequence_id)
        else:
            n_frames = _build_sequences_split(
                scenes, split_file, sequence_id=sequence_id)
        print(f"[OSMLoc] Total frames to evaluate: {n_frames}")
        if n_frames == 0:
            raise RuntimeError(
                f"[OSMLoc] No front frames found for scenes={scenes}. "
                "Check that each scene's dump.json contains _front-suffixed sequences "
                "with integer view IDs (Mapillary format). "
                "Scenes using Spotter/coordinate-based names (e.g. avignon) are "
                "not supported by evaluate_mgl."
            )

        # Apply Gaussian noise to the GPS prior if requested (same convention as
        # OrientNet: N(0, prior_noise_m) shift in metres from the GT position).
        rng = np.random.default_rng(seed)
        if prior_noise_m > 0.0:
            # max_init_error must cover the worst-case noise offset so GT stays
            # reachable. Use max(base, noise) and round up to multiple of 4 for
            # U-Net decoder alignment (4 × crop must be divisible by 16).
            effective_init_error = max(max_init_error, int(prior_noise_m) + 1)
            effective_init_error = ((effective_init_error + 3) // 4) * 4
            print(f"[OSMLoc] GPS noise σ={prior_noise_m:.1f} m  "
                  f"→ max_init_error={effective_init_error} m")
        else:
            effective_init_error = ((max_init_error + 3) // 4) * 4

        front_dump_paths = []
        for s in scenes:
            front_dump = {k: v for k, v in dumps[s].items()
                          if k.endswith("_front")}
            if sequence_id:
                seq_key_f = f"{sequence_id}_front"
                front_dump = {k: v for k, v in front_dump.items()
                              if k == seq_key_f}

            if prior_noise_m > 0.0:
                noisy_dump = {}
                for sk, seq_data in front_dump.items():
                    noisy_views = {}
                    for vname, view in seq_data.get("views", {}).items():
                        gps = view.get("gps_position")
                        if gps and len(gps) >= 2:
                            gt_lat_v, gt_lon_v = float(gps[0]), float(gps[1])
                            lat_noise = rng.normal(0, prior_noise_m / 111_320)
                            lon_noise = rng.normal(
                                0, prior_noise_m / (111_320 * np.cos(np.radians(gt_lat_v))))
                            view = dict(view)
                            view["gps_position"] = [
                                gt_lat_v + lat_noise,
                                gt_lon_v + lon_noise,
                                float(gps[2]) if len(gps) > 2 else 0.0,
                            ]
                        noisy_views[vname] = view
                    noisy_dump[sk] = {**seq_data, "views": noisy_views}
                front_dump = noisy_dump

            front_path = _DATA_ROOT / "MGL" / s / "_front_only_dump.json"
            with open(front_path, "w") as f:
                json.dump(front_dump, f)
            front_dump_paths.append(front_path)

        cfg_dotlist = [
            f"model.num_rotations={num_rotations}",
            "model.image_encoder.val=True",
            f"data.scenes={scenes}",
            f"data.max_init_error={effective_init_error}",
            "data.split=split_sequences_front.json",
        ]
        # In-place tensor propagation requires single-threaded data loading.
        if propagate_mode:
            cfg_dotlist.append("data.loading.val.num_workers=0")
        if propagate_mode == "gps_off":
            # Position prior must come from gps_position (not t_c2w which is GT).
            cfg_dotlist.append("data.init_from_gps=True")
        cfg = OmegaConf.from_dotlist(cfg_dotlist)

        try:
            _run_osmloc("_front_only_dump.json",
                        "split_sequences_front.json", cfg, frames,
                        propagate_mode=propagate_mode)
        finally:
            for p in front_dump_paths:
                p.unlink(missing_ok=True)

    elapsed = time.time() - t0

    if not frames:
        return {}

    frames.sort(key=lambda f: f[0])

    fps = len(frames) / elapsed if elapsed > 0 else 0.0
    result_dict: dict = {}
    for i, (_, scene, xy_gt, xy_pred, yaw_pred, yaw_gt) in enumerate(frames):
        proj     = tile_managers[scene].projection
        gt_ll    = proj.unproject(np.array([xy_gt]))[0]
        pred_ll  = proj.unproject(np.array([xy_pred]))[0]
        gt_lat,   gt_lon   = float(gt_ll[0]),   float(gt_ll[1])
        pred_lat, pred_lon = float(pred_ll[0]),  float(pred_ll[1])
        result_dict[str(i)] = {
            "lat":        pred_lat,
            "lon":        pred_lon,
            "yaw":        yaw_pred,
            "gt_lat":     gt_lat,
            "gt_lon":     gt_lon,
            "gt_yaw":     yaw_gt,
            "error_d":    _hav(pred_lat, pred_lon, gt_lat, gt_lon),
            "_seq_order": i,
        }
    result_dict.update({
        "model":                "OSMLoc",
        "mode":                 mode or "single",
        "frames_attempted":     len(frames),
        "frames_localized":     len(frames),
        "segment_success_rate": 100.0,
        "fps":                  fps,
    })

    from utils import evaluate as _evaluate
    out_dir = _DATA_ROOT / "MGL" / scenes[0] / "results" / "osmloc"
    _evaluate(result_dict, out_dir, sequential=False)
    return result_dict


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Run OSMLoc on MGL, ORC, or Mapillary.")
    ap.add_argument("--dataset",  required=True,
                    choices=["mgl", "orc", "mapillary"],
                    help="Dataset to evaluate on")
    ap.add_argument("--prepare",  action="store_true",
                    help="Download OSM tiles and exit (ORC / Mapillary only)")
    ap.add_argument("--seq",      default=ORC_SEQ,
                    help="ORC sequence name")
    ap.add_argument("--camera",   default=ORC_CAMERA,
                    help="ORC camera name")
    ap.add_argument("--city",     default=MAP_CITY,
                    help="Mapillary city folder name")
    ap.add_argument("--scenes",   nargs="+", default=MGL_SCENES,
                    help="MGL scenes to evaluate")
    args = ap.parse_args()

    ckpt = (_REPO_ROOT / CHECKPOINT).resolve()
    if not args.prepare and not ckpt.exists():
        print(f"ERROR: checkpoint not found: {ckpt}")
        print("Download from: https://drive.google.com/drive/folders/"
              "142HxByjjPwY9Cbwyj6kEiut_sHxs9GSD")
        sys.exit(1)

    if args.dataset == "orc":
        from orc import ORC_ROOT
        seq_dir = ORC_ROOT / args.seq
        if args.prepare:
            prepare_orc(seq_dir, camera=args.camera)
        else:
            print(f"[OSMLoc-ORC] seq={args.seq}  camera={args.camera}  "
                  f"skip={ORC_SKIP_FRAMES}  rotations={NUM_ROTATIONS}")
            evaluate_orc(seq_dir, ckpt, camera=args.camera,
                         skip_frames=ORC_SKIP_FRAMES, num_rotations=NUM_ROTATIONS,
                         num_samples=NUM_SAMPLES)

    elif args.dataset == "mapillary":
        city_dir = _DATA_ROOT / "Mapillary" / args.city
        if args.prepare:
            prepare_mapillary(city_dir)
        else:
            print(f"[OSMLoc-Mapillary] city={args.city}  rotations={NUM_ROTATIONS}")
            evaluate_mapillary(city_dir, ckpt, num_rotations=NUM_ROTATIONS,
                               num_samples=NUM_SAMPLES)

    elif args.dataset == "mgl":
        print(f"[OSMLoc-MGL] scenes={args.scenes}  rotations={NUM_ROTATIONS}")
        evaluate_mgl(args.scenes, ckpt, num_rotations=NUM_ROTATIONS,
                     num_samples=NUM_SAMPLES)
