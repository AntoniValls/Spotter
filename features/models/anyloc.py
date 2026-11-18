"""
AnyLoc wrapper — image retrieval via DINOv2 + VLAD global descriptors.

For each query frame, a VLAD descriptor is extracted and matched against
a pre-built database of GSV reference images.  The best-match image's
lat/lon (encoded in its filename) becomes the position estimate.

Vocabulary is fitted automatically on your own reference images (no external
download needed).  The only network download is the DINOv2 model weights
(handled by torch.hub on first run).

Datasets supported: ORC, Mapillary, MGL.

Standalone usage:
    cd features
    python models/anyloc.py --dataset orc --prepare          # build vocab + DB once
    python models/anyloc.py --dataset orc
    python models/anyloc.py --dataset mapillary --city Barcelona --prepare
    python models/anyloc.py --dataset mgl --scene avignon --prepare
"""

import sys
import time
import argparse
import numpy as np
from pathlib import Path

# ── path setup ────────────────────────────────────────────────────────────────
_FEAT_ROOT  = Path(__file__).resolve().parents[1]   # features/
_REPO_ROOT  = _FEAT_ROOT.parent                      # repo root
_ANYLOC_PATH = _REPO_ROOT / "modules" / "AnyLoc"

for _p in [str(_REPO_ROOT), str(_FEAT_ROOT),
           str(_FEAT_ROOT / "datasets"), str(_ANYLOC_PATH)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

# ── AnyLoc defaults ───────────────────────────────────────────────────────────
DINO_MODEL    = "dinov2_vitg14"
DESC_LAYER    = 31
DESC_FACET    = "value"
NUM_CLUSTERS  = 32
DOMAIN        = "urban"           # informational only — vocabulary is fitted locally
MAX_IMG_SIZE  = 1024              # resize long edge before extraction
DB_CACHE_FILE = "anyloc_db.npz"  # per-sequence descriptor cache
VOCAB_FILE    = "anyloc_vocab.pt" # per-sequence K-means cluster centres
N_VOCAB_IMGS  = 100               # reference images used to fit the vocabulary


# ── helpers ───────────────────────────────────────────────────────────────────

def _stub_faiss_if_broken():
    """
    AnyLoc's utilities.py imports faiss at module level, but VLAD itself only
    uses fast_pytorch_kmeans.  If faiss was compiled against a different NumPy
    ABI (1.x vs 2.x) stub it out so the import succeeds.
    Real fix: pip install faiss-cpu --upgrade
    """
    import types
    try:
        __import__("faiss")
        return
    except (ImportError, AttributeError):
        pass
    stub = types.ModuleType("faiss")
    contrib = types.ModuleType("faiss.contrib")
    contrib_torch = types.ModuleType("faiss.contrib.torch_utils")
    stub.contrib = contrib
    sys.modules.setdefault("faiss", stub)
    sys.modules.setdefault("faiss.contrib", contrib)
    sys.modules.setdefault("faiss.contrib.torch_utils", contrib_torch)


def _load_extractor(device: str):
    """Load DINOv2 feature extractor (weights cached by torch.hub)."""
    import torch, pathlib
    # torch.hub.load runs hubconf.py which does `from dinov2.hub import ...`.
    # The dinov2 package lives inside the cached repo dir, so it must be on sys.path.
    hub_dir = pathlib.Path(torch.hub.get_dir()) / "facebookresearch_dinov2_main"
    if hub_dir.exists() and str(hub_dir) not in sys.path:
        sys.path.insert(0, str(hub_dir))
    _stub_faiss_if_broken()
    from utilities import DinoV2ExtractFeatures
    return DinoV2ExtractFeatures(DINO_MODEL, DESC_LAYER, DESC_FACET, device=device)


def _make_vlad(vocab_path: Path | None = None):
    """
    Create a VLAD object.
    - If vocab_path points to an existing .pt file, load cluster centres from it.
    - Otherwise return an unfitted VLAD (call fit() before use).
    """
    import torch
    _stub_faiss_if_broken()
    from utilities import VLAD
    vlad = VLAD(NUM_CLUSTERS, desc_dim=None, cache_dir=None)
    if vocab_path is not None and vocab_path.exists():
        import fast_pytorch_kmeans as fpk
        c_centers = torch.load(vocab_path, weights_only=True)
        vlad.c_centers = c_centers
        vlad.desc_dim  = c_centers.shape[1]
        vlad.kmeans    = fpk.KMeans(NUM_CLUSTERS, mode=vlad.mode)
        vlad.kmeans.centroids = c_centers
    return vlad


def _img_to_tensor(img_path: Path, device: str):
    """Load, resize, and crop an image to a 14-patch-multiple tensor [1,C,H,W]."""
    from torchvision import transforms as tvf
    from torchvision.transforms import functional as TF
    from PIL import Image

    pil = Image.open(img_path).convert("RGB")
    base_tf = tvf.Compose([
        tvf.ToTensor(),
        tvf.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    img_t = base_tf(pil).to(device)
    _, h, w = img_t.shape
    if max(h, w) > MAX_IMG_SIZE:
        if h >= w:
            h_new, w_new = MAX_IMG_SIZE, int(w * MAX_IMG_SIZE / h)
        else:
            h_new, w_new = int(h * MAX_IMG_SIZE / w), MAX_IMG_SIZE
        img_t = TF.resize(img_t, (h_new, w_new),
                          interpolation=TF.InterpolationMode.BICUBIC)
        _, h, w = img_t.shape
    h14, w14 = (h // 14) * 14, (w // 14) * 14
    return tvf.CenterCrop((h14, w14))(img_t)[None]  # [1,C,H,W]


def _extract_patches(extractor, img_path: Path, device: str):
    """Extract raw DINOv2 patch features [N_patches, D] (no VLAD)."""
    import torch
    img_t = _img_to_tensor(img_path, device)
    with torch.no_grad():
        feats = extractor(img_t)   # [1, N, D]
    return feats.squeeze(0).cpu()  # [N, D]


def _extract_vlad(extractor, vlad, img_path: Path, device: str) -> np.ndarray:
    """Return a 1-D VLAD global descriptor (float32 numpy) for one image."""
    patches = _extract_patches(extractor, img_path, device)  # [N, D]
    gd = vlad.generate(patches)   # [num_clusters * D]
    return gd.numpy().astype(np.float32)


def _fit_vocabulary(extractor, img_dir: Path, device: str,
                    vocab_path: Path, n_imgs: int = N_VOCAB_IMGS,
                    seed: int = 0):
    """
    Sample patch descriptors from reference images, fit K-means, save vocabulary.
    Skips fitting if vocab_path already exists.
    seed: fixed for reproducible vocabulary across rebuilds.
    """
    import random
    import torch
    from tqdm import tqdm

    if vocab_path.exists():
        print(f"[AnyLoc] Vocabulary already at {vocab_path} — skipping fit")
        return

    _stub_faiss_if_broken()
    import fast_pytorch_kmeans as fpk

    jpg_files = sorted(img_dir.glob("*.jpg"))
    if not jpg_files:
        raise FileNotFoundError(f"No .jpg images in {img_dir}")

    rng = random.Random(seed)
    sample = rng.sample(jpg_files, min(n_imgs, len(jpg_files)))
    print(f"[AnyLoc] Fitting VLAD vocabulary on {len(sample)} images…")

    all_patches = []
    for p in tqdm(sample, desc="collecting patches"):
        try:
            patches = _extract_patches(extractor, p, device)   # [N, D]
            all_patches.append(patches)
        except Exception as e:
            print(f"  skipping {p.name}: {e}")

    all_patches = torch.cat(all_patches, dim=0)   # [total, D]
    print(f"[AnyLoc] K-means clustering {len(all_patches)} patches → {NUM_CLUSTERS} clusters…")
    torch.manual_seed(seed)
    np.random.seed(seed)
    km = fpk.KMeans(NUM_CLUSTERS, mode="cosine")
    km.fit(all_patches)
    torch.save(km.centroids, vocab_path)
    print(f"[AnyLoc] Vocabulary saved → {vocab_path}")


def _parse_gsv_filename(filename: str):
    """Parse lat, lon, heading from a GSV reference image filename.
    Format: image_<lat>_<lon>_<heading>_<date>.jpg
    Returns (lat, lon, heading) — heading may be None if missing.
    """
    parts = Path(filename).stem.split("_")
    try:
        lat = float(parts[1])
        lon = float(parts[2])
        heading = float(parts[3]) if len(parts) > 3 else None
        return lat, lon, heading
    except (IndexError, ValueError):
        return None, None, None


def _parse_gsv_latlon(filename: str):
    lat, lon, _ = _parse_gsv_filename(filename)
    return lat, lon


def _build_database(img_dir: Path, extractor, vlad, device: str,
                    force: bool = False,
                    image_list: list | None = None,
                    out_path: Path | None = None) -> Path:
    """
    Extract VLAD descriptors for JPG reference images.
    image_list: if provided, use this explicit list of Paths instead of all images in img_dir.
    out_path:   override the default save location (default: img_dir.parent/anyloc_db.npz).
    """
    from tqdm import tqdm

    db_path = out_path or (img_dir.parent / DB_CACHE_FILE)
    if db_path.exists() and not force:
        print(f"[AnyLoc] DB already cached at {db_path}")
        return db_path

    jpg_files = image_list if image_list is not None else sorted(img_dir.glob("*.jpg"))
    if not jpg_files:
        raise FileNotFoundError(f"No .jpg reference images in {img_dir}")
    print(f"[AnyLoc] Building DB for {len(jpg_files)} images in {img_dir.name}…")

    descs, filenames, lats, lons = [], [], [], []
    for p in tqdm(jpg_files, desc="extracting VLAD"):
        try:
            d = _extract_vlad(extractor, vlad, p, device)
            descs.append(d)
            filenames.append(p.name)
            lat, lon = _parse_gsv_latlon(p.name)
            lats.append(lat if lat is not None else np.nan)
            lons.append(lon if lon is not None else np.nan)
        except Exception as e:
            print(f"  skipping {p.name}: {e}")

    descs_arr = np.stack(descs).astype(np.float32)   # [N, D]
    np.savez(db_path, descriptors=descs_arr,
             filenames=np.array(filenames, dtype=object),
             lats=np.array(lats, dtype=np.float64),
             lons=np.array(lons, dtype=np.float64))
    print(f"[AnyLoc] DB saved → {db_path}  ({len(filenames)} images, dim={descs_arr.shape[1]})")
    return db_path


def _load_database(db_path: Path):
    """Load database .npz; return (descriptors [N,D], filenames [N], lats [N], lons [N]).

    Backward compatible: old caches without lat/lon arrays have coordinates
    parsed from filenames on the fly.
    """
    data = np.load(db_path, allow_pickle=True)
    descs     = data["descriptors"]
    filenames = data["filenames"]
    if "lats" in data and "lons" in data:
        lats = data["lats"].astype(np.float64)
        lons = data["lons"].astype(np.float64)
    else:
        parsed = [_parse_gsv_latlon(str(f)) for f in filenames]
        lats = np.array([p[0] if p[0] is not None else np.nan for p in parsed], dtype=np.float64)
        lons = np.array([p[1] if p[1] is not None else np.nan for p in parsed], dtype=np.float64)
    return descs, filenames, lats, lons


def _nearest_neighbor(
    query_desc: np.ndarray,
    db_descs:   np.ndarray,
    db_lats:    np.ndarray | None = None,
    db_lons:    np.ndarray | None = None,
    prior_lat:  float | None = None,
    prior_lon:  float | None = None,
    radius_m:   float = 32.0,
) -> tuple[int, float] | None:
    """Cosine similarity nearest neighbour, optionally GPS-constrained.

    When prior_lat is None the behaviour is identical to the unconstrained
    original (byte-identical scores, same argmax).

    When a prior is given, retrieval is restricted to references within
    radius_m (equirectangular approximation — accurate to <0.1 % at city scale).
    Returns None if the spatial mask is empty so callers can mark the frame
    failed without silently falling back to a global search.
    """
    q    = query_desc / (np.linalg.norm(query_desc) + 1e-8)
    d    = db_descs   / (np.linalg.norm(db_descs, axis=1, keepdims=True) + 1e-8)
    sims = d @ q

    if prior_lat is not None and db_lats is not None and db_lons is not None:
        dlat   = np.radians(db_lats - prior_lat)
        dlon   = np.radians(db_lons - prior_lon) * np.cos(np.radians(prior_lat))
        dist_m = 6_371_000.0 * np.sqrt(dlat ** 2 + dlon ** 2)
        mask   = np.isfinite(dist_m) & (dist_m <= radius_m)
        if not np.any(mask):
            return None
        idx = int(np.argmax(np.where(mask, sims, -np.inf)))
    else:
        idx = int(np.argmax(sims))

    return idx, float(sims[idx])


# ── ORC ───────────────────────────────────────────────────────────────────────

def prepare_orc(seq_dir: Path, force: bool = False):
    """Fit VLAD vocabulary + extract reference DB for an ORC sequence."""
    import torch
    seq_dir = Path(seq_dir)
    img_dir = seq_dir / "images"
    if not img_dir.exists():
        raise FileNotFoundError(
            f"GSV reference images not found at {img_dir}\n"
            "Run scripts/gsv_exploit.py first to download the reference database."
        )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    extractor = _load_extractor(device)
    vocab_path = seq_dir / VOCAB_FILE
    _fit_vocabulary(extractor, img_dir, device, vocab_path)
    vlad = _make_vlad(vocab_path)
    _build_database(img_dir, extractor, vlad, device, force=force)


def evaluate_orc(seq_dir: Path, camera: str | None = None,
                 num_samples: int | None = None) -> dict:
    """
    Run AnyLoc retrieval on an ORC sequence.
    Returns result_dict compatible with evaluate() / extract_metrics().
    """
    import torch
    from utils import load_sequence_orc, haversine_distance, evaluate
    from orc import DEFAULT_CAMERA

    cam = camera or DEFAULT_CAMERA
    seq_dir = Path(seq_dir)
    db_path = seq_dir / DB_CACHE_FILE

    if not db_path.exists():
        print(f"[AnyLoc] DB not found — running prepare_orc for {seq_dir.name} …")
        prepare_orc(seq_dir)

    db_descs, db_filenames, _db_lats, _db_lons = _load_database(db_path)
    print(f"[AnyLoc] Loaded DB: {len(db_filenames)} reference images")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    extractor = _load_extractor(device)
    vlad = _make_vlad(seq_dir / VOCAB_FILE)

    entries = load_sequence_orc(seq_dir, camera=cam)
    if num_samples is not None and num_samples < len(entries):
        idx = np.linspace(0, len(entries) - 1, num_samples, dtype=int)
        entries = [entries[i] for i in idx]
    print(f"[AnyLoc] Evaluating {len(entries)} ORC frames…")

    result_dict: dict = {}
    n_exceptions = 0
    start = time.time()

    for i, entry in enumerate(entries):
        print(f"\r  frame {i+1}/{len(entries)}", end="", flush=True)
        gt_lat = entry["latitude"]
        gt_lon = entry["longitude"]

        try:
            q_desc = _extract_vlad(extractor, vlad,
                                   Path(entry["image_path"]), device)
            nn_idx, score = _nearest_neighbor(q_desc, db_descs)
            match_name = db_filenames[nn_idx]
            pred_lat, pred_lon, pred_yaw = _parse_gsv_filename(match_name)

            if pred_lat is None:
                raise ValueError(f"Could not parse lat/lon from {match_name}")

            error_d = haversine_distance(pred_lat, pred_lon, gt_lat, gt_lon)
            result_dict[entry["filename"]] = {
                "lat":       pred_lat,
                "lon":       pred_lon,
                "yaw":       pred_yaw,
                "gt_lat":    gt_lat,
                "gt_lon":    gt_lon,
                "gt_yaw":    entry.get("gt_yaw") or entry.get("heading"),
                "error_d":   error_d,
                "db_match":  match_name,
                "db_score":  score,
                "_seq_order": i,
            }
        except Exception as exc:
            if n_exceptions == 0:
                print(f"\n[AnyLoc] first exception at {entry['filename']}: {exc}")
            n_exceptions += 1
            result_dict[entry["filename"]] = {
                "gt_lat":    gt_lat,
                "gt_lon":    gt_lon,
                "gt_yaw":    entry.get("gt_yaw") or entry.get("heading"),
                "_seq_order": i,
            }

    print()
    elapsed = time.time() - start
    fps = len(entries) / elapsed if elapsed > 0 else 0.0
    n_loc = sum(1 for v in result_dict.values()
                if isinstance(v, dict) and v.get("lat") is not None)

    result_dict.update({
        "fps":              fps,
        "model":            "AnyLoc",
        "mode":             "retrieval",
        "frames_attempted": len(entries),
        "frames_localized": n_loc,
        "segment_success_rate": n_loc / len(entries) * 100 if entries else 0.0,
    })

    print(f"[AnyLoc] {n_loc}/{len(entries)} localizations  FPS={fps:.1f}")
    if n_exceptions:
        print(f"[AnyLoc] exceptions={n_exceptions}")
    evaluate(result_dict, seq_dir / "results" / "anyloc", sequential=False)
    return result_dict


# ── Mapillary ─────────────────────────────────────────────────────────────────

def prepare_mapillary(city_dir: Path, force: bool = False):
    """Fit VLAD vocabulary + extract reference DB for a Mapillary city."""
    import torch
    city_dir = Path(city_dir)
    img_dir = city_dir / "images"
    if not img_dir.exists():
        raise FileNotFoundError(
            f"GSV reference images not found at {img_dir}\n"
            "Run scripts/gsv_exploit.py first."
        )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    extractor = _load_extractor(device)
    vocab_path = city_dir / VOCAB_FILE
    _fit_vocabulary(extractor, img_dir, device, vocab_path)
    vlad = _make_vlad(vocab_path)
    _build_database(img_dir, extractor, vlad, device, force=force)


def evaluate_mapillary(city_dir: Path,
                       num_samples: int | None = None) -> dict:
    """Run AnyLoc on a Mapillary city sequence."""
    import torch
    from utils import load_sequence as _load_mapillary, haversine_distance, evaluate

    city_dir = Path(city_dir)
    db_path = city_dir / DB_CACHE_FILE

    if not db_path.exists():
        print(f"[AnyLoc] DB not found — running prepare_mapillary for {city_dir.name} …")
        prepare_mapillary(city_dir)

    db_descs, db_filenames, _db_lats, _db_lons = _load_database(db_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    extractor = _load_extractor(device)
    vlad = _make_vlad(city_dir / VOCAB_FILE)

    entries = _load_mapillary(city_dir)
    if num_samples is not None and num_samples < len(entries):
        idx = np.linspace(0, len(entries) - 1, num_samples, dtype=int)
        entries = [entries[i] for i in idx]
    print(f"[AnyLoc] Evaluating {len(entries)} Mapillary frames…")

    result_dict: dict = {}
    n_exceptions = 0
    start = time.time()

    for i, entry in enumerate(entries):
        print(f"\r  frame {i+1}/{len(entries)}", end="", flush=True)
        gt_lat = entry["latitude"]
        gt_lon = entry["longitude"]
        img_path = city_dir / "mapillary_images" / entry["filename"]

        try:
            q_desc = _extract_vlad(extractor, vlad, img_path, device)
            nn_idx, score = _nearest_neighbor(q_desc, db_descs)
            match_name = db_filenames[nn_idx]
            pred_lat, pred_lon, pred_yaw = _parse_gsv_filename(match_name)
            if pred_lat is None:
                raise ValueError(f"Could not parse lat/lon from {match_name}")
            error_d = haversine_distance(pred_lat, pred_lon, gt_lat, gt_lon)
            result_dict[entry["filename"]] = {
                "lat":       pred_lat,
                "lon":       pred_lon,
                "yaw":       pred_yaw,
                "gt_lat":    gt_lat,
                "gt_lon":    gt_lon,
                "gt_yaw":    entry.get("gt_yaw") or entry.get("heading"),
                "error_d":   error_d,
                "db_match":  match_name,
                "db_score":  score,
                "_seq_order": i,
            }
        except Exception as exc:
            if n_exceptions == 0:
                print(f"\n[AnyLoc] first exception at {entry['filename']}: {exc}")
            n_exceptions += 1
            result_dict[entry["filename"]] = {
                "gt_lat":    gt_lat,
                "gt_lon":    gt_lon,
                "gt_yaw":    entry.get("gt_yaw") or entry.get("heading"),
                "_seq_order": i,
            }

    print()
    elapsed = time.time() - start
    fps = len(entries) / elapsed if elapsed > 0 else 0.0
    n_loc = sum(1 for v in result_dict.values()
                if isinstance(v, dict) and v.get("lat") is not None)

    result_dict.update({
        "fps":              fps,
        "model":            "AnyLoc",
        "mode":             "retrieval",
        "frames_attempted": len(entries),
        "frames_localized": n_loc,
        "segment_success_rate": n_loc / len(entries) * 100 if entries else 0.0,
    })

    print(f"[AnyLoc] {n_loc}/{len(entries)} localizations  FPS={fps:.1f}")
    if n_exceptions:
        print(f"[AnyLoc] exceptions={n_exceptions}")
    evaluate(result_dict, city_dir / "results" / "anyloc", sequential=False)
    return result_dict


# ── MGL ───────────────────────────────────────────────────────────────────────

def prepare_mgl(scene_dir: Path, force: bool = False,
                sequence_id: str | None = None, margin_m: float = 150.0):
    """
    Fit VLAD vocabulary + extract reference DB for an MGL scene.
    sequence_id: if given, only index GSV images within margin_m of the
                 sequence's bounding box (saves to anyloc_db_{sequence_id}.npz).
    """
    import torch
    from utils import load_sequence_mgl
    scene_dir = Path(scene_dir)
    img_dir = scene_dir / "images"
    if not img_dir.exists():
        raise FileNotFoundError(
            f"GSV reference images not found at {img_dir}\n"
            "Run scripts/gsv_exploit.py first."
        )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    extractor = _load_extractor(device)
    vocab_path = scene_dir / VOCAB_FILE
    _fit_vocabulary(extractor, img_dir, device, vocab_path)
    vlad = _make_vlad(vocab_path)

    if sequence_id is not None:
        entries = load_sequence_mgl(scene_dir, sequence_id=sequence_id)
        lats = [e["latitude"] for e in entries]
        lons = [e["longitude"] for e in entries]
        deg_m = 111_320.0
        lat_margin = margin_m / deg_m
        import math
        lon_margin = margin_m / (deg_m * math.cos(math.radians(sum(lats) / len(lats))))
        lat_min, lat_max = min(lats) - lat_margin, max(lats) + lat_margin
        lon_min, lon_max = min(lons) - lon_margin, max(lons) + lon_margin

        all_imgs = sorted(img_dir.glob("*.jpg"))
        filtered = []
        for p in all_imgs:
            lat, lon = _parse_gsv_latlon(p.name)
            if lat is not None and lat_min <= lat <= lat_max and lon_min <= lon <= lon_max:
                filtered.append(p)

        print(f"[AnyLoc] Sequence bbox filter: {len(filtered)}/{len(all_imgs)} images kept "
              f"(margin={margin_m:.0f}m)")
        db_path = scene_dir / f"anyloc_db_{sequence_id}.npz"
        _build_database(img_dir, extractor, vlad, device, force=force,
                        image_list=filtered, out_path=db_path)
    else:
        _build_database(img_dir, extractor, vlad, device, force=force)


def evaluate_mgl(scene_dir: Path,
                 sequence_id: str | None = None,
                 num_samples: int | None = None) -> dict:
    """
    Run AnyLoc on one MGL scene.  The GSV reference DB is expected at
    <scene_dir>/images/ (same convention as ORC/Mapillary).
    Pass sequence_id to restrict evaluation to a single Mapillary sequence.
    """
    import torch
    from utils import load_sequence_mgl, haversine_distance, evaluate

    scene_dir = Path(scene_dir)
    db_path = (scene_dir / f"anyloc_db_{sequence_id}.npz"
               if sequence_id else scene_dir / DB_CACHE_FILE)

    if not db_path.exists():
        print(f"[AnyLoc] DB not found — running prepare_mgl for {scene_dir.name} …")
        prepare_mgl(scene_dir, sequence_id=sequence_id)

    db_descs, db_filenames, _db_lats, _db_lons = _load_database(db_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    extractor = _load_extractor(device)
    vlad = _make_vlad(scene_dir / VOCAB_FILE)

    entries = load_sequence_mgl(scene_dir, sequence_id=sequence_id)
    if num_samples is not None and num_samples < len(entries):
        idx = np.linspace(0, len(entries) - 1, num_samples, dtype=int)
        entries = [entries[i] for i in idx]
    print(f"[AnyLoc] Evaluating {len(entries)} MGL frames…")

    result_dict: dict = {}
    n_exceptions = 0
    start = time.time()

    for i, entry in enumerate(entries):
        print(f"\r  frame {i+1}/{len(entries)}", end="", flush=True)
        gt_lat = entry["latitude"]
        gt_lon = entry["longitude"]
        img_path = scene_dir / "mapillary_images" / entry["filename"]

        try:
            q_desc = _extract_vlad(extractor, vlad, img_path, device)
            nn_idx, score = _nearest_neighbor(q_desc, db_descs)
            match_name = db_filenames[nn_idx]
            pred_lat, pred_lon, pred_yaw = _parse_gsv_filename(match_name)
            if pred_lat is None:
                raise ValueError(f"Could not parse lat/lon from {match_name}")
            error_d = haversine_distance(pred_lat, pred_lon, gt_lat, gt_lon)
            result_dict[entry["filename"]] = {
                "lat":       pred_lat,
                "lon":       pred_lon,
                "yaw":       pred_yaw,
                "gt_lat":    gt_lat,
                "gt_lon":    gt_lon,
                "gt_yaw":    entry.get("gt_yaw") or entry.get("heading"),
                "error_d":   error_d,
                "db_match":  match_name,
                "db_score":  score,
                "_seq_order": i,
            }
        except Exception as exc:
            if n_exceptions == 0:
                print(f"\n[AnyLoc] first exception at {entry['filename']}: {exc}")
            n_exceptions += 1
            result_dict[entry["filename"]] = {
                "gt_lat":    gt_lat,
                "gt_lon":    gt_lon,
                "gt_yaw":    entry.get("gt_yaw") or entry.get("heading"),
                "_seq_order": i,
            }

    print()
    elapsed = time.time() - start
    fps = len(entries) / elapsed if elapsed > 0 else 0.0
    n_loc = sum(1 for v in result_dict.values()
                if isinstance(v, dict) and v.get("lat") is not None)

    result_dict.update({
        "fps":              fps,
        "model":            "AnyLoc",
        "mode":             "retrieval",
        "frames_attempted": len(entries),
        "frames_localized": n_loc,
        "segment_success_rate": n_loc / len(entries) * 100 if entries else 0.0,
    })

    print(f"[AnyLoc] {n_loc}/{len(entries)} localizations  FPS={fps:.1f}")
    if n_exceptions:
        print(f"[AnyLoc] exceptions={n_exceptions}")
    evaluate(result_dict, scene_dir / "results" / "anyloc", sequential=False)
    return result_dict


# ── ZED ───────────────────────────────────────────────────────────────────────

def _zed_gsv_dir(seq_dir: Path, gsv_dir: Path | None) -> Path:
    """Resolve the GSV reference directory for a ZED sequence."""
    if gsv_dir is not None:
        return Path(gsv_dir)
    try:
        from utils import get_zed_gsv_dir
        return get_zed_gsv_dir(seq_dir)
    except ImportError:
        return seq_dir.parent / "gsv_images"


def prepare_zed(seq_dir: Path, gsv_dir: Path | None = None, force: bool = False):
    """Fit VLAD vocabulary + extract reference DB for a ZED sequence.

    gsv_dir: zone GSV directory (e.g. data/zed/gsv_images/gracia/).
             Resolved automatically from seq2zone.json when omitted.
             Vocab and DB are stored inside gsv_dir and shared across all
             sequences that use the same zone.
    """
    import torch
    seq_dir = Path(seq_dir)
    gsv_dir = _zed_gsv_dir(seq_dir, gsv_dir)
    if not gsv_dir.exists():
        raise FileNotFoundError(
            f"GSV reference images not found at {gsv_dir}\n"
            "Download with scripts/gsv_exploit.py for the ZED sequence area.")
    img_dir = gsv_dir / "images"
    if not img_dir.exists():
        raise FileNotFoundError(
            f"GSV images not found at {img_dir}\n"
            "Download with scripts/gsv_exploit.py for the ZED sequence area.")
    device    = "cuda" if torch.cuda.is_available() else "cpu"
    extractor = _load_extractor(device)
    vocab_path = gsv_dir / VOCAB_FILE
    _fit_vocabulary(extractor, img_dir, device, vocab_path)
    vlad = _make_vlad(vocab_path)
    db_path = gsv_dir / DB_CACHE_FILE
    _build_database(img_dir, extractor, vlad, device, force=force, out_path=db_path)


def evaluate_zed(seq_dir: Path,
                 gsv_dir: Path | None = None,
                 num_samples: int | None = None,
                 use_gps_prior: bool = False,
                 search_radius_m: float = 32.0) -> dict:
    """Run AnyLoc retrieval on a ZED sequence.

    gsv_dir: zone GSV directory. Resolved from seq2zone.json when omitted.
    Vocab and DB are read from gsv_dir (built once per zone by prepare_zed).

    use_gps_prior: if True, restrict retrieval to references within search_radius_m
        of the noisy onboard GPS (entry["gps_lat"] / entry["gps_lon"]).
        CRITICAL: uses only gps_lat/gps_lon, never gt_lat/gt_lon.
        When the radius is empty, the frame is marked as failed (no fallback).
    """
    import torch
    from utils import load_sequence_zed, haversine_distance, evaluate

    seq_dir = Path(seq_dir)
    gsv_dir = _zed_gsv_dir(seq_dir, gsv_dir)
    db_path = gsv_dir / DB_CACHE_FILE

    if not db_path.exists():
        print(f"[AnyLoc] DB not found — running prepare_zed for {seq_dir.name} …")
        prepare_zed(seq_dir, gsv_dir=gsv_dir)

    db_descs, db_filenames, db_lats, db_lons = _load_database(db_path)
    print(f"[AnyLoc] Loaded DB: {len(db_filenames)} reference images")
    if use_gps_prior:
        print(f"[AnyLoc] GPS-constrained retrieval  radius={search_radius_m:.0f}m")

    device    = "cuda" if torch.cuda.is_available() else "cpu"
    extractor = _load_extractor(device)
    vlad      = _make_vlad(gsv_dir / VOCAB_FILE)

    entries = load_sequence_zed(seq_dir, verbose=False)
    if num_samples is not None and num_samples < len(entries):
        idx     = np.linspace(0, len(entries) - 1, num_samples, dtype=int)
        entries = [entries[i] for i in idx]
    print(f"[AnyLoc] Evaluating {len(entries)} ZED frames…")

    result_dict: dict = {}
    n_radius_empty = 0
    n_exceptions   = 0
    start = time.time()

    for i, entry in enumerate(entries):
        print(f"\r  frame {i+1}/{len(entries)}", end="", flush=True)
        # Ground truth is used ONLY for error_d computation — never as prior.
        gt_lat = entry.get("gt_lat", entry["latitude"])
        gt_lon = entry.get("gt_lon", entry["longitude"])

        try:
            q_desc = _extract_vlad(extractor, vlad,
                                   Path(entry["image_path"]), device)

            if use_gps_prior:
                prior_lat = entry.get("gps_lat")
                prior_lon = entry.get("gps_lon")
                prior_lat = float(prior_lat) if prior_lat is not None else None
                prior_lon = float(prior_lon) if prior_lon is not None else None
            else:
                prior_lat = prior_lon = None

            nn_result = _nearest_neighbor(
                q_desc, db_descs, db_lats, db_lons,
                prior_lat, prior_lon, search_radius_m,
            )
            if nn_result is None:
                n_radius_empty += 1
                raise ValueError("GPS radius empty — no reference within radius")

            nn_idx, score = nn_result
            match_name    = db_filenames[nn_idx]
            pred_lat, pred_lon, pred_yaw = _parse_gsv_filename(match_name)

            if pred_lat is None:
                raise ValueError(f"Could not parse lat/lon from {match_name}")

            error_d = haversine_distance(pred_lat, pred_lon, gt_lat, gt_lon)
            result_dict[entry["filename"]] = {
                "lat":        pred_lat,
                "lon":        pred_lon,
                "yaw":        pred_yaw,
                "gt_lat":     gt_lat,
                "gt_lon":     gt_lon,
                "gt_yaw":     entry.get("gt_yaw") or entry.get("heading"),
                "error_d":    error_d,
                "db_match":   match_name,
                "db_score":   score,
                "_seq_order": i,
            }
        except Exception as exc:
            if n_exceptions == 0:
                print(f"\n[AnyLoc] first exception at {entry['filename']}: {exc}")
            n_exceptions += 1
            result_dict[entry["filename"]] = {
                "gt_lat":     gt_lat,
                "gt_lon":     gt_lon,
                "gt_yaw":     entry.get("gt_yaw") or entry.get("heading"),
                "_seq_order": i,
            }

    print()
    elapsed = time.time() - start
    fps   = len(entries) / elapsed if elapsed > 0 else 0.0
    n_loc = sum(1 for v in result_dict.values()
                if isinstance(v, dict) and v.get("lat") is not None)

    result_dict.update({
        "fps":              fps,
        "model":            "AnyLocGPS+" if use_gps_prior else "AnyLoc",
        "mode":             "retrieval_gps" if use_gps_prior else "retrieval",
        "frames_attempted": len(entries),
        "frames_localized": n_loc,
        "segment_success_rate": n_loc / len(entries) * 100 if entries else 0.0,
    })
    print(f"[AnyLoc] {n_loc}/{len(entries)} localizations  FPS={fps:.1f}")
    if use_gps_prior:
        print(f"[AnyLoc] radius_empty={n_radius_empty}  exceptions={n_exceptions - n_radius_empty}")
    elif n_exceptions:
        print(f"[AnyLoc] exceptions={n_exceptions}")
    out_label = "anyloc_gps" if use_gps_prior else "anyloc"
    evaluate(result_dict, seq_dir / "results" / out_label, sequential=False)
    return result_dict


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AnyLoc retrieval localization")
    parser.add_argument("--dataset",  required=True, choices=["orc", "mapillary", "mgl"])
    parser.add_argument("--prepare",  action="store_true",
                        help="Build VLAD descriptor DB for the reference images")
    parser.add_argument("--force",    action="store_true",
                        help="Rebuild DB even if cache already exists")
    parser.add_argument("--seq",      default="2014-06-23-15-46-19",
                        help="ORC sequence name (--dataset orc)")
    parser.add_argument("--camera",   default=None,
                        help="ORC camera (default: DEFAULT_CAMERA)")
    parser.add_argument("--city",     default="Barcelona",
                        help="Mapillary city folder name (--dataset mapillary)")
    parser.add_argument("--scene",    default=None,
                        help="MGL scene folder name (--dataset mgl)")
    parser.add_argument("--num-samples", type=int, default=None,
                        help="Evaluate only this many frames (None = all)")
    parser.add_argument("--domain",   default=DOMAIN,
                        choices=["aerial", "indoor", "urban"])
    args = parser.parse_args()

    from orc import ORC_ROOT

    if args.dataset == "orc":
        seq_dir = ORC_ROOT / args.seq
        if args.prepare or args.force:
            prepare_orc(seq_dir, camera=args.camera, force=args.force)
        evaluate_orc(seq_dir, camera=args.camera,
                     num_samples=args.num_samples, domain=args.domain)

    elif args.dataset == "mapillary":
        city_dir = _REPO_ROOT / "data" / "Mapillary" / args.city
        if args.prepare or args.force:
            prepare_mapillary(city_dir, force=args.force)
        evaluate_mapillary(city_dir, num_samples=args.num_samples,
                           domain=args.domain)

    elif args.dataset == "mgl":
        if args.scene is None:
            parser.error("--scene is required for --dataset mgl")
        scene_dir = _REPO_ROOT / "data" / "MGL" / args.scene
        evaluate_mgl(scene_dir, num_samples=args.num_samples, domain=args.domain)
