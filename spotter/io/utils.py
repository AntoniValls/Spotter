# --------------------------------------------------------------------------------------
# Run directory and manifest helpers
# --------------------------------------------------------------------------------------
from pathlib import Path
import pickle
import re
import os, sys
from typing import List, Optional, Tuple, Union
from datetime import datetime, timezone
import json
from dataclasses import asdict
import subprocess

import cv2
from spotter.paths import DATA
import numpy as np
import torch

def load_image(path, resize: int = None) -> "torch.Tensor":
    """
    Faster drop-in replacement for lightglue.utils.load_image.

    Improvements over the original:
      - cv2.IMREAD_COLOR + cv2.cvtColor once  (vs BGR flip via numpy slice = extra copy)
      - resize BEFORE channel transpose        (operates on smaller HxW array)
      - torch.from_numpy + contiguous          (zero-copy from numpy buffer vs torch.tensor)
      - divide by 255 as float32 in-place      (vs float64 numpy divide then cast)

    Returns a float32 CxHxW tensor in [0, 1], same as the original.
    """
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Could not read image at {path}.")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)      # HxWx3, uint8

    if resize is not None:
        h, w = img.shape[:2]
        scale = resize / max(h, w)
        if scale < 1.0:                             # only downscale
            h_new = int(round(h * scale))
            w_new = int(round(w * scale))
            img = cv2.resize(img, (w_new, h_new), interpolation=cv2.INTER_AREA)

    img = np.ascontiguousarray(img.transpose(2, 0, 1))   # CxHxW, uint8
    tensor = torch.from_numpy(img).float().mul_(1.0 / 255.0)
    return tensor


def progress_bar(percent_done, bar_length=50):
    # Display a progress bar
    done_length = int(bar_length * percent_done / 100)
    bar = '=' * done_length + '-' * (bar_length - done_length)
    sys.stdout.write('[%s] %i%s\r' % (bar, percent_done, '%'))
    sys.stdout.flush()

def create_run_dir(
    end_latlon: Tuple[float, float],
    base: str = str(DATA)
) -> str:
    """
    Create a unique, descriptive run directory under `base`.

    Directory name encodes end point and enabled flags.
    """
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    lat, lon = end_latlon

    name = f"{ts}_to_{lat:.5f}_{lon:.5f}"
    run_dir = os.path.join(base, name)
    os.makedirs(run_dir, exist_ok=True)
    return run_dir

def write_manifest(
    run_dir: str,
    end_latlon: Union[Tuple[float, float], str],
    use_ekf: bool,
    use_boundary: bool,
    use_route_correction: bool,
    use_gps_prefilter: bool,
    filename: str,
    include_full_cfg: bool = True  # set False if you want a minimal manifest
) -> None:
    """Persist a JSON manifest describing the current run configuration."""
    manifest = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "end_latlon": (
            {"lat": float(end_latlon[0]), "lon": float(end_latlon[1])}
            if isinstance(end_latlon, (tuple, list)) and len(end_latlon) == 2
            else {"address": str(end_latlon)}
        ),
        "use_ekf": use_ekf,
        "use_boundary": use_boundary,
        "use_route_correction": use_route_correction,
        "use_gps_prefilter": use_gps_prefilter,
        "filename": filename,
    }
    
    # Add git commit
    try:
        git_rev = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
        manifest["git_commit"] = git_rev
    except Exception:
        pass

    if include_full_cfg:
        try:
            # Requires CFG to be a dataclass tree (it is)
            from config.settings import CFG  # or import from your scope
            manifest["CFG"] = asdict(CFG)
        except Exception as e:
            manifest["CFG_dump_error"] = str(e)

    with open(os.path.join(run_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def parse_sequence_file(file_path: str, sequence_name: str) -> List[Tuple[float, float]]:
        """
        Parses the IRI_sequences_GT.txt file to extract lat/lon for a specific sequence.
        """
        with open(file_path, 'r') as f:
            content = f.read()

        # Split by the header pattern "type latitude..." to isolate blocks
        blocks = re.split(r'type\s+latitude\s+longitude\s+name\s+desc', content)
        
        target_coords = []
        for block in blocks:
            if sequence_name in block:
                # Extract all lat/lon pairs from this block
                # Matches: T <lat> <lon>
                lines = block.strip().split('\n')
                for line in lines:
                    parts = line.split()
                    if len(parts) >= 3 and parts[0] == 'T':
                        try:
                            lat, lon = float(parts[1]), float(parts[2])
                            target_coords.append((lat, lon))
                        except ValueError:
                            continue
                break
        
        if not target_coords:
            raise ValueError(f"Sequence {sequence_name} not found in {file_path}")
            
        return target_coords

def parse_feature_filename(filename):
    """
    Parse lat/lon from filename format: features_image_{lat}_{lon}_{heading}_{date}.pkl
    Returns (lat, lon, heading) or None if parsing fails.
    """
    try:
        parts = filename.replace('.pkl', '').split('_')
        # Expected format: features_image_LAT_LON_HEADING_DATE
        if len(parts) >= 5 and parts[0] == 'features' and parts[1] == 'image':
            lat = float(parts[2])
            lon = float(parts[3])
            heading = float(parts[4])
            return lat, lon, heading
    except (ValueError, IndexError):
        pass
    return None

def get_prior_from_gt(file_path, seq_id):
        """
        Parses the GT file to find the latitude and longitude for a specific IRI sequence.
        """
        target_name = f"IRI_{seq_id}"
        try:
            with open(file_path, 'r') as f:
                for line in f:
                    # Look for the line that contains our target sequence name
                    if target_name in line:
                        parts = line.split()
                        # Based on your format: type(0) lat(1) lon(2) name(3)
                        lat = float(parts[1])
                        lon = float(parts[2])

                        # Searches for a number followed by 'km' in the description
                        km_match = re.search(r"Length:\s+([\d.]+)\s+km", line)
                        if km_match:
                            # Convert km to meters and add a buffer (e.g., +200m) 
                            # so the search area covers the whole path.
                            length_km = float(km_match.group(1))
                            radius = (length_km * 1000) + 100.0 
                        else:
                            radius = 500.0 # Fallback default
                            
                        return (lat, lon), radius
                    
        except Exception as e:
            print(f"Error reading GT file: {e}")
        return None, 500.0

def load_pkl(pkl_path: str) -> Optional[dict]:
    """Load one GSV feature pickle.  Returns None if malformed.

    Supports two on-disk formats:
    - Compact (new): parallel numpy arrays with float16 descriptors.
    - Legacy: list-of-dicts under 'features_3d'.
    """
    with open(pkl_path, "rb") as fh:
        data = pickle.load(fh)

    if "image_info" not in data:
        return None

    try:
        if "kpts" in data:
            # Compact format — descriptors stored as float16, cast to float32 for LightGlue
            ref_world  = data["world"].astype(np.float32)          # [N, 3]
            ref_kpts   = data["kpts"].astype(np.float32)           # [N, 2]
            ref_desc   = data["descs"].astype(np.float32)          # [N, 256]
            ref_scores = data["scores"].astype(np.float32)         # [N]
        elif "features_3d" in data:
            # Legacy list-of-dicts format
            ref_world, ref_kpts, ref_desc, ref_scores = [], [], [], []
            for f3 in data["features_3d"]:
                wc = f3["world_coords"]
                ref_world.append([float(wc["lat"]), float(wc["lon"]), float(wc["alt"])])
                ref_kpts.append(f3["keypoint_2d"])
                ref_desc.append(f3["descriptor"])
                ref_scores.append(f3["score"])
            ref_world  = np.asarray(ref_world,  dtype=np.float32)
            ref_kpts   = np.stack(ref_kpts,   axis=0).astype(np.float32)
            ref_desc   = np.stack(ref_desc,   axis=0).astype(np.float32)
            ref_scores = np.stack(ref_scores, axis=0).astype(np.float32)
        else:
            return None
    except Exception:
        return None

    return {
        "pkl_path":   pkl_path,
        "image_info": data["image_info"],
        # LightGlue tensors (CPU; moved to device inside engine)
        "ref_world":  ref_world,
        "ref_kpts":   ref_kpts[None],    # [1, N, 2]
        "ref_desc":   ref_desc[None],    # [1, N, D]
        "ref_scores": ref_scores[None],  # [1, N]
        # Global descriptor — None for pkls without NetVLAD
        "netvlad":    data.get("netvlad"),  # [4096] float32 or None
    }

def print_timings(t: dict) -> None:
    """Print a compact timing table to stdout."""
    total = t.get("total_ms", 0)
    rows = [
        ("OSM refresh",        t.get("osm_refresh_ms", 0)),
        ("Building seg",       t.get("building_seg_ms", 0)),
        ("Feature extract",    t.get("feature_extract_ms", 0)),
        ("Proximity filter",   t.get("proximity_filter_ms", 0)),
        ("Global desc pre-filter", t.get("global_prefilter_ms", 0)),
        (f"Matching loop (N={t.get('matching_loop_n',0)}, found={t.get('candidates_found',0)})",
                               t.get("matching_loop_ms", 0)),
        ("Geo validation",     t.get("geo_validation_ms", 0)),
        ("Aggregation",        t.get("aggregation_ms", 0)),
        ("PnP",                t.get("pnp_ms", 0)),
        ("Building refine",    t.get("building_refine_ms", 0)),
    ]
    bar_width = 31
    print("\n┌" + "─" * 85 + "┐")
    print(f"│  {'Stage':<36} {'ms':>6}  {'%':>5}  {'bar':<{bar_width}}│")
    print("├" + "─" * 85 + "┤")
    for label, ms in rows:
        if ms < 0.01:
            continue
        pct = ms / total * 100 if total > 0 else 0
        filled = int(pct / 100 * bar_width)
        bar = "█" * filled + "░" * (bar_width - filled)
        print(f"│  {label:<36} {ms:>6.1f}  {pct:>4.1f}%  {bar}│")
    print("├" + "─" * 85 + "┤")
    print(f"│  {'TOTAL':<36} {total:>6.1f}  100.0%  {'':<{bar_width-1}}│")
    print("└" + "─" * 85 + "┘\n")


# --------------------------------------------------------------------------------------
# LOGGING UTILS
# --------------------------------------------------------------------------------------
class Tee:
    """
    Mirror stdout to a log file while keeping console output.

    Usage:
        tee = Tee(Path("data/logs/run.log"))
        ...                      # all print() calls go to console + file
        tee.close()

    Or as a context manager:
        with Tee(Path("data/logs/run.log")):
            ...
    """

    def __init__(self, log_path: Path):
        self._orig = sys.stdout
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(log_path, "w", buffering=1, encoding="utf-8")
        sys.stdout = self

    def write(self, data: str):
        self._orig.write(data)
        self._file.write(data)

    def flush(self):
        self._orig.flush()
        self._file.flush()

    def close(self):
        sys.stdout = self._orig
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()