import sys
import csv
import json
import math
import shutil
import traceback
import numpy as np
from pathlib import Path

# Make features/ importable when running from grab_and_play/
_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "features"))

import spotter_wrapper
from spotter_wrapper import spotter_sequential_run, spotter_single_run
from utils import extract_metrics, load_camera_intrinsics
"""
Localization script for grab_and_play sequences.
Mirror of MGL_localization.py / mapillary_localization.py for real ZED captures.

Sequence layout
---------------
grab_and_play/sequences/<name>/
    data.csv          — per-frame GPS, fused position, IMU, VIO
    images/left/      — left (front-facing) camera images

The GSV feature database must already be built for the target location:
    python features/MGL_wrapper.py --loc <location> --download --segment --extract

Usage
-----
Set LOC, SEQUENCE, MODEL, MODE at the bottom and run:
    cd features && python ../grab_and_play/localization.py
"""


# ── Sequence loader ────────────────────────────────────────────────────────────

def load_sequence_grab_and_play(
    seq_path: Path,
    camera: str = "left",
    verbose: bool = True,
    ) -> list[dict]:
    """
    Load a grab_and_play sequence from data.csv and return a list of frame dicts
    compatible with the Spotter pipeline.

    Position: gps_lat / gps_lon from the CSV (raw GPS only).
    GPS noise: gps_accuracy_m stored per-entry for use as prior_noise_m.
    Heading: derived from bearing between consecutive GPS fixes.

    Frames where gps_lat / gps_lon are missing or non-finite are skipped.

    Each returned dict has:
        filename        — e.g. "000042.png"
        image_path      — absolute path to the image file
        latitude        — degrees (raw GPS)
        longitude       — degrees (raw GPS)
        gps_accuracy_m  — GPS accuracy in metres (from data.csv)
        heading         — compass degrees (0 = N, 90 = E), or None
        K               — 3×3 camera matrix (np.float32) for this camera/resolution
        distCoeffs      — distortion coefficients (np.float32)
    """
    seq_path = Path(seq_path)
    csv_path = seq_path / "data.csv"
    images_dir = seq_path / "images" / camera

    # Map camera side → calibration section (images are 1280×720 = HD)
    _section_map = {"left": "LEFT_CAM_HD", "right": "RIGHT_CAM_HD"}
    section = _section_map.get(camera, "LEFT_CAM_HD")
    _cfg_path = str(_REPO_ROOT / "config" / "SN16094143.conf")
    K, distCoeffs = load_camera_intrinsics(section, cfg_path=_cfg_path)

    if not csv_path.exists():
        raise RuntimeError(f"data.csv not found in {seq_path}")

    rows = []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    entries = []
    for row in rows:
        try:
            lat = float(row["gps_lat"])
            lon = float(row["gps_lon"])
        except (ValueError, KeyError):
            continue
        if not (math.isfinite(lat) and math.isfinite(lon)):
            continue

        try:
            accuracy = float(row["gps_accuracy_m"])
        except (ValueError, KeyError):
            accuracy = 10.0   # safe default

        img_file = Path(row.get(f"image_{camera}", "")).name   # e.g. "000042.png"
        img_path = images_dir / img_file
        if not img_path.exists():
            continue

        entries.append({
            "filename":       img_file,
            "image_path":     str(img_path),
            "latitude":       lat,
            "longitude":      lon,
            "gps_accuracy_m": accuracy,
            "heading":        None,   # filled in below
            "K":              K.astype(np.float32),
            "distCoeffs":     distCoeffs.astype(np.float32),
            "K_hw":           (720, 1280),   # calibration resolution (H, W)
        })

    # Derive heading from bearing between consecutive GPS fixes
    for i in range(len(entries) - 1):
        lat1, lon1 = entries[i]["latitude"],     entries[i]["longitude"]
        lat2, lon2 = entries[i + 1]["latitude"], entries[i + 1]["longitude"]
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        if abs(dlat) + abs(dlon) > 1e-7:   # only when position actually changed
            bearing = math.degrees(math.atan2(dlon * math.cos(math.radians(lat1)), dlat))
            entries[i]["heading"] = (bearing + 360) % 360

    if len(entries) >= 2 and entries[-1]["heading"] is None:
        entries[-1]["heading"] = entries[-2]["heading"]

    if verbose:
        accs = [e["gps_accuracy_m"] for e in entries]
        print(f"Grab-and-play sequence loaded: {len(entries)} valid frames from '{seq_path.name}'.")
        print(f"  GPS accuracy — mean: {np.mean(accs):.1f} m  median: {np.median(accs):.1f} m  "
              f"min: {np.min(accs):.1f} m  max: {np.max(accs):.1f} m")

    return entries


def save_spotter_results(result: dict, seq_path: Path) -> Path:
    """
    Write per-frame Spotter predictions to <seq_path>/spotter_results.csv.
    Columns: frame_id, filename, spotter_lat, spotter_lon, spotter_yaw
    Returns the path to the saved file.
    """
    out_path = Path(seq_path) / "spotter_results.csv"
    fields = ["frame_id", "filename", "spotter_lat", "spotter_lon", "spotter_yaw"]

    rows = []
    for fname, entry in result.items():
        if not isinstance(entry, dict):
            continue
        lat = entry.get("lat")
        lon = entry.get("lon")
        if lat is None or lon is None:
            continue
        try:
            frame_id = int(Path(fname).stem)
        except ValueError:
            frame_id = None
        rows.append({
            "frame_id":    frame_id,
            "filename":    fname,
            "spotter_lat": lat,
            "spotter_lon": lon,
            "spotter_yaw": entry.get("yaw"),
        })

    rows.sort(key=lambda r: (r["frame_id"] is None, r["frame_id"]))

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    print(f"  Spotter results saved → {out_path.name}  ({len(rows)} frames)")
    return out_path


def list_grab_and_play_sequences(sequences_root: Path | None = None) -> list[Path]:
    """Return sorted list of sequence paths under grab_and_play/sequences/."""
    if sequences_root is None:
        sequences_root = Path(__file__).parent / "sequences"
    return sorted(p for p in sequences_root.iterdir() if p.is_dir() and (p / "data.csv").exists())


def _median_gps_noise(seq_path: Path, camera: str = "left") -> float:
    """Read data.csv and return the median gps_accuracy_m across valid frames."""
    entries = load_sequence_grab_and_play(seq_path, camera=camera, verbose=False)
    accs = [e["gps_accuracy_m"] for e in entries if math.isfinite(e["gps_accuracy_m"])]
    return float(np.median(accs)) if accs else 10.0


# ── Single-sequence runner ─────────────────────────────────────────────────────

def _run_sequence(
    gsv_base_path: Path,
    seq_path: Path,
    model: str,
    mode: str,
    camera: str = "left",
) -> dict | None:
    """
    Patch the module-level loader so spotter_{single,sequential}_run use the
    grab-and-play CSV loader, then run the requested model/mode.
    prior_noise_m is set to the median GPS accuracy of the sequence.
    Returns the result dict.
    """
    prior_noise_m = _median_gps_noise(seq_path, camera=camera)
    print(f"  GPS prior noise: {prior_noise_m:.1f} m (median accuracy)")

    spotter_wrapper.load_sequence = (
        lambda *_, **kw: load_sequence_grab_and_play(seq_path, camera=camera, **kw)
    )

    if model == "Spotter":
        if mode == "single":
            results = spotter_single_run(
                gsv_base_path,
                prior_noise_m=prior_noise_m,
                num_frames=200,
                search_radius_meters=prior_noise_m + 10,
                building_restriction=True,
                verbose=True,
                log=False,
            )
        else:
            results = spotter_sequential_run(
                gsv_base_path,
                num_segments=300,
                mode=mode,
                prior_noise_m=prior_noise_m,
                recovery=True,
                building_restriction=True,
                plot=False,
                verbose=False,
                log=False,
            )

        return results
    
    raise ValueError(f"Unknown MODEL '{model}'. Choose 'Spotter'."
                     " (grid search → run features/spotter_grid_search.py)")


# ── Main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    # ── Configuration ────────────────────────────────────────────────────────
    LOC      = "patent"              # GSV location name under data/<LOC>/
    MODEL    = "Spotter"             # "Spotter" | "GridSearch"
    MODE     = "gps_on"              # "gps_on" | "gps_off" | "single"
    SEQUENCE = "20260507_173219"     # sequence folder name, or None for all
    CAMERA   = "left"                # "left" (front-facing)
    # ─────────────────────────────────────────────────────────────────────────

    gsv_base = Path(f"../data/{LOC}")
    seq_root = Path(__file__).parent / "sequences"

    if SEQUENCE is not None:
        seq_path = seq_root / SEQUENCE
        print(f"Running on sequence '{SEQUENCE}'")
        result = _run_sequence(gsv_base, seq_path, MODEL, MODE, camera=CAMERA)
        if result is not None:
            save_spotter_results(result, seq_path)

    else:
        sequences = list_grab_and_play_sequences(seq_root)
        print(f"Running on all {len(sequences)} sequences")
        all_results = {}

        results_dir = gsv_base / "results"
        plots_dir   = results_dir / f"grab_and_play_{MODEL}_{MODE}_plots"
        results_dir.mkdir(parents=True, exist_ok=True)
        plots_dir.mkdir(parents=True, exist_ok=True)

        for i, seq_path in enumerate(sequences, 1):
            seq_name = seq_path.name
            print(f"\n[{i}/{len(sequences)}] Sequence: {seq_name}")
            try:
                result = _run_sequence(gsv_base, seq_path, MODEL, MODE, camera=CAMERA)
                if result is not None:
                    all_results[seq_name] = extract_metrics(result)
                    save_spotter_results(result, seq_path)

                    src = gsv_base / "results_spotter" / "trajectory_comparison.png"
                    dst = plots_dir / f"trajectory_comparison_{seq_name}.png"
                    if src.exists():
                        shutil.copy2(src, dst)
                        print(f"  Trajectory plot saved → {dst.name}")
            except Exception as e:
                print(f"  ✗ Failed: {e}")
                traceback.print_exc()

        print(f"\nDone. {len(all_results)}/{len(sequences)} sequences completed.")

        if all_results:
            metric_keys = list(next(iter(all_results.values())).keys())
            averaged_seq = {}
            for k in metric_keys:
                vals = [m[k] for m in all_results.values() if m.get(k) is not None]
                averaged_seq[k] = float(np.mean(vals)) if vals else None

            print(f"\n{'='*50}")
            print(f"  Averaged over {len(all_results)} sequences")
            print(f"{'='*50}")
            for k, v in averaged_seq.items():
                print(f"  {k:<20s}: {v:.3f}" if v is not None else f"  {k:<20s}: N/A")

            out = {
                "loc": LOC, "model": MODEL, "mode": MODE,
                "n_sequences": len(all_results),
                "per_sequence": all_results,
                "averaged_sequences": averaged_seq,
            }
            save_path = results_dir / f"grab_and_play_{MODEL}_{MODE}_all_sequences.json"
            with open(save_path, "w") as f:
                json.dump(out, f, indent=2)
            print(f"\nResults saved to: {save_path}")
