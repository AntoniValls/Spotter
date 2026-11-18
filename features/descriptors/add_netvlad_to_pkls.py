#!/usr/bin/env python3
"""
Scan a features directory for pkl files that are missing a NetVLAD descriptor,
compute the descriptor from the stored image path, and update the pkl in-place.

Usage
-----
    cd /home/tvallsc/Documents/PCPP-IRI
    python features/add_netvlad_to_pkls.py --features_dir data/test/features
    python features/add_netvlad_to_pkls.py --features_dir data/GSV_related/features --batch_size 32
"""
import argparse
import pickle
import sys
import tempfile
import os
from pathlib import Path

import tqdm

_REPO_ROOT = Path(__file__).resolve().parents[2]   # repo root (file is at features/descriptors/)
_FEAT_ROOT  = _REPO_ROOT / "features"
_DESC_DIR   = _FEAT_ROOT / "descriptors"
for _p in [str(_REPO_ROOT), str(_FEAT_ROOT), str(_DESC_DIR)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from netvlad import NetVLADExtractor


def resolve_image_path(raw_path: str, features_dir: Path | None = None) -> Path | None:
    """Try several base directories to locate the image file."""
    p = Path(raw_path)
    filename = p.name

    # If the stored path contains a `data/` segment, try inserting `Mapillary`
    # right after it (handles paths recorded before the Mapillary subfolder existed).
    parts = p.parts
    mapillary_candidates = []
    for i, part in enumerate(parts):
        if part == "data":
            patched = Path(*parts[:i+1]) / "Mapillary" / Path(*parts[i+1:])
            mapillary_candidates.append(patched)
            mapillary_candidates.append(_REPO_ROOT / patched)
            break

    # Sibling images/ folder: features are stored next to images/ in the same parent dir.
    # Handles relocated datasets where the stored path no longer resolves.
    sibling_candidates = []
    if features_dir is not None:
        sibling_candidates.append(features_dir.parent / "images" / filename)

    candidates = [
        p,                                    # absolute or already correct cwd
        _FEAT_ROOT / p,                       # relative to features/ (how gsv_exploit stores it)
        _REPO_ROOT / p,                       # relative to repo root
        *mapillary_candidates,
        *sibling_candidates,
    ]

    for c in candidates:
        try:
            resolved = c.resolve()
            if resolved.exists():
                return resolved
        except Exception:
            continue
    return None


def needs_netvlad(rec: dict) -> bool:
    return rec.get("netvlad") is None


def update_pkl(path: Path, desc) -> None:
    """Atomically write the updated pkl (temp file + rename)."""
    with open(path, "rb") as f:
        rec = pickle.load(f)
    rec["netvlad"] = desc
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(rec, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser(description="Add NetVLAD descriptors to pkl feature files")
    ap.add_argument("--features_dir", required=True,
                    help="Directory containing features_*.pkl files")
    ap.add_argument("--batch_size", type=int, default=16,
                    help="Images per GPU batch (default 16)")
    ap.add_argument("--model_name", default="VGG16-NetVLAD-Pitts30K",
                    help="hloc NetVLAD model name")
    args = ap.parse_args()

    features_dir = Path(args.features_dir)
    if not features_dir.is_absolute():
        features_dir = (_REPO_ROOT / features_dir).resolve()

    pkl_files = sorted(features_dir.glob("features_*.pkl"))
    if not pkl_files:
        print(f"No features_*.pkl files found in {features_dir}")
        sys.exit(1)

    print(f"Found {len(pkl_files)} pkl files in {features_dir}")

    # Identify which files need updating
    to_update: list[tuple[Path, Path]] = []  # (pkl_path, image_path)
    missing_image: list[Path] = []

    for pkl_path in tqdm.tqdm(pkl_files, desc="Scanning", unit="pkl"):
        with open(pkl_path, "rb") as f:
            rec = pickle.load(f)
        if not needs_netvlad(rec):
            continue
        img_path = resolve_image_path(rec["image_info"]["filepath"], features_dir)
        if img_path is None:
            missing_image.append(pkl_path)
            continue
        to_update.append((pkl_path, img_path))

    print(f"\n  Already have NetVLAD : {len(pkl_files) - len(to_update) - len(missing_image)}")
    print(f"  Need update          : {len(to_update)}")
    print(f"  Image not found      : {len(missing_image)}")

    if missing_image:
        print("\nWarning — could not locate images for:")
        for p in missing_image[:10]:
            print(f"  {p.name}")
        if len(missing_image) > 10:
            print(f"  … and {len(missing_image) - 10} more")

    if not to_update:
        print("\nAll pkl files already have NetVLAD descriptors. Nothing to do.")
        return

    print(f"\nLoading NetVLAD model ({args.model_name}) …")
    extractor = NetVLADExtractor(model_name=args.model_name)

    # Process in batches
    errors = 0
    for i in tqdm.tqdm(range(0, len(to_update), args.batch_size),
                       desc="Computing NetVLAD", unit="batch"):
        batch = to_update[i : i + args.batch_size]
        pkl_paths = [b[0] for b in batch]
        img_paths = [b[1] for b in batch]

        try:
            descs = extractor.describe_batch(img_paths, batch_size=args.batch_size)
        except Exception as e:
            print(f"\n[ERROR] batch {i//args.batch_size}: {e} — skipping")
            errors += 1
            continue

        for pkl_path, desc in zip(pkl_paths, descs):
            try:
                update_pkl(pkl_path, desc)
            except Exception as e:
                print(f"\n[ERROR] writing {pkl_path.name}: {e}")
                errors += 1

    updated = len(to_update) - errors * args.batch_size
    print(f"\nDone. Updated {max(updated, 0)}/{len(to_update)} pkl files.")
    if errors:
        print(f"  {errors} batch(es) failed — re-run to retry.")


if __name__ == "__main__":
    main()
