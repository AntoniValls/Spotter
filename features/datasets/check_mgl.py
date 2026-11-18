#!/usr/bin/env python3
"""
Inspect an MGL sequence: show a video of its frames with stats overlay.

Usage
-----
    cd features && python datasets/check_mgl.py --city avignon --seq xqpJmKThQPrLRcFgtrexNr
    cd features && python datasets/check_mgl.py --city avignon            # lists all sequences
    cd features && python datasets/check_mgl.py --city avignon --seq xqpJmKThQPrLRcFgtrexNr --fps 5
    cd features && python datasets/check_mgl.py --city avignon --seq xqpJmKThQPrLRcFgtrexNr --save
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

_ROOT      = Path(__file__).resolve().parents[2]
_DATA_ROOT = _ROOT / "data" / "MGL"

for _p in [str(_ROOT), str(_ROOT / "features")]:
    if _p not in sys.path:
        sys.path.insert(0, _p)


# ── Stats helpers ─────────────────────────────────────────────────────────────

def _seq_stats(entries: list[dict]) -> dict:
    """Compute statistics for a sequence of entries."""
    n = len(entries)
    times = [e["capture_time"] for e in entries if e.get("capture_time") is not None]
    if len(times) >= 2:
        diffs_ms = np.diff(times)
        diffs_ms = diffs_ms[diffs_ms > 0]
        gaps = diffs_ms / 1000.0  # seconds
    else:
        gaps = np.array([])

    lats = [e["lat"] for e in entries]
    lons = [e["lon"] for e in entries]

    # Rough route length via haversine sum
    route_m = 0.0
    for i in range(1, len(lats)):
        dlat = np.radians(lats[i] - lats[i-1])
        dlon = np.radians(lons[i] - lons[i-1])
        a = np.sin(dlat/2)**2 + np.cos(np.radians(lats[i-1])) * np.cos(np.radians(lats[i])) * np.sin(dlon/2)**2
        route_m += 6371000 * 2 * np.arcsin(np.sqrt(a))

    return {
        "n_frames":    n,
        "route_m":     route_m,
        "gap_median":  float(np.median(gaps)) if len(gaps) else 0.0,
        "gap_mean":    float(np.mean(gaps))   if len(gaps) else 0.0,
        "gap_min":     float(gaps.min())      if len(gaps) else 0.0,
        "gap_max":     float(gaps.max())      if len(gaps) else 0.0,
        "duration_s":  float((times[-1] - times[0]) / 1000) if len(times) >= 2 else 0.0,
    }


def _draw_overlay(frame: np.ndarray, idx: int, entry: dict,
                  stats: dict, gap_s: float | None) -> np.ndarray:
    """Draw per-frame info overlay on a copy of frame."""
    img = frame.copy()
    h, w = img.shape[:2]

    # semi-transparent black bar at top
    bar_h = 80
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)

    font  = cv2.FONT_HERSHEY_SIMPLEX
    white = (255, 255, 255)
    cyan  = (255, 220, 0)
    small = 0.45
    med   = 0.52

    # Frame counter + GPS
    cv2.putText(img, f"Frame {idx+1}/{stats['n_frames']}",
                (8, 20), font, med, white, 1, cv2.LINE_AA)
    cv2.putText(img, f"GPS  {entry['lat']:.6f}, {entry['lon']:.6f}",
                (8, 40), font, small, cyan, 1, cv2.LINE_AA)

    # Gap to previous frame
    if gap_s is not None:
        color = (0, 200, 0) if gap_s <= 3.0 else (0, 100, 255) if gap_s <= 10.0 else (0, 0, 255)
        cv2.putText(img, f"Gap  {gap_s:.1f}s",
                    (8, 60), font, small, color, 1, cv2.LINE_AA)

    # Right side: sequence-level stats
    stats_lines = [
        f"Frames:  {stats['n_frames']}",
        f"Route:   {stats['route_m']:.0f} m",
        f"Gap med: {stats['gap_median']:.1f}s  mean: {stats['gap_mean']:.1f}s",
        f"Gap min: {stats['gap_min']:.1f}s  max: {stats['gap_max']:.1f}s",
        f"Duration:{stats['duration_s']:.0f}s",
    ]
    for li, line in enumerate(stats_lines):
        cv2.putText(img, line, (w - 260, 16 + li * 15),
                    font, 0.38, (200, 200, 200), 1, cv2.LINE_AA)

    # Bottom progress bar
    bar_y = h - 6
    progress = int(w * (idx + 1) / stats["n_frames"])
    cv2.rectangle(img, (0, bar_y - 4), (w, bar_y + 4), (50, 50, 50), -1)
    cv2.rectangle(img, (0, bar_y - 4), (progress, bar_y + 4), (0, 180, 255), -1)

    return img


# ── Sequence loader ───────────────────────────────────────────────────────────

def _load_sequence(city: str, seq_id: str) -> tuple[list[dict], str]:
    """
    Load entries for a front sequence.  Returns (entries, seq_key).
    """
    dump_path = _DATA_ROOT / city / "dump.json"
    if not dump_path.exists():
        raise FileNotFoundError(f"dump.json not found: {dump_path}")

    with open(dump_path) as f:
        dump = json.load(f)

    seq_key = f"{seq_id}_front"
    if seq_key not in dump:
        raise KeyError(f"Sequence '{seq_key}' not found in {dump_path}")

    views    = dump[seq_key].get("views", {})
    seq_root = _DATA_ROOT / city / "mapillary_images" / "sequences" / seq_id
    if not seq_root.exists():
        seq_root = _DATA_ROOT / city / "mapillary_images"

    sorted_views = sorted(
        views.items(),
        key=lambda kv: (kv[1].get("index", 0), kv[1].get("capture_time", 0)),
    )

    entries = []
    for vname, view in sorted_views:
        candidates = [
            seq_root / f"{vname}_front.jpg",
            seq_root / f"{vname}.jpg",
            _DATA_ROOT / city / "mapillary_images" / f"{vname}.jpg",
        ]
        img_path = next((p for p in candidates if p.exists()), None)
        if img_path is None:
            continue
        gps = view.get("gps_position") or view.get("latlong")
        if gps is None or len(gps) < 2:
            continue
        entries.append({
            "img_path":    img_path,
            "lat":         float(gps[0]),
            "lon":         float(gps[1]),
            "capture_time": view.get("capture_time"),
        })

    return entries, seq_key


# ── List sequences ─────────────────────────────────────────────────────────────

def list_sequences(city: str) -> None:
    dump_path = _DATA_ROOT / city / "dump.json"
    if not dump_path.exists():
        print(f"No dump.json found for city '{city}'")
        return

    with open(dump_path) as f:
        dump = json.load(f)

    front_keys = sorted(k for k in dump if k.endswith("_front"))
    seq_base   = _DATA_ROOT / city / "mapillary_images" / "sequences"

    print(f"\n{'Sequence ID':<45} {'Frames':>7} {'Imgs':>5} {'Med(s)':>7} {'Mean(s)':>7} {'Max(s)':>7}")
    print("-" * 85)

    rows = []
    for fk in front_keys:
        seq_id = fk.replace("_front", "")
        views  = dump[fk].get("views", {})
        if len(views) < 2:
            continue

        sorted_views = sorted(views.items(),
                              key=lambda kv: (kv[1].get("index", 0), kv[1].get("capture_time", 0)))
        times = [v.get("capture_time") for _, v in sorted_views if v.get("capture_time") is not None]

        seq_root = seq_base / seq_id
        n_imgs = sum(
            1 for vn, _ in sorted_views
            if (seq_root / f"{vn}_front.jpg").exists() or (seq_root / f"{vn}.jpg").exists()
               or (_DATA_ROOT / city / "mapillary_images" / f"{vn}.jpg").exists()
        )

        if len(times) >= 2:
            diffs = np.diff(times)
            diffs = diffs[diffs > 0]
            med   = float(np.median(diffs) / 1000) if len(diffs) else 0.0
            mean  = float(np.mean(diffs) / 1000)   if len(diffs) else 0.0
            mx    = float(diffs.max() / 1000)       if len(diffs) else 0.0
        else:
            med = mean = mx = 0.0

        rows.append((med, seq_id, len(views), n_imgs, med, mean, mx))

    rows.sort()
    for _, seq_id, n_frames, n_imgs, med, mean, mx in rows:
        flag = " ✓" if n_imgs >= n_frames * 0.9 else ""
        print(f"{seq_id:<45} {n_frames:>7} {n_imgs:>5} {med:>7.1f} {mean:>7.1f} {mx:>7.1f}{flag}")

    print(f"\nTotal: {len(rows)} sequences. ✓ = ≥90% images present.")


# ── Main video player ─────────────────────────────────────────────────────────

def play(city: str, seq_id: str, fps: float = 3.0, save: bool = False,
         out_path: Path | None = None) -> None:

    print(f"Loading {city}/{seq_id} ...")
    entries, seq_key = _load_sequence(city, seq_id)

    if not entries:
        print("No valid entries found.")
        return

    stats = _seq_stats(entries)
    print(f"\n=== {seq_key} ===")
    print(f"  Frames:   {stats['n_frames']}")
    print(f"  Route:    {stats['route_m']:.0f} m")
    print(f"  Duration: {stats['duration_s']:.0f} s")
    print(f"  Gap:      median={stats['gap_median']:.1f}s  mean={stats['gap_mean']:.1f}s  "
          f"min={stats['gap_min']:.1f}s  max={stats['gap_max']:.1f}s")
    print()

    # Read first image to get display size
    first = cv2.imread(str(entries[0]["img_path"]))
    if first is None:
        print(f"Cannot read first image: {entries[0]['img_path']}")
        return
    h, w = first.shape[:2]
    # Limit display to 800px wide
    scale = min(1.0, 800 / w)
    disp_w, disp_h = int(w * scale), int(h * scale)

    writer = None
    if save:
        out = out_path or (_DATA_ROOT / city / "results" / f"check_{seq_id}.mp4")
        out.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out), fourcc, fps, (disp_w, disp_h))
        print(f"Saving to {out}")

    wait_ms = max(1, int(1000 / fps))
    times   = [e["capture_time"] for e in entries]

    cv2.namedWindow("MGL Viewer", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("MGL Viewer", disp_w, disp_h)

    for i, entry in enumerate(entries):
        img = cv2.imread(str(entry["img_path"]))
        if img is None:
            continue

        # Gap to previous frame
        gap_s = None
        if i > 0 and times[i] is not None and times[i-1] is not None:
            gap_s = (times[i] - times[i-1]) / 1000.0

        img = _draw_overlay(img, i, entry, stats, gap_s)

        if scale < 1.0:
            img = cv2.resize(img, (disp_w, disp_h), interpolation=cv2.INTER_AREA)

        cv2.imshow("MGL Viewer", img)

        if writer:
            writer.write(img)

        key = cv2.waitKey(wait_ms) & 0xFF
        if key == ord("q") or key == 27:   # q or Esc to quit
            break
        if key == ord(" "):                 # space to pause
            cv2.waitKey(0)
        if key == ord("f"):                 # f = step forward one frame (any key resumes)
            cv2.waitKey(0)

    if writer:
        writer.release()
        print(f"Saved: {out}")
    cv2.destroyAllWindows()


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Inspect an MGL sequence as a video.")
    ap.add_argument("--city",  default="avignon",  help="City folder under data/MGL/")
    ap.add_argument("--seq",   default=None,       help="Sequence ID (omit to list all)")
    ap.add_argument("--fps",   type=float, default=3.0, help="Playback speed (default 3)")
    ap.add_argument("--save",  action="store_true",    help="Save video to results/")
    ap.add_argument("--out",   default=None,           help="Output video path")
    args = ap.parse_args()

    if args.seq is None:
        list_sequences(args.city)
    else:
        out = Path(args.out) if args.out else None
        play(args.city, args.seq, fps=args.fps, save=args.save, out_path=out)
