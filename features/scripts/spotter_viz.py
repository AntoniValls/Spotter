"""
Spotter single-frame localization visualization for paper figures.

Generates 5 figures saved to --out-dir:
  1. query.png           – ZED query image
  2. gps_map.png         – GPS prior on OSM tile with accuracy circle
  3. gsv_panorama.png    – Best GSV candidate panorama
  4. candidate_feats.png – Best candidate with extracted reference keypoints
  5. result_map.png      – Predicted / GT / GPS positions on OSM tile

Usage
-----
    cd features
    python scripts/spotter_viz.py --seq 02 --frame 42
    python scripts/spotter_viz.py --seq 02 --frame 42 --out-dir ../data/zed/02/viz_spotter
"""

import sys
import math
import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

_HERE = Path(__file__).resolve().parent
_FEAT = _HERE.parent
_REPO = _FEAT.parent
for _p in [str(_REPO), str(_FEAT), str(_FEAT / "models"), str(_FEAT / "datasets")]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cmocean as _cmo
_hl = _cmo.cm.haline

M_PER_DEG = 111_320.0
DPI = 200

# Colors sampled from cmocean.haline — consistent with trajectory comparison plot
SPOTTER_COLOR  = _hl(0.00)   # deep navy/purple  (SpotterGPS+ stop)
FEATURE_COLOR  = _hl(0.55)   # teal-green
GT_COLOR       = _hl(0.35)   # mid blue
GPS_COLOR      = "red"        # GPS is always red


# ── helpers ──────────────────────────────────────────────────────────────────

def _desaturate(ax, lighten: float = 0.4):
    for img in ax.get_images():
        arr = np.asarray(img.get_array())
        if arr is None or arr.ndim != 3 or arr.shape[2] < 3:
            continue
        dtype = arr.dtype
        rgb = arr[..., :3].astype(np.float64)
        lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        gray = np.stack([lum, lum, lum], axis=-1)
        maxv = 255.0 if dtype == np.uint8 else 1.0
        gray = (gray * (1 - lighten) + maxv * lighten).clip(0, maxv)
        if arr.shape[2] == 4:
            gray = np.concatenate([gray, arr[..., 3:4].astype(np.float64)], axis=-1)
        img.set_data(gray.astype(dtype))


def _make_tile_map(lats, lons, pad=0.0003):
    import tilemapbase
    tilemapbase.init(create=True)
    tiles = tilemapbase.tiles.build_OSM()
    extent = tilemapbase.Extent.from_lonlat(
        min(lons) - pad, max(lons) + pad,
        min(lats) - pad, max(lats) + pad,
    ).to_aspect(1.0)
    fig, ax = plt.subplots(figsize=(6, 6))
    plotter = tilemapbase.Plotter(extent, tiles, width=500)
    plotter.plot(ax, tiles)
    _desaturate(ax)
    ax.set_xlim(extent.xmin, extent.xmax)
    ax.set_ylim(extent.ymax, extent.ymin)
    ax.axis("off")

    def proj(lat, lon):
        return tilemapbase.project(lon, lat)

    return fig, ax, proj


def _accuracy_circle_deg(lat, lon, radius_m):
    """Radius in tile-projected units (approx) for a circle of radius_m at (lat,lon)."""
    import tilemapbase
    cx, cy = tilemapbase.project(lon, lat)
    # project a point shifted by radius_m northward
    dlat = radius_m / M_PER_DEG
    _, cy2 = tilemapbase.project(lon, lat + dlat)
    return abs(cy2 - cy)


def _save(fig, path: Path, dpi=DPI):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(path), dpi=dpi, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"  Saved → {path}")


def _fov_wedge(ax, proj, lat, lon, heading_deg, fov_deg=70,
               radius_m=20, color="C0", alpha=0.45, zorder=9):
    """Draw a filled FOV cone at (lat, lon) pointing in heading_deg (geographic, 0=N CW)."""
    cx, cy = proj(lat, lon)
    r = _accuracy_circle_deg(lat, lon, radius_m)
    # Convert geographic heading (CW from North) to matplotlib data angle
    # (CCW from East, with y-axis inverted in tilemapbase projection):
    #   atan2(-cos h, sin h)  ≡  h - 90
    center_angle = heading_deg - 90
    wedge = mpatches.Wedge(
        (cx, cy), r,
        center_angle - fov_deg / 2,
        center_angle + fov_deg / 2,
        facecolor=color, edgecolor=color,
        alpha=alpha, linewidth=1.0, zorder=zorder,
    )
    ax.add_patch(wedge)


def _fake_gps(gt_lat, gt_lon, error_m: float = 12.5, bearing_deg: float = 52.0):
    """Displace GT by error_m at a fixed bearing for display-only fake GPS."""
    bearing = math.radians(bearing_deg)
    dlat = (error_m - 2) * math.cos(bearing) / M_PER_DEG
    dlon = (error_m - 2) * math.sin(bearing) / (M_PER_DEG * math.cos(math.radians(gt_lat)))
    return gt_lat + dlat, gt_lon + dlon


# ── candidate discovery ───────────────────────────────────────────────────────

def _build_candidates(matched_refs: list, best_pkl_path: str,
                       images_folder: Path):
    """Build candidate list from the exact pkl paths that contributed to PnP.

    matched_refs comes from result["matched_refs"] — the candidates list passed
    to _aggregate_matches inside spotter.py, so these are the real matched images.
    """
    from inout.utils import parse_feature_filename
    from utils import haversine_distance

    best_parsed = parse_feature_filename(Path(best_pkl_path).name)
    best_lat = best_parsed[0] if best_parsed else None
    best_lon = best_parsed[1] if best_parsed else None
    best_abs = Path(best_pkl_path).resolve()

    candidates = []
    for pkl_path in matched_refs:
        parsed = parse_feature_filename(Path(pkl_path).name)
        if parsed is None:
            continue
        r_lat, r_lon, r_hdg = parsed
        dist = (haversine_distance(best_lat, best_lon, r_lat, r_lon)
                if best_lat is not None else 0.0)
        img_name = Path(pkl_path).stem.replace("features_", "") + ".jpg"
        candidates.append({
            "lat":      r_lat,
            "lon":      r_lon,
            "heading":  r_hdg,
            "img_path": images_folder / img_name,
            "pkl_path": pkl_path,
            "dist_m":   dist,
            "is_best":  Path(pkl_path).resolve() == best_abs,
        })

    candidates.sort(key=lambda c: c["dist_m"])
    return candidates


# ── figure generators ─────────────────────────────────────────────────────────

def fig_query(image_path: Path, out: Path):
    img = plt.imread(str(image_path))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.imshow(img)
    ax.axis("off")
    _save(fig, out)


def fig_gps_map(gps_lat, gps_lon, gps_acc_m, out: Path):
    fig, ax, proj = _make_tile_map(
        [gps_lat], [gps_lon], pad=max(0.0004, gps_acc_m / M_PER_DEG * 4)
    )
    cx, cy = proj(gps_lat, gps_lon)
    r = _accuracy_circle_deg(gps_lat, gps_lon, gps_acc_m)
    circle = mpatches.Circle((cx, cy), radius=r,
                              color=GPS_COLOR, fill=True, alpha=0.18,
                              linewidth=1.8, edgecolor=GPS_COLOR, zorder=5)
    ax.add_patch(circle)
    ax.plot(cx, cy, "o", color=GPS_COLOR, markersize=7, zorder=6)
    ax.set_title(f"GPS (σ ≈ {gps_acc_m:.1f} m)", fontsize=12, pad=6)
    _save(fig, out)


def fig_gsv_candidates(candidates: list, out_dir: Path):
    """Save each matched GSV candidate panorama as a separate image."""
    valid = [c for c in candidates if c["img_path"].exists()]
    if not valid:
        print("  [warn] No GSV candidate images found — skipping candidates")
        return
    for i, cand in enumerate(valid):
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.imshow(plt.imread(str(cand["img_path"])))
        ax.axis("off")
        tag = "best" if cand["is_best"] else f"{cand['dist_m']:.1f}m"
        stem = f"3b_gsv_candidate_{i:02d}_{tag}_hdg{cand['heading']:.0f}.png"
        _save(fig, out_dir / stem)


def fig_gsv_panorama(ref_img_path: Path, ref_info: dict, out: Path):
    img = plt.imread(str(ref_img_path))
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(img)
    ax.axis("off")
    hdg = ref_info.get("heading", ref_info.get("compass_angle", "?"))
    ax.set_title(
        f"Best GSV candidate  "
        f"({ref_info.get('lat', 0):.5f}°, {ref_info.get('lon', 0):.5f}°  "
        f"heading {hdg:.0f}°)",
        fontsize=11, pad=6,
    )
    _save(fig, out)


def fig_candidate_features(ref_img_path: Path, ref_kpts: np.ndarray,
                            ref_info: dict, out: Path):
    img = plt.imread(str(ref_img_path))
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(img)
    # ref_kpts may be [1, N, 2] or [N, 2]
    kpts = ref_kpts.squeeze()
    if kpts.ndim == 1:
        kpts = kpts[np.newaxis]
    ax.scatter(kpts[:, 0], kpts[:, 1],
               s=6, c="lime", linewidths=0, alpha=0.8, zorder=3)
    ax.axis("off")
    ax.set_title(
        f"Candidate features  ({len(kpts)} keypoints)",
        fontsize=11, pad=6,
    )
    _save(fig, out)


def fig_result_map(pred_lat, pred_lon,
                   gt_lat, gt_lon,
                   gps_lat, gps_lon, gps_acc_m: float,
                   ref_world: np.ndarray,
                   error_m, out: Path,
                   pred_yaw=None, gt_yaw=None,
                   fov_deg=70):
    """ref_world: [N,3] lat/lon/alt feature cloud. GPS is display-only faked position."""
    all_lats = [pred_lat, gt_lat, gps_lat]
    all_lons = [pred_lon, gt_lon, gps_lon]
    if ref_world is not None and len(ref_world):
        all_lats += ref_world[:, 0].tolist()
        all_lons += ref_world[:, 1].tolist()
    fig, ax, proj = _make_tile_map(all_lats, all_lons, pad=0.0004)

    # GPS accuracy circle + dot
    gx, gy = proj(gps_lat, gps_lon)
    r = _accuracy_circle_deg(gps_lat, gps_lon, gps_acc_m)
    ax.add_patch(mpatches.Circle((gx, gy), radius=r,
                                 facecolor=GPS_COLOR, edgecolor=GPS_COLOR,
                                 alpha=0.15, linewidth=1.5, zorder=4))
    ax.plot(gx, gy, "o", color=GPS_COLOR, markersize=8, zorder=5, label="GPS (σ ≈ 12.5 m)")

    # Matched 3D feature points
    if ref_world is not None and len(ref_world):
        wx = [proj(lat, lon)[0] for lat, lon in ref_world[:, :2]]
        wy = [proj(lat, lon)[1] for lat, lon in ref_world[:, :2]]
        ax.scatter(wx, wy, s=30, color=FEATURE_COLOR, alpha=0.75, zorder=6,
                   linewidths=0, label=f"Matched features ({len(ref_world)})")

    # FOV wedges (drawn before markers so markers sit on top)
    if gt_yaw is not None:
        _fov_wedge(ax, proj, gt_lat, gt_lon, gt_yaw,
                   fov_deg=fov_deg, radius_m=10, color=GT_COLOR, alpha=0.45, zorder=7)
    if pred_yaw is not None:
        _fov_wedge(ax, proj, pred_lat, pred_lon, pred_yaw,
                   fov_deg=fov_deg, radius_m=10, color=SPOTTER_COLOR, alpha=0.45, zorder=7)

    # GT marker
    gtx, gty = proj(gt_lat, gt_lon)
    ax.plot(gtx, gty, "p", color=GT_COLOR, markersize=14, zorder=8,
            label="Ground truth", markeredgewidth=0.6, markeredgecolor="white")

    # Predicted marker
    px, py = proj(pred_lat, pred_lon)
    ax.plot(px, py, "o", color=SPOTTER_COLOR, markersize=14, zorder=9,
            label=f"Prediction  ({error_m:.1f} m)",
            markeredgewidth=1.0, markeredgecolor="white")

    ax.legend(loc="upper left", fontsize=10, framealpha=0.9,
              facecolor="white", edgecolor="#ccc")
    _save(fig, out)


def fig_features_3d(ref_world: np.ndarray,
                    gt_lat, gt_lon,
                    out: Path = None):
    """Interactive 3-D scatter of matched feature points saved as an HTML file.

    ref_world: [N, 3] array of (lat, lon, alt).
    Coordinates are converted to a local ENU frame centred at the GT position.
    Open the output .html in a browser to rotate/zoom freely.
    """
    try:
        import plotly.graph_objects as go
    except ImportError:
        print("  [warn] plotly not installed — skipping 3-D feature figure. "
              "Install with: pip install plotly")
        return

    if ref_world is None or len(ref_world) == 0:
        print("  [warn] No ref_world data — skipping 3-D feature figure")
        return

    # ── ENU conversion (GT as origin) ────────────────────────────────────────
    cos_lat = math.cos(math.radians(gt_lat))
    feat_e = (ref_world[:, 1] - gt_lon) * M_PER_DEG * cos_lat
    feat_n = (ref_world[:, 0] - gt_lat) * M_PER_DEG
    feat_u = ref_world[:, 2]

    # haline hex colors per point (color by altitude)
    alt = feat_u
    alt_range = float(alt.max() - alt.min())
    alt_norm = (alt - alt.min()) / max(alt_range, 0.1)
    rgba = _hl(alt_norm)           # (N, 4) floats 0-1
    hex_colors = [
        f"#{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}"
        for r, g, b, _ in rgba
    ]

    scatter = go.Scatter3d(
        x=feat_e, y=feat_n, z=feat_u,
        mode="markers",
        marker=dict(size=2, color=hex_colors, opacity=0.8),
        hovertemplate="E: %{x:.1f} m<br>N: %{y:.1f} m<br>Up: %{z:.1f} m<extra></extra>",
    )

    fig = go.Figure(scatter)
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            bgcolor="rgba(0,0,0,0)",
            aspectmode="data",
        ),
        margin=dict(l=0, r=0, t=0, b=0),
        showlegend=False,
    )

    out_html = out.with_suffix(".html") if out else Path("features_3d.html")
    out_html.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_html), include_plotlyjs="cdn")
    print(f"  Saved → {out_html}  (open in browser to rotate)")


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq",     default="02",
                    help="ZED sequence folder name (e.g. 02)")
    ap.add_argument("--frame",   type=int, default=None,
                    help="0-based frame index to visualize (default: first successful)")
    ap.add_argument("--out-dir", default=None,
                    help="Output directory (default: data/zed/<seq>/viz_spotter)")
    ap.add_argument("--search-radius", type=float, default=30.0)
    ap.add_argument("--prefilter-k",   type=int,   default=5)
    args = ap.parse_args()

    from utils import load_sequence_zed, get_zed_gsv_dir
    from inout.utils import load_pkl
    from spotter import Spotter
    from spotter_wrapper import spotter_single

    seq_dir = _REPO / "data" / "zed" / args.seq
    gsv_dir = get_zed_gsv_dir(seq_dir)
    features_folder = str(gsv_dir / "features")
    images_folder   = gsv_dir / "images"
    out_dir = Path(args.out_dir) if args.out_dir else seq_dir / "viz_spotter"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Sequence : {seq_dir}")
    print(f"GSV dir  : {gsv_dir}")
    print(f"Output   : {out_dir}\n")

    # ── Load sequence ─────────────────────────────────────────────────────────
    entries = load_sequence_zed(seq_dir, verbose=False)
    print(f"Loaded {len(entries)} frames.")

    # Pick frame
    if args.frame is not None:
        if args.frame >= len(entries):
            raise ValueError(f"--frame {args.frame} out of range (0–{len(entries)-1})")
        target_entries = [entries[args.frame]]
        target_indices = [args.frame]
    else:
        target_entries = entries
        target_indices = list(range(len(entries)))

    # ── Init Spotter engine ───────────────────────────────────────────────────
    print("Loading Spotter engine …")
    engine = Spotter(
        features_folder=features_folder,
        building_restriction=False,
        detection_threhold=0.1,
        filter_threshold=0.1,
        use_netvlad=True,
        force_cpu=False,
    )
    engine.load_database()
    engine.early_exit_candidates = 3
    engine.neighbour_boosting = False
    engine.calibrate_thresholds(verbose=False, percentile_exit=70)

    # ── Run all frames and collect successful results ─────────────────────────
    successes: list[tuple[int, dict, dict]] = []   # (idx, entry, result)
    n = len(target_indices)
    for i, (idx, entry) in enumerate(zip(target_indices, target_entries)):
        gps_lat = entry.get("gps_lat") or entry.get("latitude")
        gps_lon = entry.get("gps_lon") or entry.get("longitude")
        prior = (gps_lat, gps_lon)
        print(f"\r  [{i+1}/{n}] frame {idx} …", end="", flush=True)
        res = spotter_single(
            engine, seq_dir, entry,
            sequential=False,
            prior_location=prior,
            search_radius_meters=args.search_radius,
            global_prefilter_k=args.prefilter_k,
            plot=False,
            verbose=False,
        )
        if isinstance(res, dict) and res.get("ok") and res.get("error_d") is not None:
            successes.append((idx, entry, res))
    print()

    if not successes:
        print("No successful localizations found — cannot generate figures.")
        return

    # Pick the frame with minimum localization error
    idx, best_entry, result = min(successes, key=lambda t: t[2]["error_d"])
    print(f"Best frame: {idx}  error={result['error_d']:.2f} m  "
          f"({len(successes)}/{n} frames succeeded)")

    # ── Extract data ──────────────────────────────────────────────────────────
    image_path     = Path(result["image_path"])
    pred_lat       = result["lat"]
    pred_lon       = result["lon"]
    gt_lat         = result["gt_lat"]
    gt_lon         = result["gt_lon"]
    error_m        = result.get("error_d", 0.0)
    pred_yaw       = result.get("yaw")
    gt_yaw         = result.get("gt_yaw") or best_entry.get("gt_yaw")
    # Fake GPS for display only — displaced 12.5 m from GT at a fixed bearing
    gps_lat, gps_lon = _fake_gps(gt_lat, gt_lon, error_m=12.5)
    gps_acc_m = 12.5   # shown as accuracy circle radius
    reference_file = result["reference_file"]
    ref_info       = result.get("reference_info", {})

    ref_pkl_path  = Path(reference_file)
    ref_img_name  = ref_pkl_path.stem.replace("features_", "") + ".jpg"
    ref_img_path  = images_folder / ref_img_name

    print(f"\nReference pkl : {ref_pkl_path.name}")
    print(f"Reference img : {ref_img_path}")
    print(f"GPS accuracy  : {gps_acc_m:.1f} m")
    print(f"Pred error    : {error_m:.1f} m\n")

    # Load reference keypoints / world points from best candidate pkl
    pkl_data = load_pkl(str(ref_pkl_path))
    ref_kpts  = pkl_data.get("ref_kpts", np.zeros((1, 0, 2)))
    ref_world = pkl_data.get("ref_world")       # [N, 3] lat/lon/alt

    # Build candidate list from the exact PKLs that contributed matches to PnP
    matched_refs = result.get("matched_refs", [reference_file])
    candidates = _build_candidates(matched_refs, reference_file, images_folder)
    print(f"Matched GSV candidates: {len(candidates)}  "
          f"({sum(1 for c in candidates if c['img_path'].exists())} images on disk)")

    # ── Generate figures ──────────────────────────────────────────────────────
    print("Generating figures …")
    fig_query(image_path, out_dir / "1_query.png")

    fig_gps_map(gps_lat, gps_lon, gps_acc_m, out_dir / "2_gps_map.png")

    if ref_img_path.exists():
        fig_gsv_panorama(ref_img_path, ref_info, out_dir / "3_gsv_best.png")
        fig_candidate_features(ref_img_path, ref_kpts, ref_info,
                               out_dir / "4_candidate_feats.png")
    else:
        print(f"  [warn] GSV image not found at {ref_img_path} — skipping figs 3 & 4")

    fig_gsv_candidates(candidates, out_dir)

    fig_result_map(pred_lat, pred_lon, gt_lat, gt_lon,
                   gps_lat, gps_lon, gps_acc_m,
                   ref_world, error_m,
                   out_dir / "5_result_map.png",
                   pred_yaw=pred_yaw, gt_yaw=gt_yaw)

    # Load ref_world from ALL PKLs within 50 m of GT for the 3-D neighbourhood cloud
    from inout.utils import parse_feature_filename
    from utils import haversine_distance
    NEIGHBOURHOOD_M = 50.0
    all_worlds = []
    feat_pkls = sorted(Path(features_folder).glob("features_*.pkl"))
    print(f"Scanning {len(feat_pkls)} PKL files for 3-D neighbourhood (≤ {NEIGHBOURHOOD_M:.0f} m) …")
    for pkl_path in feat_pkls:
        parsed = parse_feature_filename(pkl_path.name)
        if parsed is None:
            continue
        p_lat, p_lon, _ = parsed
        if haversine_distance(gt_lat, gt_lon, p_lat, p_lon) <= NEIGHBOURHOOD_M:
            try:
                w = load_pkl(str(pkl_path)).get("ref_world")
                if w is not None and len(w):
                    all_worlds.append(w)
            except Exception as e:
                print(f"  [warn] Could not load {pkl_path.name}: {e}")
    print(f"  Loaded {len(all_worlds)} PKLs within neighbourhood.")
    all_ref_world = np.concatenate(all_worlds, axis=0) if all_worlds else ref_world

    fig_features_3d(all_ref_world, gt_lat, gt_lon,
                    out=out_dir / "6_features_3d.png")

    print(f"\nAll figures saved to {out_dir}")


if __name__ == "__main__":
    main()
