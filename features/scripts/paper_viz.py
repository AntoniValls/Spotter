#!/usr/bin/env python3
"""
paper_viz.py — SPOTTER publication figures.

Generates (in out_dir, default <seq_path>/paper_figs/):
  fig_cascade.png     — cascade funnel on OSM road-network background (metres)
  fig4a_matching.png  — LightGlue feature matches (query ↔ best reference)
  fig4b_pnp.png       — PnP inliers / outliers on query image
  fig5_kf.png         — Kalman filter: predict → measurement → update

Usage
-----
  python paper_viz.py --seq_path ../data/zed/seq_10
  python paper_viz.py --seq_path ../data/zed/seq_10 --frame_idx 80
"""

import argparse
import sys
from collections import deque
from pathlib import Path

_FEAT = Path(__file__).resolve().parents[1]
_REPO = _FEAT.parent
for _p in [str(_REPO), str(_FEAT), str(_FEAT / "models")]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Circle, Ellipse

from spotter import Spotter
from utils import (
    get_zed_gsv_dir, haversine_distance,
    kf_init, kf_predict, kf_predict_directed, kf_update, kf_pnp_sigma,
    latlon_to_utm, load_sequence_zed,
)
from core.geo import utm_to_latlon
from inout.utils import load_image

# ── Colour palette ────────────────────────────────────────────────────────────
C_ROAD    = "#AAAAAA"    # OSM road lines
C_HDG_REJ = "#F97316"    # rejected by heading (orange)
C_NV_REJ  = "#93C5FD"    # rejected by NetVLAD (light blue)
C_FINAL   = "#16A34A"    # passed all filters (green)
C_PRIOR   = "#1D4ED8"    # GPS prior (dark blue)
C_GT      = "#DC2626"
C_KF_PRED = "#F59E0B"
C_KF_MEAS = "#F97316"
C_KF_UPD  = "#10B981"
C_INL     = "#10B981"
C_OUTL    = "#EF4444"
C_PROJ    = "#2563EB"

FIG_DPI = 300
plt.rcParams.update({
    "font.family":     "DejaVu Sans",
    "font.size":       9,
    "axes.titlesize":  10,
    "axes.labelsize":  9,
    "legend.fontsize": 8,
})


# ── Utilities ─────────────────────────────────────────────────────────────────
def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  saved  {path.name}")


def _cov_ellipse(ax, cx, cy, P22, n_sigma=2, **kw) -> None:
    vals, vecs = np.linalg.eigh(P22)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    w = 2 * n_sigma * np.sqrt(max(vals[0], 0))
    h = 2 * n_sigma * np.sqrt(max(vals[1], 0))
    ax.add_patch(Ellipse((cx, cy), w, h, angle=angle, **kw))


def _rec_ll(rec):
    info = rec["image_info"]
    return float(info["lat"]), float(info["lon"])


# ── Engine ────────────────────────────────────────────────────────────────────
def build_engine(seq_path: Path) -> Spotter:
    gsv_dir = get_zed_gsv_dir(seq_path)
    engine = Spotter(
        features_folder=str(gsv_dir / "features"),
        use_netvlad=True,
        detection_threhold=0.1,
        filter_threshold=0.1,
        force_cpu=False,
    )
    engine.load_database()
    engine.neighbour_boosting = False
    engine.early_exit_candidates = 3
    engine.calibrate_thresholds(verbose=False, percentile_exit=70)
    return engine


# ── Figure: Cascade funnel on OSM map (metres) ───────────────────────────────
def draw_cascade(ax, engine, prior, radius_m,
                 spatial, heading_ok, netvlad_ok,
                 heading_deg=None, heading_tol=120.0,
                 min_panos=5, trajectory=None):
    import sys as _sys
    _mim = str(_REPO / "modules" / "mapinmeters")
    if _mim not in _sys.path:
        _sys.path.insert(0, _mim)
    import tilemapbase
    from pyproj import Proj
    from mapinmeters.extentutm import ExtentUTM

    prior_lat, prior_lon = 41.3960323145264, 2.1921951602511793
    zone_number = int((prior_lon + 180) / 6) + 1
    proj_utm = Proj(proj="utm", zone=zone_number, ellps="WGS84", preserve_units=False)

    _R2D     = 1.0 / 111_320.0
    _cos_lat = max(np.cos(np.radians(prior_lat)), 1e-6)
    margin_m = radius_m * 3.0
    dlat = margin_m * _R2D
    dlon = margin_m * _R2D / _cos_lat

    min_lat, max_lat = prior_lat - dlat, prior_lat + dlat
    min_lon, max_lon = prior_lon - dlon, prior_lon + dlon

    tilemapbase.start_logging()
    tilemapbase.init(create=True)
    tiles = tilemapbase.tiles.build_OSM()

    extent_utm = ExtentUTM(min_lon, max_lon, min_lat, max_lat, zone_number, proj_utm)
    extent_utm = extent_utm.to_aspect(1.0)
    plotter    = tilemapbase.Plotter(extent_utm, tiles, width=800)
    plotter.plot(ax, tiles)

    # Colourize: black→black, white→yellow
    for _im in ax.images:
        d = _im.get_array()
        if d is not None and d.ndim >= 3 and d.shape[2] >= 3:
            d_f = d.astype(np.float32)
            if d_f.max() > 1.5:
                d_f /= 255.0
            g   = 0.299*d_f[:,:,0] + 0.587*d_f[:,:,1] + 0.114*d_f[:,:,2]
            rgb = np.stack([g, g, g], axis=-1)
            _im.set_data(rgb)

    # ── GPS trajectory up to current frame ───────────────────────────────────
    if trajectory and len(trajectory) >= 2:
        xs = [proj_utm(lon, lat)[0] for lat, lon in trajectory]
        ys = [proj_utm(lon, lat)[1] for lat, lon in trajectory]
        ax.plot(xs, ys, color="red", linewidth=1.5, linestyle="--",
                alpha=0.8, zorder=5, solid_capstyle="round")
        ax.scatter(xs[-1], ys[-1], s=60, c="red", zorder=6,
                   edgecolors="white", linewidths=0.8)

    ax.set_xticks([]); ax.set_yticks([])


# ── Figure 4a – LightGlue matches ────────────────────────────────────────────
def draw_matching(out_dir, engine, entry, scored):
    from matplotlib.patches import ConnectionPatch
    from matplotlib.gridspec import GridSpec

    def _ref_img(ref_path):
        feat_dir   = Path(engine.features_folder)
        images_dir = feat_dir.parent / "images"
        name = Path(ref_path).stem.replace("features_", "") + ".jpg"
        return images_dir / name

    query_path = entry.get("image_path", "")
    if not Path(query_path).exists():
        print(f"[fig4a] query image not found: {query_path}"); return

    # Best candidate
    (_, best_n, _, best_ref_path,
     best_q_kpts, best_r_kpts, best_matches, _, _, _) = scored[0]
    best_img_path = _ref_img(best_ref_path)
    if not best_img_path.exists():
        print(f"[fig4a] reference image not found: {best_img_path}"); return

    # Neighbour: second scored candidate
    nb_img_path, nb_q_pts, nb_r_pts = None, None, None
    if len(scored) >= 3:
        (_, _, _, nb_ref_path,
         nb_q_kpts, nb_r_kpts, nb_matches, _, _, _) = scored[8]
        _p = _ref_img(nb_ref_path)
        if _p.exists():
            nb_img_path = _p
            nb_q_pts = nb_q_kpts[nb_matches[..., 0]].detach().cpu().numpy()
            nb_r_pts = nb_r_kpts[nb_matches[..., 1]].detach().cpu().numpy()

    q_np    = load_image(query_path,         resize=512).permute(1,2,0).cpu().numpy()
    best_np = load_image(str(best_img_path)           ).permute(1,2,0).cpu().numpy()
    q_pts   = best_q_kpts[best_matches[..., 0]].detach().cpu().numpy()
    r_pts   = best_r_kpts[best_matches[..., 1]].detach().cpu().numpy()

    has_nb  = nb_img_path is not None
    n_cols  = 2 if has_nb else 1

    fig = plt.figure(figsize=(6, 7))
    fig.patch.set_alpha(0)
    gs  = GridSpec(2, n_cols, figure=fig, hspace=0.04, wspace=0.04,
                   height_ratios=[2, 1])

    ax0 = fig.add_subplot(gs[0, :])          # query — full width
    ax1 = fig.add_subplot(gs[1, 0])          # best reference
    ax2 = fig.add_subplot(gs[1, 1]) if has_nb else None

    for ax, img in [(ax0, q_np), (ax1, best_np)]:
        ax.imshow(img); ax.axis("off"); ax.patch.set_alpha(0)
    if ax2 is not None:
        nb_np = load_image(str(nb_img_path)            ).permute(1,2,0).cpu().numpy()
        ax2.imshow(nb_np); ax2.axis("off"); ax2.patch.set_alpha(0)

    def _draw_matches(axA, axB, qps, rps, color="lime"):
        step = max(1, len(qps) // 80)
        for qp, rp in zip(qps[::step], rps[::step]):
            axA.scatter(*qp, s=20, color=color, zorder=3, linewidths=0)
            axB.scatter(*rp, s=20, color=color, zorder=3, linewidths=0)
            fig.add_artist(ConnectionPatch(
                xyA=qp, coordsA=axA.transData,
                xyB=rp, coordsB=axB.transData,
                color=color, lw=1.2, alpha=0.65, zorder=2,
            ))

    _draw_matches(ax0, ax1, q_pts, r_pts, color="lime")
    if ax2 is not None and nb_q_pts is not None:
        _draw_matches(ax0, ax2, nb_q_pts, nb_r_pts, color="lime")

    out = out_dir / "fig4a_matching.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=FIG_DPI, bbox_inches="tight", transparent=True)
    plt.close(fig)
    print(f"  saved  {out.name}")


# ── Figure 4b – PnP inliers / outliers ───────────────────────────────────────
def draw_pnp(out_dir, engine, entry, q_xy, pts3d_pnp, rvec, tvec, inliers):
    query_path = entry.get("image_path", "")
    if not Path(query_path).exists():
        print(f"[fig4b] query image not found: {query_path}")
        return

    q_img_t   = load_image(query_path, resize=512)
    q_img_rgb = (q_img_t.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)

    mask = np.zeros(len(q_xy), dtype=bool)
    mask[inliers.ravel()] = True
    proj, _ = cv2.projectPoints(pts3d_pnp, rvec, tvec, engine.K, engine.distCoeffs)
    proj = proj.reshape(-1, 2)

    fig, ax = plt.subplots(figsize=(7.25, 3.8))
    ax.imshow(q_img_rgb)
    ax.scatter(q_xy[~mask, 0], q_xy[~mask, 1], c=C_OUTL, s=8,
               label=f"Outliers  ({(~mask).sum()})", zorder=2)
    ax.scatter(q_xy[mask,  0], q_xy[mask,  1], c=C_INL, s=14,
               edgecolors="black", linewidths=0.3,
               label=f"Inliers  ({mask.sum()})", zorder=3)
    ax.scatter(proj[mask, 0], proj[mask, 1], c=C_PROJ, marker="x", s=18,
               linewidths=0.9, label="Reprojected 3D", zorder=4)
    ax.set_title(
        f"PnP pose estimation  ·  {mask.sum()} inliers / {len(q_xy)} correspondences",
        fontsize=10)
    ax.legend(loc="upper right", markerscale=1.5, framealpha=0.85)
    ax.axis("off")
    fig.tight_layout()
    _save(fig, out_dir / "fig4b_pnp.png")


# ── Figure 5 – Kalman filter correction ──────────────────────────────────────
def draw_kf(ax, prior_ll, gt_ll, raw_ll, sigma_r, kf_pred, kf_upd, kf_zone, kf_north):
    gt_e, gt_n, _, _ = latlon_to_utm(gt_ll[0], gt_ll[1])

    def _m(lat, lon):
        e, n, _, _ = latlon_to_utm(lat, lon)
        return e - gt_e, n - gt_n

    gx, gy = _m(*prior_ll)
    px, py = _m(*utm_to_latlon(kf_pred["x"][0], kf_pred["x"][1], kf_zone, kf_north))
    mx, my = _m(*raw_ll)
    ux, uy = _m(*utm_to_latlon(kf_upd["x"][0],  kf_upd["x"][1],  kf_zone, kf_north))

    _cov_ellipse(ax, px, py, kf_pred["P"][:2, :2], n_sigma=2,
                 facecolor=C_KF_PRED, alpha=0.22, edgecolor=C_KF_PRED, linewidth=1.2)
    _cov_ellipse(ax, ux, uy, kf_upd["P"][:2, :2], n_sigma=2,
                 facecolor=C_KF_UPD,  alpha=0.30, edgecolor=C_KF_UPD,  linewidth=1.2)
    ax.add_patch(Circle((mx, my), sigma_r, facecolor=C_KF_MEAS, alpha=0.18,
                         edgecolor=C_KF_MEAS, linewidth=1.2))

    def _arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color="#6B7280", lw=1.0,
                                    connectionstyle="arc3,rad=0.15"))

    _arrow(px, py, mx, my)
    _arrow(mx, my, ux, uy)

    ax.scatter(gx, gy, s=130, c=C_PRIOR,   marker="*", zorder=5,
               edgecolors="black", linewidths=0.5, label="GPS prior")
    ax.scatter(px, py, s=80,  c=C_KF_PRED, marker="D", zorder=5,
               edgecolors="black", linewidths=0.5, label="KF predicted (2σ ellipse)")
    ax.scatter(mx, my, s=80,  c=C_KF_MEAS, marker="o", zorder=5,
               edgecolors="black", linewidths=0.5, label=f"PnP meas.  (σ = {sigma_r:.1f} m)")
    ax.scatter(ux, uy, s=90,  c=C_KF_UPD,  marker="D", zorder=6,
               edgecolors="black", linewidths=0.5, label="KF updated (2σ ellipse)")
    ax.scatter(0,  0,  s=150, c=C_GT,       marker="*", zorder=7,
               edgecolors="black", linewidths=0.5, label="Ground truth")

    ax.set_xlabel("Easting offset  (m)")
    ax.set_ylabel("Northing offset  (m)")
    ax.set_title("Kalman filter correction")
    ax.legend(loc="upper left", framealpha=0.85, fontsize=7.5, handlelength=1.2)
    ax.set_aspect("equal")
    ax.grid(True, linestyle="--", alpha=0.3)


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="SPOTTER paper figures")
    ap.add_argument("--seq_path",      required=True, type=Path)
    ap.add_argument("--frame_idx",     type=int,   default=None,
                    help="Target frame index (default: auto ~20% into sequence)")
    ap.add_argument("--search_radius", type=float, default=15.0)
    ap.add_argument("--heading_tol",   type=float, default=120.0)
    ap.add_argument("--gpk",           type=int,   default=20)
    ap.add_argument("--kf_sigma_p0",   type=float, default=20.0)
    ap.add_argument("--kf_warmup",     type=int,   default=8)
    ap.add_argument("--out_dir",       type=Path,  default=None)
    args = ap.parse_args()

    seq_path = args.seq_path.resolve()
    out_dir  = args.out_dir or (seq_path / "paper_figs")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output: {out_dir}\n")

    print("Loading sequence …")
    entries = load_sequence_zed(seq_path, camera="left", verbose=False)
    print(f"  {len(entries)} frames\n")

    print("Building Spotter engine …")
    engine = build_engine(seq_path)
    print()

    # ── Pick target frame ─────────────────────────────────────────────────────
    target_idx, entry = next(
        ((i, e) for i, e in enumerate(entries) if "000550" in e.get("filename", "")),
        (None, None),
    )
    if target_idx is None:
        raise RuntimeError("Frame 000550.png not found in sequence")

    print(f"Target frame: {target_idx}  ({entry['filename']})\n")

    prior  = (entry.get("gps_lat",  entry["latitude"]),
              entry.get("gps_lon",  entry["longitude"]))
    gt_lat = entry.get("gt_lat",   entry["latitude"])
    gt_lon = entry.get("gt_lon",   entry["longitude"])

    # ── GPS heading ───────────────────────────────────────────────────────────
    gps_hist = deque(maxlen=90)
    for e in entries[max(0, target_idx - 90): target_idx + 1]:
        ge, gn, _, _ = latlon_to_utm(float(e.get("gps_lat", e["latitude"])),
                                     float(e.get("gps_lon", e["longitude"])))
        gps_hist.append((ge, gn))
    running_heading = None
    if len(gps_hist) >= 15:
        de = gps_hist[-1][0] - gps_hist[0][0]
        dn = gps_hist[-1][1] - gps_hist[0][1]
        if np.hypot(de, dn) >= 2.0:
            running_heading = float(np.degrees(np.arctan2(de, dn)) % 360)

    # ── Cascade ───────────────────────────────────────────────────────────────
    print("Running cascade …")
    _t = {}

    spatial_cands = engine._filter_by_radius(prior, args.search_radius, 0)
    print(f"  Spatial:  {len(spatial_cands)}")

    heading_cands = engine._apply_heading_filter(
        spatial_cands, running_heading, args.heading_tol, None, _t, verbose=False)
    print(f"  Heading:  {len(heading_cands)}")

    query_path = entry.get("image_path", "")
    q_feats, _, _, _, raw_q_img = engine._extract_query_features(
        query_path, entry, None, _t, verbose=False)

    netvlad_cands = engine._apply_global_prefilter(
        heading_cands, query_path, raw_q_img, q_feats, args.gpk, _t, verbose=True)
    print(f"  NetVLAD:  {len(netvlad_cands)}")

    candidates = engine._match_with_early_exit(netvlad_cands, q_feats, verbose=True)
    if not candidates:
        print("\nERROR: no candidates matched. Try a different --frame_idx.")
        return

    scored = engine._score_candidates(candidates)
    if not scored:
        print("\nERROR: no scorable candidates. Try a different --frame_idx.")
        return

    print(f"  Matched:  {len(candidates)} passed")

    best = scored[0]
    (_, best_n_m, _, best_ref_path,
     best_q_kpts, best_r_kpts, best_matches, best_scores,
     best_info, best_ref_world) = best

    q_xy, r_latlonalt, r_xy_final, final_sources, all_scores, _ = \
        engine._aggregate_matches(candidates, best, False, 8, 40, False, False)

    pnp = engine._run_pnp(q_xy, r_latlonalt, engine.K, engine.distCoeffs, verbose=True)
    if pnp is None:
        print("\nERROR: PnP failed. Try a different --frame_idx.")
        return

    rvec, tvec, inliers, pts3d_pnp, centroid, zone, north = pnp
    R, _ = cv2.Rodrigues(rvec)
    C_world = (-R.T @ tvec.reshape(3, 1)).ravel() + centroid
    raw_lat, raw_lon = utm_to_latlon(C_world[0], C_world[1], zone, northern=bool(north))

    mask = np.zeros(len(q_xy), dtype=bool)
    mask[inliers.ravel()] = True
    proj, _ = cv2.projectPoints(pts3d_pnp, rvec, tvec, engine.K, engine.distCoeffs)
    proj = proj.reshape(-1, 2)
    err  = np.linalg.norm(proj[mask] - q_xy[mask], axis=1)
    rmse = float(np.sqrt(np.mean(err ** 2))) if len(err) else 20.0
    sigma_r = kf_pnp_sigma({"reproj_rmse_px": rmse, "inliers": int(mask.sum())})

    print(f"\n  Raw PnP:    err={haversine_distance(raw_lat, raw_lon, gt_lat, gt_lon):.1f}m  "
          f"σ_r={sigma_r:.1f}m  inliers={mask.sum()}/{len(q_xy)}")

    # ── KF states for fig5 ────────────────────────────────────────────────────
    _MAX_WALK_MPS = 2.5
    dt_s = 1.0 / 15.0
    prior_e, prior_n, kf_zone, _ns = latlon_to_utm(prior[0], prior[1])
    kf_north = (_ns == "north")
    kf_pred  = kf_init(prior_e, prior_n, sigma_p0=args.kf_sigma_p0)

    for _ in range(args.kf_warmup):
        if running_heading is not None:
            de_kf = 1.0 * dt_s * np.sin(np.radians(running_heading))
            dn_kf = 1.0 * dt_s * np.cos(np.radians(running_heading))
            kf_pred = kf_predict_directed(kf_pred, _MAX_WALK_MPS * dt_s, de_kf, dn_kf)
        else:
            kf_pred = kf_predict(kf_pred, sigma_q=_MAX_WALK_MPS * dt_s)

    raw_e, raw_n, _, _ = latlon_to_utm(raw_lat, raw_lon)
    kf_upd = kf_update(kf_pred, [raw_e, raw_n], sigma_r)
    upd_lat, upd_lon = utm_to_latlon(kf_upd["x"][0], kf_upd["x"][1], kf_zone, kf_north)
    print(f"  KF updated: err={haversine_distance(upd_lat, upd_lon, gt_lat, gt_lon):.1f}m")

    # ── Generate figures ──────────────────────────────────────────────────────
    print("\nGenerating figures …")

    # Fig: cascade
    trajectory = [
        (float(e.get("gps_lat", e["latitude"])), float(e.get("gps_lon", e["longitude"])))
        for e in entries[:target_idx + 1]
    ]
    fig, ax = plt.subplots(figsize=(7.0, 7.0))
    draw_cascade(ax, engine, prior, args.search_radius,
                 spatial_cands, heading_cands, netvlad_cands,
                 heading_deg=running_heading, heading_tol=args.heading_tol,
                 trajectory=trajectory)
    fig.tight_layout()
    _save(fig, out_dir / "fig_cascade.png")

    # Fig 4a: LightGlue matches
    draw_matching(out_dir, engine, entry, scored)

    # Fig 4b: PnP inliers/outliers
    draw_pnp(out_dir, engine, entry, q_xy, pts3d_pnp, rvec, tvec, inliers)

    # Fig 5: KF correction
    f5, a5 = plt.subplots(figsize=(4.8, 4.8))
    draw_kf(a5, prior, (gt_lat, gt_lon), (raw_lat, raw_lon),
            sigma_r, kf_pred, kf_upd, kf_zone, kf_north)
    f5.tight_layout()
    _save(f5, out_dir / "fig5_kf.png")

    print(f"\nDone. Output: {out_dir}/")


if __name__ == "__main__":
    main()
