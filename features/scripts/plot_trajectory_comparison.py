"""
Smoothed trajectory comparison plot for paper figures.

Usage
-----
    cd features
    python scripts/plot_trajectory_comparison.py \
        --seq  ../data/zed/05 \
        --results results_noise \
        --smooth 15 \
        --out ../data/zed/05/results_noise/trajectory_comparison.png

Arguments
---------
--seq       ZED sequence
--results   results subdirectory name (default: results)
--smooth    Gaussian σ in frames for prediction smoothing (default: 15, 0=off)
--models    space-separated list of labels to include (default: all found)
--out       output PNG path (default: <seq>/<results>/trajectory_comparison.png)
--dpi       output DPI (default: 200)
--no-map    plain white background instead of OSM tiles
--color-map use full-colour OSM tiles (default is greyscale+lightened)
--no-gps    hide the raw GPS track from the plot
"""

import sys
import json
import argparse
import math
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.ndimage import gaussian_filter1d

_HERE = Path(__file__).resolve().parent
_FEAT = _HERE.parent
sys.path.insert(0, str(_FEAT))

# GPS-dependent models coloured with cmocean.haline — same as noise_ablation_plot.png
import cmocean as _cmo
_GPS_MODELS = ["SpotterGPS+", "OrienterNetGPS+", "OSMLocGPS+", "ZEDFused"]
_cmap = _cmo.cm.haline
_gps_colors = {
    m: _cmap(i / max(len(_GPS_MODELS) - 1, 1))
    for i, m in enumerate(_GPS_MODELS)
}

ALL_COLORS = {
    **_gps_colors,
    "ZEDFused":       _cmap(0.9),  # darker olive-yellow instead of bright haline tip
    "SpotterGPS-":    "#ff7f0e",
    "SpotterGPS-NoKF":"#ffbb78",
    "AnyLoc":         "#9467bd",
    "TartanVO":       "#8c564b",
    "DPVO":           "#e377c2",
    "MASt3R-SLAM":    "#bcbd22",
    "ZEDVIO":         "#d62728",
}

M_PER_DEG_LAT = 111_320.0

# ── Legend display names ──────────────────────────────────────────────────
# GPS+ variants drop the "+" (SpotterGPS+ -> SpotterGPS); GPS- variants drop
# the whole "GPS-" suffix (SpotterGPS- -> Spotter); a couple of one-off renames.
_DISPLAY_NAME_OVERRIDES = {
    "ZEDFused": "ZEDGPS",
    "ZEDVIO":   "ZED",
}


def _display_label(raw: str) -> str:
    if raw in _DISPLAY_NAME_OVERRIDES:
        return _DISPLAY_NAME_OVERRIDES[raw]
    if raw.endswith("GPS+"):
        return raw[:-1]
    if raw.endswith("GPS-"):
        return raw[:-4]
    return raw


def _parse_noise_m(results_subdir: str) -> float:
    """Return the injected GPS noise σ (m) encoded in the results subdir name.

    Convention (matches localization.py NOISE_ABLATION_LEVELS):
      results           →  0 m  (no noise)
      results_noise     → 10 m  (legacy default)
      results_noise_N   →  N m
    """
    if results_subdir == "results":
        return 0.0
    if results_subdir == "results_noise":
        return 10.0
    parts = results_subdir.split("_")
    if len(parts) >= 3 and parts[-1].isdigit():
        return float(parts[-1])
    return 0.0


def _apply_gps_noise(df, noise_m: float, seed: int):
    """Replay the same per-row GPS noise as localization.py's _add_gps_noise_to_entries.

    Only advances the RNG for rows where gps_lat/gps_lon are not NaN,
    matching the exact sequence used during localization.
    """
    rng = np.random.default_rng(seed)
    lats = df["gps_lat"].to_numpy(dtype=float).copy()
    lons = df["gps_lon"].to_numpy(dtype=float).copy()
    for i in range(len(lats)):
        if not np.isnan(lats[i]) and not np.isnan(lons[i]):
            lats[i] += rng.normal(0, noise_m) / M_PER_DEG_LAT
            lons[i] += rng.normal(0, noise_m) / (
                M_PER_DEG_LAT * math.cos(math.radians(lats[i]))
            )
    return lats, lons


def _latlon_to_enu(lats, lons, ref_lat, ref_lon):
    east  = (np.array(lons) - ref_lon) * M_PER_DEG_LAT * math.cos(math.radians(ref_lat))
    north = (np.array(lats) - ref_lat) * M_PER_DEG_LAT
    return east, north


def _smooth(arr, sigma):
    if sigma <= 0 or len(arr) < 3:
        return arr
    return gaussian_filter1d(arr.astype(float), sigma=sigma)


def _frame_index(frame_name: str) -> int:
    try:
        return int(Path(frame_name).stem)
    except ValueError:
        return 0


def _load_traj(path: Path):
    d = json.loads(path.read_text())
    frames = d.get("frames", {})
    if not frames:
        return None
    rows = sorted(
        (r for r in frames.values() if "lat" in r and "lon" in r),
        key=lambda r: _frame_index(r.get("frame_name", "")),
    )
    errs = [r["error_d"] for r in rows if r.get("error_d") is not None]
    return {
        "lat": np.array([r["lat"] for r in rows]),
        "lon": np.array([r["lon"] for r in rows]),
        "ape": float(np.mean(errs)) if errs else None,
    }


def _load_gt(seq_dir: Path):
    """Full ordered GT trajectory from gt_manual.csv."""
    import pandas as pd
    gt_csv = seq_dir / "gt_manual.csv"
    if not gt_csv.exists():
        return np.array([]), np.array([])
    df = pd.read_csv(gt_csv).sort_values("frame_id")
    return df["gt_lat"].to_numpy(), df["gt_lon"].to_numpy()


def _desaturate_tiles(ax, lighten: float = 0.35):
    """Convert any AxesImage tiles to greyscale and blend toward white."""
    for img in ax.get_images():
        arr = img.get_array()
        if arr is None:
            continue
        arr = np.asarray(arr)
        if arr.ndim != 3 or arr.shape[2] < 3:
            continue
        dtype = arr.dtype
        rgb = arr[..., :3].astype(np.float64)
        lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        gray = np.stack([lum, lum, lum], axis=-1)
        # blend toward white
        maxval = 255.0 if dtype == np.uint8 else 1.0
        gray = gray * (1.0 - lighten) + maxval * lighten
        if arr.shape[2] == 4:
            gray = np.concatenate([gray, arr[..., 3:4].astype(np.float64)], axis=-1)
        img.set_data(gray.clip(0, maxval).astype(dtype))


def plot_trajectory_comparison(
    seq_dir: Path,
    results_subdir: str = "results",
    smooth_sigma: float = 15,
    model_filter: list | None = None,
    out_path: Path | None = None,
    dpi: int = 200,
    use_map: bool = True,
    color_map: bool = False,
    show_gps: bool = True,
):
    results_dir = seq_dir / results_subdir
    if not results_dir.exists():
        raise FileNotFoundError(f"Results directory not found: {results_dir}")

    _EXCLUDE = {"SpotterGPS+NoKF", "SpotterGPS-NoKF"}

    trajs = {}
    for jf in sorted(results_dir.glob("*_trajectory.json")):
        label = jf.stem.replace("_trajectory", "")
        if label in _EXCLUDE:
            continue
        if model_filter and label not in model_filter:
            continue
        t = _load_traj(jf)
        if t is not None:
            trajs[label] = t

    if not trajs:
        print("No trajectory data found — nothing to plot.")
        return

    gt_lats, gt_lons = _load_gt(seq_dir)
    ref_lat = float(gt_lats.mean()) if len(gt_lats) else 0.0
    ref_lon = float(gt_lons.mean()) if len(gt_lons) else 0.0

    noise_m = _parse_noise_m(results_subdir)

    # ── Load raw GPS from data.csv (unique positions in frame order) ──────────
    gps_lats, gps_lons = np.array([]), np.array([])
    mean_gps_acc = None
    data_csv = seq_dir / "data.csv"
    if data_csv.exists():
        import pandas as pd
        df = pd.read_csv(data_csv)
        gps = df[df["gps_lat"].notna()][["gps_lat", "gps_lon"]].drop_duplicates()
        gps_lats = gps["gps_lat"].to_numpy()
        gps_lons = gps["gps_lon"].to_numpy()
        if "gps_accuracy_m" in df.columns:
            acc = df["gps_accuracy_m"].dropna()
            if len(acc):
                mean_gps_acc = float(acc.mean())

    fig, ax = plt.subplots(figsize=(7, 7))

    if use_map:
        try:
            import tilemapbase
            tilemapbase.init(create=True)
            tiles = tilemapbase.tiles.build_OSM()

            pad = 0.0005
            
            extent = tilemapbase.Extent.from_lonlat(
                gt_lons.min() - pad, gt_lons.max() + pad,
                gt_lats.min() - pad, gt_lats.max() + pad,
            ).to_aspect(1.0)

            plotter = tilemapbase.Plotter(extent, tiles, width=600)
            plotter.plot(ax, tiles)
            if not color_map:
                _desaturate_tiles(ax)

            def _proj(lats, lons):
                pts = np.array([tilemapbase.project(lo, la)
                                for la, lo in zip(lats, lons)])
                return pts[:, 0], pts[:, 1]

            gt_x, gt_y = _proj(gt_lats, gt_lons)
            ax.plot(gt_x, gt_y, color="black", linewidth=2,
                    linestyle="--", alpha=0.9, zorder=4)

            if show_gps and len(gps_lats):
                gx, gy = _proj(gps_lats, gps_lons)
                ax.plot(gx, gy, color="#f97316", linewidth=2,
                        linestyle=":", alpha=0.85, zorder=3)

            for label, t in trajs.items():
                color = ALL_COLORS.get(label, "#888888")
                rx, ry = _proj(t["lat"], t["lon"])
                sx = _smooth(rx, smooth_sigma)
                sy = _smooth(ry, smooth_sigma)
                ax.plot(sx, sy, color=color, linewidth=2, alpha=0.9, zorder=2)

            ax.set_xlim(extent.xmin, extent.xmax)
            ax.set_ylim(extent.ymax, extent.ymin)
            ax.axis("off")

        except Exception as e:
            print(f"[map] tilemapbase failed ({e}), using plain ENU plot")
            use_map = False
            plt.close(fig)
            fig, ax = plt.subplots(figsize=(7, 7))

    if not use_map:
        gt_e, gt_n = _latlon_to_enu(gt_lats, gt_lons, ref_lat, ref_lon)
        ax.plot(gt_e, gt_n, color="black", linewidth=2.5,
                linestyle="--", alpha=0.9, zorder=4)

        if show_gps and len(gps_lats):
            ge, gn = _latlon_to_enu(gps_lats, gps_lons, ref_lat, ref_lon)
            ax.plot(ge, gn, color="#f97316", linewidth=1.5,
                    linestyle=":", alpha=0.85, zorder=3)

        for label, t in trajs.items():
            color = ALL_COLORS.get(label, "#888888")
            raw_e, raw_n = _latlon_to_enu(t["lat"], t["lon"], ref_lat, ref_lon)
            se = _smooth(raw_e, smooth_sigma)
            sn = _smooth(raw_n, smooth_sigma)
            ax.plot(se, sn, color=color, linewidth=2, alpha=0.9, zorder=3)

        ax.set_aspect("equal")
        ax.set_xlabel("East (m)", fontsize=11)
        ax.set_ylabel("North (m)", fontsize=11)
        ax.grid(True, alpha=0.3)
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)

    handles = [Line2D([0], [0], color="black", linewidth=2,
                      linestyle="--", label="Ground truth")]
    if show_gps and len(gps_lats):
        if mean_gps_acc is not None:
            if noise_m > 0:
                gps_label = f"GPS  (acc = {mean_gps_acc:.1f} m + σ = {noise_m:.0f} m)"
            else:
                gps_label = f"GPS  (acc = {mean_gps_acc:.1f} m)"
        else:
            gps_label = f"GPS  (σ = {noise_m:.0f} m)" if noise_m > 0 else "GPS"
        handles.append(Line2D([0], [0], color="#f97316", linewidth=2,
                               linestyle=":", label=gps_label))
    for label, t in trajs.items():
        ape = t.get("ape")
        disp = _display_label(label)
        legend_label = f"{disp}  ({ape:.1f} m)" if ape is not None else disp
        handles.append(Line2D([0], [0], color=ALL_COLORS.get(label, "#888"),
                               linewidth=2, label=legend_label))
    ax.legend(handles=handles, loc="best", fontsize=14, framealpha=0.9)

    fig.tight_layout(pad=0.3)

    if out_path is None:
        out_path = results_dir / "trajectory_comparison.png"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq",     required=True)
    ap.add_argument("--results", default="results")
    ap.add_argument("--smooth",  type=float, default=15)
    ap.add_argument("--models",  nargs="*",  default=None)
    ap.add_argument("--out",     default=None)
    ap.add_argument("--dpi",     type=int, default=200)
    ap.add_argument("--no-map",    action="store_true")
    ap.add_argument("--color-map", action="store_true",
                    help="Use full-colour OSM tiles (default: greyscale)")
    ap.add_argument("--no-gps",    action="store_true",
                    help="Hide the GPS track from the plot")
    args = ap.parse_args()

    plot_trajectory_comparison(
        seq_dir        = (_HERE.parent.parent / "data" / "zed" / args.seq),
        results_subdir = args.results,
        smooth_sigma   = args.smooth,
        model_filter   = args.models,
        out_path       = Path(args.out) if args.out else None,
        dpi            = args.dpi,
        use_map        = not args.no_map,
        color_map      = args.color_map,
        show_gps       = not args.no_gps,
    )
