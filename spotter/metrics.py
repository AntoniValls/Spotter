import json
from pathlib import Path
from typing import Dict, Any, Optional
import numpy as np
from spotter.geo import latlon_to_utm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def evaluate(result_dict: Dict[str, Dict[str, Any]],
             output_dir: Optional[Path] = None,
             plot_trajectories: bool = True,
             plot_metrics: bool = True,
             verbose: bool = True,
             sequential: bool = True):
    """
    Evaluate localization results with improved trajectory visualization.
    """
    if output_dir is None:
        output_dir = Path("./evaluation_plots")
    output_dir.mkdir(parents=True, exist_ok=True)
    seq_name = output_dir.parent.name
    
    # --- 1. Data Collection ---
    # Sort by _seq_order when present (set by wrappers for all datasets), else
    # fall back to filename string (works for ORC where filenames are timestamps).
    frame_items = sorted(
        [(k, v) for k, v in result_dict.items() if isinstance(v, dict)],
        key=lambda kv: (kv[1].get("_seq_order") if kv[1].get("_seq_order") is not None else kv[0])
    )

    results_with_gt = []
    filenames = []

    for filename, res in frame_items:
        # Ensure we have both prediction and ground truth
        if (res.get('gt_lat') is not None and res.get('gt_lon') is not None and
            res.get('lat') is not None and res.get('lon') is not None):
            results_with_gt.append(res)
            filenames.append(filename)
    
    if not results_with_gt:
        if verbose: print("No results with ground truth found. Cannot evaluate.")
        return
    
    if verbose: print(f"Evaluating {len(results_with_gt)} frames with ground truth...")
    
    # --- 2. Metrics Calculation  ---
    errors_d = [r['error_d'] for r in results_with_gt if r.get('error_d') is not None]

    errors_yaw = [abs(r['yaw'] - r['gt_yaw']) for r in results_with_gt 
                if r.get('yaw') is not None and r.get('gt_yaw') is not None]
    errors_yaw = [(e + 180) % 360 - 180 for e in errors_yaw]
    errors_yaw = [abs(e) for e in errors_yaw]

    def recall_at_threshold(errors, threshold):
        if not errors:
            return None
        return sum(e <= threshold for e in errors) / len(errors) * 100

    # --- Position Recall ---
    R_1m = recall_at_threshold(errors_d, 1)
    R_3m = recall_at_threshold(errors_d, 3)
    R_5m = recall_at_threshold(errors_d, 5)

    # --- Orientation Recall ---
    R_1deg = recall_at_threshold(errors_yaw, 1)
    R_3deg = recall_at_threshold(errors_yaw, 3)
    R_5deg = recall_at_threshold(errors_yaw, 5)

    metrics = {
        'total_frames': len(results_with_gt),

        # --- APE / AOE ---
        'APE_mean_m':   np.mean(errors_d)    if errors_d    else None,
        'APE_median_m': np.median(errors_d)  if errors_d    else None,
        'APE_std_m':    np.std(errors_d)     if errors_d    else None,
        'AOE_mean_deg': np.mean(errors_yaw)  if errors_yaw  else None,
        'AOE_median_deg': np.median(errors_yaw) if errors_yaw else None,
        'AOE_std_deg':  np.std(errors_yaw)   if errors_yaw  else None,

        # --- kept for backwards compatibility ---
        'mean_error_m': np.mean(errors_d) if errors_d else None,
        'median_error_m': np.median(errors_d) if errors_d else None,
        'std_error_m': np.std(errors_d) if errors_d else None,

        # --- OrienterNet-style metrics ---
        'R@1m': R_1m,
        'R@3m': R_3m,
        'R@5m': R_5m,

        'R@1deg': R_1deg,
        'R@3deg': R_3deg,
        'R@5deg': R_5deg,

        # --- Other ---
        'process_rate_all': result_dict.get('segment_success_rate', result_dict.get('localization_rate', 0.0)),
        'fps': result_dict.get('fps', 0.0)
    }
    
    # Print summary
    if verbose:
        print("\n" + "="*50)
        print("EVALUATION SUMMARY")
        print("="*50)

        print("\n--- Absolute Errors ---")
        if metrics['APE_mean_m'] is not None:
            print(f"APE: {metrics['APE_mean_m']:.2f} m  (median {metrics['APE_median_m']:.2f} m, std {metrics['APE_std_m']:.2f} m)")
        if metrics['AOE_mean_deg'] is not None:
            print(f"AOE: {metrics['AOE_mean_deg']:.2f}°  (median {metrics['AOE_median_deg']:.2f}°, std {metrics['AOE_std_deg']:.2f}°)")

        print("\n--- Position Recall ---")
        print(f"R@1m: {metrics['R@1m']:.1f}%")
        print(f"R@3m: {metrics['R@3m']:.1f}%")
        print(f"R@5m: {metrics['R@5m']:.1f}%")

        print("\n--- Other ---")
        print(f"Process Rate: {metrics['process_rate_all']:.1f}%")
        print(f"FPS: {metrics['fps']:.2f}")

        print("="*50 + "\n")

    # --- 3. Trajectory Plotting ---
    if plot_trajectories:
        try:
            import tilemapbase
            from pyproj import Proj
            import matplotlib.patches as patches
            import cmocean.cm as cmo # type: ignore

            ocean_colormap = cmo.thermal
            gt_color = ocean_colormap(0.1) 
            pred_color = ocean_colormap(0.9)  
            connect_color = ocean_colormap(0.5)

            first = next(
                (v for v in result_dict.values() if isinstance(v, dict) and v.get("lat") is not None),
                None,
            )
            if first is None:
                first = next((v for v in result_dict.values() if isinstance(v, dict) and v.get("gt_lat") is not None), None)
            if first is None:
                raise ValueError("No localizable entries in result_dict")
            ref_lat = first.get("lat") or first.get("gt_lat")
            ref_lon = first.get("lon") or first.get("gt_lon")
            _, _, zone_num, is_northern = latlon_to_utm(ref_lat, ref_lon)
            is_northern = True if is_northern == "north" else False
            proj_utm = Proj(proj="utm", zone=zone_num, ellps="WGS84",
                            south=not is_northern, preserve_units=False)

            def utm_to_plot(x, y):
                lon, lat = proj_utm(x, y, inverse=True)
                return tilemapbase.project(lon, lat)

            # --- Collect points ---
            # Full GT trajectory: all frames that have gt_lat (including failed ones)
            gt_xy_full, gt_yaws_full = [], []
            for _, res in frame_items:
                if res.get('gt_lat') is not None and res.get('gt_lon') is not None:
                    gx, gy = proj_utm(res['gt_lon'], res['gt_lat'])
                    gt_xy_full.append((gx, gy))
                    gt_yaws_full.append(res.get('gt_yaw'))

            # Predictions: only successfully localized frames
            pred_xy, gt_xy = [], []
            pred_yaws, gt_yaws = [], []
            errors_plot = []

            for res in results_with_gt:
                if res.get('lat') and res.get('gt_lat') is not None:
                    px, py = proj_utm(res['lon'], res['lat'])
                    gx, gy = proj_utm(res['gt_lon'], res['gt_lat'])
                    pred_xy.append((px, py))
                    gt_xy.append((gx, gy))
                    pred_yaws.append(res.get('yaw'))
                    gt_yaws.append(res.get('gt_yaw'))
                    errors_plot.append(res.get('error_d', float('nan')))

            min_pts = 2 if sequential else 1
            if len(gt_xy_full) < 2:
                if verbose: print("Not enough GT points for trajectory plot. Skipping.")
            elif len(pred_xy) < min_pts:
                if verbose: print("Not enough predicted points for trajectory plot. Skipping.")
            else:
                # --- Project to tile space ---
                pred_plot    = np.array([utm_to_plot(x, y) for x, y in pred_xy])
                gt_plot      = np.array([utm_to_plot(x, y) for x, y in gt_xy])
                gt_plot_full = np.array([utm_to_plot(x, y) for x, y in gt_xy_full])

                all_x = np.concatenate([pred_plot[:, 0], gt_plot_full[:, 0]])
                all_y = np.concatenate([pred_plot[:, 1], gt_plot_full[:, 1]])

                span_x = all_x.max() - all_x.min()
                span_y = all_y.max() - all_y.min()
                # Non-sequential: enforce minimum context (≥2× the sequential padding)
                pad_mul =  1.2
                min_pad =  max(span_x, span_y) * 1
                pad_x   = max(span_x * pad_mul, min_pad)
                pad_y   = max(span_y * pad_mul, min_pad)

                # tilemapbase: ymin < ymax means north < south in web mercator
                extent_sq = tilemapbase.Extent(
                    all_x.min() - pad_x,
                    all_x.max() + pad_x,
                    all_y.min() - pad_y,
                    all_y.max() + pad_y,
                ).to_aspect(1.0)

                tilemapbase.init(create=True)
                tiles = tilemapbase.tiles.Carto_Light

                fig, ax = plt.subplots(figsize=(13, 11))
                plotter = tilemapbase.Plotter(extent_sq, tiles, height=800)
                plotter.plot(ax, tiles)

                # --- Heading arrow helper ---
                def draw_heading(ax, x, y, yaw_deg, color):
                    if yaw_deg is None:
                        return

                    # CORRECT CONVERSION for Y-down Web Mercator:
                    # Compass (N=0, CW) -> Tile-Map Angle (E=0, Cartesian relative to Y-down)
                    mpl_angle = yaw_deg - 90
                    scale = (extent_sq.xmax - extent_sq.xmin) * 0.03
                    wedge = patches.Wedge((x, y), scale * 1.4,
                                        mpl_angle - 20, mpl_angle + 20,
                                        color=color, alpha=0.15, zorder=5)
                    ax.add_patch(wedge)

                # --- Per-frame connecting lines ---
                for (px, py), (gx, gy) in zip(pred_plot, gt_plot):
                    ax.plot([px, gx], [py, gy],
                            color=connect_color, linewidth=1, alpha=0.8,
                            linestyle='--', zorder=4)

                # --- Ground Truth — always draw the full trajectory as a line ---
                ax.plot(gt_plot_full[:, 0], gt_plot_full[:, 1],
                        color=gt_color, linewidth=2.0, alpha=0.9, zorder=6,
                        label='Ground Truth')
                if sequential:
                    for (gx, gy), gyaw in zip(gt_plot_full, gt_yaws_full):
                        draw_heading(ax, gx, gy, gyaw, color=gt_color)

                # --- Predicted ---
                if sequential:
                    ax.plot(pred_plot[:, 0], pred_plot[:, 1],
                            color=pred_color, linewidth=2.0, alpha=0.9, zorder=6)
                    ax.scatter(pred_plot[:, 0], pred_plot[:, 1],
                            color=pred_color, s=50, zorder=7,
                            edgecolors='white', linewidths=0.5)
                    for (px, py), pyaw in zip(pred_plot, pred_yaws):
                        draw_heading(ax, px, py, pyaw, color=pred_color)
                else:
                    # Color each predicted point by its localization error
                    err_arr = np.array(errors_plot, dtype=float)
                    vmax = np.nanpercentile(err_arr, 95) if np.any(np.isfinite(err_arr)) else 20.0
                    err_norm = plt.Normalize(vmin=0, vmax=max(vmax, 1.0))
                    sc = ax.scatter(pred_plot[:, 0], pred_plot[:, 1],
                                    c=err_arr, cmap='RdYlGn_r', norm=err_norm,
                                    s=60, zorder=7, edgecolors='white', linewidths=0.5)
                    plt.colorbar(sc, ax=ax, label='Position error (m)', shrink=0.45, pad=0.02)

                ax.set_aspect('equal')
                from matplotlib.lines import Line2D
                from matplotlib.patches import Patch
                if sequential:
                    legend_elements = [
                        Line2D([0], [0], color=gt_color, lw=2, label='Ground Truth'),
                        Line2D([0], [0], color=pred_color, lw=2, label='Predicted'),
                    ]
                else:
                    legend_elements = [
                        Patch(facecolor=gt_color, label='Ground Truth'),
                        Patch(facecolor='green', label='Predicted (low error)'),
                        Patch(facecolor='red', label='Predicted (high error)'),
                    ]
                ax.legend(handles=legend_elements, loc='upper left', fontsize=10, framealpha=0.9)

                _rate_val = result_dict.get('segment_success_rate', result_dict.get('localization_rate', 0.0))
                _rate_label = 'SegRate' if sequential else 'LocalRate'
                ax.set_title(
                    f'{"Trajectory" if sequential else "Localization"} Comparison  |  '
                    f'{seq_name} | {result_dict["model"]} | {result_dict["mode"]} \n'
                    f'Mean: {metrics["mean_error_m"]:.2f} m  '
                    f'FPS: {result_dict.get("fps", 0.0):.2f}  '
                    f'{_rate_label}: {_rate_val:.1f} %',
                    fontsize=13,
                    pad=12
                )

                plt.tight_layout()
                traj_path = output_dir / "trajectory_comparison.png"
                plt.savefig(traj_path, dpi=150, bbox_inches='tight')
                if verbose: print(f"Trajectory plot saved to: {traj_path}")
                plt.close()

        except ImportError as e:
            if verbose: print(e)
            
    # --- 4. Metrics Plots  ---
    if plot_metrics:
        try:
            # --- Prepare data ---
            errors_d = [r['error_d'] for r in results_with_gt if r.get('error_d') is not None]

            errors_yaw = [abs(r['yaw'] - r['gt_yaw']) for r in results_with_gt 
                        if r.get('yaw') is not None and r.get('gt_yaw') is not None]
            errors_yaw = [(e + 180) % 360 - 180 for e in errors_yaw]
            errors_yaw = [abs(e) for e in errors_yaw]

            def recall_at_threshold(errors, threshold):
                if not errors:
                    return None
                return sum(e <= threshold for e in errors) / len(errors) * 100

            if not errors_d:
                if verbose: print("No distance errors found. Skipping metrics plots.")
            else:
                fig, axes = plt.subplots(2, 2, figsize=(16, 12))

                # =========================================================
                # --- Top Left: Position Error Histogram ---
                # =========================================================
                ax_dist = axes[0, 0]
                ax_dist.hist(errors_d, bins=30, color=gt_color, alpha=0.7, edgecolor='black')
                ax_dist.axvline(np.mean(errors_d), color='red', linestyle='--',
                                label=f'Mean: {np.mean(errors_d):.2f}m')
                ax_dist.axvline(np.median(errors_d), color='green', linestyle='--',
                                label=f'Median: {np.median(errors_d):.2f}m')
                ax_dist.axvline(5, color='orange', linestyle=':', label='5m')
                ax_dist.set_xlabel('Position Error (m)')
                ax_dist.set_ylabel('Frequency')
                ax_dist.set_title('Position Error Distribution')
                ax_dist.legend()
                ax_dist.grid(True, alpha=0.3)

                # =========================================================
                # --- Top Right: Orientation Error Histogram ---
                # =========================================================
                ax_yaw = axes[0, 1]
                if errors_yaw:
                    ax_yaw.hist(errors_yaw, bins=30, color=pred_color, alpha=0.7, edgecolor='black')
                    ax_yaw.axvline(np.mean(errors_yaw), color='red', linestyle='--',
                                label=f'Mean: {np.mean(errors_yaw):.2f}°')
                    ax_yaw.axvline(np.median(errors_yaw), color='green', linestyle='--',
                                label=f'Median: {np.median(errors_yaw):.2f}°')
                    ax_yaw.set_xlabel('Orientation Error (°)')
                    ax_yaw.set_ylabel('Frequency')
                    ax_yaw.set_title('Orientation Error Distribution')
                    ax_yaw.legend()
                    ax_yaw.grid(True, alpha=0.3)
                else:
                    ax_yaw.text(0.5, 0.5, 'No yaw data', transform=ax_yaw.transAxes,
                                ha='center', va='center')
                    ax_yaw.set_title('Orientation Error Distribution')

                # =========================================================
                # --- Bottom Left: Position Recall (OrienterNet-style) ---
                # =========================================================
                ax_pos_recall = axes[1, 0]
                pos_thresholds = [1, 3, 5, 10]
                pos_recalls = [recall_at_threshold(errors_d, t) for t in pos_thresholds]

                bars = ax_pos_recall.bar(
                    [f'{t}m' for t in pos_thresholds],
                    pos_recalls,
                    color=ocean_colormap(np.linspace(0.3, 0.8, len(pos_thresholds)))
                )

                ax_pos_recall.set_ylim(0, 100)
                ax_pos_recall.set_ylabel('Recall (%)')
                ax_pos_recall.set_title('Position Recall (R@X)')
                ax_pos_recall.grid(True, axis='y', alpha=0.3)

                for bar, val in zip(bars, pos_recalls):
                    ax_pos_recall.text(bar.get_x() + bar.get_width()/2,
                                    bar.get_height() + 1,
                                    f'{val:.1f}%',
                                    ha='center', va='bottom')

                # =========================================================
                # --- Bottom Right: Orientation Recall ---
                # =========================================================
                ax_ori_recall = axes[1, 1]

                if errors_yaw:
                    ori_thresholds = [1, 3, 5, 10]
                    ori_recalls = [recall_at_threshold(errors_yaw, t) for t in ori_thresholds]

                    bars = ax_ori_recall.bar(
                        [f'{t}°' for t in ori_thresholds],
                        ori_recalls,
                        color=ocean_colormap(np.linspace(0.3, 0.8, len(ori_thresholds)))
                    )

                    ax_ori_recall.set_ylim(0, 100)
                    ax_ori_recall.set_ylabel('Recall (%)')
                    ax_ori_recall.set_title('Orientation Recall (R@X)')
                    ax_ori_recall.grid(True, axis='y', alpha=0.3)

                    for bar, val in zip(bars, ori_recalls):
                        ax_ori_recall.text(bar.get_x() + bar.get_width()/2,
                                        bar.get_height() + 1,
                                        f'{val:.1f}%',
                                        ha='center', va='bottom')
                else:
                    ax_ori_recall.text(0.5, 0.5, 'No yaw data',
                                    transform=ax_ori_recall.transAxes,
                                    ha='center', va='center')
                    ax_ori_recall.set_title('Orientation Recall')

                # =========================================================
                # --- Final layout ---
                # =========================================================
                _recovery_label = f'| recovery={result_dict["recovery"]}' if "recovery" in result_dict else ''
                plt.suptitle(
                    f'Localization Metrics | {result_dict["model"]} | {seq_name} | {result_dict["mode"]} {_recovery_label}\n',
                    fontsize=16, fontweight='bold'
                )
                plt.tight_layout(rect=[0, 0, 1, 0.96])

                metrics_path = output_dir / "evaluation_metrics.png"
                plt.savefig(metrics_path, dpi=150, bbox_inches='tight')
                if verbose: print(f"Metrics plot saved to: {metrics_path}")
                plt.close()

        except Exception as e:
            if verbose: print(f"Error generating metrics plots: {e}")

    # --- 5. Timing Analysis ---
    TIMING_KEYS = [
        ("street_detect_ms",       "Street detection"),
        ("feature_extract_ms",     "Feature extract"),
        ("feat_image_load_ms",     "  . image load"),
        ("feat_intrinsics_ms",     "  . intrinsics"),
        ("feat_superpoint_ms",     "  . SuperPoint"),
        ("proximity_filter_ms",    "Proximity filter"),
        ("global_prefilter_ms",    "Global prefilter"),
        ("matching_loop_ms",       "Matching loop"),
        ("match_tensor_build_ms",  "  . tensor build"),
        ("match_lightglue_ms",     "  . LightGlue"),
        ("match_homography_ms",    "  . homography"),
        ("neighbour_expansion_ms", "Neighbour expansion"),
        ("scoring_ms",             "Scoring"),
        ("geo_validation_ms",   "Geo validation"),
        ("aggregation_ms",      "Aggregation"),
        ("pnp_ms",              "PnP"),
        ("building_refine_ms",  "Building refine"),
        ("jump_filter_ms",      "Jump filter"),
        ("total_ms",            "TOTAL"),
    ]

    # Collect per-frame timing dicts
    frame_timings = [
        res["timings_ms"] for res in result_dict.values()
        if isinstance(res, dict) and "timings_ms" in res
    ]

    if frame_timings:
        n = len(frame_timings)

        # Build per-stage arrays
        stage_data = {}
        for key, label in TIMING_KEYS:
            vals = [t[key] for t in frame_timings if key in t]
            if vals:
                stage_data[label] = np.array(vals)

        # ── Print summary table ───────────────────────────────────────────
        if verbose:
            print("\n" + "=" * 65)
            print(f"TIMING ANALYSIS  ({n} frames)")
            print("=" * 65)
            print(f"  {'Stage':<24} {'mean':>7}  {'median':>7}  {'std':>7}  {'max':>7}  ms")
            print("-" * 65)
            for label, vals in stage_data.items():
                sep = "-" * 65 if label == "TOTAL" else ""
                if sep:
                    print(sep)
                print(f"  {label:<24} {vals.mean():>7.1f}  "
                    f"{np.median(vals):>7.1f}  "
                    f"{vals.std():>7.1f}  "
                    f"{vals.max():>7.1f}")
            print("=" * 65 + "\n")

        # ── Save timing metrics to JSON ───────────────────────────────────
        timing_summary = {}
        for label, vals in stage_data.items():
            timing_summary[label] = {
                "mean_ms":   float(vals.mean()),
                "median_ms": float(np.median(vals)),
                "std_ms":    float(vals.std()),
                "max_ms":    float(vals.max()),
                "min_ms":    float(vals.min()),
            }
        timing_summary["n_frames"] = n

        timing_json_path = output_dir / "timing_analysis.json"
        with open(timing_json_path, "w") as f:
            json.dump(timing_summary, f, indent=2)
        if verbose: print(f"Timing summary saved to: {timing_json_path}")

    # Save metrics
    metrics_path = output_dir / "evaluation_metrics.json"
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)

    return metrics


def _heading_from_trajectory(lats: list, lons: list, sigma_frames: int = 10) -> list:
    """
    Compute direction-of-travel heading (degrees, 0=N CW) for each frame of a
    lat/lon trajectory via Gaussian-smoothed gradient.  Frames with near-zero
    displacement receive the nearest neighbour heading (extrapolated by the smoother).

    Returns a list of float | None, same length as input.
    """
    import math as _m
    from scipy.ndimage import gaussian_filter1d

    n = len(lats)
    if n < 2:
        return [None] * n

    east  = np.empty(n)
    north = np.empty(n)
    for i, (lat, lon) in enumerate(zip(lats, lons)):
        e_i, n_i, _, _ = latlon_to_utm(float(lat), float(lon))
        east[i]  = e_i
        north[i] = n_i

    sig    = max(2, sigma_frames)
    east_s  = gaussian_filter1d(east,  sigma=sig)
    north_s = gaussian_filter1d(north, sigma=sig)
    dx = np.gradient(east_s)
    dy = np.gradient(north_s)

    headings: list[float | None] = []
    for i in range(n):
        if _m.isfinite(dx[i]) and _m.isfinite(dy[i]):
            headings.append(float(_m.degrees(_m.atan2(dx[i], dy[i])) % 360.0))
        else:
            headings.append(None)
    return headings


def extract_metrics(result_dict: dict) -> dict:
    """Compute metrics from a result_dict without saving files or plots."""
    results_with_gt = [
        r for r in result_dict.values()
        if isinstance(r, dict)
        and r.get("gt_lat") is not None
        and r.get("lat") is not None
    ]
    if not results_with_gt:
        return {}

    errors_d = [r["error_d"] for r in results_with_gt if r.get("error_d") is not None]
    errors_yaw = [abs(r["yaw"] - r["gt_yaw"]) for r in results_with_gt
                  if r.get("yaw") is not None and r.get("gt_yaw") is not None]
    errors_yaw = [abs((e + 180) % 360 - 180) for e in errors_yaw]

    def recall(errors, thr):
        return sum(e <= thr for e in errors) / len(errors) * 100 if errors else None

    return {
        "APE_mean_m":    np.mean(errors_d)    if errors_d   else None,
        "APE_median_m":  np.median(errors_d)  if errors_d   else None,
        "APE_std_m":     np.std(errors_d)     if errors_d   else None,
        "AOE_mean_deg":  np.mean(errors_yaw)  if errors_yaw else None,
        "AOE_median_deg": np.median(errors_yaw) if errors_yaw else None,
        "AOE_std_deg":   np.std(errors_yaw)   if errors_yaw else None,
        "mean_error_m":  np.mean(errors_d)   if errors_d   else None,
        "R@3m":          recall(errors_d, 3),
        "R@5m":          recall(errors_d, 5),
        "R@10m":         recall(errors_d, 10),
        "R@3deg":        recall(errors_yaw, 3),
        "R@5deg":        recall(errors_yaw, 5),
        "R@10deg":       recall(errors_yaw, 10),
        "fps":           result_dict.get("fps"),
        "success_rate":  result_dict.get("segment_success_rate"),
    }
