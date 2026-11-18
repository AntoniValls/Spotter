"""
Viz utilities related to Feature extraction and Segmentation on GSV images
"""
import os, sys
import json
from pathlib import Path
import tempfile
import webbrowser


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from core.geo import latlon_to_utm
from features.utils import haversine_distance
from inout.utils import parse_feature_filename
import cv2
from typing import List, Tuple, Dict
import numpy as np
import os
import tilemapbase
from pyproj import Proj
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
mapinmeters_path = os.path.join(base_dir, 'modules', 'mapinmeters')
sys.path.append(mapinmeters_path)
from mapinmeters.extentutm import ExtentUTM

def plot_altitude_histogram(feature_data, save_dir=None):
    """
    Shows the spread of feature heights.
    A wide spread indicates successful facade feature extraction.
    Saves to save_dir/alt_{basename}.png (or temp dir if save_dir is None).
    """
    alts = [f['world_coords']['alt'] for f in feature_data['features_3d']]
    basename = os.path.splitext(
        os.path.basename(feature_data['image_info'].get('filepath', 'image'))
    )[0]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist(alts, bins=40, color='teal', edgecolor='white', alpha=0.7)
    ax.axvline(np.mean(alts), color='red', linestyle='--',
               label=f'Mean Alt: {np.mean(alts):.2f}m')
    ax.set_title("Altitude Diagnostic: Feature Height Distribution")
    ax.set_xlabel("Altitude (meters)")
    ax.set_ylabel("Count")
    ax.grid(axis='y', linestyle=':', alpha=0.6)
    ax.legend()
    plt.tight_layout()

    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        out = os.path.join(save_dir, f"alt_{basename}.png")
    else:
        out = os.path.join(tempfile.gettempdir(), f"alt_{basename}.png")
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"[viz] Altitude histogram saved → {out}")

def plot_segmentation_result(image, mask, metadata, model_seg, plots_dir, show=False):
        """
        Helper function to plot segmentation results
        """
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Original image
        axes[0].imshow(image)
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        # Mask
        axes[1].imshow(mask, cmap='gray')
        axes[1].set_title('Building Mask')
        axes[1].axis('off')
        
        # Overlay
        overlay = image.copy()
        overlay[mask > 0] = overlay[mask > 0] * 0.7 + np.array([255, 0, 0]) * 0.3  # Red overlay
        axes[2].imshow(overlay.astype(np.uint8))
        axes[2].set_title('Overlay')
        axes[2].axis('off')
        
        # Add metadata as title
        if metadata is not None:
            fig.suptitle(f"SegModel: {model_seg}, Lat: {metadata['lat']:.6f}, Lon: {metadata['lon']:.6f}, "
                        f"Heading: {metadata['heading']}°, Date: {metadata['date']}", 
                        fontsize=10)
        
        if show:
            plt.show()

        # Save plot
        image_filename = os.path.basename(metadata['filepath'])
        plot_filename = f"segmentation_{image_filename.replace('.jpg', '.png')}"
        plot_path = os.path.join(plots_dir, plot_filename)
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()  # Close to free memory

def plot_features_on_masked_image(original_image, masked_image, mask, features, filename,
                                   save_dir=None):
    """
    Save three-panel visualisation:
      Left  — original image with all detected keypoints overlaid
      Centre — segmented (building-masked) image with keypoints overlaid
      Right  — binary segmentation mask

    The figure is written to ``save_dir/features_{filename}.png`` when *save_dir*
    is given; otherwise it goes to a temp file.  ``plt.show()`` is intentionally
    avoided because the Agg backend (non-interactive) cannot display windows.
    """

    # Convert tensors to numpy
    if original_image.dim() == 3:  # (C, H, W)
        orig_np   = original_image.cpu().permute(1, 2, 0).numpy()
        masked_np = masked_image.cpu().permute(1, 2, 0).numpy()
    else:
        orig_np   = original_image.cpu().numpy()
        masked_np = masked_image.cpu().numpy()

    if orig_np.max() > 1.0:
        orig_np   = orig_np   / 255.0
        masked_np = masked_np / 255.0

    keypoints = features['keypoints'].squeeze(0).cpu().numpy()
    scores    = features['keypoint_scores'].squeeze(0).cpu().numpy()

    fig, axes = plt.subplots(1, 2, figsize=(18, 6))

    # ── Panel 1: features on original image ─────────────────────────────────
    axes[0].imshow(orig_np, cmap='gray' if orig_np.ndim == 2 else None)
    if len(keypoints) > 0:
        sc = axes[0].scatter(keypoints[:, 0], keypoints[:, 1],
                             c=scores, cmap='plasma', s=15, alpha=0.85,
                             linewidths=0, vmin=scores.min(), vmax=scores.max())
        plt.colorbar(sc, ax=axes[0], shrink=0.6, label='Score')
    axes[0].set_title(f'Features on Image\n{len(keypoints)} keypoints')
    axes[0].axis('off')

    # ── Panel 2: features on segmented (masked) image ───────────────────────
    axes[1].imshow(masked_np, cmap='gray' if masked_np.ndim == 2 else None)
    if len(keypoints) > 0:
        # Highlight only keypoints that fall inside the mask
        kp_x = keypoints[:, 0].astype(int).clip(0, mask.shape[1] - 1)
        kp_y = keypoints[:, 1].astype(int).clip(0, mask.shape[0] - 1)
        on_mask = mask[kp_y, kp_x]
        if on_mask.any():
            sc2 = axes[1].scatter(keypoints[on_mask, 0], keypoints[on_mask, 1],
                                  c=scores[on_mask], cmap='plasma', s=20, alpha=0.9,
                                  linewidths=0)
            plt.colorbar(sc2, ax=axes[1], shrink=0.6, label='Score')
        if (~on_mask).any():
            axes[1].scatter(keypoints[~on_mask, 0], keypoints[~on_mask, 1],
                            c='gray', s=8, alpha=0.3, linewidths=0)
    axes[1].set_title(f'Features on Segmented Image\n'
                      f'{on_mask.sum() if len(keypoints) > 0 else 0} on building mask')
    axes[1].axis('off')

    fig.suptitle(filename, fontsize=9, y=1.01)
    plt.tight_layout()

    # Save to file
    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        out = os.path.join(save_dir, f"features_{filename}.png")
    else:
        out = os.path.join(tempfile.gettempdir(), f"features_{filename}.png")
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"[viz] Features plot saved → {out}")


def plot_feature_extraction_summary(
    original_image,
    masked_image,
    mask,
    features,
    world_features,
    filter_data: dict,
    image_info: dict,
    zone_number: int,
    basename: str,
    save_dir=None,
):
    """
    Saves three separate images for one GSV image:
      1. ``feat_img_{basename}.png``  — original image with all SuperPoint keypoints
      2. ``feat_mask_{basename}.png`` — masked image, on-building keypoints coloured
      3. ``feat_osm_{basename}.png``  — OSM tile with accepted (blue) / rejected (red)
    """
    out_dir = save_dir if save_dir is not None else tempfile.gettempdir()
    os.makedirs(out_dir, exist_ok=True)

    # ── tensor → numpy ───────────────────────────────────────────────────────
    if original_image.dim() == 3:
        orig_np   = original_image.cpu().permute(1, 2, 0).numpy()
        masked_np = masked_image.cpu().permute(1, 2, 0).numpy()
    else:
        orig_np   = original_image.cpu().numpy()
        masked_np = masked_image.cpu().numpy()
    if orig_np.max() > 1.0:
        orig_np   = orig_np   / 255.0
        masked_np = masked_np / 255.0

    keypoints = features['keypoints'].squeeze(0).cpu().numpy()
    scores    = features['keypoint_scores'].squeeze(0).cpu().numpy()
    vmin, vmax = (scores.min(), scores.max()) if len(scores) > 0 else (0, 1)

    # Derive a consistent figsize from the image pixel dimensions so both
    # image plots come out exactly the same size.
    h_px, w_px = orig_np.shape[:2]
    fig_w = 10.0
    fig_h = fig_w * h_px / w_px

    # ── Image 1: original + all keypoints ────────────────────────────────────
    fig1, ax1 = plt.subplots(figsize=(fig_w, fig_h))
    ax1.imshow(orig_np)
    score_sc = None
    if len(keypoints) > 0:
        score_sc = ax1.scatter(keypoints[:, 0], keypoints[:, 1],
                               c=scores, cmap='plasma', s=60, alpha=0.85,
                               linewidths=0, vmin=vmin, vmax=vmax)
    #if score_sc is not None:
        #fig1.colorbar(score_sc, ax=ax1, shrink=0.7, pad=0.02, label='Score')
    ax1.axis('off')
    fig1.subplots_adjust(left=0, right=1, top=1, bottom=0)
    out1 = os.path.join(out_dir, f'feat_img_{basename}.png')
    fig1.savefig(out1, dpi=150, bbox_inches='tight', pad_inches=0)
    plt.close(fig1)
    print(f'[viz] → {out1}')

    # ── Image 2: masked image + on/off-building keypoints ────────────────────
    fig2, ax2 = plt.subplots(figsize=(fig_w, fig_h))
    ax2.imshow(masked_np)
    if len(keypoints) > 0:
        kp_x    = keypoints[:, 0].astype(int).clip(0, mask.shape[1] - 1)
        kp_y    = keypoints[:, 1].astype(int).clip(0, mask.shape[0] - 1)
        on_mask = mask[kp_y, kp_x]
        if on_mask.any():
            sc2 = ax2.scatter(keypoints[on_mask, 0], keypoints[on_mask, 1],
                              c=scores[on_mask], cmap='plasma', s=60, alpha=0.9,
                              linewidths=0, vmin=vmin, vmax=vmax)
            #fig2.colorbar(sc2, ax=ax2, shrink=0.7, pad=0.02, label='Score')
        if (~on_mask).any():
            ax2.scatter(keypoints[~on_mask, 0], keypoints[~on_mask, 1],
                        c='gray', s=8, alpha=0.3, linewidths=0)
    ax2.axis('off')
    fig2.subplots_adjust(left=0, right=1, top=1, bottom=0)
    out2 = os.path.join(out_dir, f'feat_mask_{basename}.png')
    fig2.savefig(out2, dpi=150, bbox_inches='tight', pad_inches=0)
    plt.close(fig2)
    print(f'[viz] → {out2}')

    # ── Image 3: OSM tile, accepted (blue) / rejected (red) ──────────────────
    center_lat = image_info['lat']
    center_lon = image_info['lon']
    heading    = image_info.get('heading', 0)
    buffer_m   = 30   # tighter zoom

    enu_rejected = filter_data.get('enu_rejected', np.empty((0, 2), dtype=np.float32))
    lat0 = filter_data.get('lat0', center_lat)
    lon0 = filter_data.get('lon0', center_lon)
    M_lat = 111_320.0
    M_lon = 111_320.0 * np.cos(np.radians(lat0))

    proj_utm = Proj(proj='utm', zone=zone_number, ellps='WGS84', preserve_units=False)
    center_x, center_y = proj_utm(center_lon, center_lat)

    earth_r = 6_378_137.0
    # Asymmetric margins: camera sits upper-right, more space to left and below
    buf_left  = buffer_m 
    buf_right = buffer_m 
    buf_top   = buffer_m * 0.5
    buf_bot   = buffer_m * 1.2
    dlat_top = (buf_top / earth_r) * (180 / np.pi)
    dlat_bot = (buf_bot / earth_r) * (180 / np.pi)
    cos_lat  = np.cos(np.radians(center_lat))
    dlon_l   = (buf_left  / (earth_r * cos_lat)) * (180 / np.pi)
    dlon_r   = (buf_right / (earth_r * cos_lat)) * (180 / np.pi)
    extent = ExtentUTM(center_lon - dlon_l, center_lon + dlon_r,
                       center_lat - dlat_bot, center_lat + dlat_top,
                       zone_number, proj_utm)
    extent_r = extent.to_aspect(1)  

    tilemapbase.start_logging()
    tilemapbase.init(create=True)
    tiles   = tilemapbase.tiles.build_OSM()
    plotter = tilemapbase.Plotter(extent_r, tiles, width=900)

    fig3, ax3 = plt.subplots(figsize=(fig_w * 2.5, fig_w * 2 * 9 / 16))
    plotter.plot(ax3, tiles)

    # Convert OSM tile to greyscale and lighten for a cleaner background
    for _img in ax3.get_images():
        _arr = np.asarray(_img.get_array())
        if _arr.ndim != 3 or _arr.shape[2] < 3:
            continue
        _dtype = _arr.dtype
        _rgb = _arr[..., :3].astype(np.float64)
        _lum = 0.299 * _rgb[..., 0] + 0.587 * _rgb[..., 1] + 0.114 * _rgb[..., 2]
        _gray = np.stack([_lum, _lum, _lum], axis=-1)
        _maxv = 255.0 if _dtype == np.uint8 else 1.0
        _gray = (_gray * 0.65 + _maxv * 0.35).clip(0, _maxv)
        if _arr.shape[2] == 4:
            _gray = np.concatenate([_gray, _arr[..., 3:4].astype(np.float64)], axis=-1)
        _img.set_data(_gray.astype(_dtype))

    n_rej = len(enu_rejected)
    n_acc = len(world_features) if world_features else 0

    if n_rej > 0:
        rej_lat = lat0 + enu_rejected[:, 1] / M_lat
        rej_lon = lon0 + enu_rejected[:, 0] / M_lon
        rej_x, rej_y = proj_utm(rej_lon, rej_lat)
        ax3.scatter(rej_x, rej_y, c='red', s=60, alpha=0.75, linewidths=0,
                    label=f'Rejected ({n_rej})', zorder=4)

    if n_acc > 0:
        acc_lat = np.array([f['world_coords']['lat'] for f in world_features])
        acc_lon = np.array([f['world_coords']['lon'] for f in world_features])
        acc_x, acc_y = proj_utm(acc_lon, acc_lat)
        ax3.scatter(acc_x, acc_y, c='dodgerblue', s=60, alpha=0.9,
                    edgecolors='black', linewidth=0.4,
                    label=f'Accepted ({n_acc})', zorder=5)

    arrow_len = buffer_m * 0.15
    ax3.scatter(center_x, center_y, c='orange', s=1200, marker='*',
                zorder=6, edgecolors='darkorange', linewidth=1)
    ax3.annotate('',
        xy=(center_x + arrow_len * np.sin(np.radians(heading)),
            center_y + arrow_len * np.cos(np.radians(heading))),
        xytext=(center_x, center_y),
        arrowprops=dict(arrowstyle='->', color='orange', lw=4,
                        mutation_scale=35), zorder=7)

    # Custom legend handles so marker sizes are fixed regardless of scatter s
    from matplotlib.lines import Line2D
    _leg = []
    if n_rej > 0:
        _leg.append(Line2D([0], [0], marker='o', color='w',
                           markerfacecolor='red', markersize=12, alpha=0.75,
                           label=f'Rejected ({n_rej})'))
    if n_acc > 0:
        _leg.append(Line2D([0], [0], marker='o', color='w',
                           markerfacecolor='dodgerblue', markersize=12,
                           markeredgecolor='black', markeredgewidth=0.4,
                           label=f'Accepted ({n_acc})'))
    _leg.append(Line2D([0], [0], marker='*', color='w',
                       markerfacecolor='orange', markersize=24,
                       markeredgecolor='darkorange', markeredgewidth=0.8,
                       label='Camera'))
    ax3.legend(handles=_leg, loc='upper right', fontsize=28, framealpha=0.9)
    ax3.axis('off')
    fig3.subplots_adjust(left=0, right=1, top=1, bottom=0)
    out3 = os.path.join(out_dir, f'feat_osm_{basename}.png')
    fig3.savefig(out3, dpi=150, bbox_inches='tight', pad_inches=0)
    plt.close(fig3)
    print(f'[viz] → {out3}')


def plot_gsv_tile(center_lat: float, center_lon: float,
                coordinates: List[Tuple[float, float]],
                osm_data,
                radius_km: float = 0.3,
                gt_positions: List[Tuple[float, float]] = None,
                ):
        """
        Visualize the GSV tile with coordinates, center point, and optional GT trajectory.

        gt_positions: list of (lat, lon) tuples drawn as an orange line + dots.
        """
        fig, ax = plt.subplots(1, 1, figsize=(12, 10))

        # Plot OSM data if available
        if osm_data is not None:
            edges = osm_data['edges']
            edges_latlon = edges.to_crs('EPSG:4326')
            edges_latlon.plot(ax=ax, color='gray', linewidth=1, alpha=0.7, label='Roads')

            if 'building_area' in osm_data and not osm_data['building_area'].empty:
                buildings_latlon = osm_data['building_area'].to_crs('EPSG:4326')
                buildings_latlon.plot(ax=ax, color='lightgray', alpha=0.5, label='Buildings')

            if 'walkable_area' in osm_data and not osm_data['walkable_area'].empty:
                walkable_latlon = osm_data['walkable_area'].to_crs('EPSG:4326')
                walkable_latlon.plot(ax=ax, color='lightgreen', alpha=0.3, label='Walkable Areas')

        # Plot GSV coordinates
        if coordinates:
            lats, lons = zip(*coordinates)
            ax.scatter(lons, lats, c='blue', s=10, alpha=0.6, label=f'GSV Points ({len(coordinates)})')

        # Plot GT trajectory if provided
        if gt_positions and len(gt_positions) >= 2:
            gt_lats = [p[0] for p in gt_positions]
            gt_lons = [p[1] for p in gt_positions]
            ax.plot(gt_lons, gt_lats, color='#F97316', linewidth=2.5,
                    alpha=0.9, zorder=5, label=f'GT trajectory ({len(gt_positions)} pts)')
            ax.scatter(gt_lons[0],  gt_lats[0],  c='#F97316', s=80,
                       zorder=6, edgecolors='black', linewidths=0.8)
            ax.scatter(gt_lons[-1], gt_lats[-1], c='#F97316', s=80, marker='s',
                       zorder=6, edgecolors='black', linewidths=0.8)

        # Center point
        ax.scatter(center_lon, center_lat, c='red', s=100, marker='*',
                label='Center', zorder=7, edgecolors='black', linewidth=1)

        # Radius circle
        radius_deg = radius_km / 111.32
        circle = Circle((center_lon, center_lat), radius_deg,
                    fill=False, color='red', linestyle='--', linewidth=2)
        ax.add_patch(circle)
        # PatchCollection handles can't go in the legend automatically — use a proxy
        from matplotlib.lines import Line2D
        _circle_proxy = Line2D([0], [0], color='red', linestyle='--', linewidth=2,
                               label=f'Radius ({radius_km:.2f} km)')

        ax.set_aspect('equal')
        ax.set_xlabel('Longitude')
        ax.set_ylabel('Latitude')
        ax.set_title(f'GSV Tile Visualization\nCenter: ({center_lat:.6f}, {center_lon:.6f})')
        _handles, _labels = ax.get_legend_handles_labels()
        ax.legend(handles=_handles + [_circle_proxy],
                  bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        import matplotlib
        if matplotlib.get_backend().lower() != 'agg':
            plt.show()
        else:
            _out = Path(__file__).parent / "gsv_tile_viz.png"
            plt.savefig(_out, dpi=150, bbox_inches='tight')
            print(f"Plot saved to {_out}")

        print(f"Tile Summary:")
        print(f"- Center: ({center_lat:.6f}, {center_lon:.6f})")
        print(f"- Radius: {radius_km} km")
        print(f"- Total GSV coordinates: {len(coordinates)}")
        if coordinates:
            print(f"- Coordinate density: {len(coordinates)/(3.14159 * radius_km**2):.1f} points/km²")

        return

def plot_osm_with_features(feature_data: Dict,
                           zone_number: int,
                           max_features_to_plot: int = 1000,
                           buffer_meters: int = 50,
                           save_dir=None):
        """
        Plot OSM tile with extracted feature locations for one GSV image.

        The figure is saved to ``save_dir/map_{basename}.png`` when *save_dir* is
        provided; otherwise to a temp file.  ``plt.show()`` is avoided because the
        Agg backend (non-interactive) cannot display windows.

        Args:
            feature_data: dict with keys ``image_info`` and ``features_3d``
            zone_number:  UTM zone number
            max_features_to_plot: subsample threshold for large feature sets
            buffer_meters: half-size of the map window around the camera
            save_dir:     directory to write the PNG into (created if absent)
        """
        if not feature_data or 'features_3d' not in feature_data:
            print("Invalid feature data provided")
            return

        image_info  = feature_data['image_info']
        features_3d = feature_data['features_3d']
        num_features = len(features_3d)

        center_lat = image_info['lat']
        center_lon = image_info['lon']
        heading    = image_info['heading']
        basename   = os.path.splitext(os.path.basename(image_info.get('filepath', 'image')))[0]

        proj_utm = Proj(proj="utm", zone=zone_number, ellps="WGS84", preserve_units=False)
        center_x, center_y = proj_utm(center_lon, center_lat)

        earth_radius = 6378137
        delta_lat = (buffer_meters / earth_radius) * (180 / np.pi)
        delta_lon = (buffer_meters / (earth_radius * np.cos(np.radians(center_lat)))) * (180 / np.pi)

        min_lat, max_lat = center_lat - delta_lat, center_lat + delta_lat
        min_lon, max_lon = center_lon - delta_lon, center_lon + delta_lon

        extent_utm    = ExtentUTM(min_lon, max_lon, min_lat, max_lat, zone_number, proj_utm)
        extent_utm_sq = extent_utm.to_aspect(1.0)

        tilemapbase.start_logging()
        tilemapbase.init(create=True)
        tiles = tilemapbase.tiles.build_OSM()

        fig, ax = plt.subplots(figsize=(10, 10))
        plotter = tilemapbase.Plotter(extent_utm_sq, tiles, width=600)
        plotter.plot(ax, tiles)

        # Subsample if needed
        if num_features > max_features_to_plot:
            step = num_features // max_features_to_plot
            features_3d = features_3d[::step]

        feature_xs = [proj_utm(f['world_coords']['lon'], f['world_coords']['lat'])[0]
                      for f in features_3d]
        feature_ys = [proj_utm(f['world_coords']['lon'], f['world_coords']['lat'])[1]
                      for f in features_3d]

        if feature_xs:
            ax.scatter(feature_xs, feature_ys, c='dodgerblue', s=18, alpha=0.75,
                       label=f'Features ({len(feature_xs)})', edgecolors='black',
                       linewidth=0.3, zorder=4)

        # Camera position
        ax.scatter(center_x, center_y, c='red', s=220, marker='*',
                   label='Camera', zorder=6, edgecolors='black', linewidth=1)

        # Heading arrow
        arrow_len = buffer_meters * 0.15
        ax.annotate('', xy=(center_x + arrow_len * np.sin(np.radians(heading)),
                             center_y + arrow_len * np.cos(np.radians(heading))),
                    xytext=(center_x, center_y),
                    arrowprops=dict(arrowstyle='->', color='red', lw=2), zorder=7)

        ax.set_aspect('equal')
        ax.set_xlabel('Eastings (m)')
        ax.set_ylabel('Northings (m)')
        ax.set_title(f"OSM Map — Features (UTM {zone_number})\n"
                     f"({center_lat:.6f}, {center_lon:.6f})  heading={heading}°  "
                     f"features={len(feature_xs)}")
        ax.legend(loc='upper right')
        plt.tight_layout()

        if save_dir is not None:
            os.makedirs(save_dir, exist_ok=True)
            out = os.path.join(save_dir, f"map_{basename}.png")
        else:
            out = os.path.join(tempfile.gettempdir(), f"map_{basename}.png")
        plt.savefig(out, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"[viz] Map plot saved → {out}")
        
def plot_osm_localization(gsv_info: Dict, query_result: Dict, 
                         zone_number: int, zoom_level: int = 17, buffer_meters: int = 50):
    """
    Enhanced OSM map showing:
    - GSV Reference (Red Star + Heading)
    - Initial PnP Estimate (Blue X + Predicted Heading)
    - Sidewalk Candidates (Small Orange dots)
    - Final Refined Position (Green Circle + Final Heading)
    """
    import matplotlib.patches as patches

    # --- Extract coordinates and rotations ---
    gsv_lat, gsv_lon = gsv_info["lat"], gsv_info["lon"]
    gsv_heading = gsv_info["heading"]       

    q_lat, q_lon, q_alt = query_result["lat"], query_result["lon"], query_result["alt"]

    # Extract predicted heading from the query result (Yaw from your R analysis)
    # Ensure your localize function returns 'yaw' in the result dict
    q_yaw = query_result["yaw"] 
    
    candidates = query_result.get("sidewalk_candidates", [])
    proj_utm = Proj(proj="utm", zone=zone_number, ellps="WGS84", preserve_units=False)
    
    gsv_x, gsv_y = proj_utm(gsv_lon, gsv_lat)
    q_x, q_y = proj_utm(q_lon, q_lat)

    # Extract GT lat and lon
    gt_lat = query_result['gt_lat']
    gt_lon = query_result['gt_lon']
    gt_yaw = query_result['gt_yaw']
    if gt_lat is not None:
        gt_x, gt_y = proj_utm(gt_lon, gt_lat)
        error_d = query_result['error_d']

    # --- Setup Plotting ---
    cx, cy = (gsv_x + q_x) / 2, (gsv_y + q_y) / 2
    delta = buffer_meters
    lon_min, lat_min = proj_utm(cx - delta, cy - delta, inverse=True)
    lon_max, lat_max = proj_utm(cx + delta, cy + delta, inverse=True)

     # Create ExtentUTM object
    extent_utm = ExtentUTM(lon_min, lon_max, lat_min, lat_max, zone_number, proj_utm)
    extent_utm_sq = extent_utm.to_aspect(1.0)  # Square aspect ratio
    
    # Initialize tilemapbase
    tilemapbase.start_logging()
    tilemapbase.init(create=True)
    tiles = tilemapbase.tiles.build_OSM()

    _, ax = plt.subplots(figsize=(12, 10))
    plotter = tilemapbase.Plotter(extent_utm_sq, tiles, width=600)
    plotter.plot(ax, tiles)

    def draw_fov(ax, x, y, angle_deg, color, label, length=10):

        """Helper to draw a heading arrow and a small FOV wedge"""

        # OpenCV Yaw to Map Heading conversion

        # CONVERSION: Compass (N=0, Clockwise) to Matplotlib (E=0, CCW)
        # 0 North becomes 90 deg, 90 East becomes 0 deg, 180 South becomes -90 deg
        mpl_angle = 90 - angle_deg

        # Draw a transparent wedge to show FOV
        wedge = patches.Wedge(
            (x, y), 
            length * 1.5, 
            mpl_angle - 20, 
            mpl_angle + 20, 
            color=color, 
            alpha=0.2, 
            zorder=5
        )
        ax.add_patch(wedge) 

    # 1. GSV Reference
    ax.scatter(gsv_x, gsv_y, c='red', s=250, marker='*', label='GSV Reference', zorder=10, edgecolors='black')
    draw_fov(ax, gsv_x, gsv_y, gsv_heading, 'red', 'GSV Heading')

    # 1.1 GT (If exists)
    if gt_lat is not None:
        ax.scatter(gt_x, gt_y, c='blue', s=250, marker='*', label=f'GT. (Error = {error_d:2f} m)', zorder=10, edgecolors='black')
        if gt_yaw is not None:
            draw_fov(ax, gt_x, gt_y, gt_yaw, 'blue', 'GT Heading')

    # 2. Refined Position
    ax.scatter(q_x, q_y, c='#2ecc71', s=150, marker='o', label=f'Predicted Position ({q_lat:.3f}, {q_lon:.3f}, {q_alt:.2f})', 
               zorder=9, edgecolors='black')
    draw_fov(ax, q_x, q_y, q_yaw, '#2ecc71', 'Refined Heading')

    # 2.1 Sidewalk Candidates
    sidewalk_cand = query_result.get('sidewalk_candidates')
    if sidewalk_cand:
        cand_coords = np.array([proj_utm(c[1], c[0]) for c in sidewalk_cand])
        ax.scatter(cand_coords[:, 0], cand_coords[:, 1], c='orange', s=15, 
                   label='Candidates', zorder=8, alpha=0.5)

    ax.set_aspect('equal')
    ax.legend(loc='upper right')
    ax.set_title(f"Camera Pose Visualization\nRefined RMSE: {query_result.get('reproj_rmse_px', 0):.2f} px")
    plt.show()

def plot_altitude_optimization(image_path, offsets, errors, best_offset, pts_3d_base, world_features_optimized, camera_matrix):
    fig = plt.figure(figsize=(20, 7))
    
    # --- Panel 1: Error Curve ---
    ax1 = fig.add_subplot(1, 3, 1)
    ax1.plot(offsets, errors, color='royalblue', linewidth=2)
    ax1.axvline(best_offset, color='red', linestyle='--', label=f'Best: {best_offset:+.2f}m')
    ax1.set_title("PnP Pose Error vs. Altitude")
    ax1.set_xlabel("Offset (m)")
    ax1.set_ylabel("Error (m)")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # --- Panel 2: Vertical Profile ---
    ax2 = fig.add_subplot(1, 3, 2)
    dist_horiz = np.sqrt(pts_3d_base[:, 0]**2 + pts_3d_base[:, 1]**2)
    original_up = pts_3d_base[:, 2]
    optimized_up = np.array([f['local_xyz'][2] for f in world_features_optimized])
    
    ax2.scatter(dist_horiz, original_up, alpha=0.3, s=10, color='gray', label='Original')
    ax2.scatter(dist_horiz, optimized_up, alpha=0.7, s=15, color='forestgreen', label='Optimized')
    ax2.axhline(y=-2.5, color='black', linewidth=2, label='Ground')
    ax2.set_title("Side Profile (Z-Distribution)")
    ax2.set_xlabel("Distance from Camera (m)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # --- Panel 3: Reprojection Overlay ---
    ax3 = fig.add_subplot(1, 3, 3)
    img = plt.imread(image_path)
    ax3.imshow(img)
    
    # 1. Get the best pose again for reprojection
    pts_2d_orig = np.array([f['keypoint_2d'] for f in world_features_optimized])
    pts_3d_best = np.array([f['local_xyz'] for f in world_features_optimized])
    
    success, rvec, tvec = cv2.solvePnP(pts_3d_best, pts_2d_orig, camera_matrix, None)[:3]
    
    if success:
        # Project 3D points back to 2D
        reprojected_pts, _ = cv2.projectPoints(pts_3d_best, rvec, tvec, camera_matrix, None)
        reprojected_pts = reprojected_pts.squeeze()
        
        ax3.scatter(pts_2d_orig[:, 0], pts_2d_orig[:, 1], c='red', s=10, label='Original 2D', alpha=0.5)
        ax3.scatter(reprojected_pts[:, 0], reprojected_pts[:, 1], edgecolors='lime', facecolors='none', s=20, label='Reprojected 3D')
    
    ax3.set_title("2D Reprojection Alignment")
    ax3.axis('off')
    ax3.legend(loc='upper right')

    plt.tight_layout()
    plt.show()

def plot_trajectory_comparison(all_results, output_dir, verbose=True):
    try:
        import tilemapbase
        from pyproj import Proj
        import matplotlib.patches as patches
        import cmocean.cm as cmo # type: ignore

        ocean_colormap = cmo.thermal
        gt_color = ocean_colormap(0.2) 
        spotter_color = ocean_colormap(0.9)  
        orienternet_color = ocean_colormap(0.6)  
        connect_color = ocean_colormap(0)
        seq_name = output_dir.parent.name

        # --- get UTM projection from first model ---
        first_model = next(iter(all_results.values()))
        first_entry = next(v for v in first_model.values() if isinstance(v, dict))
        
        _, _, zone_num, is_northern = latlon_to_utm(first_entry["lat"], first_entry["lon"])
        is_northern = True if is_northern == "north" else False
        proj_utm = Proj(proj="utm", zone=zone_num, ellps="WGS84",
                        south=not is_northern, preserve_units=False)

        def utm_to_plot(x, y):
            lon, lat = proj_utm(x, y, inverse=True)
            return tilemapbase.project(lon, lat)

        # Collect GT data separately BEFORE the model loop
        gt_xy_all = []
        gt_yaws_all = []
        first_result = next(iter(all_results.values()))
        for res in first_result.values():
            if not isinstance(res, dict):
                continue
            if res.get("lat") and res.get("gt_lat"):
                gx, gy = proj_utm(res['gt_lon'], res['gt_lat'])
                gt_xy_all.append((gx, gy))
                gt_yaws_all.append(res['gt_yaw'])

        gt_plot = np.array([utm_to_plot(x, y) for x, y in gt_xy_all])

        all_pred_plot = {}

        # Then in the model loop, reset properly
        for i, (model_name, result_dict) in enumerate(all_results.items()):
            pred_xy, pred_yaws = [], []  # ← Only model-specific data here
            
            for res in result_dict.values():
                if not isinstance(res, dict):
                    continue
                if res.get("lat") and res.get("gt_lat"):
                    px, py = proj_utm(res['lon'], res['lat'])
                    pred_xy.append((px, py))
                    pred_yaws.append(res['yaw'])

            if len(pred_xy) < 2:
                continue
            
            pred_plot = np.array([utm_to_plot(x, y) for x, y in pred_xy])
            all_pred_plot[model_name] = pred_plot

        # --- compute extent ---
        all_x = [gt_plot[:,0]]
        all_y = [gt_plot[:,1]]
        for p in all_pred_plot.values():
            all_x.append(p[:,0])
            all_y.append(p[:,1])

        all_x = np.concatenate(all_x)
        all_y = np.concatenate(all_y)

        span_x = all_x.max() - all_x.min()
        span_y = all_y.max() - all_y.min()
        pad_x  = span_x * 0.2
        pad_y  = span_y * 0.2
        
        # tilemapbase: ymin < ymax means north < south in web mercator
        extent_sq = tilemapbase.Extent(
            all_x.min() - pad_x,
            all_x.max() + pad_x,
            all_y.min() - pad_y,
            all_y.max() + pad_y,
        )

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

        # --- plot GT ---
        ax.plot(gt_plot[:,0], gt_plot[:,1],
                color=gt_color, linewidth=2.0, alpha=0.8, label="Ground Truth")
        ax.scatter(gt_plot[:, 0], gt_plot[:, 1],
                        color=gt_color, s=40, zorder=7,
                        edgecolors='white', linewidths=0.5)
        for (gx, gy), gyaw in zip(gt_plot, gt_yaws_all):
            draw_heading(ax, gx, gy, gyaw, color=gt_color)

        # --- plot models ---
        for i, (model_name, pred_plot) in enumerate(all_pred_plot.items()):
            if model_name == "spotter":
                color = spotter_color
            else:
                color = orienternet_color

            # # --- Per-frame connecting lines ---
            # for (px, py), (gx, gy) in zip(pred_plot, gt_plot):
            #     ax.plot([px, gx], [py, gy],
            #             color=connect_color, linewidth=1, alpha=0.8,
            #             linestyle='--', zorder=4)
            
            ax.plot(pred_plot[:,0], pred_plot[:,1],
                    color=color, linewidth=2,
                    label=model_name)
            ax.scatter(pred_plot[:, 0], pred_plot[:, 1],
                        color=color, s=50, zorder=7,
                        edgecolors='white', linewidths=0.5)
            for (px, py), pyaw in zip(pred_plot, pred_yaws):
                draw_heading(ax, px, py, pyaw, color=color)

        ax.set_aspect('equal')
        from matplotlib.lines import Line2D
        legend_elements = [
            Line2D([0], [0], color=gt_color, lw=2, label='Ground Truth'),
            Line2D([0], [0], color=spotter_color, lw=2, label='Spotter'),
            Line2D([0], [0], color=orienternet_color, lw=2, label='OrienterNet')
        ]
        ax.legend(handles=legend_elements, loc='upper left', fontsize=10, framealpha=0.9)
        ax.set_title(
            f'Trajectory Comparison  |  '
            f'{seq_name}',
            fontsize=13,
            pad=12
        )

        plt.tight_layout()
        path = output_dir / "trajectory_comparison_all_models.png"
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()

        if verbose:
            print(f"Saved trajectory comparison to {path}")

    except ImportError as e:
        print(f"Plot skipped: {e}")

def plot_metrics_comparison(all_metrics, output_dir, verbose=True):
    import matplotlib.pyplot as plt
    import numpy as np

    # Define all metrics with labels and whether lower is better
    metrics_config = [
        ("mean_error_m", "Mean Error (m)", True),
        ("R@3m", "R@3m (%)", False),
        ("R@5m", "R@5m (%)", False),
        ("R@10m", "R@10m (%)", False),
        ("R@3deg", "R@3º (%)", False),
        ("R@5deg", "R@5º (%)", False),
        ("R@10deg", "R@10º (%)", False),
        ("process_rate_all", "PR (%)", False),
        ("fps", "FPS", False),
    ]

    models = list(all_metrics.keys())

    # Prepare table data with models as rows
    table_data = []
    for model in models:
        row = [model.upper()]  # First column is model name
        for metric_key, _, _ in metrics_config:
            value = all_metrics[model].get(metric_key)
            if value is not None:
                row.append(f"{value:.2f}" if isinstance(value, float) else str(value))
            else:
                row.append("N/A")
        table_data.append(row)

    # Headers: Model name + all metric labels
    headers = ["Model"] + [label for _, label, _ in metrics_config]

    # Create figure with table
    fig, ax = plt.subplots(figsize=(14, len(models) * 0.8 + 1))
    ax.axis('off')

    # Create table
    table = ax.table(
        cellText=table_data,
        colLabels=headers,
        cellLoc='center',
        loc='center'
    )

    # Style the table
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 1.6)

    # Style header row
    for i in range(len(headers)):
        table[(0, i)].set_facecolor('#4472C4')
        table[(0, i)].set_text_props(color='white', fontweight='bold')

    # Style alternating rows
    for row_idx in range(len(table_data)):
        for col_idx in range(len(headers)):
            if row_idx % 2 == 0:
                table[(row_idx + 1, col_idx)].set_facecolor('#F2F2F2')
            else:
                table[(row_idx + 1, col_idx)].set_facecolor('#FFFFFF')

    # Highlight best values per metric (now in columns)
    for col_idx, (metric_key, _, lower_better) in enumerate(metrics_config):
        values = []
        for row_idx, model in enumerate(models):
            val = all_metrics[model].get(metric_key)
            if val is not None:
                values.append((val, row_idx))

        if values:
            if lower_better:
                best_val, best_row = min(values, key=lambda x: x[0])
            else:
                best_val, best_row = max(values, key=lambda x: x[0])

            # Highlight the best cell in this column
            table[(best_row + 1, col_idx + 1)].set_text_props(fontweight='bold', color='#C00000')

    # Add title
    ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold', pad=20)

    # Adjust layout and save
    plt.tight_layout()
    path = output_dir / "metrics_comparison_table.png"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()

    if verbose:
        print(f"Saved metrics comparison table to {path}")

import folium
import numpy as np
import networkx as nx

def plot_gsv_graph(engine, output_path="gsv_graph.html"):
    """
    Plot the GSV street graph on an interactive folium map.
    Nodes = panorama positions, edges = street connections.
    """
    # Center map on mean position
    center_lat = float(engine._db_coords[:, 0].mean())
    center_lon = float(engine._db_coords[:, 1].mean())
    
    m = folium.Map(location=[center_lat, center_lon], zoom_start=17,
                   tiles='CartoDB positron')

    # Determine connected components for coloring
    components = list(nx.connected_components(engine._gsv_graph))
    # Largest component = blue, isolated = red
    largest = max(components, key=len)
    
    # Draw edges first (so nodes render on top)
    for i, j, data in engine._gsv_graph.edges(data=True):
        ei, ni = engine._gsv_node_utm[i]
        ej, nj = engine._gsv_node_utm[j]
        
        # Convert UTM back to latlon
        # Need zone — grab from first record
        rec_i = engine._gsv_node_to_records[i][0]
        parsed_i = parse_feature_filename(Path(rec_i["pkl_path"]).name)
        lat_i, lon_i = parsed_i[0], parsed_i[1]
        
        rec_j = engine._gsv_node_to_records[j][0]
        parsed_j = parse_feature_filename(Path(rec_j["pkl_path"]).name)
        lat_j, lon_j = parsed_j[0], parsed_j[1]
        
        weight = data.get('weight', 0)
        color = '#3388ff' if weight <= 20 else '#ff8800'  # orange = long edge
        
        folium.PolyLine(
            locations=[[lat_i, lon_i], [lat_j, lon_j]],
            color=color,
            weight=2,
            opacity=0.6,
            tooltip=f"edge {i}↔{j}: {weight:.1f}m"
        ).add_to(m)

    # Draw nodes
    for node_id in engine._gsv_graph.nodes():
        recs = engine._gsv_node_to_records[node_id]
        rec = recs[0]
        parsed = parse_feature_filename(Path(rec["pkl_path"]).name)
        if not parsed:
            continue
        lat, lon = parsed[0], parsed[1]
        
        degree = engine._gsv_graph.degree(node_id)
        in_largest = node_id in largest
        
        # Color by component and degree
        if not in_largest:
            color = 'red'
        elif degree == 1:
            color = 'orange'     # dead end
        elif degree == 2:
            color = 'green'      # straight street
        else:
            color = 'blue'       # intersection

        # Tooltip shows all headings at this panorama
        headings = []
        for r in recs:
            p = parse_feature_filename(Path(r["pkl_path"]).name)
            if p and len(p) > 2:
                headings.append(str(p[2]))
        heading_str = ', '.join(headings) if headings else '?'
        
        folium.CircleMarker(
            location=[lat, lon],
            radius=5 if degree >= 3 else 3,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.8,
            tooltip=f"node={node_id} degree={degree} headings=[{heading_str}] n_pkl={len(recs)}"
        ).add_to(m)

    # Legend
    legend_html = """
    <div style="position: fixed; bottom: 30px; left: 30px; z-index: 1000;
                background: white; padding: 10px; border-radius: 6px;
                border: 1px solid #ccc; font-size: 12px;">
        <b>GSV Graph</b><br>
        <span style="color:blue">●</span> Intersection (degree ≥ 3)<br>
        <span style="color:green">●</span> Straight street (degree 2)<br>
        <span style="color:orange">●</span> Dead end (degree 1)<br>
        <span style="color:red">●</span> Isolated component<br>
        <span style="color:#3388ff">—</span> Normal edge (≤20m)<br>
        <span style="color:#ff8800">—</span> Long edge (>20m)<br>
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    if output_path is None:
        tmp = tempfile.NamedTemporaryFile(suffix=".html", delete=False)
        output_path = tmp.name
        tmp.close()

    m.save(output_path)
    webbrowser.open(f"file://{os.path.abspath(output_path)}")
    print(f"Graph opened in browser ({output_path})")
    return m

import folium
import webbrowser
import tempfile
import os
from features.utils import AdaptiveThresholds


def _start_debug_server(port=8765):
    """Start a background HTTP server in the CWD for live debug maps."""
    import threading
    import http.server
    import socketserver

    class _SilentHandler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

    server = socketserver.TCPServer(("127.0.0.1", port), _SilentHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return port


def plot_filter_by_graph_debug(
    engine,
    prior: tuple,
    expected_advanced_m: float,
    search_radius_m: float,
    gt_latlon: tuple = None,
    root_latlon: tuple = None,
    prior_reliability: float = 1.0,
    segment_idx: int = 0,
    frame_idx: int = 0,
    recent_predictions: list = None,
    thresholds: 'AdaptiveThresholds' = None,
    # Post-localization result info
    res: dict = None,
    success: bool = None,
    filter_reason: str = None,
    jump: float = None,
    jump_threshold: float = None,
    last_latlon: tuple = None,
):
    """
    Debug visualization for a single sequential localization frame.
    Shows graph candidates, localization result, jump, prediction trail, and outcome.
    Called AFTER spotter_single + filter_results so it can display the full picture.
    """
    import networkx as nx
    from core.geo import latlon_to_utm
    import folium
    import webbrowser
    from pathlib import Path
    from inout.utils import parse_feature_filename
    from features.utils import haversine_distance
    import numpy as np

    # ── Street-segment detection ──────────────────────────────────────────────
    is_in_street = False
    street_path = None

    prior_e, prior_n, _, _ = latlon_to_utm(prior[0], prior[1])
    dists_prior = np.hypot(
        engine._gsv_node_utm[:, 0] - prior_e,
        engine._gsv_node_utm[:, 1] - prior_n,
    )
    prior_node = int(np.argmin(dists_prior))

    if recent_predictions is not None and len(recent_predictions) >= 3:
        is_in_street, street_path = engine._detect_street_segment(
            prior_node, recent_predictions
        )

    # ── Dijkstra from prior ───────────────────────────────────────────────────
    max_dist = expected_advanced_m + search_radius_m
    try:
        path_lengths = nx.single_source_dijkstra_path_length(
            engine._gsv_graph, prior_node,
            cutoff=max_dist,
            weight='weight',
        )
    except nx.NodeNotFound:
        path_lengths = {}

    dijkstra_candidates = []
    for node_id, path_dist in path_lengths.items():
        node_e, node_n = engine._gsv_node_utm[node_id]
        dist_to_prior = float(np.hypot(node_e - prior_e, node_n - prior_n))
        graph_key = abs(path_dist - expected_advanced_m)
        sort_key = prior_reliability * dist_to_prior + (1.0 - prior_reliability) * graph_key
        for rec in engine._gsv_node_to_records[node_id]:
            dijkstra_candidates.append((rec, sort_key, path_dist, node_id, 'dijkstra'))
    dijkstra_candidates.sort(key=lambda x: x[1])

    # ── Street candidates ─────────────────────────────────────────────────────
    street_candidates = []
    street_nodes_set = set()
    if is_in_street and street_path is not None:
        street_nodes_set = set(street_path)
        try:
            prior_idx = street_path.index(prior_node)
            path_distances = {prior_node: 0.0}
            cumulative = 0.0
            for i in range(prior_idx, len(street_path) - 1):
                try:
                    cumulative += engine._gsv_graph[street_path[i]][street_path[i+1]]['weight']
                except KeyError:
                    break
                path_distances[street_path[i+1]] = cumulative
            cumulative = 0.0
            for i in range(prior_idx, 0, -1):
                try:
                    cumulative += engine._gsv_graph[street_path[i]][street_path[i-1]]['weight']
                except KeyError:
                    break
                path_distances[street_path[i-1]] = -cumulative
            for node_id, path_dist in path_distances.items():
                if abs(path_dist - expected_advanced_m) <= search_radius_m:
                    sort_key = abs(path_dist - expected_advanced_m)
                    for rec in engine._gsv_node_to_records[node_id]:
                        street_candidates.append((rec, sort_key, path_dist, node_id, 'street'))
            street_candidates.sort(key=lambda x: x[1])
        except (ValueError, nx.NetworkXError):
            pass

    active_candidates = street_candidates if (is_in_street and len(street_candidates) > 5) else dijkstra_candidates
    active_mode = 'street' if (is_in_street and len(street_candidates) > 5) else 'dijkstra'
    mode_text = "STREET MODE" if active_mode == 'street' else "DIJKSTRA MODE"
    mode_color = "#FF6B35" if active_mode == 'street' else "#4A90E2"

    # ── Node type map ─────────────────────────────────────────────────────────
    node_types = {}
    for node_id in range(len(engine._gsv_node_utm)):
        deg = engine._gsv_graph.degree(node_id)
        node_types[node_id] = 'intersection' if deg >= 3 else ('street' if deg == 2 else 'deadend')

    # ── Parse localization result ─────────────────────────────────────────────
    pred_latlon = None
    ref_latlon = None
    pred_error = None
    if res is not None and res.get("ok"):
        pred_latlon = (res["lat"], res["lon"])
        if gt_latlon:
            pred_error = haversine_distance(pred_latlon[0], pred_latlon[1], gt_latlon[0], gt_latlon[1])
        # Parse reference image location from its filename
        ref_path = res.get("reference_file", "")
        if ref_path:
            ref_parsed = parse_feature_filename(Path(ref_path).name)
            if ref_parsed:
                ref_latlon = (ref_parsed[0], ref_parsed[1])

    # ── Build map ─────────────────────────────────────────────────────────────
    m = folium.Map(location=[prior[0], prior[1]], zoom_start=18,
                   tiles='CartoDB positron')

    # 1. Graph edges (light gray)
    for i, j in engine._gsv_graph.edges():
        rec_i = engine._gsv_node_to_records.get(i)
        rec_j = engine._gsv_node_to_records.get(j)
        if not rec_i or not rec_j:
            continue
        p_i = parse_feature_filename(Path(rec_i[0]["pkl_path"]).name)
        p_j = parse_feature_filename(Path(rec_j[0]["pkl_path"]).name)
        if p_i and p_j:
            folium.PolyLine(
                [[p_i[0], p_i[1]], [p_j[0], p_j[1]]],
                color='#cccccc', weight=1, opacity=0.3
            ).add_to(m)

    # 2. Street path (thick orange)
    if is_in_street and street_path is not None:
        street_coords = []
        for node_id in street_path:
            rec = engine._gsv_node_to_records[node_id][0]
            parsed = parse_feature_filename(Path(rec["pkl_path"]).name)
            if parsed:
                street_coords.append([parsed[0], parsed[1]])
        if len(street_coords) > 1:
            folium.PolyLine(
                street_coords,
                color='#FF6B35', weight=5, opacity=0.8,
                tooltip=f"Street segment ({len(street_path)} nodes)"
            ).add_to(m)

    # 3. Recent-prediction trail (teal line + dots)
    if recent_predictions and len(recent_predictions) >= 2:
        trail_coords = [[lat, lon] for lat, lon, _ in recent_predictions]
        folium.PolyLine(
            trail_coords,
            color='#4ECDC4', weight=3, opacity=0.7,
            tooltip="Recent predictions trail"
        ).add_to(m)
        for i, (tlat, tlon, _) in enumerate(recent_predictions):
            folium.CircleMarker(
                location=[tlat, tlon],
                radius=4, color='#4ECDC4', fill=True, fill_color='#4ECDC4',
                fill_opacity=0.8, weight=1,
                tooltip=f"Past prediction t-{len(recent_predictions)-i}"
            ).add_to(m)

    # 4. Active candidates (green→red gradient by rank)
    seen_nodes = set()
    n_cands = len(active_candidates)
    for rank, (rec, sort_key, path_dist, node_id, source) in enumerate(active_candidates):
        if node_id in seen_nodes:
            continue
        seen_nodes.add(node_id)
        parsed = parse_feature_filename(Path(rec["pkl_path"]).name)
        if not parsed:
            continue
        lat, lon = parsed[0], parsed[1]
        t = rank / max(n_cands - 1, 1)
        r_c = int(255 * t)
        g_c = int(255 * (1 - t))
        color = f'#{r_c:02x}{g_c:02x}33'
        node_type = node_types.get(node_id, 'street')
        radius = 8 if node_type == 'intersection' else 6
        weight = 3 if node_type == 'intersection' else 2
        node_e, node_n = engine._gsv_node_utm[node_id]
        dist_to_prior = float(np.hypot(node_e - prior_e, node_n - prior_n))
        in_street_tag = " [STREET]" if node_id in street_nodes_set else ""
        folium.CircleMarker(
            location=[lat, lon],
            radius=radius, color=color, fill=True, fill_color=color,
            fill_opacity=0.85, weight=weight,
            tooltip=(
                f"rank={rank} | {node_type.upper()}{in_street_tag}<br>"
                f"sort_key={sort_key:.1f} | mode={source}<br>"
                f"path_dist={path_dist:.1f}m | dist_to_prior={dist_to_prior:.1f}m<br>"
                f"|dist-exp|={abs(path_dist - expected_advanced_m):.1f}m<br>"
                f"node={node_id} (deg={engine._gsv_graph.degree(node_id)})"
            )
        ).add_to(m)

    # 5. Dijkstra candidates dimmed when street mode is active
    if active_mode == 'street' and dijkstra_candidates:
        dijkstra_nodes = set()
        for rec, sort_key, path_dist, node_id, _ in dijkstra_candidates[:20]:
            if node_id in seen_nodes or node_id in dijkstra_nodes:
                continue
            dijkstra_nodes.add(node_id)
            parsed = parse_feature_filename(Path(rec["pkl_path"]).name)
            if not parsed:
                continue
            folium.CircleMarker(
                location=[parsed[0], parsed[1]],
                radius=4, color='#999999', fill=True, fill_color='#999999',
                fill_opacity=0.3, weight=1,
                tooltip=f"Dijkstra (unused) | node={node_id}"
            ).add_to(m)

    # 6. Snapped prior node (blue ring)
    if prior_node < len(engine._gsv_node_to_records):
        prior_node_rec = engine._gsv_node_to_records[prior_node][0]
        prior_node_parsed = parse_feature_filename(Path(prior_node_rec["pkl_path"]).name)
        if prior_node_parsed:
            folium.CircleMarker(
                location=[prior_node_parsed[0], prior_node_parsed[1]],
                radius=12, color='blue', fill=False, weight=3,
                tooltip=f"Prior snapped node | node={prior_node}"
            ).add_to(m)

    # 7. Reference image used for matching (purple marker)
    if ref_latlon:
        ref_info = res.get("reference_info", {}) if res else {}
        folium.Marker(
            location=[ref_latlon[0], ref_latlon[1]],
            tooltip=(
                f"Reference match<br>"
                f"matches={res.get('reference_matches','?')} | "
                f"score={res.get('combined_score', float('nan')):.3f}<br>"
                f"{Path(res.get('reference_file','')).name}"
            ),
            icon=folium.Icon(color='purple', icon='camera', prefix='fa')
        ).add_to(m)

    # 8. Prediction result marker (green=success, red=failure, gray=no result)
    if pred_latlon:
        pred_color = 'green' if success else 'red'
        pred_label = (
            f"PREDICTION ({'SUCCESS' if success else 'FAIL'})<br>"
            f"error={pred_error:.1f}m<br>" if pred_error is not None else
            f"PREDICTION ({'SUCCESS' if success else 'FAIL'})<br>"
        )
        if pred_error is not None:
            pred_label = (
                f"PREDICTION ({'SUCCESS' if success else 'FAIL'})<br>"
                f"error={pred_error:.1f}m<br>"
                f"matches={res.get('matches','?')} inliers={res.get('inliers','?')}<br>"
                f"rmse={res.get('reproj_rmse_px', float('nan')):.1f}px<br>"
                f"score={res.get('combined_score', float('nan')):.3f}"
            )
        folium.Marker(
            location=[pred_latlon[0], pred_latlon[1]],
            tooltip=pred_label,
            icon=folium.Icon(color=pred_color, icon='crosshairs', prefix='fa')
        ).add_to(m)
        # Error line: prediction → GT
        if gt_latlon:
            folium.PolyLine(
                [[pred_latlon[0], pred_latlon[1]], [gt_latlon[0], gt_latlon[1]]],
                color='#cc2222' if not success else '#22cc22',
                weight=2, opacity=0.8, dash_array='6 4',
                tooltip=f"Error: {pred_error:.1f}m" if pred_error else "Error line"
            ).add_to(m)

    # 9. Jump line: last_latlon → prediction (dashed gray)
    if last_latlon and pred_latlon and jump is not None:
        folium.PolyLine(
            [[last_latlon[0], last_latlon[1]], [pred_latlon[0], pred_latlon[1]]],
            color='#888888', weight=2, opacity=0.6, dash_array='4 4',
            tooltip=f"Jump: {jump:.1f}m (threshold={jump_threshold:.1f}m)" if jump_threshold else f"Jump: {jump:.1f}m"
        ).add_to(m)

    # 10. First fix reference (orange flag)
    if root_latlon:
        folium.Marker(
            location=[root_latlon[0], root_latlon[1]],
            tooltip="First fix (reference)",
            icon=folium.Icon(color='orange', icon='flag', prefix='fa')
        ).add_to(m)

    # 11. Prior marker (blue star)
    folium.Marker(
        location=[prior[0], prior[1]],
        tooltip=f"Prior (search center) | reliability={prior_reliability:.2f}",
        icon=folium.Icon(color='blue', icon='star', prefix='fa')
    ).add_to(m)

    # 12. Ground truth (green star)
    if gt_latlon:
        folium.Marker(
            location=[gt_latlon[0], gt_latlon[1]],
            tooltip="Ground truth",
            icon=folium.Icon(color='green', icon='star', prefix='fa')
        ).add_to(m)

    # 13. Threshold circles
    folium.Circle(
        location=[prior[0], prior[1]],
        radius=expected_advanced_m,
        color='orange', fill=False, weight=2, dash_array='5 5',
        tooltip=f"expected_advanced={expected_advanced_m:.1f}m"
    ).add_to(m)
    folium.Circle(
        location=[prior[0], prior[1]],
        radius=search_radius_m,
        color='blue', fill=False, weight=2, dash_array='5 5',
        tooltip=f"search_radius={search_radius_m:.1f}m"
    ).add_to(m)
    if jump_threshold is not None:
        folium.Circle(
            location=[prior[0], prior[1]],
            radius=jump_threshold,
            color='red', fill=False, weight=2, dash_array='10 5', opacity=0.6,
            tooltip=f"jump_threshold={jump_threshold:.1f}m"
        ).add_to(m)

    # 14. Outcome banner (top-center)
    if success is not None:
        outcome_color = "#22aa22" if success else "#cc2222"
        outcome_text = f"SUCCESS" if success else f"FAIL: {filter_reason or '?'}"
        error_line = f"<br>error={pred_error:.1f}m" if pred_error is not None else ""
        jump_line = (f"<br>jump={jump:.1f}m / thr={jump_threshold:.1f}m"
                     if jump is not None and jump_threshold is not None and np.isfinite(jump)
                     else "")
        outcome_html = f"""
        <div style="position:fixed;top:10px;left:50%;transform:translateX(-50%);
                    z-index:1001;background:{outcome_color};color:white;
                    padding:8px 18px;border-radius:6px;font-size:14px;font-weight:bold;
                    box-shadow:0 2px 8px rgba(0,0,0,0.4);text-align:center">
            Seg {segment_idx+1} Fr {frame_idx+1} &nbsp;|&nbsp; {outcome_text}{error_line}{jump_line}
        </div>
        """
        m.get_root().html.add_child(folium.Element(outcome_html))

    # 15. Legend (bottom-left)
    street_info = f"street_nodes={len(street_path)}<br>" if is_in_street and street_path else ""
    thresh_info = ""
    if thresholds:
        thresh_info = (
            f"<b>Adaptive:</b> "
            f"ok={thresholds.consecutive_successes} fail={thresholds.consecutive_failures}<br>"
        )
    legend_html = f"""
    <div style="position:fixed;bottom:30px;left:30px;z-index:1000;
                background:white;padding:12px;border-radius:8px;
                border:2px solid {mode_color};font-size:11px;min-width:260px;
                box-shadow:0 2px 6px rgba(0,0,0,0.3)">
        <div style="background:{mode_color};color:white;padding:5px;margin:-12px -12px 8px -12px;
                    border-radius:6px 6px 0 0;font-weight:bold;text-align:center">
            {mode_text} &nbsp;|&nbsp; Seg {segment_idx+1} Fr {frame_idx+1}
        </div>
        exp_adv={expected_advanced_m:.1f}m &nbsp; radius={search_radius_m:.1f}m<br>
        reliability={prior_reliability:.2f} &nbsp; candidates={len(seen_nodes)}<br>
        {street_info}{thresh_info}
        <hr style="margin:5px 0">
        <span style="color:orange">⚑</span> First fix &nbsp;
        <span style="color:blue">★</span> Prior &nbsp;
        <span style="color:green">★</span> GT<br>
        <span style="color:purple">📷</span> Reference match &nbsp;
        <span style="color:green">✛</span>/<span style="color:red">✛</span> Prediction<br>
        <span style="color:#4ECDC4">━</span> Trail &nbsp;
        <span style="color:#FF6B35;font-weight:bold">━</span> Street &nbsp;
        <span style="color:#888">- -</span> Jump<br>
        <span style="color:#00ff33">●</span> Best cand &nbsp;
        <span style="color:#ff0033">●</span> Worst cand &nbsp;
        <span style="color:#999">○</span> Unused
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    # 16. Metrics panel (top-right)
    metrics_lines = []
    if gt_latlon:
        prior_drift = haversine_distance(prior[0], prior[1], gt_latlon[0], gt_latlon[1])
        metrics_lines.append(f"Prior drift: {prior_drift:.1f}m")
        # GT node membership
        gt_e, gt_n, _, _ = latlon_to_utm(gt_latlon[0], gt_latlon[1])
        dists_gt = np.hypot(engine._gsv_node_utm[:, 0] - gt_e, engine._gsv_node_utm[:, 1] - gt_n)
        gt_node = int(np.argmin(dists_gt))
        gt_in_top10 = any(nid == gt_node for _, _, _, nid, _ in active_candidates[:10])
        gt_status_txt = "✓ GT in top-10" if gt_in_top10 else "✗ GT NOT in top-10"
        gt_status_col = "#22cc22" if gt_in_top10 else "#cc2222"
        metrics_lines.append(f'<span style="color:{gt_status_col}">{gt_status_txt}</span>')
    if pred_error is not None:
        metrics_lines.append(f"Pred error: {pred_error:.1f}m")
    if res is not None and res.get("ok"):
        metrics_lines.append(f"Matches: {res.get('matches','?')} | Inliers: {res.get('inliers','?')}")
        metrics_lines.append(f"RMSE: {res.get('reproj_rmse_px', float('nan')):.1f}px")
        metrics_lines.append(f"Score: {res.get('combined_score', float('nan')):.4f}")
        t = res.get("timings_ms", {})
        if t:
            total = t.get("total_ms", 0)
            metrics_lines.append(f"Time: {total:.0f}ms ({1000/total:.1f} FPS)" if total > 0 else "")
    elif res is not None:
        metrics_lines.append(f"Reason: {res.get('reason', '?')}")
    if jump is not None:
        jump_ok = jump_threshold is None or jump <= jump_threshold
        jcol = "#22cc22" if jump_ok else "#cc2222"
        j_str = f"{jump:.1f}m" if np.isfinite(jump) else "∞"
        metrics_lines.append(f'Jump: <span style="color:{jcol}">{j_str}</span> / {jump_threshold:.1f}m' if jump_threshold else f"Jump: {j_str}")
    if metrics_lines:
        metrics_body = "<br>".join(l for l in metrics_lines if l)
        metrics_html = f"""
        <div style="position:fixed;top:60px;right:10px;z-index:1000;
                    background:white;padding:10px;border-radius:8px;
                    border:2px solid #ccc;font-size:11px;min-width:200px;
                    box-shadow:0 2px 6px rgba(0,0,0,0.3)">
            <b>Frame metrics</b><hr style="margin:4px 0">
            {metrics_body}
        </div>
        """
        m.get_root().html.add_child(folium.Element(metrics_html))

    # ── Auto-reload JS: browser polls version file, reloads on change ────────
    _reload_js = """
    <script>
    (function() {
        var _ver = null;
        setInterval(function() {
            fetch('/debug_graph_version.txt?t=' + Date.now())
                .then(function(r) { return r.text(); })
                .then(function(v) {
                    if (_ver === null) { _ver = v.trim(); return; }
                    if (v.trim() !== _ver) { location.reload(); }
                })
                .catch(function() {});
        }, 500);
    })();
    </script>
    """
    m.get_root().html.add_child(folium.Element(_reload_js))

    # ── Save & open ───────────────────────────────────────────────────────────
    _DEBUG_PORT = 8765
    output_path = "debug_graph_live.html"
    version_path = "debug_graph_version.txt"

    # Bump version BEFORE saving HTML so the browser reloads after the new file lands
    _frame_count = getattr(plot_filter_by_graph_debug, '_frame_count', 0) + 1
    plot_filter_by_graph_debug._frame_count = _frame_count
    with open(version_path, "w") as _vf:
        _vf.write(str(_frame_count))

    m.save(output_path)

    if not hasattr(plot_filter_by_graph_debug, '_server_started'):
        _start_debug_server(_DEBUG_PORT)
        plot_filter_by_graph_debug._server_started = True

    if not hasattr(plot_filter_by_graph_debug, '_browser_opened'):
        webbrowser.open(f"http://127.0.0.1:{_DEBUG_PORT}/{output_path}")
        plot_filter_by_graph_debug._browser_opened = True
        print(f"  [debug] Opened: http://127.0.0.1:{_DEBUG_PORT}/{output_path}")
        print(f"  [debug] Browser auto-refreshes after each Enter press")

    outcome_str = ("SUCCESS" if success else f"FAIL ({filter_reason})") if success is not None else "?"
    print(f"  [debug] Seg {segment_idx+1} Fr {frame_idx+1} | {mode_text} | {outcome_str} | {len(seen_nodes)} cands", end="")
    if pred_error is not None:
        print(f" | err={pred_error:.1f}m", end="")
    if jump is not None and np.isfinite(jump):
        print(f" | jump={jump:.1f}m", end="")
    print()

    input("  Press Enter to continue...")
    
def visualize_feature_clusters(
    features_dir=None,
    metadata_file=None,
    output_html=None,
    num_clusters=1,
):
    """
    Visualize the spatial distribution of feature files across the city using Folium.
    Clusters feature files into zones and highlights storage hotspots.

    Parameters
    ----------
    features_dir : str or Path, optional
        Folder containing .pkl feature files.
        Defaults to ``../data/Barcelona1/features`` when None.
    metadata_file : str or Path, optional
        Path to a Mapillary-style ``metadata.json`` that maps image filenames to
        lat/lon.  When None the function reads lat/lon directly from each pkl's
        ``image_info`` dict (KITTI / any dataset that embeds geo-info in the pkl).
    output_html : str or Path, optional
        Where to save the interactive HTML map.
        Defaults to ``<features_dir>/../statistics/gsv_features_map.html``.
    num_clusters : int
        Number of KMeans spatial clusters.
    """
    import pickle
    from collections import defaultdict
    import folium
    from folium.plugins import MarkerCluster
    from sklearn.cluster import KMeans # type: ignore
    from scipy.spatial import ConvexHull

    # ---------------------------
    # Resolve paths / defaults
    # ---------------------------
    if features_dir is None:
        features_dir = "../data/Barcelona1/features"
        if metadata_file is None:
            metadata_file = "../data/Barcelona1/metadata/metadata.json"

    features_path = Path(features_dir)

    if output_html is None:
        output_html = features_path.parent / "statistics" / "gsv_features_map.html"

    def _human_bytes(num):
        if num == 0: return "0 B"
        for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
            if num < 1024: return f"{num:.2f} {unit}"
            num /= 1024
        return f"{num:.2f} PB"

    print("=" * 70)
    print("GSV CLUSTER ANALYTICS & SPATIAL MAPPING")
    print("=" * 70)

    # ---------------------------
    # Load feature files
    # ---------------------------
    if metadata_file is not None:
        # Mapillary mode: lat/lon from external metadata.json
        if not os.path.exists(metadata_file):
            raise FileNotFoundError(f"Metadata not found at {metadata_file}")
        with open(metadata_file, 'r') as fh:
            _meta_list = json.load(fh)
        meta_lookup = {os.path.basename(e['filepath']): e for e in _meta_list}
        feature_files = list(features_path.glob("features_*.pkl"))

        points_data, coords, total_bytes, unique_locs = [], [], 0, set()
        for f in feature_files:
            img_name = f.name.replace("features_", "").replace(".pkl", ".jpg")
            meta = meta_lookup.get(img_name)
            if not meta:
                continue
            size = os.path.getsize(f)
            lat, lon = meta['lat'], meta['lon']
            total_bytes += size
            unique_locs.add((round(lat, 6), round(lon, 6)))
            points_data.append({'lat': lat, 'lon': lon, 'size': size, 'name': f.name})
            coords.append([lat, lon])
    else:
        # KITTI / embedded mode: lat/lon from image_info inside each pkl
        feature_files = list(features_path.glob("*.pkl"))
        points_data, coords, total_bytes, unique_locs = [], [], 0, set()
        for f in feature_files:
            try:
                with open(f, "rb") as fh:
                    d = pickle.load(fh)
            except Exception:
                continue
            info = d.get("image_info", {})
            lat = info.get("lat")
            lon = info.get("lon")
            if lat is None or lon is None:
                continue
            lat, lon = float(lat), float(lon)
            size = os.path.getsize(f)
            total_bytes += size
            unique_locs.add((round(lat, 6), round(lon, 6)))
            points_data.append({'lat': lat, 'lon': lon, 'size': size, 'name': f.name})
            coords.append([lat, lon])

    if not points_data:
        print("❌ No data points found to process.")
        return

    # --- K-Means Clustering ---
    X = np.array(coords)
    n_clusters = min(num_clusters, len(points_data))
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(X)

    cluster_stats = defaultdict(lambda: {'size': 0, 'points': []})
    for i, label in enumerate(cluster_labels):
        cluster_stats[label]['size'] += points_data[i]['size']
        cluster_stats[label]['points'].append(coords[i])

    # --- Map Generation ---
    m = folium.Map(location=np.mean(X, axis=0), zoom_start=14)
    colors = ['red', 'blue', 'green', 'purple', 'orange', 'darkred', 'cadetblue']

    for label, data in cluster_stats.items():
        pts = np.array(data['points'])
        color = colors[label % len(colors)]
        
        # Draw Convex Hull (The Shape of the Zone)
        if len(pts) >= 3:
            hull = ConvexHull(pts)
            hull_points = pts[hull.vertices].tolist()
            folium.Polygon(
                locations=hull_points,
                color=color,
                fill=True,
                fill_opacity=0.25,
                weight=2,
                tooltip=f"Zone {label+1}: {_human_bytes(data['size'])}"
            ).add_to(m)

        # Label at Cluster Center
        center = np.mean(pts, axis=0)
        folium.map.Marker(
            center,
            icon=folium.DivIcon(
                html=f'''<div style="font-family: sans-serif; color: white; 
                        background-color: {color}; padding: 4px 8px; border-radius: 4px;
                        font-weight: bold; width: max-content; border: 1px solid black;
                        box-shadow: 2px 2px 5px rgba(0,0,0,0.3);">
                        Zone {label+1}: {_human_bytes(data['size'])}</div>'''
            )
        ).add_to(m)

    marker_cluster = MarkerCluster(name="Feature Files").add_to(m)
    for p in points_data:
        folium.CircleMarker(
            [p['lat'], p['lon']], radius=3, color='black', fill=True,
            popup=f"{p['name']}<br>{_human_bytes(p['size'])}"
        ).add_to(marker_cluster)

    os.makedirs(Path(output_html).parent, exist_ok=True)
    m.save(str(output_html))
    try:
        import webbrowser
        webbrowser.open(f"file://{os.path.abspath(output_html)}")

    except Exception:
        pass 

    # ---------------------------
    # 🧠 Final Insights Output
    # ---------------------------
    print("\n📊 STORAGE SUMMARY")
    print("----------------------------")
    print(f"Total feature size: {_human_bytes(total_bytes)}")
    print(f"Unique locations:   {len(unique_locs)}")
    print(f"Clustered Zones:    {n_clusters}")

    print("\n🧠 INSIGHTS TO PRESENT")
    print("----------------------------")
    print(f"• Total dataset size: {_human_bytes(total_bytes)}")
    print(f"• Average per image: {_human_bytes(total_bytes // max(1,len(points_data)))}")
    print(f"• Average per location: {_human_bytes(total_bytes // max(1,len(unique_locs)))}")
    print(f"• Spatial density: {len(points_data)} images grouped into {n_clusters} natural clusters")
    print("• Zones represent organic data concentrations (Position-based)")
    print(f"• Storage hotspots identified visually via Convex Hull polygons")
    print(f"\nInteractive map saved: {output_html}")

if __name__ == "__main__":
    """
    Run to visualize features on OSM map for a random GSV image.
    """
    # import pickle
    # import glob
    # import random
    # features_dir = "../data/GSV_related/features/"  

    # # Get all .pkl files in the directory
    # all_features = glob.glob(os.path.join(features_dir, "*.pkl"))

    # if not all_features:
    #     print(f"❌ No feature files found in {features_dir}")
    # else:        
    #     # Pick a random feature file
    #     feature_filepath = random.choice(all_features)
    #     feature_filename = os.path.basename(feature_filepath)
        
    #     print(f"Randomly selected: {feature_filename}")
        
    #     # Load the feature data
    #     feature_filepath = os.path.join(features_dir, "features_image_41.3863478400573_2.148478000946927_90_2023-03.pkl")
    #     with open(feature_filepath, 'rb') as f:
    #         feature_data = pickle.load(f)
        
    #     # Plot
    #     plot_osm_with_features(feature_data)
    visualize_feature_clusters()


def plot_kitti_gt_on_osm(gt_csv_path, seq_name: str = None, save_path=None):
    """
    Plot a KITTI sequence GT trajectory on an OSM basemap.

    Parameters
    ----------
    gt_csv_path : str or Path
        Path to the gt_poses.csv produced by KITTI_wrapper.py --save-gt.
    seq_name : str, optional
        Sequence label shown in the title (e.g. "00"). Inferred from the path if None.
    save_path : str or Path, optional
        If given, saves the figure to this path instead of (only) showing it.
    """
    import contextily as ctx
    from pyproj import Transformer

    gt_csv_path = Path(gt_csv_path)
    if seq_name is None:
        seq_name = gt_csv_path.parent.name

    lats, lons, headings = [], [], []
    with open(gt_csv_path) as f:
        for line in f:
            if line.startswith("#") or line.startswith("frame"):
                continue
            parts = line.strip().split(",")
            if len(parts) < 8:
                continue
            lats.append(float(parts[1]))
            lons.append(float(parts[2]))
            headings.append(float(parts[7]))

    lats     = np.array(lats)
    lons     = np.array(lons)
    headings = np.array(headings)

    to_merc = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    xs, ys  = to_merc.transform(lons, lats)

    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle(f"KITTI seq {seq_name} — GT trajectory on OSM",
                 fontsize=13, fontweight="bold")

    ax = axes[0]
    sc = ax.scatter(xs, ys, c=headings, cmap="hsv", s=4, vmin=0, vmax=360, zorder=3)
    ax.plot(xs[0],  ys[0],  "go", ms=10, label="Start", zorder=5)
    ax.plot(xs[-1], ys[-1], "rs", ms=10, label="End",   zorder=5)
    ctx.add_basemap(ax, source=ctx.providers.OpenStreetMap.Mapnik, zoom=16)
    plt.colorbar(sc, ax=ax, label="Heading (°)")
    ax.set_axis_off()
    ax.set_title(f"Trajectory ({len(lats)} frames, coloured by heading)")
    ax.legend(loc="upper right")

    ax2 = axes[1]
    ax2.plot(headings, linewidth=0.8, color="steelblue")
    ax2.set_xlabel("Frame index")
    ax2.set_ylabel("Heading (°)")
    ax2.set_title("Heading over time")
    ax2.set_ylim(0, 360)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved → {save_path}")

    plt.show()


def plot_database_exploration(features_dir, gt_csv_path=None, save_path=None):
    """
    Visual exploration of a GSV feature database (pkl files).

    Shows four panels:
      1. GSV viewpoints on OSM, coloured by feature count  (+GT trajectory if provided)
      2. Histogram of features-per-pkl
      3. Nearest-neighbour coverage gap: distance from each GT frame to its
         closest GSV viewpoint (only if gt_csv_path is given)
      4. Feature count along the GT trajectory (only if gt_csv_path is given)

    Parameters
    ----------
    features_dir : str or Path
        Folder containing the .pkl feature files.
    gt_csv_path : str or Path, optional
        gt_poses.csv produced by KITTI_wrapper --save-gt.
        When given, the GT trajectory is overlaid and coverage gaps are analysed.
    save_path : str or Path, optional
        If given, saves the figure here.
    """
    import pickle
    import contextily as ctx
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    from pyproj import Transformer

    features_dir = Path(features_dir)
    pkls = sorted(features_dir.glob("*.pkl"))
    if not pkls:
        print(f"No pkl files found in {features_dir}")
        return

    # ── Load database ──────────────────────────────────────────────────────
    db_lats, db_lons, db_counts = [], [], []
    for p in pkls:
        with open(p, "rb") as f:
            d = pickle.load(f)
        info = d.get("image_info", {})
        db_lats.append(float(info.get("lat", 0)))
        db_lons.append(float(info.get("lon", 0)))
        n = len(d["kpts"]) if "kpts" in d else len(d.get("features_3d", []))
        db_counts.append(n)

    db_lats   = np.array(db_lats)
    db_lons   = np.array(db_lons)
    db_counts = np.array(db_counts)

    # ── Load GT if available ───────────────────────────────────────────────
    gt_lats = gt_lons = None
    if gt_csv_path is not None:
        gt_csv_path = Path(gt_csv_path)
        _gl, _glo = [], []
        with open(gt_csv_path) as f:
            for line in f:
                if line.startswith("#") or line.startswith("frame"):
                    continue
                parts = line.strip().split(",")
                if len(parts) < 3:
                    continue
                _gl.append(float(parts[1]))
                _glo.append(float(parts[2]))
        gt_lats = np.array(_gl)
        gt_lons = np.array(_glo)

    # ── Convert to Web Mercator ────────────────────────────────────────────
    to_merc = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    db_xs, db_ys = to_merc.transform(db_lons, db_lats)
    if gt_lats is not None:
        gt_xs, gt_ys = to_merc.transform(gt_lons, gt_lats)

    # ── Coverage gap: distance from each GT frame to nearest GSV viewpoint ─
    gap_m = nearest_counts = None
    if gt_lats is not None:
        from scipy.spatial import cKDTree
        cos_lat = np.cos(np.radians(gt_lats.mean()))
        scale   = np.array([111320, 111320 * cos_lat])
        tree    = cKDTree(np.stack([db_lats, db_lons], axis=1) * scale)
        gap_m, nn_idx = tree.query(np.stack([gt_lats, gt_lons], axis=1) * scale)
        nearest_counts = db_counts[nn_idx]

    # ── Figure layout ──────────────────────────────────────────────────────
    has_gt = gt_lats is not None
    n_rows = 2 if has_gt else 1
    fig, axes = plt.subplots(n_rows, 2, figsize=(16, 7 * n_rows))
    if n_rows == 1:
        axes = axes[np.newaxis, :]
    fig.suptitle(
        f"Database exploration — {features_dir.parent.name}\n"
        f"{len(pkls)} viewpoints · {db_counts.sum():,} total keypoints · "
        f"mean {db_counts.mean():.0f} · median {int(np.median(db_counts))} kpts/pkl",
        fontsize=12, fontweight="bold",
    )

    # ── Panel 1: map ───────────────────────────────────────────────────────
    ax = axes[0, 0]
    norm = mcolors.Normalize(vmin=0, vmax=np.percentile(db_counts, 95))
    sc = ax.scatter(db_xs, db_ys, c=db_counts, cmap="plasma", s=18,
                    norm=norm, zorder=4, label="GSV viewpoints")
    if has_gt:
        ax.plot(gt_xs, gt_ys, color="deepskyblue", linewidth=1.5,
                zorder=3, alpha=0.7, label="GT trajectory")
        ax.plot(gt_xs[0],  gt_ys[0],  "go", ms=8, zorder=6)
        ax.plot(gt_xs[-1], gt_ys[-1], "rs", ms=8, zorder=6)
    ctx.add_basemap(ax, source=ctx.providers.OpenStreetMap.Mapnik, zoom=16)
    plt.colorbar(sc, ax=ax, label="Keypoints per viewpoint")
    ax.set_axis_off()
    ax.set_title("GSV database coverage (colour = # keypoints)")
    if has_gt:
        ax.legend(loc="upper right", fontsize=9)

    # ── Panel 2: histogram ─────────────────────────────────────────────────
    ax2 = axes[0, 1]
    ax2.hist(db_counts, bins=30, color="steelblue", edgecolor="white", linewidth=0.4)
    ax2.axvline(db_counts.mean(),     color="tomato", linestyle="--",
                label=f"Mean {db_counts.mean():.0f}")
    ax2.axvline(np.median(db_counts), color="orange", linestyle="--",
                label=f"Median {int(np.median(db_counts))}")
    ax2.set_xlabel("Keypoints per pkl")
    ax2.set_ylabel("Number of viewpoints")
    ax2.set_title("Feature count distribution")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    sparse = (db_counts <= 10).sum()
    ax2.text(0.98, 0.95, f"≤10 kpts: {sparse} pkls ({sparse/len(pkls)*100:.0f}%)",
             transform=ax2.transAxes, ha="right", va="top", fontsize=9, color="tomato")

    # ── Panel 3: coverage gap ──────────────────────────────────────────────
    if has_gt:
        frame_idx = np.arange(len(gt_lats))

        ax3 = axes[1, 0]
        ax3.plot(frame_idx, gap_m, linewidth=0.8, color="darkorange")
        ax3.axhline(30, color="red", linestyle="--", linewidth=0.8, label="30 m threshold")
        ax3.fill_between(frame_idx, gap_m, 30,
                         where=gap_m > 30, alpha=0.25, color="red", label="Gap > 30 m")
        ax3.set_xlabel("GT frame index")
        ax3.set_ylabel("Distance to nearest GSV viewpoint (m)")
        ax3.set_title(
            f"Coverage gap along GT  "
            f"({(gap_m > 30).mean()*100:.0f}% of frames > 30 m from any viewpoint)")
        ax3.legend(fontsize=9)
        ax3.grid(True, alpha=0.3)

        # ── Panel 4: nearest kpts along trajectory ─────────────────────────
        ax4 = axes[1, 1]
        ax4.plot(frame_idx, nearest_counts, linewidth=0.7, color="mediumpurple")
        ax4.axhline(10, color="red", linestyle="--", linewidth=0.8, label="10 kpts threshold")
        ax4.fill_between(frame_idx, nearest_counts, 10,
                         where=nearest_counts < 10, alpha=0.25, color="red", label="< 10 kpts")
        ax4.set_xlabel("GT frame index")
        ax4.set_ylabel("Keypoints in nearest GSV viewpoint")
        ax4.set_title("Feature richness of nearest GSV viewpoint along GT")
        ax4.legend(fontsize=9)
        ax4.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved → {save_path}")

    plt.show()


def create_localization_gif(
    result_dict: dict,
    images_dir,
    save_path,
    model_name: str = "Spotter",
    max_frames: int = 120,
    fps: int = 4,
    zoom: int = 17,
    trail_len: int = 20,
    frame_order: list | None = None,
):
    """
    Create an animated GIF (or MP4/PNG grid) showing localization performance.

    Layout (16:9):
      Left  — query image
      Right — OSM map with growing trajectory trail, GT star, predicted dot

    Parameters
    ----------
    result_dict : dict
        Output of spotter_single_run / spotter_sequential_run.
        Keys are filenames, values are per-frame result dicts.
    images_dir : str or Path
        Folder containing the query images (mapillary_images/).
    save_path : str or Path
        .gif → animated GIF  |  .mp4 → video (needs opencv)  |  other → PNG grid
    model_name : str
        Label shown on the output.
    max_frames : int
        Cap on frames rendered (subsampled evenly if longer).
    fps : int
        Frames per second.
    zoom : int
        OSM tile zoom level.
    trail_len : int
        Number of past GT positions shown as a fading trail.
    """
    import contextily as ctx
    from pyproj import Transformer
    from PIL import Image as PILImage
    import io
    import matplotlib.patches as mpatches

    images_dir = Path(images_dir)
    save_path  = Path(save_path)

    # ── Collect ordered frame results ────────────────────────────────────────
    frame_items = [
        (fname, res) for fname, res in result_dict.items()
        if isinstance(res, dict) and res.get("ok") and res.get("gt_lat") is not None
    ]
    if frame_order:
        order_index = {fname: i for i, fname in enumerate(frame_order)}
        frame_items.sort(key=lambda x: order_index.get(x[0], len(frame_order)))
    else:
        frame_items.sort(key=lambda x: x[0])

    if not frame_items:
        print("No successful frames with GT found in result_dict.")
        return

    if len(frame_items) > max_frames:
        step = len(frame_items) / max_frames
        frame_items = [frame_items[int(i * step)] for i in range(max_frames)]

    # ── Map extent ───────────────────────────────────────────────────────────
    to_merc = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)

    gt_lons = [r["gt_lon"] for _, r in frame_items]
    gt_lats = [r["gt_lat"] for _, r in frame_items]
    pr_lons = [r["lon"]    for _, r in frame_items]
    pr_lats = [r["lat"]    for _, r in frame_items]

    all_xs, all_ys = to_merc.transform(gt_lons + pr_lons, gt_lats + pr_lats)
    all_xs, all_ys = np.array(all_xs), np.array(all_ys)
    pad      = max((all_xs.max() - all_xs.min()) * 0.20, 80)
    map_xlim = (all_xs.min() - pad, all_xs.max() + pad)
    map_ylim = (all_ys.min() - pad, all_ys.max() + pad)

    # ── Style ────────────────────────────────────────────────────────────────
    GT_COL    = "#00d4ff"
    OK_COL    = "#44ff88"
    PRED_COL  = "#ff4444"
    TRAIL_COL = "#00d4ff"
    BG        = "#0d1117"
    PANEL_BG  = "#161b22"
    SZ_IN, DPI = 8, 130   # square canvas

    # PiP thumbnail: bottom-right, % of canvas width, 4px border
    PIP_FRAC   = 0.35
    PIP_BORDER = 4
    PIP_PAD    = 10        # pixels from canvas edge

    pil_frames = []

    for fi, (fname, res) in enumerate(frame_items):
        # Prefer the image_path stored in the result (set by run_localization)
        stored = res.get("image_path")
        if stored and Path(stored).exists():
            img_path = Path(stored)
        else:
            img_path = images_dir / Path(fname).name
            if not img_path.exists():
                candidates = list(images_dir.glob(Path(fname).stem + ".*"))
                img_path = candidates[0] if candidates else None

        if not (img_path and img_path.exists()):
            print(f"  [frame {fi}] image not found: {img_path}")

        # ── Map panel (full square) ──────────────────────────────────────────
        fig = plt.figure(figsize=(SZ_IN + 2, SZ_IN), facecolor=BG)
        ax_map = fig.add_axes([0, 0, 1, 1])   # fill the entire figure

        ax_map.set_facecolor(PANEL_BG)
        ax_map.set_xlim(map_xlim)
        ax_map.set_ylim(map_ylim)
        try:
            ctx.add_basemap(ax_map, source=ctx.providers.CartoDB.DarkMatter,
                            zoom=zoom, crs="EPSG:3857")
        except Exception:
            try:
                ctx.add_basemap(ax_map, source=ctx.providers.OpenStreetMap.Mapnik,
                                zoom=zoom, crs="EPSG:3857")
            except Exception:
                ax_map.set_facecolor("#1a1a2e")

        # Fading trail
        trail_start = max(0, fi - trail_len)
        t_lons = [frame_items[j][1]["gt_lon"] for j in range(trail_start, fi + 1)]
        t_lats = [frame_items[j][1]["gt_lat"] for j in range(trail_start, fi + 1)]
        if len(t_lons) > 1:
            txs, tys = to_merc.transform(t_lons, t_lats)
            for ti in range(len(txs) - 1):
                alpha = 0.15 + 0.55 * ti / max(len(txs) - 1, 1)
                ax_map.plot(txs[ti:ti+2], tys[ti:ti+2],
                            color=TRAIL_COL, linewidth=1.8, alpha=alpha, zorder=3)
            ax_map.plot(txs[:-1], tys[:-1], "o", color=TRAIL_COL,
                        markersize=3, alpha=0.5, zorder=3)

        # GT star + predicted dot
        gt_x, gt_y = to_merc.transform(res["gt_lon"], res["gt_lat"])
        pr_x, pr_y = to_merc.transform(res["lon"],    res["lat"])
        err     = res.get("error_d", float("nan"))
        dot_col = OK_COL if (not np.isnan(err) and err < 10) else PRED_COL

        ax_map.plot(gt_x, gt_y, "*", color=GT_COL, markersize=16,
                    markeredgecolor="white", markeredgewidth=0.5, zorder=6)
        ax_map.plot(pr_x, pr_y, "o", color=dot_col, markersize=11,
                    markeredgecolor="white", markeredgewidth=0.5, zorder=7)
        ax_map.plot([gt_x, pr_x], [gt_y, pr_y],
                    color="white", linewidth=1.2, alpha=0.5, linestyle="--", zorder=5)

        # Heading arrows
        arrow_len = (map_xlim[1] - map_xlim[0]) * 0.04
        for yaw_key, x, y, col in [("gt_yaw", gt_x, gt_y, GT_COL),
                                    ("yaw",    pr_x, pr_y, dot_col)]:
            yaw = res.get(yaw_key)
            if yaw is not None:
                ang = np.radians(90 - yaw)
                ax_map.annotate(
                    "", xy=(x + arrow_len * np.cos(ang), y + arrow_len * np.sin(ang)),
                    xytext=(x, y),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.8), zorder=8,
                )

        ax_map.set_axis_off()

        # Overlay text (top-left)
        err_str = f"{err:.1f} m" if not np.isnan(err) else "N/A"
        ax_map.text(0.02, 0.98, f"{model_name}  ·  Visual Geo-Localization",
                    transform=ax_map.transAxes, color="white",
                    fontsize=11, fontweight="bold", va="top", ha="left",
                    bbox=dict(boxstyle="round,pad=0.3", fc=BG, alpha=0.6, ec="none"))
        ax_map.text(0.02, 0.92, f"Frame {fi+1}/{len(frame_items)}  |  error: {err_str}",
                    transform=ax_map.transAxes, color="#aaaaaa",
                    fontsize=9, va="top", ha="left",
                    bbox=dict(boxstyle="round,pad=0.25", fc=BG, alpha=0.5, ec="none"))

        # Legend (top-right)
        ax_map.legend(
            handles=[
                mpatches.Patch(color=GT_COL,   label="Ground truth"),
                mpatches.Patch(color=OK_COL,   label="Predicted  (<10 m)"),
                mpatches.Patch(color=PRED_COL, label="Predicted  (≥10 m)"),
            ],
            loc="upper right", fontsize=8, framealpha=0.5,
            labelcolor="white", facecolor=BG, edgecolor="none",
        )

        # ── Render map to PIL ────────────────────────────────────────────────
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=DPI, facecolor=BG)
        plt.close(fig)
        buf.seek(0)
        canvas_img = PILImage.open(buf).copy().convert("RGB")
        cw, ch = canvas_img.size   # should be square (SZ_IN*DPI × SZ_IN*DPI)

        # ── PiP: paste query image bottom-right ──────────────────────────────
        pip_w = int(cw * PIP_FRAC)
        if img_path and img_path.exists():
            try:
                qimg = PILImage.open(str(img_path)).convert("RGB")
                # preserve aspect ratio
                qw, qh = qimg.size
                pip_h = int(pip_w * qh / qw)
                qimg  = qimg.resize((pip_w, pip_h), PILImage.LANCZOS)

                # border
                pip_x = cw - pip_w - PIP_PAD - PIP_BORDER
                pip_y = ch - pip_h - PIP_PAD - PIP_BORDER
                border_box = PILImage.new(
                    "RGB", (pip_w + 2*PIP_BORDER, pip_h + 2*PIP_BORDER), (255, 255, 255)
                )
                canvas_img.paste(border_box, (pip_x - PIP_BORDER, pip_y - PIP_BORDER))
                canvas_img.paste(qimg, (pip_x, pip_y))
            except Exception:
                pass

        pil_frames.append(canvas_img)

        if (fi + 1) % 10 == 0:
            print(f"  rendered {fi+1}/{len(frame_items)} frames")

    if not pil_frames:
        print("No frames rendered.")
        return

    save_path.parent.mkdir(parents=True, exist_ok=True)
    ext = save_path.suffix.lower()

    if ext == ".gif":
        # Build a global palette from a sample of frames so every frame uses
        # the same colour table — eliminates the per-frame palette flicker that
        # makes GIFs look jerky.
        sample_step = max(1, len(pil_frames) // 8)
        sample = pil_frames[::sample_step]
        combined = PILImage.new("RGB", (sample[0].width * len(sample), sample[0].height))
        for i, s in enumerate(sample):
            combined.paste(s, (i * s.width, 0))
        global_palette = combined.quantize(colors=256, method=PILImage.Quantize.MEDIANCUT)

        quantized = [
            f.quantize(palette=global_palette, dither=PILImage.Dither.NONE)
            for f in pil_frames
        ]
        quantized[0].save(
            save_path, save_all=True, append_images=quantized[1:],
            duration=int(1000 / fps), loop=0, optimize=False, disposal=2,
        )
    elif ext in (".mp4", ".avi", ".mov"):
        import cv2
        w, h = pil_frames[0].size
        out = cv2.VideoWriter(str(save_path),
                              cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        for frame in pil_frames:
            out.write(cv2.cvtColor(np.array(frame), cv2.COLOR_RGB2BGR))
        out.release()
    else:
        cols = min(len(pil_frames), 4)
        rows = (len(pil_frames) + cols - 1) // cols
        fw, fh = pil_frames[0].size
        canvas = PILImage.new("RGB", (cols * fw, rows * fh), (13, 17, 23))
        for i, frame in enumerate(pil_frames):
            canvas.paste(frame, ((i % cols) * fw, (i // cols) * fh))
        canvas.save(save_path)

    print(f"Saved → {save_path}  ({len(pil_frames)} frames @ {fps} fps)")
    return save_path

