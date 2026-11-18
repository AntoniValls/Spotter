import os, sys
from pathlib import Path

from matplotlib import pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from PIL import Image
import cv2
import numpy as np
import torch
from features.utils import cam_pose_from_gsv, haversine_distance, intrinsics_from_fov, remove_3d_outliers
from viz.features_viz import plot_altitude_optimization
sys.path.append("../modules/map-anything")
from mapanything.utils.image import preprocess_inputs

"""
This module implements the core logic to filter MapAnything features and convert them to world coordinates.
It includes adaptive thresholds based on the distribution of predicted points, and an optional altitude optimization step via PnP.
"""

def select_nearby_views(
    metadata,
    lat,
    lon,
    radius_m=50,
    max_views=10,
    ):
    """
    Select nearby MapAnything views based on geographic distance to build the scene.
    """
    nearby = []    
    for m in metadata:
        m["dist"] = haversine_distance(lat, lon, m["lat"], m["lon"])
        if m["dist"] <= radius_m:
            nearby.append(m)
    nearby = sorted(nearby, key=lambda x: x["dist"])
    nearby = nearby[:max_views]
    return nearby

def build_views(metadata_subset, masks_dir):
    """
    Builds the input views for MapAnything, applying building masks and 
    calculating intrinsics and poses."""

    lat0 = np.mean([m["lat"] for m in metadata_subset])
    lon0 = np.mean([m["lon"] for m in metadata_subset])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    views = []
    camera_matrices = []
    for m in metadata_subset:
        # 1. Load the original image
        img_pil = Image.open(m["filepath"]).convert("RGB")
        img_np = np.array(img_pil, dtype=np.float32)
        h, w = img_np.shape[:2]

        # 2. Locate and apply the building mask
        basename = os.path.splitext(os.path.basename(m["filepath"]))[0]
        mask_path = os.path.join(masks_dir, f'mask_{basename}.npy')

        if os.path.exists(mask_path):
            mask = np.load(mask_path)
            
            # 1. Handle potential Boolean or float types by converting to uint8
            # 2. Ensure it has at least 2 dimensions before Pillow touches it
            if mask.ndim == 1:
                # If it's flat, we attempt to reshape it to image dimensions
                # This assumes the flat size matches h * w
                mask = mask.reshape((h, w)) 

            if mask.shape[:2] != (h, w):
                # Convert to uint8 (0 or 255) so Pillow recognizes it as an 'L' (Luminance) mode image
                mask_for_resize = (mask.astype(np.uint8) * 255) 
                mask = np.array(Image.fromarray(mask_for_resize).resize((w, h), resample=Image.NEAREST))
            
            # Final conversion back to boolean for indexing
            mask_bool = mask.astype(bool)
            
            # Apply mask: Set non-building pixels to 0
            # We use [..., None] if img_np is (H, W, 3) and mask is (H, W)
            img_np[~mask_bool] = 0 
        else:
            print(f"⚠️ Warning: Mask not found for {basename}. Using unmasked image.")

        # 3. Calculate Intrinsics and Pose
        intr = intrinsics_from_fov(m["fov"], w, h)
        camera_matrices.append(intr)
        pose = cam_pose_from_gsv(
            m["lat"], m["lon"],
            lat0, lon0,
            m["heading"]
        )

        # 4. Build View Dictionary
        views.append({
            "img": torch.from_numpy(img_np).to(device),
            "intrinsics": torch.from_numpy(intr).to(device),
            "camera_poses": torch.from_numpy(pose).to(device),
            "is_metric_scale": torch.tensor([True], device=device),
        })

    return preprocess_inputs(views), camera_matrices

def optimize_altitude_via_pnp(world_features, camera_matrix, image_path, dist_coeffs=None, plot=False):
    """
    Performs a 'telescopic search' for altitude by minimizing PnP re-localization error.
    Coordinates aligned to: [East, -Up, North]
    """

    if not world_features:
        return []
    
    # 1. Prepare 2D and 3D data
    pts_2d = np.array([f['keypoint_2d'] for f in world_features], dtype=np.float32)
    # Original local XYZ (East, North, Up)
    pts_3d_base = np.array([f['local_xyz'] for f in world_features], dtype=np.float32)
    
    if dist_coeffs is None:
        dist_coeffs = np.zeros((4, 1))

    ## --- GROUND CONSTRAINT LOGIC ---
    # Camera is at alt = 2.5m. Local 'Up' (Z) of 0 is camera level.
    lowest_up_value = np.min(pts_3d_base[:, 2])
    ground_level_relative_to_cam = -2.5
    
    # Offset calculation remains in the 'Up' domain
    min_physical_offset = ground_level_relative_to_cam - lowest_up_value
    
    # 2. Define search range
    max_search_height = 15.0 
    step_size = 0.25
    offsets = np.arange(min_physical_offset, min_physical_offset + max_search_height, step_size)
    
    errors = []
    valid_offsets = []
    best_error = float('inf')
    best_offset = min_physical_offset 
    
    # Target: The camera is at origin in the local frame
    true_camera_pos = np.array([0, 0, 0], dtype=np.float32)

    for delta_h in offsets:
        # Shift the world features vertically (Up component)
        pts_3d_shifted = pts_3d_base.copy()
        pts_3d_shifted[:, 2] += delta_h 
        
        # --- COORDINATE CONVENTION ALIGNMENT ---
        # Transform [E, N, U] -> [E, -U, N] to match the camera's local frame
        pts_pnp = np.zeros_like(pts_3d_shifted)
        pts_pnp[:, 0] = pts_3d_shifted[:, 0]  # East -> X (Right)
        pts_pnp[:, 1] = -pts_3d_shifted[:, 2] # Up   -> -Y (Down)
        pts_pnp[:, 2] = pts_3d_shifted[:, 1]  # North -> Z (Forward)
        
        # 3. Solve PnP
        try:
            success, rvec, tvec, _ = cv2.solvePnPRansac(
                pts_pnp, pts_2d, camera_matrix, dist_coeffs, 
                reprojectionError=8.0, iterationsCount=100,
                flags=cv2.SOLVEPNP_SQPNP # Matching the solver in your second snippet
            )
        
            if success:
                R, _ = cv2.Rodrigues(rvec)
                # predicted_cam_pos is now in the [E, -U, N] coordinate space
                predicted_cam_pos = -R.T @ tvec
                
                # 4. Calculate error 
                error = np.linalg.norm(predicted_cam_pos.flatten() - true_camera_pos)
                errors.append(error)
                valid_offsets.append(delta_h)

                if error < best_error:
                    best_error = error
                    best_offset = delta_h

        except Exception as e:
            continue # Silent fail for optimization iterations

    if best_offset != min_physical_offset:
        print(f"🚀 Applied Altitude Correction: {best_offset:+.2f}m (Residual Pose Error: {best_error:.2f}m)")    

        for f in world_features:
            # Update local XYZ (Keep in original ENU for the rest of the app)
            f['local_xyz'][2] += best_offset
            # Update World Altitude
            f['world_coords']['alt'] += best_offset

    if plot:
        # Pass the optimized features for visualization
        plot_altitude_optimization(
            image_path=image_path,
            offsets=valid_offsets, 
            errors=errors, 
            best_offset=best_offset, 
            pts_3d_base=pts_3d_base, 
            world_features_optimized=world_features,
            camera_matrix=camera_matrix
        )

    return world_features

# ── OSM building-facade helpers ───────────────────────────────────────────────
_osm_facade_cache: dict = {}


def _get_osm_building_facades(lat0: float, lon0: float, radius_m: float = 150.0) -> list:
    """
    Return OSM building facade segments as a list of (2,2) float32 arrays
    [[e1,n1],[e2,n2]] in ENU metres relative to (lat0, lon0).
    Results are cached per ~100 m grid cell.
    """
    import osmnx as ox
    from shapely.geometry import Polygon, MultiPolygon

    key = (round(lat0, 3), round(lon0, 3))
    if key in _osm_facade_cache:
        return _osm_facade_cache[key]

    m_per_deg_lat = 111320.0
    m_per_deg_lon = 111320.0 * np.cos(np.radians(lat0))

    try:
        gdf = ox.features_from_point((lat0, lon0), tags={"building": True}, dist=radius_m)
    except Exception:
        _osm_facade_cache[key] = []
        return []

    segments = []
    for _, row in gdf.iterrows():
        geom = row.geometry
        if geom is None:
            continue
        polys = (
            [geom] if isinstance(geom, Polygon)
            else list(geom.geoms) if isinstance(geom, MultiPolygon)
            else []
        )
        for poly in polys:
            coords = list(poly.exterior.coords)
            for j in range(len(coords) - 1):
                lon1, lat1 = coords[j][0],     coords[j][1]
                lon2, lat2 = coords[j + 1][0], coords[j + 1][1]
                e1 = (lon1 - lon0) * m_per_deg_lon
                n1 = (lat1 - lat0) * m_per_deg_lat
                e2 = (lon2 - lon0) * m_per_deg_lon
                n2 = (lat2 - lat0) * m_per_deg_lat
                segments.append(np.array([[e1, n1], [e2, n2]], dtype=np.float32))

    _osm_facade_cache[key] = segments
    return segments


def _min_dist_pts_to_facades(pts: np.ndarray, facades: list) -> np.ndarray:
    """
    Vectorised minimum distance from each row of pts (N, 2) to any segment
    in facades (list of (2,2) arrays).  Returns (N,) distances.
    """
    if not facades:
        return np.full(len(pts), np.inf)

    segs = np.stack(facades, axis=0)          # (M, 2, 2)
    A    = segs[:, 0, :]                       # (M, 2)
    B    = segs[:, 1, :]                       # (M, 2)
    AB   = B - A                               # (M, 2)
    ab_sq = np.sum(AB ** 2, axis=1)            # (M,)
    ab_sq = np.where(ab_sq < 1e-12, 1e-12, ab_sq)

    P   = pts[:, np.newaxis, :]                # (N, 1, 2)
    A_  = A[np.newaxis, :, :]                  # (1, M, 2)
    AB_ = AB[np.newaxis, :, :]                 # (1, M, 2)

    t       = np.sum((P - A_) * AB_, axis=2) / ab_sq[np.newaxis, :]   # (N, M)
    t       = np.clip(t, 0.0, 1.0)
    closest = A_ + t[:, :, np.newaxis] * AB_                           # (N, M, 2)
    dists   = np.linalg.norm(P - closest, axis=2)                      # (N, M)
    return np.min(dists, axis=1)                                        # (N,)


def locate_features_with_mapanything(
    features_2d,
    pred,
    image_info,
    conf_threshold=0.1,
    require_mask=True,
    remove_outliers=True,
    visualize_debug=True,
    verbose=False,
    save_dir=None,
    filter_data=None,
    ):
    """
    Main function to filter MapAnything features and convert them to world coordinates.
    Applies adaptive thresholds based on the distribution of predicted points, and 
    includes an optional altitude optimization step via PnP.
    """
    # -------------------------
    # MapAnything outputs
    # -------------------------
    pts3d = pred["pts3d_cam"][0].cpu().numpy()  
    conf  = pred["conf"][0].cpu().numpy()
    mask  = pred["mask"][0, ..., 0].cpu().numpy()
    H, W = pts3d.shape[:2]

    # Pre-calculate geometry
    x_grid, z_grid = pts3d[..., 0], pts3d[..., 2]
    dist_horiz = np.sqrt(x_grid**2 + z_grid**2)
    angles = np.degrees(np.arctan2(x_grid, z_grid))

    # -------------------------
    # SuperPoint outputs
    # -------------------------
    keypoints = features_2d["keypoints"].squeeze(0).cpu().numpy()
    scores = features_2d["keypoint_scores"].squeeze(0).cpu().numpy()
    descriptors = features_2d["descriptors"].squeeze(0).cpu().numpy()

    # ── ENU transform parameters (needed for OSM filter and final conversion) ─
    lat0_img = image_info["lat"]
    lon0_img = image_info["lon"]
    yaw      = np.radians(image_info["heading"])
    cos_y    = np.cos(yaw)
    sin_y    = np.sin(yaw)

    # ── OLD adaptive filter (RC / DJ / blob) ── COMMENTED OUT ────────────────
    # The radial-cut and depth-jump filters are ineffective for narrow streets
    # where building facades are naturally close to the camera.  The blob filter
    # was also over-aggressive, depleting the reference feature database.
    # Replaced below by an OSM building-facade proximity filter.
    # ─────────────────────────────────────────────────────────────────────────

    # ── NEW: OSM building-facade filter ───────────────────────────────────────
    # Pass 1 — basic sanity (vectorised): bounds, finite depth, mask, conf, range.
    MAX_DEPTH = 80.0
    kp_rc = np.round(keypoints).astype(int)          # (N, 2)  col=x, row=y
    in_bounds = (
        (kp_rc[:, 0] >= 0) & (kp_rc[:, 0] < W) &
        (kp_rc[:, 1] >= 0) & (kp_rc[:, 1] < H)
    )
    ib_idx = np.where(in_bounds)[0]                  # original indices in bounds
    xs, ys  = kp_rc[ib_idx, 0], kp_rc[ib_idx, 1]

    p_all = pts3d[ys, xs]                            # (N', 3)
    d_all = dist_horiz[ys, xs]                       # (N',)

    keep = np.isfinite(p_all).all(axis=1) & (d_all <= MAX_DEPTH)
    if require_mask:
        keep &= mask[ys, xs] >= 0.5
    keep &= conf[ys, xs] >= conf_threshold

    sel            = ib_idx[keep]                    # original keypoint indices kept
    features_world = list(p_all[keep])
    valid_data     = [
        {'idx': int(i), 'keypoint_2d': [float(keypoints[i, 0]), float(keypoints[i, 1])],
         'descriptor': descriptors[i], 'score': float(scores[i])}
        for i in sel
    ]

    # Pass 2 — OSM proximity: discard points further than OSM_FACADE_DIST metres
    # from any real building-facade edge fetched from OpenStreetMap.
    OSM_FACADE_DIST = 5.0   # metres
    osm_counter   = 0
    enu_kept      = np.empty((0, 2), dtype=np.float32)
    enu_rejected  = np.empty((0, 2), dtype=np.float32)
    facades       = []

    if features_world:
        fw_arr    = np.array(features_world)
        east_arr  =  fw_arr[:, 0] * cos_y + fw_arr[:, 2] * sin_y
        north_arr = -fw_arr[:, 0] * sin_y + fw_arr[:, 2] * cos_y
        enu_all   = np.stack([east_arr, north_arr], axis=1)          # (N, 2)

        facades = _get_osm_building_facades(lat0_img, lon0_img, radius_m=150)
        if facades:
            min_dists   = _min_dist_pts_to_facades(enu_all, facades)
            keep        = min_dists <= OSM_FACADE_DIST
            osm_counter = int(np.sum(~keep))
            enu_kept     = enu_all[keep]
            enu_rejected = enu_all[~keep]
            features_world = [features_world[j] for j in range(len(features_world)) if keep[j]]
            valid_data     = [valid_data[j]     for j in range(len(valid_data))     if keep[j]]
        else:
            enu_kept = enu_all   # No OSM data — keep all sanity-checked points

    if filter_data is not None:
        filter_data['enu_kept']     = enu_kept
        filter_data['enu_rejected'] = enu_rejected
        filter_data['facades']      = facades
        filter_data['lat0']         = lat0_img
        filter_data['lon0']         = lon0_img

    if verbose:
        print(f"\n🎯 Feature Filtering Summary (OSM facade filter):")
        print(f"  Threshold: {OSM_FACADE_DIST:.1f}m | OSM-rejected: {osm_counter} | Kept: {len(features_world)}")

    # --- VISUALIZER ---
    if visualize_debug:
        _, ax = plt.subplots(figsize=(10, 10))
        facades_viz = _get_osm_building_facades(lat0_img, lon0_img, radius_m=150)
        for seg in facades_viz:
            ax.plot([seg[0, 0], seg[1, 0]], [seg[0, 1], seg[1, 1]],
                    c='#888888', lw=1.0, alpha=0.7, zorder=1)
        if len(enu_rejected) > 0:
            ax.scatter(enu_rejected[:, 0], enu_rejected[:, 1], c='red', s=12,
                       label=f'OSM-rejected ({osm_counter})', alpha=0.5, zorder=4)
        if len(enu_kept) > 0:
            ax.scatter(enu_kept[:, 0], enu_kept[:, 1], c='blue', s=25,
                       edgecolors='black', label=f'Kept ({len(features_world)})', zorder=5)
        circle = plt.Circle((0, 0), OSM_FACADE_DIST, color='cyan', fill=False,
                             linestyle='--', linewidth=1.2,
                             label=f'Facade dist ≤ {OSM_FACADE_DIST:.0f}m', zorder=3)
        ax.add_patch(circle)
        ax.scatter([0], [0], c='green', marker='*', s=200, label='Camera', zorder=10)
        ax.set_title(f"OSM Facade Filter — Heading {image_info.get('heading')}°\n"
                     f"OSM-rejected: {osm_counter} | Kept: {len(features_world)} | Threshold: {OSM_FACADE_DIST:.0f}m")
        ax.set_xlabel("East (m)")
        ax.set_ylabel("North (m)")
        ax.axis('equal')
        ax.grid(True, alpha=0.2)
        ax.legend(loc='upper right')
        import tempfile as _tmpfile
        import os as _os
        _basename = _os.path.splitext(
            _os.path.basename(image_info.get("filepath", "image"))
        )[0]
        _out_dir = save_dir if save_dir is not None else _tmpfile.gettempdir()
        _os.makedirs(_out_dir, exist_ok=True)
        _out = _os.path.join(_out_dir, f"debug_filter_{_basename}.png")
        plt.savefig(_out, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"[viz] Debug filter plot saved → {_out}")

    if len(features_world) == 0:
        return []

    features_world = np.asarray(features_world)

    # -------------------------
    # Outlier removal (optional)
    # -------------------------
    if remove_outliers and len(features_world) > 10:
        inlier_mask = remove_3d_outliers(
            features_world,
            dbscan_eps=0.5,
            use_dbscan=False,
            dbscan_min_samples=5,
            ransac_residual_threshold=5.0,
            verbose=True
        )

        features_world = features_world[inlier_mask]
        valid_data = [valid_data[i] for i in range(len(valid_data)) if inlier_mask[i]]

        if len(features_world) == 0:
            return []

    # -------------------------
    # Convert MapAnything world → ENU
    # -------------------------
    x = features_world[:, 0]   # right
    y = features_world[:, 1]   # down
    z = features_world[:, 2]   # forward

    east  =  x * cos_y + z * sin_y
    north = -x * sin_y + z * cos_y
    up    = -y

    # -------------------------
    # ENU → lat/lon/alt
    # -------------------------
    alt0_img = 2.5  # camera height above ground (metres)

    meters_per_degree_lat = 111320.0
    meters_per_degree_lon = 111320.0 * np.cos(np.radians(lat0_img))

    world_features = []

    for i, data in enumerate(valid_data):
        lat = lat0_img + north[i] / meters_per_degree_lat
        lon = lon0_img + east[i]  / meters_per_degree_lon
        alt = alt0_img + up[i]

        world_features.append({
            "keypoint_2d": data['keypoint_2d'],
            "world_coords": {
                "lat": lat,
                "lon": lon,
                "alt": alt
            },
            "local_xyz": [east[i], north[i], up[i]], 
            "descriptor": data['descriptor'],
            "score": data['score']
        })

    return world_features
