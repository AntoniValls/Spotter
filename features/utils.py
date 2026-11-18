import configparser
import math
from pathlib import Path
import json
from typing import Dict, Any, Optional
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from core.geo import latlon_to_utm, _get_transformer
 
"""
Useful utilities for run management, manifest writing, evaluation...
"""

# --------------------------------------------------------------------------------------
# CAMERA UTILS
# --------------------------------------------------------------------------------------
def analyze_rotation(R):
    """
    Extract camera orientation from rotation matrix.
    R: Rotation matrix from cv2.solvePnP (world to camera transform)
    
    Coordinate systems:
    - World: X=East, Y=North, Z=Up (UTM-based)
    - Camera (OpenCV): X=right, Y=down, Z=forward
    """
    import math
    
    # Apply coordinate system transform: OpenCV camera to standard camera (Y-up)
    # This accounts for OpenCV's Y-down convention
    flip_y = np.array([
        [1,  0,  0],
        [0, -1,  0],
        [0,  0,  1]
    ])
    
    # Transform R to a Y-up camera coordinate system
    R_corrected = flip_y @ R
    
    # Now get camera orientation in world frame
    R_world = R_corrected.T
    
    # Extract the camera's forward direction (where Z-axis points in world coords)
    forward = R_world[:, 2]
    
    # Calculate heading (yaw) - angle from North (Y-axis) in XY plane
    heading = math.degrees(math.atan2(forward[0], forward[1]))
    heading = (heading + 360) % 360
    
    # Calculate pitch - angle from horizontal plane
    pitch = math.degrees(math.asin(-forward[2]))
    
    # Calculate roll - rotation around the forward axis
    up = R_world[:, 1]  # Camera's up direction in world coords
    
    # Project up vector onto plane perpendicular to forward
    up_horizontal = up - forward * np.dot(up, forward)
    up_horizontal_norm = np.linalg.norm(up_horizontal)
    
    if up_horizontal_norm > 1e-6:
        up_horizontal = up_horizontal / up_horizontal_norm
        
        # Calculate roll relative to world up
        world_up = np.array([0, 0, 1])
        
        # Right vector perpendicular to forward in horizontal plane
        world_right = np.cross(forward, world_up)
        world_right_norm = np.linalg.norm(world_right)
        
        if world_right_norm > 1e-6:
            world_right = world_right / world_right_norm
            
            roll = math.degrees(math.atan2(
                np.dot(up_horizontal, world_right),
                np.dot(up_horizontal, world_up)
            ))
        else:
            roll = 0.0
    else:
        roll = 0.0
    
    return heading, pitch, roll

def heading_to_rotation(heading_deg):
    yaw = -math.radians(heading_deg) + math.pi / 2
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array(
        [[c, -s, 0],
         [s,  c, 0],
         [0,  0, 1]],
        dtype=np.float32
    )

def intrinsics_from_fov(fov_deg, w, h):
    f = (w / 2) / math.tan(math.radians(fov_deg) / 2)
    return np.array(
        [[f, 0, w / 2],
         [0, f, h / 2],
         [0, 0, 1]],
        dtype=np.float32
    )

def load_camera_intrinsics(section, cfg_path="../config/SN16094143.conf"):
    """
    Read intrinsics from a calibration file and return the 3x3 camera matrix K.

    Parameters
    ----------
    cfg_path : str
        Path to the calibration .ini/.cfg file.
    section : str
        Section name inside the file, e.g. "LEFT_CAM_2K", "RIGHT_CAM_HD", etc.

    Returns
    -------
    K : np.ndarray
        3x3 numpy array with the camera matrix:
            [[fx, 0,  cx],
             [0,  fy, cy],
             [0,  0,   1]]

    dist : np.ndarray
        Distortion coefficients in OpenCV order: [k1, k2, p1, p2, k3]
    """
    parser = configparser.ConfigParser()
    # keep case-sensitive keys (cx, fx, ...)
    parser.optionxform = str
    parser.read(cfg_path)

    if section not in parser:
        raise ValueError(f"Section '{section}' not found in {cfg_path}")

    cam_sec = parser[section]

    # --- Camera intrinsics ---
    fx = float(cam_sec["fx"])
    fy = float(cam_sec["fy"])
    cx = float(cam_sec["cx"])
    cy = float(cam_sec["cy"])

    K = np.array([[fx, 0.0, cx],
                  [0.0, fy, cy],
                  [0.0, 0.0, 1.0]], dtype=float)
    
    # --- Distortion coefficients ---
    # handle missing keys gracefully (some sections may not include all)
    k1 = float(cam_sec.get("k1", 0))
    k2 = float(cam_sec.get("k2", 0))
    p1 = float(cam_sec.get("p1", 0))
    p2 = float(cam_sec.get("p2", 0))
    k3 = float(cam_sec.get("k3", 0))

    dist = np.array([k1, k2, p1, p2, k3], dtype=float)

    return K, dist

def build_mapillary_intrinsics(metadata_entry, loaded_img_tensor):
    """
    Build K and distCoeffs from Mapillary metadata.

    Mapillary stores camera_parameters as [f_normalized, k1, k2] where
    f_normalized = fx / max(width, height)  (normalized by the LARGEST dimension).
    Distortion coefficients are dimensionless and resolution-independent.
    The loaded image may be smaller than metadata w/h due to download compression,
    but using actual tensor dims + f_norm correctly rescales fx/fy automatically.
    """
    _, img_height, img_width = loaded_img_tensor.shape

    cam_params = metadata_entry["camera_parameters"]
    f_norm = cam_params[0]
    k1     = cam_params[1]
    k2     = cam_params[2]

    # Mapillary normalizes focal length by max(width, height)
    # This is the critical fix vs. always dividing by width
    scale = max(img_width, img_height)
    fx = f_norm * scale
    fy = fx  # square pixels assumed

    # Principal point at image center
    cx = img_width  / 2.0
    cy = img_height / 2.0

    K = np.array([
        [fx,  0.0, cx],
        [0.0, fy,  cy],
        [0.0, 0.0, 1.0]
    ], dtype=np.float32)

    # k1, k2 are resolution-independent — no scaling needed
    distCoeffs = np.array([k1, k2, 0.0, 0.0, 0.0], dtype=np.float32)

    return K, distCoeffs

# --------------------------------------------------------------------------------------
# GEO UTILS
# --------------------------------------------------------------------------------------
def haversine_distance(lat1, lon1, lat2, lon2):
    """Calculate distance in meters between two lat/lon points using Haversine formula."""
    R = 6371000  # Earth radius in meters
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    
    a = np.sin(dphi/2)**2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda/2)**2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))
    return R * c

def camera_to_world_coordinates_metric(points_camera, camera_pose, ground_truth_position):
    """
    Transform points from camera coordinates to world coordinates (lat/lon/alt)
    For models with metric depth (like MapAnything)
    
    Args:
        points_camera: (N, 3) array of points in camera space (metric scale)
        camera_pose: (4, 4) camera pose matrix (cam2world)
        ground_truth_position: dict with 'lat', 'lon', 'altitude', 'heading'
        
    Returns:
        list of dicts with 'lat', 'lon', 'alt' for each point
    """
    # MapAnything gives cam2world, so we transform points directly
    # Add homogeneous coordinate
    points_homogeneous = np.hstack([points_camera, np.ones((len(points_camera), 1))])
    
    # Transform to world coordinates
    points_world_homogeneous = (camera_pose @ points_homogeneous.T).T
    points_world = points_world_homogeneous[:, :3]
    
    # Convert to East-North-Up coordinate system
    # Assuming MapAnything uses standard camera convention (X=right, Y=down, Z=forward)
    east = points_world[:, 0]
    north = points_world[:, 2]
    up = -points_world[:, 1]
    
    # Apply heading rotation to align with world coordinates
    # cam_heading = ground_truth_position.get('heading', 0)
    # heading_rad = np.radians(cam_heading)
    # cos_h = np.cos(heading_rad)
    # sin_h = np.sin(heading_rad)
    
    # east_rotated = east * cos_h + north * sin_h
    # north_rotated = -east * sin_h + north * cos_h
    
    # Get ground truth camera position
    cam_lat = ground_truth_position['lat']
    cam_lon = ground_truth_position['lon']
    cam_alt = ground_truth_position.get('altitude', 0)
    
    # Convert meters to degrees
    meters_per_degree_lat = 111320.0
    meters_per_degree_lon = 111320.0 * np.cos(np.radians(cam_lat))
    
    # Convert to lat/lon/alt
    world_features = []
    for i in range(len(points_camera)):
        lat = cam_lat + (north[i] / meters_per_degree_lat)
        lon = cam_lon + (east[i] / meters_per_degree_lon)
        alt = cam_alt + up[i]
        
        world_features.append({
            'lat': lat,
            'lon': lon,
            'alt': alt
        })
    
    return world_features

def gps_to_local_enu(lat, lon, lat0, lon0):

    R = 6378137.0
    dlat = math.radians(lat - lat0)
    dlon = math.radians(lon - lon0)
    east = R * dlon * math.cos(math.radians(lat0))
    north = R * dlat
    return np.array([east, north, 0.0], dtype=np.float32)

def cam_pose_from_gsv(lat, lon, lat0, lon0, heading_deg, cam_height=2.5):
    """
    cam2world pose in OpenCV convention:
    +X right, +Y down, +Z forward
    World frame: ENU (X=East, Y=North, Z=Up)
    """

    # --- Position in ENU ---
    pos = gps_to_local_enu(lat, lon, lat0, lon0)
    pos[2] = cam_height  # camera height above ground

    # --- Heading (GSV: 0°=North, 90°=East) ---
    heading_rad = math.radians(heading_deg)

    forward = np.array([
        math.sin(heading_rad),  # East
        math.cos(heading_rad),  # North
        0.0
    ], dtype=np.float32)
    forward /= np.linalg.norm(forward)

    up = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    right = np.cross(forward, up)
    right /= np.linalg.norm(right)

    # Re-orthogonalize up
    up = np.cross(right, forward)

    # --- Build cam2world rotation (OpenCV axes) ---
    # X = right, Y = down, Z = forward
    R = np.stack([
        right,
        -up,        # +Y is down in OpenCV
        forward
    ], axis=1)

    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3] = R
    pose[:3, 3] = pos
    return pose

def latlonalt_to_pts3d(r_latlonalt: np.ndarray):
    """Convert [N,3] lat/lon/alt array to UTM pts3d. Returns (pts3d, zone, hemisphere) or (None, None, None)."""
    lats, lons = r_latlonalt[:, 0], r_latlonalt[:, 1]
    lat0, lon0 = float(lats[0]), float(lons[0])
    zone = int((lon0 + 180) / 6) + 1
    hemisphere = 'north' if lat0 >= 0 else 'south'
    proj_str = f"+proj=utm +zone={zone} +{hemisphere} +ellps=WGS84 +datum=WGS84 +units=m +no_defs"
    xs, ys = _get_transformer("epsg:4326", proj_str).transform(lons, lats)
    zs = r_latlonalt[:, 2]
    pts3d = np.column_stack([xs, ys, zs]).astype(np.float32)
    return pts3d, zone, hemisphere

# ---------------------------------------------------------------------------------------
# FEATURE UTILS
# ---------------------------------------------------------------------------------------
def remove_3d_outliers(points_3d, 
                       dbscan_eps=0.5, 
                       dbscan_min_samples=5,
                       ransac_residual_threshold=0.3,
                       use_ransac=True,
                       use_dbscan=True,
                       verbose=True):
    
    from sklearn.cluster import DBSCAN # type: ignore
    from sklearn.linear_model import RANSACRegressor # type: ignore
    from sklearn.preprocessing import StandardScaler # type: ignore

    """
    Remove outliers from 3D points using RANSAC plane fitting and/or DBSCAN clustering
    
    Args:
        points_3d: (N, 3) array of 3D points
        dbscan_eps: DBSCAN epsilon (max distance between points in cluster)
        dbscan_min_samples: Minimum points to form a cluster
        ransac_residual_threshold: Maximum distance from plane for inliers
        use_ransac: If True, use RANSAC plane fitting
        use_dbscan: If True, use DBSCAN clustering
        verbose: Print statistics
        
    Returns:
        Boolean mask indicating which points are inliers (True = keep, False = outlier)
    """
    n_points = len(points_3d)
    inlier_mask = np.ones(n_points, dtype=bool)
    
    # Method 1: RANSAC plane fitting (removes points far from dominant plane)
    if use_ransac and n_points >= 10:
        try:
            # Fit plane using RANSAC: z = ax + by + c
            X = points_3d[:, :2]  # x, y coordinates
            y = points_3d[:, 2]   # z coordinate
            
            ransac = RANSACRegressor(
                residual_threshold=ransac_residual_threshold,
                min_samples=min(10, n_points // 2),
                max_trials=100,
                random_state=42
            )
            ransac.fit(X, y)
            
            ransac_inliers = ransac.inlier_mask_
            inlier_mask = inlier_mask & ransac_inliers
            
            if verbose:
                print(f"   RANSAC plane fitting:")
                print(f"     • Inliers: {ransac_inliers.sum()} / {n_points}")
                print(f"     • Outliers removed: {(~ransac_inliers).sum()}")
                
        except Exception as e:
            if verbose:
                print(f"   ⚠️  RANSAC failed: {e}")
    
    # Method 2: DBSCAN clustering (removes isolated points)
    if use_dbscan and inlier_mask.sum() >= 10:
        try:
            # Only cluster points that passed RANSAC
            points_to_cluster = points_3d[inlier_mask]
            
            # Normalize points for DBSCAN
            scaler = StandardScaler()
            points_normalized = scaler.fit_transform(points_to_cluster)
            
            # Cluster
            clustering = DBSCAN(
                eps=dbscan_eps, 
                min_samples=dbscan_min_samples
            ).fit(points_normalized)
            
            labels = clustering.labels_
            
            # Find largest cluster (main facade)
            unique_labels, counts = np.unique(labels[labels >= 0], return_counts=True)
            
            if len(unique_labels) > 0:
                largest_cluster_label = unique_labels[np.argmax(counts)]
                dbscan_inliers = labels == largest_cluster_label
                
                # Map back to original indices
                temp_mask = np.zeros(n_points, dtype=bool)
                temp_mask[np.where(inlier_mask)[0][dbscan_inliers]] = True
                inlier_mask = temp_mask
                
                if verbose:
                    n_clusters = len(unique_labels)
                    n_noise = (labels == -1).sum()
                    largest_cluster_size = counts.max()
                    
                    print(f"   DBSCAN clustering:")
                    print(f"     • Found {n_clusters} cluster(s)")
                    print(f"     • Noise points: {n_noise}")
                    print(f"     • Largest cluster: {largest_cluster_size} points")
                    print(f"     • Keeping largest cluster only")
            else:
                if verbose:
                    print(f"   ⚠️  DBSCAN: No clusters found, keeping all points")
                    
        except Exception as e:
            if verbose:
                print(f"   ⚠️  DBSCAN failed: {e}")
    
    # Method 3: Statistical outlier removal (remove points far from mean)
    if inlier_mask.sum() >= 10:
        points_remaining = points_3d[inlier_mask]
        
        # Calculate distance from centroid
        centroid = points_remaining.mean(axis=0)
        distances = np.linalg.norm(points_remaining - centroid, axis=1)
        
        # Remove points beyond 3 standard deviations
        mean_dist = distances.mean()
        std_dist = distances.std()
        statistical_inliers = distances < (mean_dist + 3 * std_dist)
        
        # Map back to original indices
        temp_mask = np.zeros(n_points, dtype=bool)
        temp_mask[np.where(inlier_mask)[0][statistical_inliers]] = True
        
        stat_removed = inlier_mask.sum() - temp_mask.sum()
        inlier_mask = temp_mask
        
        if verbose and stat_removed > 0:
            print(f"   Statistical outlier removal:")
            print(f"     • Removed {stat_removed} points beyond 3σ")
    
    return inlier_mask

def filter_matches_per_reference(q_xy, r_latlonalt):
    """
    Apply 3D outlier removal to matches of ONE reference image
    """
    # Convert lat/lon to UTM
    xs, ys = [], []
    zone = north = None
    for lat, lon, alt in r_latlonalt:
        x, y, zone, north = latlon_to_utm(float(lat), float(lon))
        xs.append(x)
        ys.append(y)

    pts3d = np.column_stack([xs, ys, r_latlonalt[:, 2]]).astype(np.float32)

    # Remove outliers
    inlier_mask = remove_3d_outliers(
        pts3d,
        use_dbscan=False,
        ransac_residual_threshold=0.4,
        verbose=False
    )

    return q_xy[inlier_mask], r_latlonalt[inlier_mask]

def filter_matches_gms(q_kpts, r_kpts, img_size_q, img_size_r):
    """
    q_kpts: (N, 2) numpy array of matched query keypoints
    r_kpts: (N, 2) numpy array of matched reference keypoints
    """
    import cv2
    
    # Since we are passing ONLY the matched points, 
    # the index in q_kpts [i] matches the index in r_kpts [i]
    cv2_matches = [cv2.DMatch(i, i, 0) for i in range(len(q_kpts))]
    
    q_cv_kpts = [cv2.KeyPoint(x=float(p[0]), y=float(p[1]), size=1) for p in q_kpts]
    r_cv_kpts = [cv2.KeyPoint(x=float(p[0]), y=float(p[1]), size=1) for p in r_kpts]
    
    # GMS Filter
    # withRotation=False is usually better for street facades
    inlier_mask = cv2.xfeatures2d.matchGMS(
        img_size_q, img_size_r, 
        q_cv_kpts, r_cv_kpts, 
        cv2_matches, 
        withRotation=False, 
        withScale=False, 
        thresholdFactor=6.0
    )
    
    return np.array(inlier_mask, dtype=bool)

def save_world_keypoints_as_ply(
    world_features,
    filename,
    ref_lat=None,
    ref_lon=None,
    color_by="alt",   # "alt", "score", or None
):
    """
    Save localized keypoints as a PLY point cloud (ENU, meters).

    Args:
        world_features: output list from locate_features_with_mapanything
        filename: path to output .ply file
        ref_lat, ref_lon: reference GPS (if None, uses first point)
        color_by: "alt", "score", or None
    """

    if len(world_features) == 0:
        raise ValueError("No world features to save.")

    # -------------------------
    # Reference point
    # -------------------------
    if ref_lat is None or ref_lon is None:
        ref_lat = world_features[0]["world_coords"]["lat"]
        ref_lon = world_features[0]["world_coords"]["lon"]

    meters_per_deg_lat = 111320.0
    meters_per_deg_lon = 111320.0 * np.cos(np.radians(ref_lat))

    # -------------------------
    # Extract ENU + attributes
    # -------------------------
    points = []
    values = []

    for f in world_features:
        lat = f["world_coords"]["lat"]
        lon = f["world_coords"]["lon"]
        alt = f["world_coords"]["alt"]

        east = (lon - ref_lon) * meters_per_deg_lon
        north = (lat - ref_lat) * meters_per_deg_lat
        up = alt

        points.append((east, north, up))

        if color_by == "alt":
            values.append(alt)
        elif color_by == "score":
            values.append(f["score"] if f["score"] is not None else 0.0)

    points = np.array(points)
    values = np.array(values) if len(values) > 0 else None

    # -------------------------
    # Normalize values to RGB
    # -------------------------
    if values is not None:
        vmin, vmax = values.min(), values.max()
        if vmax > vmin:
            values_norm = (values - vmin) / (vmax - vmin)
        else:
            values_norm = np.zeros_like(values)

        # Simple blue → yellow colormap
        colors = np.stack([
            (values_norm * 255).astype(np.uint8),          # R
            (values_norm * 255).astype(np.uint8),          # G
            ((1 - values_norm) * 255).astype(np.uint8),    # B
        ], axis=1)
    else:
        colors = np.full((len(points), 3), 255, dtype=np.uint8)

    # -------------------------
    # Write PLY
    # -------------------------
    with open(filename, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")

        for (x, y, z), (r, g, b) in zip(points, colors):
            f.write(f"{x:.6f} {y:.6f} {z:.6f} {r} {g} {b}\n")

    print(f"✅ Saved {len(points)} points to '{filename}'")

def save_pointcloud_ply(points, colors, filename):
    with open(filename, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")

        for p, c in zip(points, colors):
            f.write(
                f"{p[0]:.5f} {p[1]:.5f} {p[2]:.5f} "
                f"{int(c[0])} {int(c[1])} {int(c[2])}\n"
            )

# ---------------------------------------------------------------------------------------
# SEQUENCE LOADING UTILS
# ---------------------------------------------------------------------------------------
def load_sequence(base_path: Path, verbose: bool = True) -> list[dict]:
    """Load and validate Mapillary metadata, returning sorted perspective entries."""
    mapillary_images_dir = base_path / "mapillary_images"
    metadata_path        = base_path / "metadata.json"

    with open(metadata_path, "r") as f:
        metadata = json.load(f)

    valid = [
        m for m in metadata
        if m.get("camera_type") == "perspective"
        and (mapillary_images_dir / m["filename"]).exists()
    ]

    if not valid:
        raise RuntimeError(f"No valid perspective images found in {base_path}")

    valid.sort(key=lambda x: x["filename"])

    if verbose:
        print(f"Sequence loaded: {len(valid)} valid frames.")

    return valid

def list_mgl_sequences(base_path: Path) -> list[str]:
    """
    Return the sorted list of unique Mapillary sequence IDs available for an
    MGL location.  Sequence IDs are derived from dump.json keys by stripping
    the trailing ``_<direction>`` suffix (e.g. ``"abc_front"`` → ``"abc"``).
    """
    import json as _json
    dump_path = Path(base_path) / "dump.json"
    if not dump_path.exists():
        raise RuntimeError(f"dump.json not found in {base_path}")
    with open(dump_path) as fh:
        keys = list(_json.load(fh).keys())
    seen, ordered = set(), []
    for k in keys:
        seq_id = "_".join(k.split("_")[:-1])   # strip direction suffix
        if seq_id not in seen:
            seen.add(seq_id)
            ordered.append(seq_id)
    return ordered


def load_sequence_mgl(
    base_path: Path,
    verbose: bool = True,
    *,
    sequence_id: str | None = None,
    direction: str | None = "front",
) -> list[dict]:
    """
    Load a MGL (Map-Guided Localization) location as a list of frame dicts
    compatible with the Spotter pipeline.

    Reads data from ``dump.json`` (written by OrienterNet's prepare.py), which
    contains per-view metadata (lat/lon/compass_angle) and per-camera intrinsics.

    Image search order for each view:
      1. ``mapillary_images/sequences/<sequence_id>/``  (reorganised, front-only)
      2. ``mapillary_images/``                          (flat mapillary dir)
      3. ``images/``                                    (original MGL layout)

    Parameters
    ----------
    base_path : Path
        Root directory for the MGL location (e.g. ``../data/MGL/avignon``).
    sequence_id : str or None
        If given, only frames belonging to this Mapillary sequence are loaded.
        Pass ``None`` (default) to load the full location.
    verbose : bool
        Print a summary line when done.

    Each returned dict has the same keys used by the Mapillary pipeline:
      filename, image_path, latitude, longitude, altitude,
      compass_angle, K, distCoeffs, sequence_id
    """
    import json as _json

    base_path = Path(base_path)
    dump_path = base_path / "dump.json"

    if not dump_path.exists():
        raise RuntimeError(
            f"dump.json not found in {base_path}. "
            "Run OrienterNet's prepare.py for this location first."
        )

    with open(dump_path) as fh:
        dump = _json.load(fh)

    # Candidate image directories in priority order
    seq_images_root = base_path / "mapillary_images" / "sequences"
    mapillary_dir   = base_path / "mapillary_images"
    images_dir      = base_path / "images"

    dist = np.zeros(5, dtype=np.float32)

    _cam_K: dict = {}
    def _get_K(camera: dict) -> np.ndarray:
        cid = camera["id"]
        if cid not in _cam_K:
            fx, fy, cx, cy = camera["params"]
            _cam_K[cid] = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
        return _cam_K[cid]

    def _find_image(view_id: str, seq: str) -> Path | None:
        candidates = [
            seq_images_root / seq / f"{view_id}.jpg",
            mapillary_dir   / f"{view_id}.jpg",
            images_dir      / f"{view_id}.jpg",
        ]
        for p in candidates:
            if p.exists():
                return p
        return None

    entries = []
    for dump_key, seq_data in dump.items():
        # dump key format: "<seq_id>_<direction>"
        parts = dump_key.split("_")
        dump_direction = parts[-1]          # "front" | "back" | "left" | "right"
        seq = "_".join(parts[:-1])
        if sequence_id is not None and seq != sequence_id:
            continue
        if direction is not None and dump_direction != direction:
            continue

        cameras = seq_data.get("cameras", {})
        views   = seq_data.get("views",   {})

        for view_id, view in views.items():
            img_file = _find_image(view_id, seq)
            if img_file is None:
                continue

            cam = cameras.get(view["camera_id"])
            if cam is None:
                continue

            gps = view.get("gps_position")
            if gps and len(gps) == 3:
                lat, lon, alt = gps
            else:
                ll = view.get("latlong", [0.0, 0.0])
                lat, lon, alt = ll[0], ll[1], 0.0

            # Derive heading from the camera-to-world rotation matrix using the
            # same convention as Spotter's analyze_rotation: the camera forward
            # axis in world coords is R_c2w[:,2]; heading = atan2(East, North).
            # This avoids relying on compass_angle which is 0 for most MGL views.
            R_c2w = view.get("R_c2w")
            if R_c2w is not None:
                fwd = np.array(R_c2w)[:, 2]
                heading = float((np.degrees(np.arctan2(fwd[0], fwd[1])) + 360) % 360)
            else:
                heading = float(view.get("compass_angle", 0.0))

            entries.append({
                "filename":      img_file.name,
                "image_path":    str(img_file),
                "latitude":      float(lat),
                "longitude":     float(lon),
                "altitude":      float(alt),
                "compass_angle": heading,
                "K":             _get_K(cam),
                "distCoeffs":    dist,
                "sequence_id":   seq,
                "_seq_index":    int(view.get("index", 0)),
                "_capture_time": int(view.get("capture_time", 0)),
            })

    if not entries:
        msg = (f"No valid MGL frames found in {base_path}"
               + (f" for sequence '{sequence_id}'" if sequence_id else ""))
        raise RuntimeError(msg)

    # Sort by sequence identity first, then by frame index within each sequence.
    # This preserves temporal order for sequential localization.
    entries.sort(key=lambda x: (x["sequence_id"], x["_seq_index"], x["_capture_time"]))

    if verbose:
        tag = f"sequence '{sequence_id}'" if sequence_id else "all sequences"
        dir_tag = f" [{direction}]" if direction else ""
        print(f"MGL loaded ({tag}){dir_tag}: {len(entries)} frames from {base_path.name}")

    return entries


# ── ORC (Oxford RobotCar) ─────────────────────────────────────────────────────

def load_sequence_orc(
    seq_dir,
    camera: str | None = None,
    subsample_m: float = 1.0,
    verbose: bool = True,
) -> list[dict]:
    """
    Load an ORC sequence and return frame dicts compatible with the Spotter pipeline.

    Reads ins.csv for GT position/heading, matches each image (timestamp filename)
    to the nearest INS timestamp, and optionally attaches raw GPS from gps.csv.

    Each returned dict: filename, image_path, latitude, longitude, heading,
    K, distCoeffs, K_hw, and (when available) gps_lat, gps_lon, gps_accuracy_m.
    """
    import math
    import pandas as pd
    from orc import ORC_INTRINSICS, DEFAULT_CAMERA, _ins_path, _images_dir

    if camera is None:
        camera = DEFAULT_CAMERA

    seq_dir = Path(seq_dir)
    ins_file = _ins_path(seq_dir)
    if not ins_file.exists():
        raise FileNotFoundError(f"ins.csv not found: {ins_file}")
    imgs_dir = _images_dir(seq_dir, camera)
    if not imgs_dir.exists():
        raise FileNotFoundError(f"Images directory not found: {imgs_dir}")

    df_ins = (pd.read_csv(str(ins_file))
                .dropna(subset=["latitude", "longitude"])
                .sort_values("timestamp")
                .reset_index(drop=True))
    ins_ts = df_ins["timestamp"].values.astype(np.int64)

    gps_path = seq_dir / "gps" / seq_dir.name / "gps" / "gps.csv"
    if gps_path.exists():
        df_gps = (pd.read_csv(str(gps_path))
                    .dropna(subset=["latitude", "longitude"])
                    .sort_values("timestamp")
                    .reset_index(drop=True))
        gps_ts = df_gps["timestamp"].values.astype(np.int64)
    else:
        df_gps = gps_ts = None

    # ORC dirs sometimes contain both 16-digit (correct) and 19-digit (×1000 artifact)
    # variants of the same frame.  Keep only the canonical 16-digit timestamp files.
    png_files = sorted(p for p in imgs_dir.glob("*.png") if len(p.stem) == 16 and p.stem.isdigit())
    if not png_files:
        # Fallback: accept any numeric stem
        png_files = sorted(p for p in imgs_dir.glob("*.png") if p.stem.isdigit())
    if not png_files:
        raise FileNotFoundError(f"No PNG images in {imgs_dir}")

    def _nearest(sorted_ts, query_ts):
        idx  = np.clip(np.searchsorted(sorted_ts, query_ts), 0, len(sorted_ts) - 1)
        left = np.maximum(idx - 1, 0)
        return np.where(np.abs(query_ts - sorted_ts[left]) < np.abs(query_ts - sorted_ts[idx]),
                        left, idx)

    img_ts   = np.array([int(p.stem) for p in png_files], dtype=np.int64)
    near_ins = _nearest(ins_ts, img_ts)
    near_gps = _nearest(gps_ts, img_ts) if gps_ts is not None else None

    intr = ORC_INTRINSICS.get(camera, ORC_INTRINSICS[DEFAULT_CAMERA])
    K = np.array([[intr["fx"], 0.0, intr["cx"]],
                  [0.0, intr["fy"], intr["cy"]],
                  [0.0, 0.0,        1.0       ]], dtype=np.float32)
    dist = np.array([intr["k1"], intr["k2"], intr["p1"], intr["p2"], intr["k3"]], dtype=np.float32)
    K_hw = (intr["height"], intr["width"])

    entries, accumulated, last_lat, last_lon = [], 0.0, None, None
    lat_deg_m = 111_320.0

    for i, (img_path, ins_idx) in enumerate(zip(png_files, near_ins)):
        row = df_ins.iloc[ins_idx]
        lat, lon = float(row["latitude"]), float(row["longitude"])
        if not (math.isfinite(lat) and math.isfinite(lon)):
            continue
        if subsample_m > 0 and last_lat is not None:
            dlat = (lat - last_lat) * lat_deg_m
            dlon = (lon - last_lon) * lat_deg_m * math.cos(math.radians(lat))
            accumulated += math.hypot(dlat, dlon)
            if accumulated < subsample_m:
                continue
            accumulated = 0.0
        last_lat, last_lon = lat, lon
        try:
            heading = (math.degrees(float(row["yaw"]))) % 360.0
        except (KeyError, ValueError):
            heading = None
        entry = {
            "filename":   img_path.name,
            "image_path": str(img_path),
            "latitude":   lat,
            "longitude":  lon,
            "heading":    heading,
            "K":          K.copy(),
            "distCoeffs": dist.copy(),
            "K_hw":       K_hw,
        }
        if near_gps is not None:
            grow = df_gps.iloc[near_gps[i]]
            glat, glon = float(grow["latitude"]), float(grow["longitude"])
            if math.isfinite(glat) and math.isfinite(glon):
                entry["gps_lat"] = glat
                entry["gps_lon"] = glon
                try:
                    entry["gps_accuracy_m"] = max(float(grow["latitude_sigma"]),
                                                  float(grow["longitude_sigma"]))
                except (KeyError, ValueError):
                    pass
        entries.append(entry)

    if verbose:
        print(f"ORC loaded: {len(entries)} frames from '{seq_dir.name}' (camera: {camera})")
        if entries:
            lats = [e["latitude"]  for e in entries]
            lons = [e["longitude"] for e in entries]
            print(f"  Lat [{min(lats):.5f}, {max(lats):.5f}]  "
                  f"Lon [{min(lons):.5f}, {max(lons):.5f}]")
    return entries


def list_orc_sequences(orc_root=None) -> list[Path]:
    """Return sorted list of valid ORC sequence directories."""
    from orc import ORC_ROOT as _ORC_ROOT, _ins_path
    if orc_root is None:
        orc_root = _ORC_ROOT
    orc_root = Path(orc_root)
    if not orc_root.exists():
        return []
    return sorted(p for p in orc_root.iterdir() if p.is_dir() and _ins_path(p).exists())


def median_gps_noise_orc(seq_dir, camera: str | None = None) -> float:
    """Return the median GPS accuracy (metres) from gps.csv for an ORC sequence."""
    import math
    entries = load_sequence_orc(seq_dir, camera=camera, verbose=False)
    accs = [e["gps_accuracy_m"] for e in entries
            if "gps_accuracy_m" in e and math.isfinite(e["gps_accuracy_m"])]
    return float(np.median(accs)) if accs else 10.0


def get_zed_zone(seq_path: Path) -> str | None:
    """Return the zone name for a ZED sequence (reads seq2zone.json)."""
    import json as _json
    seq_path = Path(seq_path)
    zone_file = seq_path.parent / "seq2zone.json"
    if not zone_file.exists():
        return None
    mapping = _json.loads(zone_file.read_text())
    return mapping.get(seq_path.name)


def get_zed_gsv_dir(seq_path: Path) -> Path:
    """Return the GSV reference directory for a ZED sequence.

    For numbered sequences with seq2zone.json: data/zed/gsv_images/{zone}/
    Fallback (old timestamp-named sequences):   seq_path.parent/gsv_images/
    """
    seq_path = Path(seq_path)
    zone = get_zed_zone(seq_path)
    if zone:
        return seq_path.parent / "gsv_images" / zone
    return seq_path.parent / "gsv_images"


def _attach_gt_yaw(entries: list[dict]) -> None:
    """
    Compute and attach gt_yaw (degrees, 0=N clockwise) and gt_yaw_reliable to
    each entry in-place.

    Primary source: direction-of-travel from Gaussian-smoothed GT positions.
    Gaussian smoothing (σ ≈ 2 s) gives a stable gradient even across brief stops.
    Fallback for frames where the smoothed displacement is below MIN_SPEED_MF:
    VIO quaternion yaw, shifted by the offset calibrated at the nearest reliable
    GT-position-derived heading.  The offset is updated forward-only (causal).
    """
    from scipy.ndimage import gaussian_filter1d
    import math as _m

    n = len(entries)
    if n < 4:
        return

    # ── GT positions → UTM ───────────────────────────────────────────────────
    east  = np.empty(n)
    north = np.empty(n)
    for i, e in enumerate(entries):
        lat = e.get("gt_lat", e["latitude"])
        lon = e.get("gt_lon", e["longitude"])
        e_i, n_i, _, _ = latlon_to_utm(lat, lon)
        east[i]  = e_i
        north[i] = n_i

    # ── Gaussian smoothing — σ ≈ 2 s ────────────────────────────────────────
    ts = [e.get("timestamp_ms") for e in entries]
    if ts[0] is not None and ts[-1] is not None and ts[-1] > ts[0]:
        fps_est = n / ((ts[-1] - ts[0]) / 1000.0)
    else:
        fps_est = 5.0
    sigma = max(3, round(2.0 * fps_est))

    east_s  = gaussian_filter1d(east,  sigma=sigma)
    north_s = gaussian_filter1d(north, sigma=sigma)

    dx = np.gradient(east_s)    # dEasting  per frame
    dy = np.gradient(north_s)   # dNorthing per frame
    speed_mf = np.hypot(dx, dy)

    MIN_SPEED_MF = 0.03          # m/frame ≈ 0.15 m/s at 5 fps
    heading = np.degrees(np.arctan2(dx, dy)) % 360.0
    reliable = speed_mf >= MIN_SPEED_MF

    # ── VIO quaternion yaw (ZED convention: Y is up) ─────────────────────────
    vio_yaw = np.full(n, float("nan"))
    for i, e in enumerate(entries):
        qx = e.get("vio_qx", float("nan"))
        qy = e.get("vio_qy", float("nan"))
        qz = e.get("vio_qz", float("nan"))
        qw = e.get("vio_qw", float("nan"))
        if all(_m.isfinite(v) for v in (qx, qy, qz, qw)):
            # Yaw = rotation around Y (up) in ZED VIO frame
            vio_yaw[i] = _m.degrees(
                _m.atan2(2.0 * (qw * qy + qx * qz),
                         1.0 - 2.0 * (qy * qy + qz * qz))
            )

    # ── Build forward-causal VIO-to-world offset ─────────────────────────────
    # Updated every time a reliable GT heading is available.
    vio_offset = float("nan")
    gt_yaw     = heading.copy()
    gt_yaw_rel = reliable.copy()

    for i in range(n):
        if reliable[i] and _m.isfinite(vio_yaw[i]):
            # Calibrate offset: world_heading = vio_yaw + offset
            raw_offset = heading[i] - vio_yaw[i]
            vio_offset = (raw_offset + 180.0) % 360.0 - 180.0  # wrap to [-180, 180]

        if not reliable[i]:
            if _m.isfinite(vio_yaw[i]) and _m.isfinite(vio_offset):
                gt_yaw[i]     = (vio_yaw[i] + vio_offset) % 360.0
                gt_yaw_rel[i] = True
            # else: keep Gaussian-smoothed heading (reasonable extrapolation)

    for i, e in enumerate(entries):
        e["gt_yaw"]          = float(gt_yaw[i]) if _m.isfinite(gt_yaw[i]) else None
        e["gt_yaw_reliable"] = bool(gt_yaw_rel[i])


def load_sequence_zed(
    seq_path: Path,
    camera: str = "left",
    verbose: bool = True,
) -> list[dict]:
    """
    Load a ZED camera sequence from data.csv.

    Returns a list of frame dicts compatible with the Spotter pipeline.
    Position: gps_lat / gps_lon (raw GPS).  Heading: derived from bearing
    between consecutive GPS fixes.

    Each dict: filename, image_path, latitude, longitude, gps_accuracy_m,
    heading, K, distCoeffs, K_hw.
    """
    import csv as _csv
    import math as _math

    seq_path = Path(seq_path)
    csv_path = seq_path / "data.csv"
    # Fallback img_dir for sequences that don't store path in CSV
    _img_dir_frames = seq_path / "frames" / camera
    _img_dir_images = seq_path / "images" / camera
    _csv_col = "image_left" if camera == "left" else "image_right"

    _section_map = {"left": "LEFT_CAM_HD", "right": "RIGHT_CAM_HD"}
    section = _section_map.get(camera, "LEFT_CAM_HD")
    _REPO_UTILS = Path(__file__).resolve().parents[1]
    K, distCoeffs = None, None
    for _cfg in [seq_path / "SN16094143.conf",
                 _REPO_UTILS / "config" / "SN16094143.conf"]:
        if _cfg.exists():
            K, distCoeffs = load_camera_intrinsics(section, str(_cfg))
            break
    if K is None:
        raise FileNotFoundError(
            f"SN16094143.conf not found in {seq_path} or {_REPO_UTILS}/config/")

    if not csv_path.exists():
        raise RuntimeError(f"data.csv not found in {seq_path}")

    entries = []
    with open(csv_path, newline="") as f:
        for row in _csv.DictReader(f):
            try:
                lat = float(row["gps_lat"])
                lon = float(row["gps_lon"])
            except (ValueError, KeyError):
                continue
            if not (_math.isfinite(lat) and _math.isfinite(lon)):
                continue
            try:
                accuracy = float(row["gps_accuracy_m"])
            except (ValueError, KeyError):
                accuracy = 10.0
            try:
                speed_mps = float(row["gps_speed_mps"])
            except (ValueError, KeyError):
                speed_mps = None
            try:
                timestamp_ms = int(row["host_timestamp_ms"])
            except (ValueError, KeyError):
                timestamp_ms = None
            _nan = float("nan")
            try:
                vio_qx = float(row["vio_qx"])
                vio_qy = float(row["vio_qy"])
                vio_qz = float(row["vio_qz"])
                vio_qw = float(row["vio_qw"])
            except (ValueError, KeyError):
                vio_qx = vio_qy = vio_qz = _nan
                vio_qw = _nan
            try:
                vio_tx = float(row["vio_tx"])
                vio_ty = float(row["vio_ty"])
            except (ValueError, KeyError):
                vio_tx = vio_ty = _nan
            fid = int(row["frame_id"])
            csv_rel = row.get(_csv_col, "").strip()
            if csv_rel:
                img_path = seq_path / csv_rel
            elif _img_dir_frames.exists():
                img_path = _img_dir_frames / f"{fid:06d}.png"
            else:
                img_path = _img_dir_images / f"{fid:06d}.png"
            if not img_path.exists():
                continue
            entries.append({
                "filename":       f"{fid:06d}.png",
                "image_path":     str(img_path),
                "frame_id":       fid,
                "latitude":       lat,
                "longitude":      lon,
                "gps_lat":        lat,
                "gps_lon":        lon,
                "gps_accuracy_m": accuracy,
                "gps_speed_mps":  speed_mps,
                "timestamp_ms":   timestamp_ms,
                "heading":        None,
                "gt_yaw":         None,
                "gt_yaw_reliable": False,
                "vio_qx":         vio_qx,
                "vio_qy":         vio_qy,
                "vio_qz":         vio_qz,
                "vio_qw":         vio_qw,
                "vio_tx":         vio_tx,
                "vio_ty":         vio_ty,
                "K":              K.astype(np.float32),
                "distCoeffs":     distCoeffs.astype(np.float32),
                "K_hw":           (720, 1280),
            })

    if verbose:
        accs = [e["gps_accuracy_m"] for e in entries]
        print(f"ZED sequence loaded: {len(entries)} valid frames from '{seq_path.name}'.")
        if accs:
            print(f"  GPS accuracy — mean: {np.mean(accs):.1f} m  "
                  f"median: {np.median(accs):.1f} m  "
                  f"min: {np.min(accs):.1f} m  max: {np.max(accs):.1f} m")
    # Enrich with ground truth — prefer gt_manual.csv (manual annotation),
    # fall back to GT.txt projection.
    manual_csv = seq_path / "gt_manual.csv"
    if manual_csv.exists():
        manual_gt = {}
        with open(manual_csv, newline="") as _f:
            for _row in _csv.DictReader(_f):
                manual_gt[int(_row["frame_id"])] = (
                    float(_row["gt_lat"]), float(_row["gt_lon"]))
        for entry in entries:
            if entry["frame_id"] in manual_gt:
                entry["gt_lat"], entry["gt_lon"] = manual_gt[entry["frame_id"]]
            else:
                entry["gt_lat"] = entry["latitude"]
                entry["gt_lon"] = entry["longitude"]
        if verbose:
            print(f"  gt_manual.csv loaded — {len(manual_gt)} manually annotated GT positions.")
    else:
        gt = interpolate_gt_zed(seq_path, [e["latitude"] for e in entries],
                                           [e["longitude"] for e in entries])
        for entry, (gt_lat, gt_lon) in zip(entries, gt):
            entry["gt_lat"] = gt_lat
            entry["gt_lon"] = gt_lon
        if verbose and gt[0] != (entries[0]["latitude"], entries[0]["longitude"]):
            print(f"  GT.txt loaded — using {len(entries)} interpolated ground-truth positions.")

    _attach_gt_yaw(entries)
    return entries


def interpolate_gt_zed(
    seq_path: Path,
    lats: list[float],
    lons: list[float],
) -> list[tuple[float, float]]:
    """Project GPS positions onto the GT.txt polyline for each ZED frame.

    Loads GT.txt (sparse hand-annotated waypoints), densifies the polyline,
    and snaps each (lat, lon) to the nearest point on that polyline.
    Falls back to the original GPS when GT.txt is missing or has < 2 points.

    Returns a list of (gt_lat, gt_lon) tuples, one per input position.
    """
    import csv as _csv, math as _math
    from scipy.spatial import cKDTree
    from pyproj import Proj

    seq_path  = Path(seq_path)
    fallback  = list(zip(lats, lons))

    # Resolve GT.txt: prefer per-sequence file, fall back to root-level multi-seq file
    gt_path_local  = seq_path / "GT.txt"
    gt_path_root   = seq_path.parent / "GT.txt"
    if gt_path_local.exists():
        gt_path   = gt_path_local
        seq_filter = None          # single-seq file: use all rows
    elif gt_path_root.exists():
        gt_path   = gt_path_root
        seq_filter = seq_path.name # multi-seq file: filter to this sequence
    else:
        return fallback

    if not lats:
        return fallback

    # Parse GT.txt — in multi-seq files, named rows mark the start of each
    # sequence's section; subsequent unnamed rows belong to that section.
    waypoints: list[tuple[float, float]] = []
    collecting = (seq_filter is None)  # immediately collect in single-seq mode
    with open(gt_path, newline="", encoding="utf-8-sig") as f:
        for row in _csv.DictReader(f, delimiter="\t"):
            name = (row.get("name") or "").strip()
            if seq_filter is not None:
                if name == seq_filter:
                    collecting = True
                    # the named row itself is the first waypoint of the section
                elif name and name != seq_filter and collecting:
                    break          # reached next sequence section
            try:
                wlat = float(row["latitude"]); wlon = float(row["longitude"])
            except (ValueError, KeyError):
                continue
            if collecting and _math.isfinite(wlat) and _math.isfinite(wlon):
                waypoints.append((wlat, wlon))

    if len(waypoints) < 2:
        return fallback

    # UTM projection centred on the first GT waypoint
    ref_lon = waypoints[0][1]
    utm_zone = int((ref_lon + 180) / 6) + 1
    proj = Proj(proj="utm", zone=utm_zone, ellps="WGS84")

    gt_xy = np.array([proj(lon, lat) for lat, lon in waypoints])  # (N, 2) easting/northing

    # Densify to 4000 arc-length–equidistant points
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(gt_xy[:, 0]),
                                                      np.diff(gt_xy[:, 1])))])
    t = np.linspace(0.0, arc[-1], 4000)
    dense = np.column_stack([np.interp(t, arc, gt_xy[:, 0]),
                              np.interp(t, arc, gt_xy[:, 1])])

    tree = cKDTree(dense)
    result: list[tuple[float, float]] = []
    for lat, lon in zip(lats, lons):
        px, py = proj(lon, lat)
        _, idx = tree.query([px, py])
        gt_lon_f, gt_lat_f = proj(dense[idx, 0], dense[idx, 1], inverse=True)
        result.append((float(gt_lat_f), float(gt_lon_f)))
    return result


class AdaptiveThresholds:
    """Manages adaptive thresholds based on prediction context."""
    
    def __init__(
        self,
        segment_length: float,
        prior_noise: float = 0,
        radius_growth_rate: float = 0.6,   # multiplier added per consecutive failure
        radius_growth_cap: float = 10,    # max total multiplier above 1 (radius ≤ base*(1+cap))
        min_search_radius: float | None = None,  # override computed floor
    ):
        self.segment_length = segment_length
        self.prior_noise = prior_noise
        self.radius_growth_rate = radius_growth_rate
        self.radius_growth_cap  = radius_growth_cap

        # Base parameters (reasonable defaults)
        computed_min = 30 + prior_noise * 2
        self.min_search_radius = min_search_radius if min_search_radius is not None else computed_min
        self.max_search_radius = 100 + prior_noise
        if prior_noise > 0:
            self.base_search_radius = max(segment_length * 5, self.min_search_radius) 
        else:
            self.base_search_radius = min(segment_length * 5, self.min_search_radius)  
        self.search_radius = self.base_search_radius
        
        # State tracking
        self.consecutive_successes = 0
        self.consecutive_failures = 0
        self.recent_confidence_scores = []  # Last 5 confidence scores
        self.recent_jumps = []  # Last 5 jump distances
        self.is_in_street_segment = False

        # Online match-count calibration
        self.recent_match_counts = []   # reference_matches from successful frames
        self._online_min_matches = None
        self._online_exit_matches = None
        self._online_calibration_window = 20  # rolling window size
        self._online_calibration_warmup = 5   # minimum observations before first update
        
    def update_success(self, res: dict, jump: float):
        """Update thresholds after successful localization."""
        self.consecutive_successes += 1
        self.consecutive_failures = 0

        # Track confidence
        if 'confidence_score' in res:
            self.recent_confidence_scores.append(res['confidence_score'])
            if len(self.recent_confidence_scores) > 5:
                self.recent_confidence_scores.pop(0)

        # Track jump magnitude
        self.recent_jumps.append(jump)
        if len(self.recent_jumps) > 5:
            self.recent_jumps.pop(0)
    
    def update_failure(self):
        """Update thresholds after failed localization."""
        self.consecutive_failures += 1
        self.consecutive_successes = 0

    def get_search_radius(self, is_in_street: bool, mode: str) -> float:
        """
        Get search radius based on confidence and context.
        
        High confidence in street → tight radius
        Low confidence or intersection → wider radius
        """
        base = self.base_search_radius
        
        if mode == "gps_off":
            if is_in_street and self.consecutive_successes >= 3:
                # Confident street tracking: tighten radius
                multiplier = 0.8
            elif self.consecutive_failures > 0:
                # Failures: expand radius proportional to failure count, capped by cap
                multiplier = 1.0 + min(
                    self.consecutive_failures * self.radius_growth_rate,
                    self.radius_growth_cap,
                )
            else:
                # Normal exploration
                multiplier = 1.0

            radius = base * multiplier
            self.search_radius = np.clip(radius, self.min_search_radius, self.max_search_radius)
        
        else: # gps_on — no prior tracking, use full max radius
            self.search_radius = base

        return self.search_radius
    
    def get_expected_advanced(self, mode: str, prior_reliability: float) -> float:
        """
        Get expected advancement based on prior_reliability.

        reliability=1.0 → ×1 (normal step)
        reliability=0.5 → ×2
        reliability≈0   → ×10 (cap)

        Accumulating failures naturally lowers reliability → larger advance.
        """
        if mode == "gps_off":
            # prior_reliability already encodes failure streak + confidence,
            # so one formula handles both cases: more failures → lower reliability → larger advance
            prior_reliability = max(prior_reliability, 0.1)
            multiplier = min(1.0 / prior_reliability, 10.0)
            return self.segment_length * multiplier

        else:  # gps_on
            return 0

    def get_jump_threshold(self, is_in_street: bool, mode: str) -> float:
        """
        Get jump threshold based on context.
        
        Street mode: stricter (expect smooth motion)
        Intersection mode: looser (allow turns)
        """
        # if is_in_street and mode == "gps_off" and self.consecutive_successes >= 2:
        #     # In street with good tracking: strict threshold
        #     # Allow ~2x the recent median jump
        #     if len(self.recent_jumps) >= 2:
        #         return float(np.median(self.recent_jumps[-3:])) * 2.5
        #     else:
        #         return self.segment_length * 2.0
        # else:
        #     # At intersection or uncertain: allow larger jumps
        #     return self.search_radius * 2.5
        return self.search_radius * 2.5
    
    def get_prior_reliability(self, mode: str) -> float:
        """
        Calculate prior reliability based on recent performance.
        
        Uses both success streak and prediction confidence.
        """

        if mode == "gps_off":
            # Base reliability on success streak
            if self.consecutive_failures > 0:
                streak_factor = max(0.0, 1.0 - self.consecutive_failures * 0.25)
            else:
                streak_factor = min(1.0, 0.5 + self.consecutive_successes * 0.15)
            
            # Adjust based on confidence scores
            if len(self.recent_confidence_scores) >= 2:
                avg_conf = np.mean(self.recent_confidence_scores)
                # Low confidence_score (good) → high reliability
                # High confidence_score (bad) → low reliability
                # confidence_score = rmse/inliers², so lower is better
                # Typical range: 0.01-0.5
                conf_factor = np.clip(1.0 - avg_conf * 2.0, 0.3, 1.0)
            else:
                conf_factor = 1.0
            
            return streak_factor * conf_factor
        
        else: # gps_on
            return 1.0
    
def filter_results(res: dict, threshold_dict: dict, verbose: bool = True):

    ok            = res['ok']
    pred_lat      = res.get("lat", float("nan"))
    pred_lon      = res.get("lon", float("nan"))
    error_d       = res.get("error_d", float("nan"))
    reason        = res.get("reason", "unknown")
    conf          = res.get("confidence_score", 0)
    inliers       = res.get("inliers", 0)
    rmse          = res.get("reproj_rmse_px", 0)
    ref_file      = res.get("reference_file", "?")
    ref_matches   = res.get("reference_matches", 0)
    total_matches = res.get("matches", 0)

    if verbose:
        print(f"  raw result : ok={ok}  error={error_d:.1f}m  "
              f"conf={conf:.3f}  inliers={inliers}  rmse={rmse:.2f}px")
        print(f"  prediction : ({pred_lat:.5f},{pred_lon:.5f})  jump={threshold_dict['jump']:.1f}m")
        print(f"  best_ref   : {Path(ref_file).name}  ref_matches={ref_matches}  total_matches={total_matches}")

    if not ok:
        return False, f"Engine rejected: {reason}"

    jump = threshold_dict['jump']
    if jump > threshold_dict['jump_threshold']:
        return False, f"Implausible jump ({jump:.1f}m > jump_threshold={threshold_dict['jump_threshold']:.1f}m)"

    # conf_score = rmse / inliers² — lower is better.
    # Data shows clean separation: good matches avg 0.030, false-locks all ≥ 0.099.
    max_conf = threshold_dict.get('max_conf', 0.12)
    if conf > max_conf:
        return False, f"Weak match (conf={conf:.3f} > {max_conf:.2f})"

    return True, f"Error_d={error_d:.1f}m"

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


# ---------------------------------------------------------------------------------------
# KALMAN FILTER  (2-D position, random-walk process model)
# ---------------------------------------------------------------------------------------

def kf_init(x_utm: float, y_utm: float, sigma_p0: float = 30.0) -> dict:
    """
    Initialise a 2-D Kalman Filter state at the given UTM position.

    State x = [easting, northing].
    Covariance P = sigma_p0^2 * I, expressing initial position uncertainty.

    Parameters
    ----------
    x_utm, y_utm : float
        Initial UTM easting / northing (metres).
    sigma_p0 : float
        1-sigma initial position uncertainty (metres).  Default 30 m.

    Returns
    -------
    dict with keys 'x' (np.ndarray [2]) and 'P' (np.ndarray [2, 2]).
    """
    return {
        "x": np.array([x_utm, y_utm], dtype=np.float64),
        "P": np.eye(2, dtype=np.float64) * sigma_p0 ** 2,
    }


def kf_predict(state: dict, sigma_q: float = 20.0) -> dict:
    """
    KF predict step using a random-walk process model (no explicit dt).

    The process noise Q = sigma_q^2 * I models the expected displacement
    between consecutive successful localisations.  A value of ~20 m covers
    typical inter-segment distances without being too tight.

    Parameters
    ----------
    state : dict
        Output of kf_init or kf_update.
    sigma_q : float
        Process noise std (metres).  Tune to ~expected displacement per step.

    Returns
    -------
    New state dict (predicted, before measurement).
    """
    Q = np.eye(2, dtype=np.float64) * sigma_q ** 2
    return {
        "x": state["x"].copy(),          # F = I for random walk
        "P": state["P"] + Q,
    }


def kf_predict_directed(state: dict, sigma_q: float, de: float, dn: float) -> dict:
    """
    KF predict with directional bias.
    Advances position by (de, dn) metres then adds isotropic random-walk noise.
    Equivalent to kf_predict when de=dn=0.
    """
    Q = np.eye(2, dtype=np.float64) * sigma_q ** 2
    return {
        "x": state["x"] + np.array([de, dn], dtype=np.float64),
        "P": state["P"] + Q,
    }


def kf_update(state: dict, z_utm: np.ndarray, sigma_r: float) -> dict:
    """
    KF update step given a 2-D UTM measurement.

    Parameters
    ----------
    state : dict
        Predicted state from kf_predict.
    z_utm : array-like [2]
        Measured [easting, northing] in metres.
    sigma_r : float
        1-sigma measurement noise (metres).  Derived from PnP quality via
        kf_pnp_sigma().

    Returns
    -------
    Updated state dict.
    """
    z = np.asarray(z_utm, dtype=np.float64)
    R = np.eye(2, dtype=np.float64) * sigma_r ** 2
    H = np.eye(2, dtype=np.float64)             # measurement directly observes position

    S = H @ state["P"] @ H.T + R               # innovation covariance
    K = state["P"] @ H.T @ np.linalg.inv(S)    # Kalman gain

    x_upd = state["x"] + K @ (z - H @ state["x"])
    P_upd = (np.eye(2, dtype=np.float64) - K @ H) @ state["P"]
    return {"x": x_upd, "P": P_upd}


def kf_pnp_sigma(res: dict, scale: float = 3.0,
                 sigma_min: float = 2.0, sigma_max: float = 50.0) -> float:
    """
    Map PnP result quality metrics to a 1-sigma position uncertainty (metres).

    Formula:  sigma = scale * rmse_px / sqrt(inliers)

    A high RMSE or few inliers → large sigma → the KF down-weights this
    measurement and relies more on the predicted (smoothed) position.

    Parameters
    ----------
    res : dict
        Localization result from engine.run().
    scale : float
        Tuning constant that relates pixel RMSE to metres.  Default 3.0.
    sigma_min, sigma_max : float
        Clipping bounds (metres).

    Returns
    -------
    float  (measurement noise std in metres)
    """
    rmse    = float(res.get("reproj_rmse_px", 20.0))
    inliers = max(int(res.get("inliers", 1)), 1)
    sigma   = scale * rmse / np.sqrt(inliers)
    return float(np.clip(sigma, sigma_min, sigma_max))

