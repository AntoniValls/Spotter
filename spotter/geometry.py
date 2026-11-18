import json
from pathlib import Path
import configparser
import math
import numpy as np
from spotter.paths import ZED_CALIBRATION
from spotter.geo import latlon_to_utm, _get_transformer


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


def load_camera_intrinsics(section, cfg_path=str(ZED_CALIBRATION)):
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


def load_camera_calibration_json(path):
    """Load a pinhole + radtan calibration (config/viture_luma_pro.json).

    Returns (K [3x3 float32], distCoeffs [k1,k2,p1,p2] float32, (height, width)) - the same
    K / distCoeffs convention the engine expects, with (height, width) as the K_hw of the frame.
    """
    d = json.loads(Path(path).read_text())
    fx, fy, cx, cy = d["intrinsics"]
    w, h = d["resolution"]
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
    return K, np.array(d["distortion_coeffs"], dtype=np.float32), (int(h), int(w))
