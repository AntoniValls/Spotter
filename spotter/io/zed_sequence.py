from pathlib import Path
import numpy as np
from spotter.paths import REPO_ROOT
from spotter.geometry import load_camera_intrinsics
from spotter.geo import latlon_to_utm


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
    _REPO_UTILS = REPO_ROOT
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
