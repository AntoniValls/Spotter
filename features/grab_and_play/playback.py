#!/usr/bin/env python3
"""
Offline ZED Fusion API replay from a captured sequence.

Reads the SVO recording + GPS timestamps from data.csv, runs the ZED Fusion
pipeline frame-by-frame, and writes fused geo-poses to fused_poses.csv.

Requires the sequence to have been captured with:
    python capture.py --svo ...

Usage:
    python playback.py <sequence_dir>
    python playback.py <sequence_dir> --out my_results.csv
"""

import argparse
import csv
import sys
from pathlib import Path

import pyzed.sl as sl


def _load_gps_fixes(csv_path: Path) -> list[dict]:
    """Return list of GPS rows that have valid coordinates, keyed by gps_host_time_ms."""
    fixes = []
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            if row["gps_lat"] and row["gps_lon"] and row["gps_host_time_ms"]:
                fixes.append({
                    "gps_ms": float(row["gps_host_time_ms"]),
                    "lat":    float(row["gps_lat"]),
                    "lon":    float(row["gps_lon"]),
                    "acc":    float(row["gps_accuracy_m"]) if row["gps_accuracy_m"] else 5.0,
                })
    return fixes


def _load_frame_host_times(csv_path: Path) -> dict[int, float]:
    """Map frame_id → host_timestamp_ms (wall-clock when that frame was grabbed)."""
    result = {}
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            if row["host_timestamp_ms"]:
                result[int(row["frame_id"])] = float(row["host_timestamp_ms"])
    return result


def _nearest_fix(fixes: list[dict], host_ms: float) -> dict | None:
    if not fixes:
        return None
    return min(fixes, key=lambda g: abs(g["gps_ms"] - host_ms))


def _make_gnss_data(lat: float, lon: float, acc_m: float) -> sl.GNSSData:
    g = sl.GNSSData()
    g.set_coordinates(lat, lon, 0.0, True)
    std = max(acc_m / 2.0, 0.1)
    g.latitude_std  = std * 1e-5
    g.longitude_std = std * 1e-5
    g.altitude_std  = std
    var = std ** 2
    g.position_covariances = [var, 0, 0, 0, var, 0, 0, 0, var]
    g.gnss_mode   = sl.GNSS_MODE.FIX_3D.value
    g.gnss_status = sl.GNSS_STATUS.SINGLE.value
    return g


OUT_FIELDS = [
    "frame_id", "zed_timestamp_ns", "host_timestamp_ms",
    # raw GPS fix that was ingested for this frame (nearest by wall-clock)
    "gps_lat", "gps_lon", "gps_accuracy_m",
    # ZED Fusion output
    "fused_lat", "fused_lon", "fused_alt",
    "gnss_fusion_status", "calib_std_yaw_deg",
    # camera VIO pose in world frame (RIGHT_HANDED_Z_UP_X_FWD, metres)
    "vio_tx", "vio_ty", "vio_tz",
    "vio_qx", "vio_qy", "vio_qz", "vio_qw",
]


def run(args):
    seq_dir  = Path(args.seq_dir)
    svo_path = seq_dir / "record.svo2"
    csv_path = seq_dir / "data.csv"
    out_path = Path(args.out) if args.out else seq_dir / "fused_poses.csv"

    if not svo_path.exists():
        sys.exit(
            f"[ERROR] SVO not found: {svo_path}\n"
            f"        Re-capture with:  python capture.py --svo"
        )
    if not csv_path.exists():
        sys.exit(f"[ERROR] data.csv not found: {csv_path}")

    gps_fixes      = _load_gps_fixes(csv_path)
    frame_host_ms  = _load_frame_host_times(csv_path)
    print(f"[INFO] {len(gps_fixes)} GPS fixes, {len(frame_host_ms)} frames in CSV")

    # ── ZED camera from SVO ───────────────────────────────────────────────────
    cam = sl.Camera()
    ip  = sl.InitParameters()
    ip.set_from_svo_file(str(svo_path))
    ip.svo_real_time_mode = False          # process every frame, no wall-clock throttle
    ip.coordinate_system  = sl.COORDINATE_SYSTEM.RIGHT_HANDED_Z_UP_X_FWD
    ip.coordinate_units   = sl.UNIT.METER
    ip.sdk_verbose        = 1
    if cam.open(ip) != sl.ERROR_CODE.SUCCESS:
        sys.exit("[ZED] could not open SVO file")
    if cam.enable_positional_tracking(sl.PositionalTrackingParameters()) != sl.ERROR_CODE.SUCCESS:
        sys.exit("[ZED] positional tracking failed")

    # ── Fusion ────────────────────────────────────────────────────────────────
    fusion = sl.Fusion()
    fip = sl.InitFusionParameters()
    fip.coordinate_units = sl.UNIT.METER
    if fusion.init(fip) != sl.FUSION_ERROR_CODE.SUCCESS:
        sys.exit("[Fusion] init failed")

    comm = sl.CommunicationParameters()
    cam.start_publishing(comm)

    uuid = sl.CameraIdentifier(cam.get_camera_information().serial_number)
    fusion.subscribe(uuid, comm, sl.Transform())

    ptfp     = sl.PositionalTrackingFusionParameters()
    ptfp.enable_GNSS_fusion = True
    gnss_cal = sl.GNSSCalibrationParameters()
    gnss_cal.target_yaw_uncertainty              = 0.5
    gnss_cal.enable_translation_uncertainty_target = True
    gnss_cal.enable_reinitialization             = True
    gnss_cal.gnss_vio_reinit_threshold           = 5
    ptfp.gnss_calibration_parameters = gnss_cal
    fusion.enable_positionnal_tracking(ptfp)

    # ── replay loop ───────────────────────────────────────────────────────────
    rt           = sl.RuntimeParameters()
    fused_pose   = sl.Pose()
    geo_pose     = sl.GeoPose()
    frame        = 0
    last_gps_ms  = None

    print(f"[INFO] replaying → {out_path}\n")

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUT_FIELDS)
        writer.writeheader()

        n_frames = cam.get_svo_number_of_frames()
        while True:
            err = cam.grab(rt)
            if err != sl.ERROR_CODE.SUCCESS:
                if cam.get_svo_position() >= n_frames - 1:
                    print(f"\n[INFO] end of SVO — {frame} frames processed")
                    break
                continue

            ts_ns   = cam.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds()
            host_ms = frame_host_ms.get(frame)

            # ingest GPS only when a new fix is available for this frame's time
            fix = _nearest_fix(gps_fixes, host_ms) if host_ms else None
            if fix and fix["gps_ms"] != last_gps_ms:
                fusion.ingest_gnss_data(_make_gnss_data(fix["lat"], fix["lon"], fix["acc"]))
                last_gps_ms = fix["gps_ms"]

            fused_lat = fused_lon = fused_alt = None
            gnss_status = calib_std = None
            tx = ty = tz = qx = qy = qz = qw = None

            if fusion.process() == sl.FUSION_ERROR_CODE.SUCCESS:
                fusion.get_position(fused_pose)
                t = fused_pose.get_translation().get()
                q = fused_pose.get_orientation().get()
                tx, ty, tz = float(t[0]), float(t[1]), float(t[2])
                qx, qy, qz, qw = float(q[0]), float(q[1]), float(q[2]), float(q[3])

                status      = fusion.get_geo_pose(geo_pose)
                gnss_status = getattr(status, "name", str(status))
                calib_std   = fusion.get_current_gnss_calibration_std()[1]

                if status == sl.GNSS_FUSION_STATUS.OK:
                    fused_lat = geo_pose.latlng_coordinates.get_latitude(False)
                    fused_lon = geo_pose.latlng_coordinates.get_longitude(False)
                    fused_alt = geo_pose.latlng_coordinates.get_altitude()

            writer.writerow({
                "frame_id":          frame,
                "zed_timestamp_ns":  ts_ns,
                "host_timestamp_ms": host_ms,
                "gps_lat":           fix["lat"] if fix else None,
                "gps_lon":           fix["lon"] if fix else None,
                "gps_accuracy_m":    fix["acc"] if fix else None,
                "fused_lat":         fused_lat,
                "fused_lon":         fused_lon,
                "fused_alt":         fused_alt,
                "gnss_fusion_status": gnss_status,
                "calib_std_yaw_deg": calib_std,
                "vio_tx": tx, "vio_ty": ty, "vio_tz": tz,
                "vio_qx": qx, "vio_qy": qy, "vio_qz": qz, "vio_qw": qw,
            })
            f.flush()
            frame += 1

            if frame % 30 == 0:
                lat_s = f"{fused_lat:.5f}" if fused_lat else "—"
                lon_s = f"{fused_lon:.5f}" if fused_lon else "—"
                std_s = f"{calib_std:.2f}°" if calib_std else "—"
                print(f"  [{frame:5d}]  {gnss_status or 'no_fusion':<14}  "
                      f"fused=({lat_s}, {lon_s})  calib_std={std_s}")

    cam.close()
    print(f"[INFO] results saved → {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Offline ZED Fusion API replay")
    ap.add_argument("seq_dir", help="Sequence directory (must contain record.svo2 and data.csv)")
    ap.add_argument("--out", default=None, help="Output CSV (default: <seq_dir>/fused_poses.csv)")
    run(ap.parse_args())
