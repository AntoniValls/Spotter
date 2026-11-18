#!/usr/bin/env python3
"""Real-time Spotter loop.

Live camera + phone GPS (gps_on):
    python apps/live.py --features data/<city>/features \
        --device 0 --hfov 90 --gps-url ws://<phone-ip>:8080/sensor/connect?type=android.sensor.location

GPS-free (start position needed, as offline GT frame 0):
    ... --mode gps_off --start 41.4036,2.1744 --device /dev/video2

Replay a recorded sequence through the same loop:
    ... --sequence data/<seq> --mode gps_on [--realtime]
"""
from __future__ import annotations

import argparse
import csv
import sys
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np


from spotter.io.frames import Frame, FrameSource, OpenCVFrameSource, open_sequence
from spotter.io.gps import FixedGPS, SensorServerGPS
from spotter.online.tracker import LiveTracker, intrinsics_from_hfov


class LatestFrame(FrameSource):
    """Grabs on a thread and always returns the newest frame (drops stale ones)."""

    def __init__(self, src: FrameSource):
        self.src, self._f, self._seen = src, None, -1
        self._cv, self._stop, self._eof = threading.Condition(), False, False
        threading.Thread(target=self._run, daemon=True, name="grab").start()

    def _run(self):
        while not self._stop:
            f = self.src.read()
            with self._cv:
                if f is None:
                    self._eof = True
                else:
                    self._f = f
                self._cv.notify_all()
            if f is None:
                return

    def read(self):
        with self._cv:
            self._cv.wait_for(lambda: self._eof or (self._f and self._f.index != self._seen))
            if self._f is None or self._f.index == self._seen:
                return None
            self._seen = self._f.index
            return self._f

    def close(self):
        self._stop = True
        self.src.close()


def overlay(img, r, fps, args, tr):
    h = img.shape[0]
    ok = r["success"]
    lines = [f"{args.mode}  {'OK' if ok else 'FAIL: ' + r['reason'][:60]}",
             f"lat/lon: {r['lat']:.6f}, {r['lon']:.6f}" if ok else "lat/lon: --",
             f"FPS {fps:4.1f}  frame {r['timings_ms'].get('total', 0):5.0f} ms "
             f"(engine {r['timings_ms'].get('engine', 0):.0f}, prep {r['timings_ms'].get('preprocess', 0):.0f})",
             f"ok {tr.n_success}/{tr.n_frames}  radius x{tr.radius_scale:.2f}"]
    for i, t in enumerate(lines):
        y = 24 + 24 * i
        cv2.putText(img, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 255, 0) if ok else (0, 120, 255), 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", required=True, help="folder with the GSV feature pickles")
    ap.add_argument("--mode", choices=["gps_on", "gps_off"], default="gps_on")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--device", help="V4L2 index, /dev/videoN, or stream URL")
    src.add_argument("--sequence", help="recorded sequence dir (data.csv + images)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--cam-fps", type=int, default=30)
    ap.add_argument("--calib", help="camera calibration JSON for a live camera (e.g. config/viture_luma_pro.json)")
    ap.add_argument("--hfov", type=float, default=None, help="approximate horizontal FOV in degrees if no --calib (live camera)")
    ap.add_argument("--gps-url", help="SensorServer WebSocket URL (live, gps_on)")
    ap.add_argument("--gps-fixed", help="lat,lon constant GPS (testing)")
    ap.add_argument("--start", help="lat,lon start position for gps_off (default: first GPS fix)")
    ap.add_argument("--realtime", action="store_true", help="sequence: replay at recorded speed")
    ap.add_argument("--num-frames", type=int)
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--log-csv", help="write per-frame results here")
    ap.add_argument("--radius", type=float, default=38.0)
    ap.add_argument("--no-kf", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    from spotter.online.engine import Spotter
    engine = Spotter(features_folder=args.features, building_restriction=False, use_netvlad=True,
                     detection_threhold=0.1, filter_threshold=0.1, force_cpu=args.cpu)
    engine.load_database()

    gps = None
    if args.sequence:
        source = open_sequence(args.sequence, realtime=args.realtime, num_frames=args.num_frames)
        K, dist, hw = source.K, source.dist, source.K_hw
    else:
        if args.calib is None and args.hfov is None:
            sys.exit("a live camera needs --calib <json> (preferred) or an approximate --hfov")
        dev = int(args.device) if args.device.isdigit() else args.device
        cam = OpenCVFrameSource(dev, args.width, args.height, args.cam_fps)
        source = LatestFrame(cam)
        if args.calib:
            from spotter.geometry import load_camera_calibration_json
            K, dist, hw = load_camera_calibration_json(args.calib)
            if (cam.height, cam.width) != hw:
                sys.exit(f"camera delivers {cam.width}x{cam.height} but the calibration is for {hw[1]}x{hw[0]}; "
                         f"pass --width/--height to match")
            print(f"Camera {cam.width}x{cam.height}, calibrated K fx={K[0,0]:.1f}")
        else:
            hw = (cam.height, cam.width)
            K, dist = intrinsics_from_hfov(cam.width, cam.height, args.hfov)
            print(f"Camera {cam.width}x{cam.height}, K fx={K[0,0]:.1f} (approx, from hfov={args.hfov}°)")
        if args.gps_url:
            gps = SensorServerGPS(args.gps_url)
        elif args.gps_fixed:
            gps = FixedGPS(*map(float, args.gps_fixed.split(",")))
        elif args.mode == "gps_on" or not args.start:
            sys.exit("live run needs --gps-url or --gps-fixed (gps_off also accepts --start only)")
        if gps:
            gps.start()

    start = tuple(map(float, args.start.split(","))) if args.start else None
    tracker = LiveTracker(engine, K, dist, hw, mode=args.mode, search_radius_m=args.radius,
                          use_kf=not args.no_kf, start_latlon=start)

    writer = fh = None
    if args.log_csv:
        fh = open(args.log_csv, "w", newline="")
        writer = csv.writer(fh)
        writer.writerow(["frame", "ts_ms", "success", "lat", "lon", "raw_lat", "raw_lon",
                         "reason", "total_ms", "engine_ms"])

    print("Running - press q in the window (or Ctrl-C) to stop.")
    times = deque(maxlen=30)
    try:
        for fr in source:
            t0 = time.perf_counter()
            fix = fr.gps if fr.gps is not None else (gps.latest() if gps else None)
            r = tracker.step(fr.image_bgr, fr.ts_ms, fix, name=fr.name or "live")
            times.append(time.perf_counter() - t0)
            fps = len(times) / sum(times)
            if writer:
                writer.writerow([fr.index, f"{fr.ts_ms:.0f}", int(r["success"]), r["lat"], r["lon"],
                                 r.get("raw_lat"), r.get("raw_lon"), r["reason"],
                                 f"{r['timings_ms'].get('total', 0):.1f}",
                                 f"{r['timings_ms'].get('engine', 0):.1f}"])
            if not args.no_display:
                cv2.imshow("Spotter", overlay(fr.image_bgr.copy(), r, fps, args, tracker))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            elif fr.index % 30 == 0:
                print(f"[{fr.index}] {fps:.1f} FPS  ok={tracker.n_success}/{tracker.n_frames}  "
                      f"{r['lat']}, {r['lon']}  {r['reason']}")
    except KeyboardInterrupt:
        pass
    finally:
        source.close()
        if gps:
            gps.close()
        if fh:
            fh.close()
        if not args.no_display:
            cv2.destroyAllWindows()
    print(f"Done: {tracker.n_success}/{tracker.n_frames} localized"
          + (f", mean {len(times)/sum(times):.1f} FPS (last 30)" if times else ""))


if __name__ == "__main__":
    main()
