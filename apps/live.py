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


class TrajectoryMap:
    """Top-down panel on OpenStreetMap tiles: database viewpoints (grey), raw PnP
    fixes (orange), filtered trajectory (green) and the current position (red)."""

    TILE_URL = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"

    def __init__(self, db_latlon, size=720, pad_frac=0.08, max_zoom=19):
        self.size = size
        lat_lo, lon_lo = db_latlon.min(0)
        lat_hi, lon_hi = db_latlon.max(0)
        # square extent in Web-Mercator world units (0..1), centred on the database
        x0, y1 = self._merc(lat_lo, lon_lo)
        x1, y0 = self._merc(lat_hi, lon_hi)
        span = max(x1 - x0, y1 - y0) * (1 + 2 * pad_frac)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        self.ox, self.oy, self.span = cx - span / 2, cy - span / 2, span
        z = max_zoom
        while span * 256 * 2 ** z > 1.5 * size and z > 1:      # ~1.5x oversampling is plenty
            z -= 1
        self.base = self._tiles(z)
        for lat, lon in db_latlon:
            cv2.circle(self.base, self._px(lat, lon), 3, (90, 90, 90), -1, cv2.LINE_AA)
        self.track, self.raw = [], []

    @staticmethod
    def _merc(lat, lon):
        x = (lon + 180.0) / 360.0
        y = (1 - np.log(np.tan(np.radians(lat)) + 1 / np.cos(np.radians(lat))) / np.pi) / 2
        return x, y

    def _px(self, lat, lon):
        x, y = self._merc(lat, lon)
        return (int((x - self.ox) / self.span * self.size), int((y - self.oy) / self.span * self.size))

    def _tiles(self, z):
        import requests
        from spotter.paths import TMP
        cache = TMP / "osm_tiles"
        cache.mkdir(parents=True, exist_ok=True)
        n = 2 ** z
        tx0, tx1 = int(self.ox * n), int((self.ox + self.span) * n)
        ty0, ty1 = int(self.oy * n), int((self.oy + self.span) * n)
        mosaic = np.full(((ty1 - ty0 + 1) * 256, (tx1 - tx0 + 1) * 256, 3), 40, np.uint8)
        ok = 0
        for tx in range(tx0, tx1 + 1):
            for ty in range(ty0, ty1 + 1):
                f = cache / f"{z}_{tx}_{ty}.png"
                try:
                    if not f.exists():
                        r = requests.get(self.TILE_URL.format(z=z, x=tx, y=ty), timeout=10,
                                         headers={"User-Agent": "spotter-research-viewer/0.1"})
                        r.raise_for_status()
                        f.write_bytes(r.content)
                    t = cv2.imread(str(f))
                    mosaic[(ty - ty0) * 256:(ty - ty0 + 1) * 256, (tx - tx0) * 256:(tx - tx0 + 1) * 256] = t
                    ok += 1
                except Exception as e:                       # offline / blocked: dark fallback tile
                    print(f"[map] tile {z}/{tx}/{ty} unavailable: {e}")
        print(f"[map] zoom {z}, {ok}/{(tx1 - tx0 + 1) * (ty1 - ty0 + 1)} OSM tiles")
        # crop mosaic to [ox, ox+span] x [oy, oy+span] and resize to the panel
        cx0, cy0 = int((self.ox * n - tx0) * 256), int((self.oy * n - ty0) * 256)
        side = int(self.span * n * 256)
        crop = mosaic[cy0:cy0 + side, cx0:cx0 + side]
        img = cv2.resize(crop, (self.size, self.size), interpolation=cv2.INTER_AREA)
        cv2.putText(img, "(c) OpenStreetMap contributors", (self.size - 215, self.size - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (40, 40, 40), 1, cv2.LINE_AA)
        return img

    def draw(self, r):
        if r.get("raw_lat") is not None:
            self.raw.append(self._px(r["raw_lat"], r["raw_lon"]))
        if r["success"]:
            self.track.append(self._px(r["lat"], r["lon"]))
        img = self.base.copy()
        for p in self.raw:
            cv2.circle(img, p, 3, (0, 140, 255), -1, cv2.LINE_AA)
        if len(self.track) > 1:
            cv2.polylines(img, [np.array(self.track, np.int32)], False, (0, 200, 0), 3, cv2.LINE_AA)
        if self.track:
            cv2.circle(img, self.track[-1], 8, (0, 0, 255), -1, cv2.LINE_AA)
            cv2.circle(img, self.track[-1], 8, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(img, "grey: GSV viewpoints  orange: raw PnP  green: filtered", (8, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1, cv2.LINE_AA)
        return img


def compose(frame, tmap, h=720):
    f = cv2.resize(frame, (int(frame.shape[1] * h / frame.shape[0]), h))
    return np.hstack([f, tmap])


def matching_image(frame_bgr, r, features_dir, n_frame, ts_ms):
    """Viture frame (left) | best GSV reference (right) with the LightGlue matches:
    green = PnP inliers, red = outliers. Proposed / corrected position written on top."""
    h, w = frame_bgr.shape[:2]
    s = 512 / max(h, w)
    q = cv2.resize(frame_bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    ref_pkl = r.get("reference_file")
    dbg = r.get("match_dbg")
    ref = None
    if ref_pkl and dbg is not None:
        stem = Path(str(ref_pkl)).stem.replace("features_", "")
        ref = cv2.imread(str(Path(features_dir).parent / "images" / (stem + ".jpg")))
    if ref is None:
        canvas = np.full((q.shape[0] + 90, q.shape[1], 3), 30, np.uint8)
        canvas[90:] = q
        cv2.putText(canvas, "no matching available: " + str(r["reason"])[:70], (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 120, 255), 1, cv2.LINE_AA)
        return canvas
    ref_h = 512
    rs = ref_h / ref.shape[0]
    ref = cv2.resize(ref, (round(ref.shape[1] * rs), ref_h), interpolation=cv2.INTER_AREA)
    H = max(q.shape[0], ref.shape[0])
    body = np.full((H, q.shape[1] + ref.shape[1], 3), 20, np.uint8)
    body[:q.shape[0], :q.shape[1]] = q
    body[:ref.shape[0], q.shape[1]:] = ref
    sel = [i for i, src in enumerate(dbg["debug_sources"]) if src == "best"]
    inl = dbg["debug_inlier_mask"]
    for i in sorted(sel, key=lambda i: inl[i]):                    # draw inliers last (on top)
        a = dbg["debug_q_xy"][i]
        b = dbg["debug_r_xy"][i]
        pa = (int(a[0]), int(a[1]))
        pb = (int(b[0] * rs) + q.shape[1], int(b[1] * rs))
        col = (0, 220, 0) if inl[i] else (60, 60, 255)
        cv2.line(body, pa, pb, col, 1, cv2.LINE_AA)
        cv2.circle(body, pa, 2, col, -1)
        cv2.circle(body, pb, 2, col, -1)
    f = lambda a, b: f"{a:.6f}, {b:.6f}" if a is not None else "--"
    lines = [f"frame {n_frame}  t={ts_ms / 1000:.1f}s   ref: {Path(str(ref_pkl)).stem.replace('features_image_', '')[:48]}",
             f"matches {r.get('matches')} (best ref {r.get('reference_matches')})  inliers {r.get('inliers')}  "
             f"rmse {r.get('reproj_rmse_px', float('nan')):.2f}px    shown: {len(sel)} ({int(inl[sel].sum())} inliers)",
             f"proposed : {f(r.get('prop_lat'), r.get('prop_lon'))}   jump {r.get('jump_m', float('nan')):.1f} m "
             f"(limit {r.get('jump_thr_m', float('nan')):.1f})",
             f"corrected: {f(r['lat'], r['lon'])}   [{r['reason'][:48]}]"]
    head = np.full((100, body.shape[1], 3), 30, np.uint8)
    for i, t in enumerate(lines):
        cv2.putText(head, t, (8, 20 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 220, 0) if r["success"] else (0, 160, 255), 1, cv2.LINE_AA)
    return np.vstack([head, body])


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
    ap.add_argument("--report-every", type=int, default=30,
                    help="no-display: print a detailed report (matching, proposed, corrected position) every N frames")
    ap.add_argument("--match-every", type=int, default=0,
                    help="every N frames save the query | best-GSV-reference matching image to tmp/matching/ "
                         "(and show it in a window unless --no-display)")
    ap.add_argument("--plot-traj", action="store_true",
                    help="show the live window with the camera frame and the trajectory on the OSM map (every frame)")
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--log-csv", help="write per-frame results here")
    ap.add_argument("--radius", type=float, default=38.0)
    ap.add_argument("--prefilter-k", type=int, default=None,
                    help="NetVLAD prefilter size (default: paper setting, 40 gps_off / 20 gps_on with the KF)")
    ap.add_argument("--vio", help="VIO poses CSV (vio/vio_replay) used as the motion model instead of the "
                                  "random walk, gps_off only")
    ap.add_argument("--vio-sigma", type=float, default=0.4,
                    help="VIO drift: position std grows as sigma*sqrt(distance walked), m/sqrt(m)")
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
    vio = None
    if args.vio:
        if args.mode != "gps_off" or args.no_kf:
            sys.exit("--vio needs --mode gps_off with the Kalman filter on")
        from spotter.io.vio import VioTrack
        vio = VioTrack(args.vio)
        print(f"VIO: {len(vio.t)} poses, {vio.t[0]:.1f}-{vio.t[-1]:.1f} s")
    tracker = LiveTracker(engine, K, dist, hw, mode=args.mode, search_radius_m=args.radius,
                          use_kf=not args.no_kf, start_latlon=start, vio=vio, vio_sigma_m=args.vio_sigma,
                          global_prefilter_k=args.prefilter_k)

    writer = fh = None
    if args.log_csv:
        fh = open(args.log_csv, "w", newline="")
        writer = csv.writer(fh)
        writer.writerow(["frame", "ts_ms", "success", "lat", "lon", "raw_lat", "raw_lon",
                         "reason", "total_ms", "engine_ms"])

    tmap = TrajectoryMap(engine._db_coords) if (args.plot_traj and not args.no_display) else None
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
            if args.match_every and fr.index % args.match_every == 0:
                from spotter.paths import TMP
                mimg = matching_image(fr.image_bgr, r, args.features, fr.index, fr.ts_ms)
                (TMP / "matching").mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(TMP / "matching" / f"frame_{fr.index:05d}.png"), mimg)
                if not args.no_display:
                    cv2.imshow("Matching", mimg)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
            if tmap is not None:
                cv2.imshow("Spotter", compose(overlay(fr.image_bgr.copy(), r, fps, args, tracker), tmap.draw(r)))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            elif fr.index % args.report_every == 0:
                f = lambda a, b: f"{a:.6f}, {b:.6f}" if a is not None else "--"
                print(f"[{fr.index}] t={fr.ts_ms / 1000:.1f}s  {fps:.1f} FPS  ok={tracker.n_success}/{tracker.n_frames}  "
                      f"radius x{tracker.radius_scale:.2f}\n"
                      f"    matching : ref={Path(str(r.get('reference_file', '--'))).name}  "
                      f"matches={r.get('matches', '--')} (ref {r.get('reference_matches', '--')})  "
                      f"inliers={r.get('inliers', '--')}  rmse={r.get('reproj_rmse_px', float('nan')):.2f}px\n"
                      f"    proposed : {f(r.get('prop_lat'), r.get('prop_lon'))}   "
                      f"(prior {f(*r.get('prior', (None, None)))}, jump {r.get('jump_m', float('nan')):.1f} m / thr {r.get('jump_thr_m', float('nan')):.1f} m)\n"
                      f"    corrected: {f(r['lat'], r['lon'])}   [{r['reason']}]"
                      + (f"\n    vio      : {'ACTIVE' if r.get('vio_active') else 'not active'}  "
                         f"yaw={r.get('vio_theta_deg') if r.get('vio_theta_deg') is None else round(r['vio_theta_deg'], 1)} deg  "
                         f"fixes={r.get('vio_fixes')}  rms={r.get('vio_rms_m') if r.get('vio_rms_m') is None else round(r['vio_rms_m'], 1)} m"
                         if vio is not None else ""))
    except KeyboardInterrupt:
        pass
    finally:
        source.close()
        if gps:
            gps.close()
        if fh:
            fh.close()
        cv2.destroyAllWindows()
    print(f"Done: {tracker.n_success}/{tracker.n_frames} localized"
          + (f", mean {len(times)/sum(times):.1f} FPS (last 30)" if times else ""))


if __name__ == "__main__":
    main()
