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
import os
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
from spotter.params import DEFAULT_PATH, Params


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


def build_parser():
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
                    help="headless only: print a detailed report (matching, proposed, corrected position) every N frames")
    ap.add_argument("--match-every", type=int, default=0,
                    help="every N frames save the query | best-GSV-reference matching image to tmp/matching/")
    ap.add_argument("--report-png", default=None,
                    help="headless runs write a report plot (trajectory on OSM + FPS and success statistics) at the end; "
                         "default tmp/run_<recording>_<date>.png")
    ap.add_argument("--no-display", action="store_true",
                    help="headless: no UI window, text report every --report-every frames (e.g. over ssh)")
    ap.add_argument("--log-csv", help="write per-frame results here")
    ap.add_argument("--config", default=str(DEFAULT_PATH),
                    help="parameter file (spotter/params.py lists them all); edited and saved from the dev UI too")
    ap.add_argument("--radius", type=float, default=None, help="override search_radius_m of the config file")
    ap.add_argument("--prefilter-k", type=int, default=None, help="override prefilter_k of the config file")
    ap.add_argument("--vio", help="VIO poses CSV (vio/vio_replay) used as the motion model instead of the "
                                  "random walk, gps_off only")
    ap.add_argument("--vio-sigma", type=float, default=None, help="override vio_sigma_m of the config file")
    ap.add_argument("--spatial-filter", choices=["euclidean", "graph"], default=None,
                    help="override spatial_filter of the config file")
    ap.add_argument("--no-kf", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    return ap


def run_tracker(args, chan=None, values=None):
    """Load the database, open the source and run the tracker until the source ends or `chan.stop` is set.

    chan=None: headless (text report). With a Channel (UI mode) this runs in its own process and publishes
    every frame to the window process, so that the tracker never competes with the UI for the GIL.
    """
    from spotter.devui.ipc import Publisher
    pub = Publisher(chan) if chan is not None else None
    try:
        _run_tracker(args, pub, values)
    except SystemExit as e:                      # argument/setup errors: show them in the window too
        if pub:
            pub.error(str(e.code))
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        if pub:
            pub.error(f"{type(e).__name__}: {e}")


def _run_tracker(args, pub, values):
    from spotter.params import Params
    P = Params(values)
    if pub:
        pub.status("loading the database ...")
    from spotter.online.engine import Spotter
    engine = Spotter(features_folder=args.features, building_restriction=False, use_netvlad=True,
                     detection_threhold=P.detection_threshold, filter_threshold=P.filter_threshold, force_cpu=args.cpu)
    road_graph = P.spatial_filter == "graph" and args.mode == "gps_off"
    engine.load_database(neighbour_radius_m=P.neighbour_radius_m, neighbour_max_heading_deg=P.neighbour_max_heading_deg,
                         gsv_graph_radius_m=P.gsv_graph_radius_m, osm_area=int(P.osm_area), build_graph=road_graph)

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
    tracker = LiveTracker(engine, K, dist, hw, P, mode=args.mode, use_kf=not args.no_kf,
                          use_road_graph=road_graph, start_latlon=start, vio=vio)

    writer = fh = None
    if args.log_csv:
        fh = open(args.log_csv, "w", newline="")
        writer = csv.writer(fh)
        writer.writerow(["frame", "ts_ms", "success", "lat", "lon", "raw_lat", "raw_lon",
                         "reason", "total_ms", "engine_ms"])

    total_frames = source.total() if args.sequence else None     # None: a live camera cannot restart
    if pub:
        pub.caps({"restart": total_frames is not None, "total": total_frames})
        pub.status("running")
    times = deque(maxlen=30)
    records = []                                 # headless: one light record per frame, for the end-of-run report plot
    t_loop = [None]

    def loop():
        steps = 0                                # frames still owed to "step" presses while paused
        eof = False
        while True:
            if pub is not None:
                if pub.stop.is_set():
                    break
                for c in pub.commands():
                    if isinstance(c, tuple) and c[0] == "params":       # live change from the config panels
                        P.update(c[1])
                        tracker.apply_params()
                    elif c == "step" and pub.paused.is_set():
                        steps += 1
                    elif c == "restart" and total_frames is not None:
                        source.reset()
                        tracker.reset()
                        tracker.recalibrate_if_needed()                  # percentile_exit may have changed
                        times.clear()
                        eof = False
                        pub.restart()
                        steps += 1 if pub.paused.is_set() else 0   # paused: show the first frame
                if eof or (pub.paused.is_set() and steps == 0):
                    time.sleep(0.03)
                    continue
                if pub.paused.is_set():
                    steps -= 1
            fr = source.read()
            if t_loop[0] is None:
                t_loop[0] = time.perf_counter()
            if fr is None:                       # end of the recording / camera failure
                if pub is None:
                    break
                eof = True
                pub.finished()
                continue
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
            if pub is None:
                records.append({"index": fr.index, "ts_ms": fr.ts_ms, "success": bool(r["success"]), "lat": r["lat"],
                                "lon": r["lon"], "raw_lat": r.get("raw_lat"), "raw_lon": r.get("raw_lon"),
                                "reason": r["reason"], "inliers": r.get("inliers"), "reproj_rmse_px": r.get("reproj_rmse_px"),
                                "jump_m": r.get("jump_m"), "total_ms": r["timings_ms"].get("total", 0.0),
                                "engine_ms": r["timings_ms"].get("engine", 0.0)})
            if pub is not None:
                from spotter.devui.state import Snapshot
                h, w = fr.image_bgr.shape[:2]
                prev = cv2.resize(fr.image_bgr, (960, round(960 * h / w)), interpolation=cv2.INTER_AREA) if w > 960 \
                    else fr.image_bgr
                r_ui = {k: v for k, v in r.items() if k != "match_dbg"}      # the window does not need the matches
                pub.publish(Snapshot(fr.index, fr.ts_ms, prev, r_ui, fps, tracker.n_success, tracker.n_frames,
                                     tracker.radius_scale))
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


    try:
        loop()
    except KeyboardInterrupt:
        pass
    finally:
        source.close()
        if gps:
            gps.close()
        if fh:
            fh.close()
    print(f"Done: {tracker.n_success}/{tracker.n_frames} localized"
          + (f", mean {len(times)/sum(times):.1f} FPS (last 30)" if times else ""))
    if pub:
        pub.finished()
    elif records:                                # headless: a plot to look at afterwards
        try:
            from datetime import datetime
            from spotter.devui.osm_map import db_latlon_from_features
            from spotter.online.report import save_run_report
            from spotter.paths import TMP
            name = Path(args.sequence).name if args.sequence else f"camera{args.device}"
            out = args.report_png or str(TMP / f"run_{name}_{datetime.now():%Y%m%d_%H%M%S}.png")
            info = [("database", Path(args.features).parent.name), ("mode", args.mode)]
            if args.mode == "gps_off":
                info.append(("spatial filter", P.spatial_filter if road_graph or P.spatial_filter == "euclidean" else "euclidean"))
            info.append(("search radius", f"{P.search_radius_m:g} m (x adaptive)"))
            if args.vio:
                info.append(("VIO", f"{Path(args.vio).name}, drift {P.vio_sigma_m:g} m/sqrt(m)"))
            if str(args.config) and Path(args.config).exists():
                info.append(("parameters", Path(args.config).name))
            path = save_run_report(records, Path(out), title=f"{name}  -  Spotter, {args.mode}",
                                   info=info, db_latlon=db_latlon_from_features(args.features), start=start,
                                   wall_s=(time.perf_counter() - t_loop[0]) if t_loop[0] else None)
            print(f"Report plot saved to {path}")
        except Exception as e:                   # never lose the run because of the plot
            import traceback
            traceback.print_exc()
            print(f"Could not write the report plot: {e}")


def load_params(args):
    """config file, then the command-line overrides."""
    params = Params.load(args.config)
    for flag, key in (("radius", "search_radius_m"), ("prefilter_k", "prefilter_k"),
                      ("vio_sigma", "vio_sigma_m"), ("spatial_filter", "spatial_filter")):
        if getattr(args, flag) is not None:
            params.set(key, getattr(args, flag))
    return params


def main():
    args = build_parser().parse_args()
    params = load_params(args)
    use_ui = not args.no_display
    if use_ui and not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
        print("No display found: running headless (text report).")
        use_ui = False
    if use_ui:
        try:
            import spotter.devui.app  # noqa: F401  (pulls in imgui-bundle)
        except ImportError as e:
            print(f"Dev UI not available ({e}); running headless. To get the window: pip install -r requirements-ui.txt")
            use_ui = False
    if not use_ui:
        print("Running - Ctrl-C to stop.")
        run_tracker(args, None, params.to_dict())
        return

    import multiprocessing as mp
    from spotter.devui.app import DevUI
    from spotter.devui.ipc import Channel
    from spotter.devui.osm_map import TrajectoryMap, db_latlon_from_features
    from spotter.devui.state import SharedState

    ctx = mp.get_context("spawn")                # a clean process: CUDA must not be inherited
    chan = Channel(ctx)
    proc = ctx.Process(target=run_tracker, args=(args, chan, params.to_dict()), name="tracker")
    proc.start()                                 # loads the database while the window and the map come up
    info = {"mode": args.mode, "database": Path(args.features).parent.name,
            "source": Path(args.sequence).name if args.sequence else str(args.device)}
    if args.vio:
        info["VIO"] = Path(args.vio).name
    shared = SharedState(info)
    shared.attach(chan)
    shared.params = params                       # the config panels edit this copy and send the changes
    tmap = TrajectoryMap(db_latlon_from_features(args.features))
    print("Running - F11 opens the dev UI, Esc quits.")
    try:
        DevUI(shared, tmap).run()
    except KeyboardInterrupt:
        pass
    chan.stop.set()
    proc.join(20)
    if proc.is_alive():
        proc.terminate()
    try:                                         # unlink the queue's semaphores (os._exit skips this)
        from multiprocessing import util
        util._run_finalizers()
    except Exception:
        pass
    # The system libGLX aborts ("corrupted size vs. prev_size") in its exit-time destructor after a window
    # was used, although everything above finished cleanly. Everything is saved and closed: skip it.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
