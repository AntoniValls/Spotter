#!/usr/bin/env python3
"""Plot several live.py runs (--log-csv files) on OpenStreetMap tiles.

    python experiments/figures/plot_runs_osm.py --features data/gsv_images/mataro/features \
        --run "random walk=tmp/mataro_base.csv" --run "VIO=tmp/mataro_vio.csv" --start LAT,LON \
        --out tmp/mataro_compare.png

Lines: filtered output of each run (gaps where the frame was rejected are not bridged); dots: raw PnP fixes.
"""
import argparse
import re
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "apps"))
from live import TrajectoryMap   # noqa: E402  (OSM tile background + lat/lon -> pixel)

COLORS = [(40, 120, 255), (200, 120, 0), (60, 170, 60), (0, 200, 230)]   # BGR: orange, blue, green, yellow (VIO alone is magenta)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True, help="database features folder (viewpoints drawn in grey)")
    ap.add_argument("--run", action="append", required=True, help='"label=path/to/log.csv" (repeatable)')
    ap.add_argument("--start", help="lat,lon of the start (drawn as a star)")
    ap.add_argument("--vio", help="VIO poses CSV (vio/vio_replay): drawn on its own, aligned to the map")
    ap.add_argument("--vio-align", type=int, default=-1,
                    help="index (in --run order) of the run whose raw PnP fixes give the VIO yaw (default: last)")
    ap.add_argument("--out", default=str(REPO / "tmp" / "runs_osm.png"))
    ap.add_argument("--size", type=int, default=1000)
    args = ap.parse_args()

    db = np.array([[float(m.group(1)), float(m.group(2))]
                   for f in Path(args.features).glob("*.pkl") if (m := re.search(r"image_([\d.]+)_([\d.]+)_", f.name))])
    runs = []
    for spec in args.run:
        label, path = spec.split("=", 1)
        d = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding=None)
        ok = d["success"].astype(int) == 1
        runs.append((label, d, ok))
    tmap = TrajectoryMap(db, size=args.size)
    vio_pts, vio_info = None, ""
    if args.vio:
        from spotter.io.vio import VioTrack, fit_yaw
        assert args.start, "--vio needs --start (anchors the VIO start on the map)"
        lat0, lon0 = map(float, args.start.split(","))
        mx = 111320.0 * np.cos(np.radians(lat0))
        to_en = lambda la, lo: np.stack([(np.asarray(lo, float) - lon0) * mx, (np.asarray(la, float) - lat0) * 111320.0], -1)
        vio = VioTrack(args.vio)
        d = runs[args.vio_align][1]
        fin = np.isfinite(d["raw_lat"].astype(float))
        ts = d["ts_ms"].astype(float)[fin][::5]
        en = to_en(d["raw_lat"].astype(float)[fin][::5], d["raw_lon"].astype(float)[fin][::5])
        xy = [vio.at(t) for t in ts]
        keep = [i for i, v in enumerate(xy) if v is not None]
        v = np.stack([xy[i] for i in keep])
        theta, rms, base = fit_yaw(v, en[keep], np.ones(len(keep)), huber_m=10.0)   # robust, one constant yaw
        c, sn = np.cos(theta), np.sin(theta)
        v0 = vio.xy - vio.xy[0]                                                   # anchored at the start point
        e_n = np.stack([c * v0[:, 0] - sn * v0[:, 1], sn * v0[:, 0] + c * v0[:, 1]], -1)
        vio_pts = [tmap._px(lat0 + p[1] / 111320.0, lon0 + p[0] / mx) for p in e_n]
        plen = float(np.sum(np.linalg.norm(np.diff(vio.xy, axis=0), axis=1)))
        vio_info = f"VIO alone: {plen:.0f} m walked, yaw {np.degrees(theta):.0f} deg fitted to PnP (rms {rms:.0f} m)"
    img = tmap.base.copy()
    f = args.size / 1000
    dots = img.copy()                       # raw PnP fixes on a layer that is blended in, under the lines
    for i, (label, d, ok) in enumerate(runs):
        for a, b in zip(d["raw_lat"], d["raw_lon"]):
            if np.isfinite(float(a)):
                cv2.circle(dots, tmap._px(float(a), float(b)), 2, COLORS[i % len(COLORS)], -1, cv2.LINE_AA)
    img = cv2.addWeighted(dots, 0.4, img, 0.6, 0)
    if vio_pts:
        cv2.polylines(img, [np.array(vio_pts, np.int32)], False, (200, 0, 200), max(3, int(4 * f)), cv2.LINE_AA)
        cv2.circle(img, vio_pts[-1], 9, (200, 0, 200), -1, cv2.LINE_AA)
        cv2.circle(img, vio_pts[-1], 9, (255, 255, 255), 2, cv2.LINE_AA)
    for i, (label, d, ok) in enumerate(runs):
        col = COLORS[i % len(COLORS)]
        lat, lon = d["lat"].astype(float), d["lon"].astype(float)
        pts = [tmap._px(a, b) if o else None for a, b, o in zip(lat, lon, ok)]
        for p, q in zip(pts[:-1], pts[1:]):
            if p is not None and q is not None:
                cv2.line(img, p, q, col, max(2, int(3 * f)), cv2.LINE_AA)
        last = next((p for p in reversed(pts) if p is not None), None)
        if last:
            cv2.circle(img, last, 9, col, -1, cv2.LINE_AA)
            cv2.circle(img, last, 9, (255, 255, 255), 2, cv2.LINE_AA)
    if args.start:
        s = tmap._px(*map(float, args.start.split(",")))
        cv2.drawMarker(img, s, (0, 0, 0), cv2.MARKER_STAR, 26, 3, cv2.LINE_AA)
        cv2.drawMarker(img, s, (0, 255, 255), cv2.MARKER_STAR, 22, 2, cv2.LINE_AA)
    y = 24
    cv2.rectangle(img, (6, 6), (460 if vio_pts else 330, 30 + 24 * (len(runs) + (1 if vio_pts else 0)) + 24), (255, 255, 255), -1)
    for i, (label, d, ok) in enumerate(runs):
        cv2.circle(img, (20, y + 2), 7, COLORS[i % len(COLORS)], -1)
        cv2.putText(img, f"{label}: {ok.sum()}/{len(ok)} frames localized", (34, y + 7),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1, cv2.LINE_AA)
        y += 24
    if vio_pts:
        cv2.circle(img, (20, y + 2), 7, (200, 0, 200), -1)
        cv2.putText(img, vio_info, (34, y + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1, cv2.LINE_AA)
        y += 24
    cv2.putText(img, "star = start   dots = raw PnP fixes   line = filtered", (14, y + 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (60, 60, 60), 1, cv2.LINE_AA)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.out, img)
    print("saved", args.out)


if __name__ == "__main__":
    main()
