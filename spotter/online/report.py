"""End-of-run report for headless runs: one PNG with the trajectory on OpenStreetMap tiles, run statistics and
two time series (frame time, success rate and inliers).

Used by apps/live.py when there is no window (--no-display, ssh). Needs matplotlib; draws without a display.
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def _metres(lat: np.ndarray, lon: np.ndarray, lat0: float, lon0: float) -> np.ndarray:
    return np.stack([(lon - lon0) * 111320.0 * np.cos(np.radians(lat0)), (lat - lat0) * 111320.0], axis=1)


def _rolling(x: np.ndarray, n: int) -> np.ndarray:
    n = max(1, min(n, len(x)))
    return np.convolve(x, np.ones(n) / n, mode="same")


def run_stats(records: List[dict], wall_s: Optional[float]) -> Dict[str, object]:
    """Numbers shown in the report (also handy to print)."""
    ok = np.array([bool(r["success"]) for r in records])
    total = np.array([r["total_ms"] for r in records], float)
    engine = np.array([r["engine_ms"] for r in records], float)
    ts = np.array([r["ts_ms"] for r in records], float) / 1000.0
    out: Dict[str, object] = {"frames": len(records), "localized": int(ok.sum())}
    out["success_rate"] = float(ok.mean()) if len(ok) else 0.0
    # frame times without the first frame (it only initialises) and the warm-up of the first few engine calls
    steady = total[3:] if len(total) > 6 else total
    out["frame_ms_median"] = float(np.median(steady)) if len(steady) else float("nan")
    out["frame_ms_p90"] = float(np.percentile(steady, 90)) if len(steady) else float("nan")
    out["frame_ms_max"] = float(steady.max()) if len(steady) else float("nan")
    out["engine_ms_median"] = float(np.median(engine[3:] if len(engine) > 6 else engine))
    out["fps_median"] = 1000.0 / out["frame_ms_median"] if out["frame_ms_median"] > 0 else float("nan")
    out["fps_mean_wall"] = len(records) / wall_s if wall_s else None
    out["wall_s"] = wall_s
    out["recording_s"] = float(ts.max() - ts.min()) if len(ts) else 0.0
    out["realtime_factor"] = (out["recording_s"] / wall_s) if wall_s else None
    reasons = Counter(re.sub(r"\s*\(.*", "", str(r["reason"])).strip() for r in records if not r["success"])
    out["rejected"] = reasons.most_common(3)
    inl = [r["inliers"] for r in records if r["success"] and r.get("inliers") is not None]
    rm = [r["reproj_rmse_px"] for r in records if r["success"] and r.get("reproj_rmse_px") is not None]
    out["inliers_median"] = float(np.median(inl)) if inl else None
    out["rmse_median_px"] = float(np.median(rm)) if rm else None
    lat = np.array([r["lat"] for r in records if r["success"]], float)
    lon = np.array([r["lon"] for r in records if r["success"]], float)
    if len(lat) > 1:
        xy = _metres(lat, lon, lat[0], lon[0])
        i = np.clip(np.searchsorted(ts[ok], np.arange(ts[ok][0], ts[ok][-1], 1.0)), 0, len(xy) - 1)   # 1 s samples: jitter-free length
        out["path_m"] = float(np.linalg.norm(np.diff(xy[i], axis=0), axis=1).sum()) if len(i) > 1 else 0.0
        out["net_m"] = float(np.linalg.norm(xy[-1] - xy[0]))
    jumps = [r["jump_m"] for r in records if r.get("jump_m") is not None and np.isfinite(r["jump_m"]) and r["success"]]
    out["jump_median_m"] = float(np.median(jumps)) if jumps else None
    return out


def save_run_report(records: List[dict], out_path: Path, *, title: str, info: Sequence[Tuple[str, str]],
                    db_latlon: np.ndarray, start: Optional[Tuple[float, float]] = None,
                    wall_s: Optional[float] = None) -> Path:
    """records: one dict per frame with ts_ms, success, lat, lon, raw_lat, raw_lon, reason, inliers, reproj_rmse_px,
    jump_m, total_ms, engine_ms. Returns the written path."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    from spotter.devui.osm_map import TrajectoryMap

    st = run_stats(records, wall_s)
    ok = np.array([bool(r["success"]) for r in records])
    ts = np.array([r["ts_ms"] for r in records], float) / 1000.0
    ts -= ts[0]
    x_end = ts[-1] if ts[-1] > ts[0] else ts[0] + 1.0          # a one-frame run has no time span

    # --- map: database viewpoints + the whole track decide the extent
    lat = np.array([r["lat"] if r["success"] else np.nan for r in records], float)
    lon = np.array([r["lon"] if r["success"] else np.nan for r in records], float)
    raw = np.array([[r["raw_lat"], r["raw_lon"]] for r in records if r.get("raw_lat") is not None], float).reshape(-1, 2)
    pts = [db_latlon, np.stack([lat[ok], lon[ok]], axis=1)]
    if len(raw):
        pts.append(raw)
    tmap = TrajectoryMap(np.vstack(pts), size=1000)
    base = tmap.base[:, :, ::-1]                                  # BGR -> RGB

    BG, PANEL, TEXT, DIM = "#050607", "#0b0f12", "#f2f2f2", "#a8a8a8"
    ACCENT, GOOD, WARN, BAD = "#26d9e6", "#4de89e", "#ffbd38", "#ff5c66"
    plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": PANEL, "savefig.facecolor": BG, "text.color": TEXT,
                         "axes.labelcolor": DIM, "xtick.color": DIM, "ytick.color": DIM, "axes.edgecolor": "#1b3a44",
                         "font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(17, 9.2), dpi=110)
    gs = GridSpec(3, 2, figure=fig, width_ratios=[1.15, 1.0], height_ratios=[1.25, 1.0, 1.0], hspace=0.38, wspace=0.08,
                  left=0.015, right=0.985, top=0.93, bottom=0.07)
    fig.suptitle(title, color=TEXT, fontsize=15, x=0.015, ha="left", fontweight="bold")

    ax = fig.add_subplot(gs[:, 0])
    ax.imshow(base)
    ax.set_xticks([]); ax.set_yticks([])
    if len(raw):
        r_px = np.array([tmap._px(a, b) for a, b in raw])
        ax.scatter(r_px[:, 0], r_px[:, 1], s=5, c=WARN, alpha=0.35, linewidths=0, label="raw PnP fixes")
    px = np.array([tmap._px(a, b) if np.isfinite(a) else (np.nan, np.nan) for a, b in zip(lat, lon)])
    ax.plot(px[:, 0], px[:, 1], color=GOOD, lw=2.4, label="filtered track")          # NaN gaps break the line at rejected frames
    first = np.flatnonzero(ok)
    if len(first):
        ax.scatter(*px[first[-1]], s=110, c=BAD, edgecolors="white", linewidths=1.5, zorder=5, label="end")
    s_px = tmap._px(*start) if start else (tuple(px[first[0]]) if len(first) else None)
    if s_px is not None:
        ax.scatter(*s_px, s=240, marker="*", c="#ffe600", edgecolors="black", linewidths=1.2, zorder=6, label="start")
    leg = ax.legend(loc="lower left", fontsize=9, facecolor=PANEL, edgecolor="#1b3a44", framealpha=0.92)
    for t in leg.get_texts():
        t.set_color(TEXT)
    ax.text(0.995, 0.005, "(c) OpenStreetMap contributors", transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color="#303030")

    # --- statistics
    at = fig.add_subplot(gs[0, 1]); at.axis("off")
    def f(v, spec, none="--"):
        return none if v is None else format(v, spec)
    rows = [("localized", f"{st['localized']} / {st['frames']}  ({100 * st['success_rate']:.1f} %)"),
            ("frame time", f"median {st['frame_ms_median']:.0f} ms   p90 {st['frame_ms_p90']:.0f} ms   max {st['frame_ms_max']:.0f} ms"),
            ("FPS", f"median {st['fps_median']:.1f}" + (f"   mean over the run {st['fps_mean_wall']:.1f}" if st['fps_mean_wall'] else "")),
            ("engine only", f"median {st['engine_ms_median']:.0f} ms"),
            ("recording", f"{st['recording_s']:.0f} s" + (f", processed in {st['wall_s']:.0f} s (x{st['realtime_factor']:.2f} real time)" if st['wall_s'] else "")),
            ("track", (f"{st['path_m']:.0f} m walked, {st['net_m']:.0f} m net" if 'path_m' in st else "--")),
            ("matching", f"median {f(st['inliers_median'], '.0f')} inliers, {f(st['rmse_median_px'], '.1f')} px rmse"),
            ("accepted jump", f"median {f(st['jump_median_m'], '.1f')} m from the prior")]
    if st["rejected"]:
        rows.append(("rejected", "; ".join(f"{n}: {k}" for k, n in st["rejected"])))
    rows += [(k, v) for k, v in info]
    y = 0.97
    for k, v in rows:
        at.text(0.0, y, k, transform=at.transAxes, fontsize=10.5, color=DIM, va="top")
        at.text(0.2, y, v, transform=at.transAxes, fontsize=10.5, color=TEXT, va="top")
        y -= 0.075

    # --- time series
    total = np.array([r["total_ms"] for r in records], float)
    engine = np.array([r["engine_ms"] for r in records], float)
    a1 = fig.add_subplot(gs[1, 1])
    a1.plot(ts, total, color=ACCENT, lw=0.8, alpha=0.5, label="frame")
    a1.plot(ts, _rolling(total, 15), color=ACCENT, lw=2.0, label="frame, 15-frame mean")
    a1.plot(ts, _rolling(engine, 15), color=WARN, lw=1.4, label="engine, 15-frame mean")
    a1.set_ylabel("ms per frame"); a1.set_xlim(ts[0], x_end); a1.set_ylim(0, max(float(np.percentile(total, 99)) * 1.15, 10))
    a1.grid(color="#16262c", lw=0.6)
    a1.set_title("frame time", color=TEXT, fontsize=11, loc="left")
    l1 = a1.legend(loc="upper right", fontsize=8, facecolor=PANEL, edgecolor="#1b3a44")
    for t in l1.get_texts():
        t.set_color(TEXT)

    a2 = fig.add_subplot(gs[2, 1])
    a2.fill_between(ts, 0, _rolling(ok.astype(float), 30) * 100, color=GOOD, alpha=0.35, linewidth=0)
    a2.plot(ts, _rolling(ok.astype(float), 30) * 100, color=GOOD, lw=1.8)
    a2.set_ylabel("localized, 30-frame mean (%)", color=GOOD); a2.set_ylim(0, 105); a2.set_xlim(ts[0], x_end)
    a2.set_xlabel("recording time (s)"); a2.grid(color="#16262c", lw=0.6)
    a2.set_title("localization success and inliers", color=TEXT, fontsize=11, loc="left")
    inl_t = [t for t, r in zip(ts, records) if r["success"] and r.get("inliers") is not None]
    inl_v = [r["inliers"] for r in records if r["success"] and r.get("inliers") is not None]
    if inl_v:
        a3 = a2.twinx()
        a3.scatter(inl_t, inl_v, s=4, c=WARN, alpha=0.5, linewidths=0)
        a3.set_ylabel("inliers", color=WARN); a3.tick_params(axis="y", colors=WARN)
        a3.set_ylim(0, max(inl_v) * 1.15)
        a3.set_facecolor("none")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
