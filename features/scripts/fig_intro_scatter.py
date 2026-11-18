#!/usr/bin/env python3
"""
fig_intro_scatter.py — Introduction-page scatter: APE vs FPS across all
evaluated methods, colored by model typology.

Usage
-----
  python fig_intro_scatter.py
  python fig_intro_scatter.py --out_dir ../paper_figs
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator

FIG_DPI = 300
plt.rcParams.update({
    "font.family":     "DejaVu Sans",
    "font.size":       12,
    "axes.labelsize":  15,
    "legend.fontsize": 13,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
})

# ── Categorical palette — hues spread around the wheel for max contrast ──────
CAT_COLOR = {
    "Ours":             "#2a78d6",   # blue
    "Sensor-based":     "#eda100",   # yellow/gold
    "VO/SLAM":          "#e34948",   # red
    "Map-based":        "#008300",   # green
    "Retrieval-based":  "#4a3aa7",   # violet
}
CAT_ORDER = list(CAT_COLOR.keys())

# ── Data: (display label, APE [m], FPS, typology, label offset (dx, dy) in
#          points, horizontal alignment) — only the GPS+ variant is kept for
#          any method that has a GPS+/GPS- (or plain/GPS+) pair ─────────────
DATA = [
    ("Spotter (ours)",    8.13,  45.5, "Ours",             ( 0, -18), "center"),
    ("ZED",               15.90,   5.0, "Sensor-based",     ( 10,   6), "left"),
    ("TartanVO",          38.97,  28.1, "VO/SLAM",          ( 10,   4), "left"),
    ("DPVO",               9.78,  43.8, "VO/SLAM",          ( 10, -10), "left"),
    ("MASt3R-SLAM",       30.75,   0.8, "VO/SLAM",          ( 10,   4), "left"),
    ("OrienterNet",       10.00,  13.0, "Map-based",        ( 10,   4), "left"),
    ("OSMLoc",             6.89,  12.7, "Map-based",        (-10, -11), "right"),
    ("AnyLoc",            11.71,   2.0, "Retrieval-based",  ( 10,  -9), "left"),
]

OURS_CATEGORY = "Ours"


def make_figure(out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 4.6))

    for method, ape, fps, cat, offset, ha in DATA:
        is_ours = cat == OURS_CATEGORY
        if is_ours:
            # Halo behind Spotter's star so it reads as the standout point.
            ax.scatter(fps, ape, marker="*", s=1500, c=CAT_COLOR[cat],
                       alpha=0.18, linewidths=0, zorder=3)
        ax.scatter(
            fps, ape,
            marker="*",
            s=380 if is_ours else 210,
            c=CAT_COLOR[cat],
            edgecolors="black",
            linewidths=0.7,
            zorder=4 if is_ours else 3,
        )
        ax.annotate(
            method, (fps, ape),
            textcoords="offset points", xytext=offset,
            fontsize=12 if is_ours else 11,
            fontweight="bold" if is_ours else "normal",
            color="#0b0b0b",
            ha=ha,
            zorder=5,
        )

    # ── Linear FPS axis: bunches the slow methods together on the left and
    #    pushes Spotter out to the isolated high-FPS end. APE stays log so
    #    Spotter's and OSMLoc's low errors remain visually comparable. ────────
    ax.set_yscale("log")

    ax.set_xlim(-1, 49)
    ax.set_ylim(5.5, 48)

    x_ticks = [0, 10, 20, 30, 40]
    y_ticks = [10, 20, 30, 40]
    ax.xaxis.set_major_locator(FixedLocator(x_ticks))
    ax.xaxis.set_major_formatter(FixedFormatter([str(t) for t in x_ticks]))
    ax.yaxis.set_major_locator(FixedLocator(y_ticks))
    ax.yaxis.set_major_formatter(FixedFormatter([str(t) for t in y_ticks]))
    ax.yaxis.set_minor_locator(NullLocator())

    ax.set_xlabel("FPS  (higher is better →)")
    ax.set_ylabel("APE  [m]  (lower is better ↓)")

    ax.grid(True, which="major", linestyle="--", linewidth=0.6, alpha=0.35)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    legend_handles = [
        Line2D([0], [0], marker="*", linestyle="None", markersize=12,
               markerfacecolor=CAT_COLOR[cat], markeredgecolor="black",
               markeredgewidth=0.7, label=cat)
        for cat in CAT_ORDER
    ]
    ax.legend(
        handles=legend_handles, title=None, loc="lower center",
        bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False,
        handletextpad=0.4, columnspacing=1.1,
    )

    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        path = out_dir / f"fig_intro_scatter.{ext}"
        fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight", facecolor="white")
        print(f"  saved  {path}")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Intro-page APE-vs-FPS scatter")
    ap.add_argument("--out_dir", type=Path,
                     default=Path(__file__).resolve().parents[1] / "paper_figs")
    args = ap.parse_args()
    make_figure(args.out_dir.resolve())


if __name__ == "__main__":
    main()
