"""
APE comparison for SpotterGPS- (and optionally other models):
  • Before interpolation — only directly predicted frames (no 'interpolated' flag)
  • After  interpolation — all frames (including linearly-interpolated ones)

Also generates bar-chart statistics: all sequences, top-10, top-15 by pre-interp APE.

Requires trajectory JSONs saved with INTERPOLATE=True in localization.py.
Old JSONs without the 'interpolated' field will show N/A for the pre-interp column.

Usage
-----
    cd features
    python scripts/spotter_ape_interpolation.py
    python scripts/spotter_ape_interpolation.py --model SpotterGPS+ --results results
    python scripts/spotter_ape_interpolation.py --no-plot
"""

import json
import math
import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

_HERE     = Path(__file__).resolve().parent
_FEAT     = _HERE.parent
_REPO     = _FEAT.parent
_ZED_ROOT = _REPO / "data" / "zed"

ZONE_COLORS = {"gracia": "#4c72b0", "guinardo": "#dd8452", "poblenou": "#55a868"}


# ── helpers ───────────────────────────────────────────────────────────────────

def _ape(errors):
    return float(np.mean(errors)) if errors else None

def _recall(errors, thr):
    if not errors:
        return None
    return sum(e <= thr for e in errors) / len(errors) * 100

def _fmt(v):
    return f"{v:6.2f}" if v is not None else "   N/A"

def _rfmt(v):
    return f"{v:5.1f}" if v is not None else "  N/A"


# ── data loading ──────────────────────────────────────────────────────────────

def load_and_split(traj_path: Path):
    with open(traj_path) as f:
        data = json.load(f)

    frames = list(data.get("frames", {}).values())
    has_interp_flag = any("interpolated" in fr for fr in frames)

    all_errors = [fr["error_d"] for fr in frames
                  if fr.get("error_d") is not None and math.isfinite(fr["error_d"])]
    pred_errors = None
    if has_interp_flag:
        pred_errors = [fr["error_d"] for fr in frames
                       if fr.get("error_d") is not None
                       and math.isfinite(fr["error_d"])
                       and not fr.get("interpolated")]

    n_pred  = len(pred_errors) if pred_errors is not None else None
    n_total = len(all_errors)
    return pred_errors, all_errors, n_pred, n_total


def collect(sequences, seq2zone, model, results_subdir):
    rows = []
    for seq in sequences:
        path = _ZED_ROOT / seq / results_subdir / f"{model}_trajectory.json"
        zone = seq2zone[seq]
        if not path.exists():
            rows.append({"seq": seq, "zone": zone, "missing": True})
            continue
        pred_errs, all_errs, n_pred, n_total = load_and_split(path)
        rows.append({
            "seq":       seq,
            "zone":      zone,
            "missing":   False,
            "pred_errs": pred_errs,
            "all_errs":  all_errs,
            "n_pred":    n_pred,
            "n_total":   n_total,
            "ape_pred":  _ape(pred_errs),
            "ape_all":   _ape(all_errs),
            "loc_pct":   (n_pred / n_total * 100) if (n_pred and n_total) else None,
            "r3_pred":   _recall(pred_errs, 3),
            "r5_pred":   _recall(pred_errs, 5),
            "r3_all":    _recall(all_errs,  3),
            "r5_all":    _recall(all_errs,  5),
        })
    return rows


# ── console table ─────────────────────────────────────────────────────────────

def print_table(rows, model, results_subdir):
    COLS = (f"{'Seq':>4}  {'Zone':>9}  {'N_pred':>7}  {'N_total':>8}  "
            f"{'APE_pred':>9}  {'APE_all':>8}  {'Loc%':>6}  "
            f"{'R@3_p':>6}  {'R@3_a':>6}  {'R@5_p':>6}  {'R@5_a':>6}")
    SEP = "─" * len(COLS)

    print(f"\n  Model : {model}   Results dir : {results_subdir}")
    print(f"\n{COLS}\n{SEP}")

    zone_pred: dict[str, list] = {}
    zone_all:  dict[str, list] = {}
    total_pred, total_all = [], []

    for r in rows:
        if r["missing"]:
            print(f"  {r['seq']:>3}  {r['zone']:>9}  (no JSON)")
            continue
        np_s = f"{r['n_pred']:>7}" if r["n_pred"] is not None else "    N/A"
        loc_s = f"{r['loc_pct']:>5.1f}%" if r["loc_pct"] is not None else "   N/A"
        print(f"  {r['seq']:>3}  {r['zone']:>9}  {np_s}  {r['n_total']:>8}  "
              f"{_fmt(r['ape_pred']):>9}  {_fmt(r['ape_all']):>8}  {loc_s}  "
              f"{_rfmt(r['r3_pred']):>6}  {_rfmt(r['r3_all']):>6}  "
              f"{_rfmt(r['r5_pred']):>6}  {_rfmt(r['r5_all']):>6}")

        z = r["zone"]
        zone_pred.setdefault(z, []); zone_all.setdefault(z, [])
        if r["pred_errs"]:
            zone_pred[z].extend(r["pred_errs"]); total_pred.extend(r["pred_errs"])
        if r["all_errs"]:
            zone_all[z].extend(r["all_errs"]);   total_all.extend(r["all_errs"])

    print(SEP)
    for zone in ["gracia", "guinardo", "poblenou"]:
        pe = zone_pred.get(zone, []);  ae = zone_all.get(zone, [])
        loc_p = f"{len(pe)/len(ae)*100:>5.1f}%" if ae else "   N/A"
        print(f"  {'':>3}  {zone.upper():>9}  {len(pe) if pe else 'N/A':>7}  {len(ae):>8}  "
              f"{_fmt(_ape(pe) if pe else None):>9}  {_fmt(_ape(ae)):>8}  {loc_p}  "
              f"{_rfmt(_recall(pe,3) if pe else None):>6}  {_rfmt(_recall(ae,3)):>6}  "
              f"{_rfmt(_recall(pe,5) if pe else None):>6}  {_rfmt(_recall(ae,5)):>6}")
    print(SEP)
    loc_p = f"{len(total_pred)/len(total_all)*100:>5.1f}%" if total_all else "   N/A"
    print(f"  {'':>3}  {'OVERALL':>9}  {len(total_pred) if total_pred else 'N/A':>7}  "
          f"{len(total_all):>8}  "
          f"{_fmt(_ape(total_pred) if total_pred else None):>9}  {_fmt(_ape(total_all)):>8}  "
          f"{loc_p}  "
          f"{_rfmt(_recall(total_pred,3) if total_pred else None):>6}  "
          f"{_rfmt(_recall(total_all,3)):>6}  "
          f"{_rfmt(_recall(total_pred,5) if total_pred else None):>6}  "
          f"{_rfmt(_recall(total_all,5)):>6}")
    print()


# ── plots ─────────────────────────────────────────────────────────────────────

def _bar_panel(ax, subset, title, key_pred="ape_pred", key_all="ape_all"):
    """Grouped horizontal bars: pre-interp (solid) / post-interp (hatched)."""
    valid = [r for r in subset if not r["missing"] and r[key_all] is not None]
    if not valid:
        ax.set_visible(False)
        return

    labels  = [r["seq"] for r in valid]
    ape_all = [r[key_all]  for r in valid]
    ape_pre = [r[key_pred] for r in valid]
    loc_pct = [r["loc_pct"] for r in valid]
    zones   = [r["zone"]   for r in valid]
    colors  = [ZONE_COLORS.get(z, "#888") for z in zones]

    y = np.arange(len(valid))
    h = 0.38

    # Post-interp (hatched, lighter)
    bars_all = ax.barh(y - h/2, ape_all, height=h,
                       color=colors, alpha=0.40, hatch="//", edgecolor=colors,
                       label="Post-interp (all frames)")
    # Pre-interp (solid)
    has_pre = any(v is not None for v in ape_pre)
    if has_pre:
        bars_pre = ax.barh(y + h/2, [v or 0 for v in ape_pre], height=h,
                           color=colors, alpha=0.85,
                           label="Pre-interp (predicted only)")
        for bar, v, lp in zip(bars_pre, ape_pre, loc_pct):
            if v is not None:
                lp_s = f"  {lp:.0f}%" if lp is not None else ""
                ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                        f"{v:.1f}m{lp_s}", va="center", fontsize=7)
    for bar, v in zip(bars_all, ape_all):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                f"{v:.1f}m", va="center", fontsize=7, alpha=0.6)

    ax.set_yticks(y)
    ax.set_yticklabels([f"seq {l}" for l in labels], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("APE (m)", fontsize=9)
    ax.set_title(title, fontsize=10, fontweight="bold", loc="left")
    ax.grid(True, axis="x", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_results(rows, model, results_subdir, out_path: Path):
    valid = [r for r in rows if not r["missing"] and r["ape_all"] is not None]
    if not valid:
        print("  [plot] No data to plot.")
        return

    # Sort by post-interp APE (ascending = best first)
    sorted_all = sorted(valid, key=lambda r: r["ape_all"])
    top10 = sorted_all[:10]
    top15 = sorted_all[:15]

    # ── layout: 3 panels stacked vertically ──────────────────────────────────
    n_all  = len(valid)
    n_top10 = len(top10)
    n_top15 = len(top15)

    fig, axes = plt.subplots(
        3, 1,
        figsize=(11, max(6, 0.45 * n_all + 0.45 * n_top15 + 2)),
        gridspec_kw={"height_ratios": [n_all, n_top15, n_top10]},
    )
    fig.suptitle(f"{model}  —  Pre vs Post interpolation APE\n"
                 f"({results_subdir})", fontsize=12, fontweight="bold", y=1.01)

    _bar_panel(axes[0], sorted_all,
               f"All sequences  (n={n_all}, sorted by post-interp APE)")
    _bar_panel(axes[1], top15,
               f"Top-15 sequences by post-interp APE")
    _bar_panel(axes[2], top10,
               f"Top-10 sequences by post-interp APE")

    # Legend (shared)
    zone_handles = [mpatches.Patch(color=c, label=z.capitalize())
                    for z, c in ZONE_COLORS.items()]
    interp_handles = [
        mpatches.Patch(facecolor="#888", alpha=0.85, label="Pre-interp (predicted only)"),
        mpatches.Patch(facecolor="#888", alpha=0.40, hatch="//", label="Post-interp (all frames)"),
    ]
    fig.legend(handles=zone_handles + interp_handles,
               loc="lower center", ncol=len(zone_handles) + 2,
               fontsize=8, framealpha=0.9,
               bbox_to_anchor=(0.5, -0.02))

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [plot] → {out_path}")



def print_top_n(rows):
    """Print ranked top-15 and top-10 lists with pooled overall APE."""
    valid = [r for r in rows if not r["missing"] and r["ape_all"] is not None]
    sorted_all = sorted(valid, key=lambda r: r["ape_all"])
    top15 = sorted_all[:15]
    top10 = sorted_all[:10]

    for label, subset in [("TOP-15", top15), ("TOP-10", top10)]:
        print(f"\n  ── {label} sequences (post-interp APE) ──")
        pool_pred, pool_all = [], []
        for rank, r in enumerate(subset, 1):
            pre_s = f"{r['ape_pred']:.2f}m" if r["ape_pred"] is not None else "N/A"
            loc_s = f"{r['loc_pct']:.1f}%"  if r["loc_pct"]  is not None else "N/A"
            print(f"    {rank:>2}. seq {r['seq']}  ({r['zone']:<9})  "
                  f"pre={pre_s:>8}  post={r['ape_all']:.2f}m  Loc={loc_s}")
            if r.get("pred_errs"): pool_pred.extend(r["pred_errs"])
            if r.get("all_errs"):  pool_all.extend(r["all_errs"])
        pre_ov  = f"{_ape(pool_pred):.2f}m" if pool_pred else "N/A"
        post_ov = f"{_ape(pool_all):.2f}m"  if pool_all  else "N/A"
        loc_ov  = f"{len(pool_pred)/len(pool_all)*100:.1f}%" if pool_all else "N/A"
        print(f"    {'─'*58}")
        print(f"    {'OVERALL':>28}   pre={pre_ov:>8}  post={post_ov}  Loc={loc_ov}")


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model",   default="SpotterGPS-")
    ap.add_argument("--results", default="results")
    ap.add_argument("--no-plot", action="store_true",
                    help="Skip generating the PNG chart")
    ap.add_argument("--out", default=None,
                    help="Output PNG path (default: evaluation/ape_interp_<model>.png)")
    args = ap.parse_args()

    seq2zone  = json.loads((_ZED_ROOT / "seq2zone.json").read_text())
    sequences = sorted(seq2zone)

    rows = collect(sequences, seq2zone, args.model, args.results)
    print_table(rows, args.model, args.results)
    print_top_n(rows)

    if not args.no_plot:
        out = (Path(args.out) if args.out
               else _HERE.parent / "evaluation" / f"ape_interp_{args.model}.png")
        plot_results(rows, args.model, args.results, out)


if __name__ == "__main__":
    main()
