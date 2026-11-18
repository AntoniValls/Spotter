"""
Localization results evaluation.

Reads *_trajectory.json files already saved by localization.py (SAVE_TRAJECTORY=True)
and produces:
  • per-sequence metric tables
  • per-area aggregation   (ZED: gracia / guinardo / poblenou)
  • overall aggregation    (pooled frames across all sequences)
  • CSV + JSON reports
  • summary PNG bar charts
  • interactive comparison HTML maps (reproduced from saved JSONs — no model re-run)

No model code is imported or executed.

Run
---
    cd features && python evaluation/eval.py
    python evaluation/eval.py --datasets ZED
    python evaluation/eval.py --models Spotter OSMLoc
    python evaluation/eval.py --maps          # also write/refresh comparison.html maps
"""

# ══════════════════════════════════════════════════════════════════════════════
#  CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════


MGL_LOCS:         list[str] = ["avignon"]
MAPILLARY_CITIES: list[str] = ["Barcelona"]
ORC_SEQS:         list[str] = ["2014-05-19-13-20-57"]

# ══════════════════════════════════════════════════════════════════════════════

import json
import math
import argparse
import time
import csv as _csv
from pathlib import Path
from collections import defaultdict

_HERE      = Path(__file__).resolve().parent
_FEAT_ROOT = _HERE.parent
_REPO_ROOT = _FEAT_ROOT.parent

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ── Model schedule and colours (duplicated here so no model code is imported) ─

ALL_SCHEDULE = [
    # (label,              model_key,     mode,       datasets,                          )
    #("SpotterSingle",    "Spotter",     "single",  {"Mapillary","MGL","ORC","ZED"}),
    ("SpotterGPS+",      "Spotter",     "gps_on",  {"Mapillary","MGL","ORC","ZED"}),
    ("SpotterGPS+NoKF",  "Spotter",     "gps_on",  {"Mapillary","MGL","ORC","ZED"}),
    ("SpotterGPS-",      "Spotter",     "gps_off", {"Mapillary","MGL","ORC","ZED"}),
    ("SpotterGPS-NoKF",  "Spotter",     "gps_off", {"Mapillary","MGL","ORC","ZED"}),
    # ("SpotterGPS+BR",     "Spotter",     "gps_on",  {"Mapillary","MGL","ORC","ZED"}),
    # ("SpotterGPS+NoKFBR", "Spotter",     "gps_on",  {"Mapillary","MGL","ORC","ZED"}),
    # ("SpotterGPS-BR",     "Spotter",     "gps_off", {"Mapillary","MGL","ORC","ZED"}),
    # ("SpotterGPS-NoKFBR", "Spotter",     "gps_off", {"Mapillary","MGL","ORC","ZED"}),
    ("OrienterNetGPS+",  "OrienterNet", "gps_on",  {"Mapillary","MGL","ORC","ZED"}),
    ("OrienterNetGPS-",  "OrienterNet", "gps_off", {"Mapillary","MGL","ORC","ZED"}),
    ("OSMLocGPS+",       "OSMLoc",      "gps_on",  {"Mapillary","MGL","ORC","ZED"}),
    ("OSMLocGPS-",       "OSMLoc",      "gps_off", {"Mapillary","MGL","ORC","ZED"}),
    ("AnyLoc",           "AnyLoc",      None,      {"Mapillary","MGL","ORC","ZED"}),
    ("TartanVO",         "TartanVO",    None,      {"MGL","ORC","ZED"}            ),
    ("DPVO",             "DPVO",        None,      {"MGL","ORC","ZED"}            ),
    #("ORBSLAM3",         "ORBSLAM3",    None,      {"MGL","ORC","ZED"}            ),
    ("MASt3R-SLAM",      "MASt3R-SLAM", None,      {"MGL","ORC","ZED"}            ),
    ("ZEDFused",         "ZEDFused",    None,      {"ZED"}                        ),
    ("ZEDVIO",           "ZEDVIO",      None,      {"ZED"}                        ),
]

# Labels whose localization rate is inherently 100% (dead-reckoning / VIO — never fail to produce a pose)
ALWAYS_LOC_100: frozenset[str] = frozenset({"ZEDFused", "ZEDVIO"})

# Models whose GPS prior is actively used — loaded from results_noise/ when --noise is passed
GPS_DEPENDENT: frozenset[str] = frozenset({
    "SpotterGPS+",
    "OrienterNetGPS+",
    "OSMLocGPS+",
    "ZEDFused",
})

# Noise ablation levels: injected σ (m) → results subdirectory
NOISE_SUBDIRS: dict[int, str] = {
    0:  "results",
    5:  "results_noise_5",
    10: "results_noise",
    15: "results_noise_15",
    20: "results_noise_20",
    25: "results_noise_25",
    30: "results_noise_30",
}

ALL_COLORS = {
    "SpotterSingle":     "#1f77b4",
    "SpotterGPS+":       "#17becf",
    "SpotterGPS+NoKF":   "#aec7e8",
    "SpotterGPS-":       "#ff7f0e",
    "SpotterGPS-NoKF":   "#ffbb78",
    "SpotterGPS+BR":     "#006ba4",
    "SpotterGPS+NoKFBR": "#6baed6",
    "SpotterGPS-BR":     "#a63603",
    "SpotterGPS-NoKFBR": "#fd8d3c",
    "OrienterNetGPS+":   "#74c476",
    "OrienterNetGPS-":   "#006d2c",
    "OrienterNetBrute":  "#98df8a",
    "OSMLocGPS+":        "#ff6b6b",
    "OSMLocGPS-":        "#b22222",
    "OSMLocBrute":       "#ff9896",
    "AnyLoc":            "#9467bd",
    "TartanVO":          "#8c564b",
    "DPVO":              "#e377c2",
    "ORBSLAM3":          "#7f7f7f",
    "MASt3R-SLAM":       "#bcbd22",
    "ZEDFused":          "#2ca02c",
    "ZEDVIO":            "#d62728",
}

# Canonical column order for tables / CSV
METRIC_COLS = [
    ("ATE_rmse_m",     "ATE↓(m)",    ".2f"),
    ("APE_mean_m",     "APE↓(m)",    ".2f"),
    ("APE_median_m",   "MedAPE↓(m)", ".2f"),
    ("APE_std_m",      "APE_std",    ".2f"),
    ("R@3m",           "R@3m↑(%)",   ".1f"),
    ("R@5m",           "R@5m↑(%)",   ".1f"),
    ("R@10m",          "R@10m↑(%)",  ".1f"),
    ("AOE_mean_deg",   "AOE↓(°)",    ".1f"),
    ("R@3deg",         "R@3°↑(%)",   ".1f"),
    ("R@5deg",         "R@5°↑(%)",   ".1f"),
    ("R@10deg",        "R@10°↑(%)",  ".1f"),
    ("fps",            "FPS",        ".1f"),
    ("success_rate",   "Loc%",       ".1f"),
]

# ── Metrics ───────────────────────────────────────────────────────────────────
def _valid(x) -> bool:
    return x is not None and isinstance(x, (int, float)) and not math.isnan(x)


def _recall(errors: list[float], thr: float) -> float | None:
    return sum(e <= thr for e in errors) / len(errors) * 100 if errors else None


def compute_metrics(frames: list[dict], fps=None, success_rate=None) -> dict:
    """
    Compute all metrics from a list of per-frame dicts.
    Each dict must have at least 'error_d' (position error in metres).
    Heading error uses 'yaw' vs 'gt_yaw'.
    """
    errors_d   = [f["error_d"] for f in frames if _valid(f.get("error_d"))]
    errors_yaw = []
    for f in frames:
        if _valid(f.get("yaw")) and _valid(f.get("gt_yaw")):
            diff = abs(f["yaw"] - f["gt_yaw"])
            errors_yaw.append(abs((diff + 180) % 360 - 180))

    return {
        "ATE_rmse_m":     float(np.sqrt(np.mean(np.array(errors_d) ** 2))) if errors_d else None,
        "APE_mean_m":     float(np.mean(errors_d))    if errors_d   else None,
        "APE_median_m":   float(np.median(errors_d))  if errors_d   else None,
        "APE_std_m":      float(np.std(errors_d))     if errors_d   else None,
        "R@3m":           _recall(errors_d, 3),
        "R@5m":           _recall(errors_d, 5),
        "R@10m":          _recall(errors_d, 10),
        "AOE_mean_deg":   float(np.mean(errors_yaw))  if errors_yaw else None,
        "AOE_median_deg": float(np.median(errors_yaw)) if errors_yaw else None,
        "R@3deg":         _recall(errors_yaw, 3),
        "R@5deg":         _recall(errors_yaw, 5),
        "R@10deg":        _recall(errors_yaw, 10),
        "fps":            fps,
        "success_rate":   success_rate,
        "n_frames":       len(errors_d),
    }


def _avg(vals: list) -> float | None:
    vals = [v for v in vals if _valid(v)]
    return float(np.mean(vals)) if vals else None


def aggregate_metrics(metric_list: list[dict]) -> dict:
    """Simple average over a list of per-sequence metric dicts."""
    keys = [k for k, _, _ in METRIC_COLS]
    return {k: _avg([m.get(k) for m in metric_list]) for k in keys}


# ── Trajectory JSON I/O ───────────────────────────────────────────────────────

def load_trajectory(path: Path) -> dict:
    """
    Load one *_trajectory.json.

    Returns a dict with:
      'frames'        – list[dict] of per-frame records
      'fps'           – float or None
      'success_rate'  – float or None
      'model', 'mode' – strings
    """
    with open(path) as f:
        data = json.load(f)
    frames = list(data.get("frames", {}).values())
    return {
        "frames":       frames,
        "fps":          data.get("fps"),
        "success_rate": data.get("segment_success_rate"),
        "model":        data.get("model", path.stem),
        "mode":         data.get("mode", ""),
    }


def load_results_dir(results_dir: Path, model_subset: list[str] | None = None) -> dict[str, dict]:
    """
    Load all *_trajectory.json files from results_dir.
    Returns {label: traj_dict}.
    """
    out = {}
    for p in sorted(results_dir.glob("*_trajectory.json")):
        label = p.stem.replace("_trajectory", "")
        if model_subset and label not in model_subset:
            continue
        try:
            traj = load_trajectory(p)
            if label in ALWAYS_LOC_100:
                traj["success_rate"] = 100.0
            out[label] = traj
        except Exception as exc:
            print(f"  [warn] Could not load {p.name}: {exc}")
    return out


def compute_all_metrics(trajs: dict[str, dict]) -> dict[str, dict]:
    """Compute metrics for every loaded trajectory."""
    return {
        label: compute_metrics(t["frames"], fps=t.get("fps"), success_rate=t.get("success_rate"))
        for label, t in trajs.items()
    }


def pool_trajectories(traj_list: list[dict]) -> dict:
    """Merge a list of trajectory dicts (all frames pooled, fps/success_rate averaged)."""
    return {
        "frames":       [f for t in traj_list for f in t["frames"]],
        "fps":          _avg([t.get("fps") for t in traj_list]),
        "success_rate": _avg([t.get("success_rate") for t in traj_list]),
        "model":        traj_list[0]["model"] if traj_list else "",
        "mode":         traj_list[0]["mode"]  if traj_list else "",
    }


# ── Console table ─────────────────────────────────────────────────────────────

_PRINT_COLS = [
    ("APE_mean_m", "APE↓(m)",  ".2f"),
    ("R@3m",       "R@3m↑(%)", ".1f"),
    ("R@5m",       "R@5m↑(%)", ".1f"),
    ("R@10m",      "R@10m↑(%)",".1f"),
    ("fps",        "FPS",      ".1f"),
]

def print_table(metrics: dict[str, dict], title: str = "", model_order: list[str] | None = None):
    if not metrics:
        print(f"  {title}: (no data)")
        return

    models = [m for m in (model_order or []) if m in metrics] or list(metrics.keys())
    lw     = max(len(m) for m in models) + 2
    cws    = [max(len(h), 9) for _, h, _ in _PRINT_COLS]
    sep    = "─" * (lw + sum(w + 2 for w in cws) + 2)

    if title:
        print(f"\n{'═'*len(sep)}\n  {title}\n{'═'*len(sep)}")
    print("  " + f"{'Model':<{lw}}" + "".join(f"  {h:>{w}}" for (_, h, _), w in zip(_PRINT_COLS, cws)))
    print(sep)
    for model in models:
        m   = metrics[model]
        row = "  " + f"{model:<{lw}}"
        for (key, _, fmt), w in zip(_PRINT_COLS, cws):
            v    = m.get(key)
            cell = f"{v:{fmt}}" if _valid(v) else "–"
            row += f"  {cell:>{w}}"
        print(row)
    print(sep)


# ── Paper-quality image table ─────────────────────────────────────────────────

_PAPER_COLS = [
    ("APE_mean_m", "APE(m)",  ".2f", True),
    ("R@3m",       "R@3m%",   ".1f", False),
    ("R@5m",       "R@5m%",   ".1f", False),
    ("R@10m",      "R@10m%",  ".1f", False),
    ("fps",        "FPS",     ".1f", False),
]  # (key, header, fmt, lower_is_better)


def _render_metrics_table(ax, metrics: dict, model_order: list, title: str):
    models = [m for m in model_order if m in metrics]
    if not models:
        ax.axis("off")
        ax.set_title(title, fontsize=9, fontweight="bold", loc="left", pad=4)
        return

    col_keys = [c[0] for c in _PAPER_COLS]
    col_heads = [c[1] for c in _PAPER_COLS]
    col_fmts  = [c[2] for c in _PAPER_COLS]
    lower_better = {c[0] for c in _PAPER_COLS if c[3]}

    # Build numeric and display values
    cell_num  = [[metrics[m].get(k) for k in col_keys] for m in models]
    cell_text = [
        [f"{v:{fmt}}" if _valid(v) else "–" for v, fmt in zip(row, col_fmts)]
        for row in cell_num
    ]

    # Best value per column
    best = []
    for ci, key in enumerate(col_keys):
        vals = [cell_num[ri][ci] for ri in range(len(models)) if _valid(cell_num[ri][ci])]
        if not vals:
            best.append(None)
        elif key in lower_better:
            best.append(min(vals))
        else:
            best.append(max(vals))

    table = ax.table(
        cellText=cell_text,
        rowLabels=models,
        colLabels=col_heads,
        cellLoc="center",
        rowLoc="right",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.0, 1.5)

    # Header styling
    for ci in range(len(col_keys)):
        cell = table[0, ci]
        cell.set_facecolor("#2c3e50")
        cell.set_text_props(color="white", fontweight="bold")
    # Row styling
    for ri, m in enumerate(models):
        # row label
        base_c = ALL_COLORS.get(m, "#cccccc")
        table[ri + 1, -1].set_facecolor(base_c + "44")
        table[ri + 1, -1].set_text_props(fontweight="bold")
        for ci in range(len(col_keys)):
            v    = cell_num[ri][ci]
            cell = table[ri + 1, ci]
            if _valid(v) and best[ci] is not None and abs(v - best[ci]) < 1e-9:
                cell.set_facecolor("#a8d5b5")   # green — best in column
            elif ri % 2 == 0:
                cell.set_facecolor("#f5f5f5")
            else:
                cell.set_facecolor("#ffffff")

    ax.axis("off")
    ax.set_title(title, fontsize=9, fontweight="bold", loc="left", pad=6)


# ── Output writers ────────────────────────────────────────────────────────────

def write_csv(metrics: dict[str, dict], path: Path):
    if not metrics:
        return
    keys    = [k for k, _, _ in METRIC_COLS]
    headers = ["model"] + [h for _, h, _ in METRIC_COLS]
    with open(path, "w", newline="") as f:
        w = _csv.writer(f)
        w.writerow(headers)
        for model, m in metrics.items():
            w.writerow([model] + [f"{m[k]:.4f}" if _valid(m.get(k)) else "" for k in keys])
    print(f"  [csv]  → {path}")


def write_json(data: dict, path: Path):
    def _clean(obj):
        if isinstance(obj, dict):
            return {k: _clean(v) for k, v in obj.items()}
        if isinstance(obj, (np.floating, np.integer)):
            return float(obj)
        if isinstance(obj, float) and math.isnan(obj):
            return None
        return obj
    with open(path, "w") as f:
        json.dump(_clean(data), f, indent=2)
    print(f"  [json] → {path}")


# ── Summary PNG ───────────────────────────────────────────────────────────────

def summary_png(
    groups: dict[str, dict[str, dict]],   # {group_label: {model: metrics}}
    model_order: list[str],
    title: str,
    out_path: Path,
):
    groups = {g: m for g, m in groups.items() if m}
    if not groups:
        return
    models  = [m for m in model_order if any(m in g for g in groups.values())]
    if not models:
        return

    n_groups = len(groups)
    metric_cfg = [
        ("ATE_rmse_m",   "ATE (m) ↓",   False),
        ("R@5m",         "R@5m (%) ↑",  True),
        ("R@10m",        "R@10m (%) ↑", True),
        ("AOE_mean_deg", "AOE (°) ↓",   False),
    ]

    fig, axes = plt.subplots(
        4, n_groups,
        figsize=(max(5, 3.5 * n_groups), max(4, 0.45 * len(models) + 2)),
        squeeze=False,
    )
    fig.suptitle(title, fontsize=12, fontweight="bold")

    y      = np.arange(len(models))
    colors = [ALL_COLORS.get(m, "#aaaaaa") for m in models]

    for col, (group_label, group_m) in enumerate(groups.items()):
        for row, (key, ylabel, higher_better) in enumerate(metric_cfg):
            ax   = axes[row][col]
            vals = [group_m.get(m, {}).get(key) or 0.0 for m in models]
            bars = ax.barh(y, vals, color=colors, alpha=0.85, edgecolor="white")
            for bar, v in zip(bars, vals):
                if v > 0:
                    ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                            f"{v:.1f}", va="center", fontsize=7)
            ax.set_yticks(y)
            ax.set_yticklabels(models if col == 0 else [], fontsize=7)
            ax.set_xlabel(ylabel, fontsize=8)
            if row == 0:
                ax.set_title(group_label, fontsize=9, fontweight="bold")
            ax.invert_yaxis()
            ax.grid(True, axis="x", alpha=0.3)
            ax.set_xlim(0, 105 if higher_better else None)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [png]  → {out_path}")


_DEFAULT_METRIC_CFG = [
    ("ATE_rmse_m",   "ATE (m) ↓",   False, None),
    ("APE_mean_m",   "APE (m) ↓",   False, None),
    ("R@3m",         "R@3m (%) ↑",  True,  100),
    ("R@5m",         "R@5m (%) ↑",  True,  100),
    ("R@10m",        "R@10m (%) ↑", True,  100),
    ("AOE_mean_deg", "AOE (°) ↓",   False, None),
    ("R@3deg",       "R@3° (%) ↑",  True,  100),
    ("R@5deg",       "R@5° (%) ↑",  True,  100),
    ("R@10deg",      "R@10° (%) ↑", True,  100),
    ("fps",          "FPS",         True,  None),
    ("success_rate", "Loc% ↑",      True,  100),
]

def overall_png(
    metrics: dict[str, dict],
    model_order: list[str],
    title: str,
    out_path: Path,
    metric_cfg: list | None = None,
):
    """Bar chart of chosen metrics (default: APE, R@3m, R@5m, R@10m, FPS, Loc%)."""
    models = [m for m in model_order if m in metrics]
    if not models:
        return

    if metric_cfg is None:
        metric_cfg = _DEFAULT_METRIC_CFG

    n_panels = len(metric_cfg)
    n_cols = min(n_panels, 3)
    n_rows = (n_panels + n_cols - 1) // n_cols
    fig_w = 5 * n_cols
    fig_h = max(5, len(models) * 0.42 + 2.5)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_w, fig_h))
    axes = np.array(axes).reshape(n_rows, n_cols)
    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.01)

    y      = np.arange(len(models))
    colors = [ALL_COLORS.get(m, "#aaaaaa") for m in models]

    for idx, (key, xlabel, higher_better, xlim_max) in enumerate(metric_cfg):
        row, col = divmod(idx, n_cols)
        ax   = axes[row][col]
        vals = [metrics.get(m, {}).get(key) or 0.0 for m in models]
        peak = max(vals) if any(v > 0 for v in vals) else 1.0
        bars = ax.barh(y, vals, color=colors, alpha=0.85, edgecolor="white", height=0.7)
        for bar, v in zip(bars, vals):
            if v > 0:
                ax.text(bar.get_width() + peak * 0.015,
                        bar.get_y() + bar.get_height() / 2,
                        f"{v:.1f}", va="center", fontsize=7)
        ax.set_yticks(y)
        ax.set_yticklabels(models if col == 0 else [], fontsize=7)
        ax.set_xlabel(xlabel, fontsize=9)
        ax.invert_yaxis()
        ax.grid(True, axis="x", alpha=0.3)
        ax.set_xlim(0, (xlim_max * 1.08) if xlim_max is not None else peak * 1.18)

    # hide unused axes when panels don't fill the grid
    for idx in range(n_panels, n_rows * n_cols):
        row, col = divmod(idx, n_cols)
        axes[row][col].set_visible(False)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [png]  → {out_path}")


# ── HTML map ──────────────────────────────────────────────────────────────────

def _metrics_panel_html(metrics: dict, colors: dict) -> str:
    if not metrics:
        return ""
    header = (
        '<tr style="border-bottom:1px solid #bbb">'
        '<th style="text-align:left;padding:2px 8px">Model</th>'
        '<th style="padding:2px 8px">ATE(m)</th>'
        '<th style="padding:2px 8px">APE(m)</th>'
        '<th style="padding:2px 8px">R@3m%</th>'
        '<th style="padding:2px 8px">R@5m%</th>'
        '<th style="padding:2px 8px">R@10m%</th>'
        '<th style="padding:2px 8px">AOE(°)</th>'
        '<th style="padding:2px 8px">R@3°%</th>'
        '<th style="padding:2px 8px">R@5°%</th>'
        '<th style="padding:2px 8px">R@10°%</th>'
        '<th style="padding:2px 8px">Loc%</th>'
        '<th style="padding:2px 8px">FPS</th>'
        '</tr>'
    )
    rows = ""
    for label, m in metrics.items():
        color = colors.get(label, "#888")
        def _fmt(v, f=".1f"): return f"{v:{f}}" if _valid(v) else "–"
        rows += (
            f'<tr><td><span style="color:{color};font-size:15px">■</span>&nbsp;{label}</td>'
            f'<td style="text-align:right;padding:2px 8px">{_fmt(m.get("ATE_rmse_m"),".2f")}</td>'
            f'<td style="text-align:right;padding:2px 8px">{_fmt(m.get("APE_mean_m"),".2f")}</td>'
            f'<td style="text-align:right;padding:2px 8px">{_fmt(m.get("R@3m"),".0f")}</td>'
            f'<td style="text-align:right;padding:2px 8px">{_fmt(m.get("R@5m"),".0f")}</td>'
            f'<td style="text-align:right;padding:2px 8px">{_fmt(m.get("R@10m"),".0f")}</td>'
            f'<td style="text-align:right;padding:2px 8px">{_fmt(m.get("AOE_mean_deg"),".1f")}</td>'
            f'<td style="text-align:right;padding:2px 8px">{_fmt(m.get("R@3deg"),".0f")}</td>'
            f'<td style="text-align:right;padding:2px 8px">{_fmt(m.get("R@5deg"),".0f")}</td>'
            f'<td style="text-align:right;padding:2px 8px">{_fmt(m.get("R@10deg"),".0f")}</td>'
            f'<td style="text-align:right;padding:2px 8px">{_fmt(m.get("success_rate"),".0f")}</td>'
            f'<td style="text-align:right;padding:2px 8px">{_fmt(m.get("fps"),".1f")}</td></tr>'
        )
    return (
        '<div style="position:fixed;bottom:24px;right:12px;z-index:9999;'
        'background:rgba(255,255,255,0.94);padding:8px 12px;border-radius:7px;'
        'box-shadow:0 2px 10px rgba(0,0,0,0.25);font-family:monospace;font-size:11px;min-width:560px;">'
        '<b style="font-size:12px">Metrics summary</b>'
        '<table style="border-collapse:collapse;margin-top:5px;width:100%">'
        f'{header}{rows}</table></div>'
    )


def generate_html_map(
    trajs: dict[str, dict],      # {label: traj_dict}
    out_path: Path,
):
    """
    Build a Folium comparison map entirely from saved trajectory data.
    GT positions are read from the gt_lat/gt_lon fields in each frame.
    """
    try:
        import folium
        from folium import FeatureGroup, LayerControl, Element
        import matplotlib.cm as _cm
        import matplotlib.colors as _mcolors
    except ImportError:
        print("  [map] folium not installed — skipping")
        return

    # Collect GT from any model's frames (they all store gt_lat/gt_lon)
    gt_latlon: list[tuple] = []
    gps_latlon: list[tuple] = []
    for traj in trajs.values():
        frames_with_gt = sorted(
            [f for f in traj["frames"] if _valid(f.get("gt_lat")) and _valid(f.get("gt_lon"))],
            key=lambda f: f.get("_seq_order", 0),
        )
        if frames_with_gt:
            gt_latlon = [(f["gt_lat"], f["gt_lon"]) for f in frames_with_gt]
            # GPS track (stored as 'gps_lat'/'gps_lon' if present)
            gps_latlon = [
                (f["gps_lat"], f["gps_lon"]) for f in traj["frames"]
                if _valid(f.get("gps_lat")) and _valid(f.get("gps_lon"))
                and abs(f["gps_lat"]) > 0.1
            ]
            break

    if not gt_latlon:
        print(f"  [map] No GT positions in frames — skipping {out_path.name}")
        return

    ref_lat = np.mean([p[0] for p in gt_latlon])
    ref_lon = np.mean([p[1] for p in gt_latlon])

    fmap = folium.Map(location=[ref_lat, ref_lon], zoom_start=16, tiles="CartoDB positron")
    folium.TileLayer("OpenStreetMap", name="OpenStreetMap").add_to(fmap)
    folium.TileLayer("CartoDB dark_matter", name="CartoDB (dark)").add_to(fmap)

    # GT track
    fg_gt = FeatureGroup(name="Ground Truth", show=True)
    folium.PolyLine(gt_latlon, color="#111111", weight=2.5, opacity=0.9,
                    dash_array="8 5", tooltip="Ground Truth").add_to(fg_gt)
    fg_gt.add_to(fmap)

    # GPS track (if available)
    if gps_latlon:
        fg_gps = FeatureGroup(name="GPS Track", show=False)
        folium.PolyLine(gps_latlon, color="#1565C0", weight=2.0, opacity=0.75,
                        dash_array="4 6", tooltip="GPS Track").add_to(fg_gps)
        fg_gps.add_to(fmap)

    # Per-model predictions
    _err_cmap = _cm.get_cmap("RdYlGn_r")
    metrics_map: dict[str, dict] = {}

    for label, traj in trajs.items():
        frames_sorted = sorted(traj["frames"], key=lambda f: f.get("_seq_order", 0))
        ll  = [(f["lat"], f["lon"]) for f in frames_sorted if _valid(f.get("lat"))]
        err = [f.get("error_d")    for f in frames_sorted if _valid(f.get("lat"))]
        if not ll:
            continue

        valid_err = [e for e in err if _valid(e)]
        err_norm  = _mcolors.Normalize(vmin=0, vmax=min(max(valid_err, default=50.0), 50.0))
        color     = ALL_COLORS.get(label, "#aaaaaa")

        fg = FeatureGroup(name=label, show=False)
        for i, (lat, lon) in enumerate(ll):
            e = err[i]
            dot_color = _mcolors.to_hex(_err_cmap(err_norm(e))) if _valid(e) else color
            tip = f"{label}: {e:.1f}m" if _valid(e) else f"{label}: no GT"
            folium.CircleMarker(
                location=[lat, lon], radius=4,
                color=dot_color, fill=True, fill_color=dot_color,
                fill_opacity=0.85, weight=0, tooltip=tip,
            ).add_to(fg)
        fg.add_to(fmap)

        m = compute_metrics(traj["frames"], fps=traj.get("fps"), success_rate=traj.get("success_rate"))
        if m:
            metrics_map[label] = m

    LayerControl(collapsed=False).add_to(fmap)
    fmap.get_root().html.add_child(Element(_metrics_panel_html(metrics_map, ALL_COLORS)))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fmap.save(str(out_path))
    print(f"  [map]  → {out_path}")


# ── Dataset evaluators ────────────────────────────────────────────────────────

def eval_zed(
    zed_root: Path,
    model_subset: list[str] | None,
    generate_maps: bool,
    eval_out: Path,
    results_subdir: str = "results",
    noise_labels: frozenset[str] | None = None,
    verbose: bool = True,
    print_top15: bool = True,
    save_outputs: bool = True,
) -> dict[str, dict]:
    """
    noise_labels: if provided, those model labels are loaded from results_subdir
                  while all others are loaded from "results".
    """
    model_order = [s[0] for s in ALL_SCHEDULE if "ZED" in s[3]]
    if model_subset:
        model_order = [m for m in model_order if m in model_subset]

    seq2zone_path = zed_root / "seq2zone.json"
    with open(seq2zone_path) as _f:
        ZED_SEQ2ZONE: dict[str, str] = json.load(_f)

    # ── Load all sequences ────────────────────────────────────────────────────
    seq_trajs:   dict[str, dict[str, dict]] = {}   # {seq: {label: traj}}
    for seq in sorted(ZED_SEQ2ZONE):
        if noise_labels:
            # Load baseline models from "results", noise models from results_subdir
            trajs = load_results_dir(zed_root / seq / "results", model_subset)
            noise_dir = zed_root / seq / results_subdir
            if noise_dir.exists():
                trajs.update(load_results_dir(noise_dir, list(noise_labels)))
        else:
            rd = zed_root / seq / results_subdir
            if not rd.exists():
                continue
            trajs = load_results_dir(rd, model_subset)
        if trajs:
            seq_trajs[seq] = trajs

    if not seq_trajs:
        print("[ZED] No trajectory JSONs found.")
        return {}

    # ── Per-sequence metrics ──────────────────────────────────────────────────
    seq_metrics: dict[str, dict[str, dict]] = {
        seq: compute_all_metrics(trajs)
        for seq, trajs in seq_trajs.items()
    }

    # ── Per-area aggregation (pool frames within area) ────────────────────────
    area_model_trajs: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for seq, trajs in seq_trajs.items():
        zone = ZED_SEQ2ZONE[seq]
        for label, traj in trajs.items():
            area_model_trajs[zone][label].append(traj)

    area_metrics: dict[str, dict[str, dict]] = {}
    for zone, model_trajs in area_model_trajs.items():
        area_seqs = [seq for seq, z in ZED_SEQ2ZONE.items() if z == zone]
        area_metrics[zone] = {
            label: compute_metrics(
                pool_trajectories(traj_list)["frames"],
                fps          = _avg([t.get("fps")          for t in traj_list]),
                success_rate = _avg([t.get("success_rate") for t in traj_list]),
            )
            for label, traj_list in model_trajs.items()
        }

    # ── Overall (all sequences pooled) ────────────────────────────────────────
    overall_model_trajs: dict[str, list] = defaultdict(list)
    for trajs in seq_trajs.values():
        for label, traj in trajs.items():
            overall_model_trajs[label].append(traj)

    overall_metrics: dict[str, dict] = {
        label: compute_metrics(
            pool_trajectories(traj_list)["frames"],
            fps          = _avg([t.get("fps")          for t in traj_list]),
            success_rate = _avg([t.get("success_rate") for t in traj_list]),
        )
        for label, traj_list in overall_model_trajs.items()
    }

    # ── Print (most granular first, average last) ─────────────────────────────
    if verbose:
        for seq in sorted(seq_metrics):
            zone = ZED_SEQ2ZONE.get(seq, "?")
            print_table(seq_metrics[seq], f"ZED seq {seq} ({zone})", model_order)
        for zone in ["gracia", "guinardo", "poblenou"]:
            if zone in area_metrics:
                print_table(area_metrics[zone], f"ZED — {zone.upper()}", model_order)

    def _top_n_table(ref_label: str, n: int = 15):
        _ref_apes = {
            seq: seq_metrics[seq][ref_label]["APE_mean_m"]
            for seq in seq_metrics
            if _valid(seq_metrics[seq].get(ref_label, {}).get("APE_mean_m"))
        }
        if not _ref_apes:
            return
        _topn = sorted(_ref_apes, key=_ref_apes.__getitem__)[:n]
        _topn_trajs: dict[str, list] = defaultdict(list)
        for _seq in _topn:
            for _lbl, _traj in seq_trajs[_seq].items():
                _topn_trajs[_lbl].append(_traj)
        _topn_metrics: dict[str, dict] = {
            _lbl: compute_metrics(
                pool_trajectories(_tl)["frames"],
                fps          = _avg([t.get("fps")          for t in _tl]),
                success_rate = _avg([t.get("success_rate") for t in _tl]),
            )
            for _lbl, _tl in _topn_trajs.items()
        }
        _preview = ", ".join(_topn[:3]) + (f" … ({len(_topn)} seqs)" if len(_topn) > 3 else "")
        print_table(_topn_metrics,
                    f"ZED — TOP-{len(_topn)} seqs by {ref_label} APE  [{_preview}]",
                    model_order)
        return _topn_metrics

    top15_metrics = _top_n_table("SpotterGPS+", n=15) if print_top15 else None
    if verbose:
        _top_n_table("SpotterGPS-", n=19)
        print_table(overall_metrics, "ZED — OVERALL (all sequences pooled)", model_order)

    # ── Save ──────────────────────────────────────────────────────────────────
    if save_outputs:
        eval_out.mkdir(parents=True, exist_ok=True)
        write_json({"dataset": "ZED", "overall": overall_metrics,
                    "by_area": area_metrics, "by_seq": seq_metrics},
                   eval_out / "zed_metrics.json")
        summary_png(
            {"Overall":  overall_metrics,
             "Gracia":   area_metrics.get("gracia", {}),
             "Guinardo": area_metrics.get("guinardo", {}),
             "Poblenou": area_metrics.get("poblenou", {})},
            model_order, title="ZED localization — summary",
            out_path=eval_out / "zed_summary.png",
        )
        overall_png(overall_metrics, model_order,
                    title="ZED — overall (all sequences)",
                    out_path=eval_out / "zed_overall.png")

    # ── HTML maps ─────────────────────────────────────────────────────────────
    if generate_maps and save_outputs:
        for seq, trajs in seq_trajs.items():
            _map_dir = zed_root / seq / ("results" if noise_labels else results_subdir)
            generate_html_map(trajs, _map_dir / "comparison.html")

    return overall_metrics, top15_metrics


def eval_dataset(
    dataset: str,
    sequences: list[dict],    # [{"base": Path, "label": str}]
    model_subset: list[str] | None,
    generate_maps: bool,
    eval_out: Path,
) -> dict[str, dict]:
    model_order = [s[0] for s in ALL_SCHEDULE if dataset in s[3]]
    if model_subset:
        model_order = [m for m in model_order if m in model_subset]

    all_seq_metrics: dict[str, dict[str, dict]] = {}
    all_model_trajs: dict[str, list] = defaultdict(list)

    for seq_info in sequences:
        base_path = seq_info["base"]
        label     = seq_info["label"]
        rd        = base_path / "results"
        if not rd.exists():
            print(f"  [{dataset}] No results/ at {base_path} — skipping")
            continue
        trajs = load_results_dir(rd, model_subset)
        if not trajs:
            continue
        for lbl, traj in trajs.items():
            all_model_trajs[lbl].append(traj)
        all_seq_metrics[label] = compute_all_metrics(trajs)
        print_table(all_seq_metrics[label], f"{dataset} — {label}", model_order)
        if generate_maps:
            generate_html_map(trajs, rd / "comparison.html")

    if not all_model_trajs:
        return {}

    overall: dict[str, dict] = {
        lbl: compute_metrics(
            pool_trajectories(traj_list)["frames"],
            fps          = _avg([t.get("fps")          for t in traj_list]),
            success_rate = _avg([t.get("success_rate") for t in traj_list]),
        )
        for lbl, traj_list in all_model_trajs.items()
    }
    print_table(overall, f"{dataset} — OVERALL (averaged)", model_order)

    eval_out.mkdir(parents=True, exist_ok=True)
    write_csv(overall, eval_out / f"{dataset.lower()}_overall.csv")
    for lbl, m in all_seq_metrics.items():
        write_csv(m, eval_out / f"{dataset.lower()}_{lbl}.csv")
    write_json({"dataset": dataset, "by_seq": all_seq_metrics, "overall": overall},
               eval_out / f"{dataset.lower()}_metrics.json")
    summary_png({"Overall": overall}, model_order,
                title=f"{dataset} localization — summary",
                out_path=eval_out / f"{dataset.lower()}_summary.png")
    overall_png(overall, model_order,
                title=f"{dataset} — overall",
                out_path=eval_out / f"{dataset.lower()}_overall.png")

    return overall


# ══════════════════════════════════════════════════════════════════════════════
#  NOISE ABLATION
# ══════════════════════════════════════════════════════════════════════════════

def noise_ablation(zed_root: Path, model_subset: list[str] | None, eval_out: Path):
    """
    For each noise level in NOISE_SUBDIRS:
      - load GPS-dependent models from that level's subdir, rest from results/
      - print overall table
    Also prints the top-15 SpotterGPS+ table (noise=0 only).
    Saves a line-plot of APE_mean_m and R@5m vs noise level for GPS-dependent models.
    """
    model_order = [s[0] for s in ALL_SCHEDULE if "ZED" in s[3]]
    if model_subset:
        model_order = [m for m in model_order if m in model_subset]
    gps_models = [m for m in model_order if m in GPS_DEPENDENT]

    noise_levels = sorted(NOISE_SUBDIRS)
    ablation: dict[int, dict[str, dict]] = {}

    for noise_m in noise_levels:
        subdir    = NOISE_SUBDIRS[noise_m]
        noise_lbl = GPS_DEPENDENT if noise_m > 0 else None
        overall, _ = eval_zed(
            zed_root, model_subset, generate_maps=False,
            eval_out=eval_out / subdir,
            results_subdir=subdir,
            noise_labels=noise_lbl,
            verbose=False,
            print_top15=False,
            save_outputs=False,
        )
        ablation[noise_m] = overall

    # ── Console output ────────────────────────────────────────────────────────
    print_table(ablation[0], "ZED — OVERALL (all models, GPS noise = 0 m)", model_order)
    for noise_m in noise_levels:
        print_table(
            {m: v for m, v in ablation[noise_m].items() if m in GPS_DEPENDENT},
            f"ZED — GPS-dependent models, noise σ = {noise_m} m",
            gps_models,
        )

    # ── Image: table 1 (all models, noise=0) + row of GPS tables per level ───
    from matplotlib.gridspec import GridSpec

    n_all  = len([m for m in model_order if m in ablation[0]])
    n_gps  = len([m for m in gps_models  if m in ablation[0]])
    n_lvls = len(noise_levels)

    row_h_all = max(3.5, n_all * 0.30 + 1.2)
    row_h_gps = max(2.5, n_gps * 0.30 + 1.2)
    fig_w = 26
    fig_h = row_h_all + row_h_gps
    fig = plt.figure(figsize=(fig_w, fig_h))
    gs  = GridSpec(2, n_lvls, figure=fig,
                   height_ratios=[row_h_all, row_h_gps],
                   hspace=0.08, wspace=0.05)

    # Row 0: overall all-models table spans all columns
    ax_all = fig.add_subplot(gs[0, :])
    _render_metrics_table(ax_all, ablation[0], model_order,
                          "ZED OVERALL — all models  (GPS noise = 0 m)")

    # Row 1: one GPS-only table per noise level
    for i, noise_m in enumerate(noise_levels):
        ax = fig.add_subplot(gs[1, i])
        gps_metrics = {m: v for m, v in ablation[noise_m].items() if m in GPS_DEPENDENT}
        _render_metrics_table(ax, gps_metrics, gps_models,
                              f"σ = {noise_m} m")

    out_tbl = eval_out / "noise_ablation_tables.png"
    out_tbl.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_tbl, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  [png]  → {out_tbl}")

    # ── Line plot: APE and recalls vs noise level ─────────────────────────────
    if not gps_models:
        return

    import cmocean
    xs     = noise_levels
    cmap   = cmocean.cm.haline
    colors = [cmap(i / max(len(gps_models) - 1, 1)) for i in range(len(gps_models))]

    fig_p, ax = plt.subplots(figsize=(7, 5))
    for model, color in zip(gps_models, colors):
        ys    = [ablation[n].get(model, {}).get("APE_mean_m") for n in xs]
        valid = [(x, y) for x, y in zip(xs, ys) if y is not None]
        if not valid:
            continue
        vx, vy = zip(*valid)
        ax.plot(vx, vy, marker="o", label=model, color=color, linewidth=2)

    ax.set_xlabel("GPS noise σ (m)", fontsize=11)
    ax.set_ylabel("APE (m)", fontsize=11)
    ax.set_xticks(xs)
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=9)
    fig_p.tight_layout()
    out_plt = eval_out / "noise_ablation_plot.png"
    fig_p.savefig(out_plt, dpi=150, bbox_inches="tight")
    plt.close(fig_p)
    print(f"  [png]  → {out_plt}")


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Localization results evaluation (read-only)")
    parser.add_argument("--datasets", nargs="+",
                        default=["ZED"],
                        help="Datasets to include (default: ZED)")
    parser.add_argument("--models", nargs="+", default=None,
                        help="Restrict to these model labels (default: all)")
    parser.add_argument("--maps", action="store_true",
                        help="Regenerate comparison HTML maps from saved JSONs")
    parser.add_argument("--noise", action="store_true",
                        help="Load GPS-dependent models from results_noise/ and the rest from results/")
    parser.add_argument("--noise-ablation", action="store_true",
                        help="Run GPS noise ablation across 0/5/10/20/30 m levels")
    args = parser.parse_args()

    datasets       = args.datasets
    model_subset   = args.models
    gen_maps       = args.maps
    results_subdir = "results_noise" if args.noise else "results"
    noise_labels   = GPS_DEPENDENT    if args.noise else None

    data_root = _REPO_ROOT / "data"
    eval_out  = _HERE / results_subdir
    eval_out.mkdir(parents=True, exist_ok=True)

    # ── Noise ablation mode — runs instead of normal eval ────────────────────
    if args.noise_ablation:
        t0 = time.perf_counter()
        noise_ablation(data_root / "zed", model_subset, _HERE)
        print(f"\nDone in {(time.perf_counter()-t0)/60:.1f} min\n")
        return

    model_order = [s[0] for s in ALL_SCHEDULE]
    if model_subset:
        model_order = [m for m in model_order if m in model_subset]

    t0 = time.perf_counter()
    cross: dict[str, dict[str, dict]] = {}

    if "ZED" in datasets:
        print(f"\n{'='*70}\n  DATASET: ZED\n{'='*70}")
        res, _ = eval_zed(data_root / "zed", model_subset, gen_maps, eval_out,
                          results_subdir=results_subdir, noise_labels=noise_labels)
        if res:
            cross["ZED"] = res

    if "MGL" in datasets:
        print(f"\n{'='*70}\n  DATASET: MGL\n{'='*70}")
        seqs = [{"base": data_root / "MGL" / loc, "label": loc} for loc in MGL_LOCS]
        res = eval_dataset("MGL", seqs, model_subset, gen_maps, eval_out)
        if res:
            cross["MGL"] = res

    if "Mapillary" in datasets:
        print(f"\n{'='*70}\n  DATASET: Mapillary\n{'='*70}")
        seqs = [{"base": data_root / "Mapillary" / city, "label": city}
                for city in MAPILLARY_CITIES]
        res = eval_dataset("Mapillary", seqs, model_subset, gen_maps, eval_out)
        if res:
            cross["Mapillary"] = res

    if "ORC" in datasets:
        print(f"\n{'='*70}\n  DATASET: ORC\n{'='*70}")
        orc_root = _REPO_ROOT / "data" / "OxfordRobotCar"
        seqs = [{"base": orc_root / s, "label": s} for s in ORC_SEQS]
        res = eval_dataset("ORC", seqs, model_subset, gen_maps, eval_out)
        if res:
            cross["ORC"] = res

    # ── Cross-dataset summary ─────────────────────────────────────────────────
    if len(cross) > 1:
        print(f"\n{'█'*70}\n  CROSS-DATASET SUMMARY\n{'█'*70}")
        for ds, m in cross.items():
            print_table(m, title=ds, model_order=model_order)
        summary_png(cross, model_order,
                    title="Cross-dataset localization summary",
                    out_path=eval_out / "cross_dataset_summary.png")
        write_json({"cross_dataset": cross}, eval_out / "cross_dataset_metrics.json")
        write_csv(
            {f"{ds}|{m}": v for ds, metrics in cross.items() for m, v in metrics.items()},
            eval_out / "cross_dataset_metrics.csv",
        )

    print(f"\nDone in {(time.perf_counter()-t0)/60:.1f} min  —  results in {eval_out}\n")


if __name__ == "__main__":
    main()
