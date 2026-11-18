"""
solve_gps_off.py — GPS-off performance playground.

Edit EXPERIMENTS to add/remove strategies, then run:
    python solve_gps_off.py                   # all seqs, all experiments
    python solve_gps_off.py --exp sigma_q_fix # single experiment
    python solve_gps_off.py --seq 02 17       # specific sequences only
    python solve_gps_off.py --exp A B --seq 02 17 --save
"""

import sys
import json
import math
import argparse
import time
from pathlib import Path
from collections import defaultdict

_FEAT = Path(__file__).resolve().parent        # features/
_REPO = _FEAT.parent                           # repo root
for _p in [str(_REPO), str(_FEAT), str(_FEAT / "models"), str(_FEAT / "datasets")]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
from utils import load_sequence_zed, get_zed_gsv_dir, haversine_distance
import spotter_wrapper as _sw
from spotter_wrapper import spotter_sequential_run

ZED_ROOT   = _REPO / "data" / "zed"
SEQ2ZONE   = json.loads((ZED_ROOT / "seq2zone.json").read_text())
RESULTS_DIR = _FEAT / "evaluation" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ── Shared Spotter config (matches localization.py defaults for ZED/gps_off) ──
BASE_CFG = dict(
    mode                = "gps_off",
    max_conf            = 0.20,
    search_radius_meters= 38.0,
    global_prefilter_k  = 40,
    percentile_exit     = 70,
    early_exit_candidates = 3,
    pnp_margin_m        = 22.0,
    use_kf              = True,
    eval                = False,
    plot                = False,
    log                 = False,
    verbose             = False,
    # playground knobs
    sigma_q_scale       = 1.0,
    kf_gate_mult        = 3.0,
    use_road_graph      = True,
)

# ── Experiments — add your own here ───────────────────────────────────────────
# Each entry: (label, description, param-overrides-on-top-of-BASE_CFG)
EXPERIMENTS: dict[str, tuple[str, dict]] = {

    "baseline": (
        "Original σ_q (per-frame), road-graph ON",
        dict(sigma_q_scale=1.0, kf_gate_mult=3.0, use_road_graph=True,
             # revert adaptive σ_q: use fixed per-frame noise by setting scale to reproduce old formula
             # actual revert needs sigma_q_revert flag — kept here for reference
             ),
    ),

    "sigma_q_fix": (
        "Adaptive σ_q ∝ √(T_since_fix · dt), road-graph ON  ← current code",
        dict(sigma_q_scale=1.0, kf_gate_mult=3.0, use_road_graph=True),
    ),

    "wider_gate": (
        "Adaptive σ_q + KF gate at 5σ",
        dict(sigma_q_scale=1.0, kf_gate_mult=5.0, use_road_graph=True),
    ),

    "no_graph": (
        "Adaptive σ_q + simple radius search (no road-graph)",
        dict(sigma_q_scale=1.0, kf_gate_mult=3.0, use_road_graph=False),
    ),

    "no_graph_wider_gate": (
        "Adaptive σ_q + no road-graph + 5σ gate",
        dict(sigma_q_scale=1.0, kf_gate_mult=5.0, use_road_graph=False),
    ),

    "large_radius": (
        "Adaptive σ_q + search radius 60m",
        dict(sigma_q_scale=1.0, kf_gate_mult=3.0, use_road_graph=True,
             search_radius_meters=60.0),
    ),

    "lower_conf": (
        "Adaptive σ_q + looser confidence gate (max_conf=0.30)",
        dict(sigma_q_scale=1.0, kf_gate_mult=3.0, use_road_graph=True,
             max_conf=0.30),
    ),

    "more_candidates": (
        "Adaptive σ_q + more prefilter candidates (k=60)",
        dict(sigma_q_scale=1.0, kf_gate_mult=3.0, use_road_graph=True,
             global_prefilter_k=60),
    ),

    "sigma_scale_2": (
        "σ_q × 2 (extra-wide KF uncertainty)",
        dict(sigma_q_scale=2.0, kf_gate_mult=3.0, use_road_graph=True),
    ),

    "combo_best": (
        "Adaptive σ_q × 2 + 5σ gate + large radius",
        dict(sigma_q_scale=2.0, kf_gate_mult=5.0, use_road_graph=True,
             search_radius_meters=55.0),
    ),
}

# ─────────────────────────────────────────────────────────────────────────────

def _haversine_m(lat1, lon1, lat2, lon2):
    R = 6_371_000.0
    f1, f2 = math.radians(lat1), math.radians(lat2)
    df = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(df/2)**2 + math.cos(f1)*math.cos(f2)*math.sin(dl/2)**2
    return 2 * R * math.asin(math.sqrt(max(0.0, a)))


def _interpolate(result_dict):
    """Linear interpolation of failed frames (mirrors localization.py)."""
    import math as _math
    frame_items = sorted(
        [(k, v) for k, v in result_dict.items()
         if isinstance(v, dict) and "_seq_order" in v],
        key=lambda x: x[1]["_seq_order"],
    )
    if not frame_items:
        return
    orders = np.array([v["_seq_order"] for _, v in frame_items], dtype=float)
    lats   = np.array([v.get("lat", np.nan) for _, v in frame_items], dtype=float)
    lons   = np.array([v.get("lon", np.nan) for _, v in frame_items], dtype=float)
    valid  = np.isfinite(lats) & np.isfinite(lons)
    if valid.sum() < 2:
        return
    interp_lats = np.interp(orders, orders[valid], lats[valid])
    interp_lons = np.interp(orders, orders[valid], lons[valid])
    for i, (k, v) in enumerate(frame_items):
        if not valid[i]:
            lat_i, lon_i = float(interp_lats[i]), float(interp_lons[i])
            result_dict[k]["lat"] = lat_i
            result_dict[k]["lon"] = lon_i
            result_dict[k]["interpolated"] = True
            gt_lat = v.get("gt_lat")
            gt_lon = v.get("gt_lon")
            if gt_lat is not None and gt_lon is not None:
                result_dict[k]["error_d"] = _haversine_m(lat_i, lon_i, gt_lat, gt_lon)


def _ape_metrics(result_dict):
    """Compute APE mean/median and R@3/5/10m from a result_dict."""
    errors = [
        v["error_d"]
        for v in result_dict.values()
        if isinstance(v, dict) and v.get("error_d") is not None
    ]
    if not errors:
        return dict(ape=float("nan"), med=float("nan"),
                    r3=0.0, r5=0.0, r10=0.0, n=0)
    e = np.array(errors)
    return dict(
        ape  = float(np.mean(e)),
        med  = float(np.median(e)),
        r3   = float(np.mean(e <= 3)  * 100),
        r5   = float(np.mean(e <= 5)  * 100),
        r10  = float(np.mean(e <= 10) * 100),
        n    = len(e),
    )


def run_experiment(exp_name: str, seqs: list[str], verbose_seqs=False) -> dict:
    """Run one experiment on the given sequences. Returns {seq: metrics}."""
    _, overrides = EXPERIMENTS[exp_name]
    cfg = {**BASE_CFG, **overrides}

    seq_results = {}
    for seq in seqs:
        seq_dir = ZED_ROOT / seq
        if not seq_dir.exists():
            print(f"  [skip] {seq} — directory not found")
            continue

        gsv_dir = get_zed_gsv_dir(seq_dir)
        feats   = str(gsv_dir / "features")

        entries = load_sequence_zed(seq_dir, verbose=False)
        noise   = float(np.median([e["gps_accuracy_m"] for e in entries]))

        # Patch the loader so spotter_sequential_run uses ZED format (same as localization.py)
        _sd = seq_dir
        _sw.load_sequence = lambda p, *a, **k: load_sequence_zed(_sd, camera="left", **k)

        t0 = time.time()
        res = spotter_sequential_run(
            seq_dir,
            features_folder=feats,
            prior_noise_m=noise,
            **cfg,
        )
        elapsed = time.time() - t0

        _interpolate(res)
        m = _ape_metrics(res)
        m["elapsed_s"] = elapsed
        seq_results[seq] = m

        zone = SEQ2ZONE.get(seq, "?")
        print(f"    seq {seq:>2} ({zone:<9})  "
              f"APE={m['ape']:6.1f}m  Med={m['med']:6.1f}m  "
              f"R@10={m['r10']:5.1f}%  ({elapsed:.0f}s)")

    return seq_results


def print_comparison(all_results: dict[str, dict[str, dict]],
                     seqs: list[str],
                     save_path: Path | None = None):
    """Print a side-by-side comparison table. all_results[exp_name][seq] = metrics."""
    exp_names = list(all_results.keys())

    # zone grouping
    zones = defaultdict(list)
    for s in seqs:
        zones[SEQ2ZONE.get(s, "?")].append(s)

    lines = []
    header = f"{'Seq':<5} {'Zone':<10}" + "".join(f"  {e[:16]:>16}" for e in exp_names)
    lines.append("=" * len(header))
    lines.append(header)
    lines.append("-" * len(header))

    def _row(seq, results_by_exp, label=None):
        tag = label or seq
        row = f"{tag:<5} {SEQ2ZONE.get(seq, '?'):<10}"
        for en in exp_names:
            m = results_by_exp.get(en, {}).get(seq, {})
            ape = m.get("ape", float("nan"))
            row += f"  {ape:>15.1f}m" if np.isfinite(ape) else f"  {'—':>16}"
        return row

    for seq in seqs:
        lines.append(_row(seq, all_results))

    lines.append("-" * len(header))

    # Zone summaries
    for zone, zseqs in sorted(zones.items()):
        zone_row = f"{'':5} {zone+' (avg)':<10}"
        for en in exp_names:
            vals = [all_results.get(en, {}).get(s, {}).get("ape", float("nan"))
                    for s in zseqs]
            vals = [v for v in vals if np.isfinite(v)]
            avg  = float(np.mean(vals)) if vals else float("nan")
            zone_row += f"  {avg:>15.1f}m" if np.isfinite(avg) else f"  {'—':>16}"
        lines.append(zone_row)

    lines.append("=" * len(header))

    # Overall
    overall_row = f"{'ALL':<5} {'':10}"
    for en in exp_names:
        vals = [all_results.get(en, {}).get(s, {}).get("ape", float("nan"))
                for s in seqs]
        vals = [v for v in vals if np.isfinite(v)]
        avg  = float(np.mean(vals)) if vals else float("nan")
        overall_row += f"  {avg:>15.1f}m" if np.isfinite(avg) else f"  {'—':>16}"
    lines.append(overall_row)

    # R@10m overall
    r10_row = f"{'R@10m':<5} {'':10}"
    for en in exp_names:
        # weighted R@10 across sequences (frame-weighted)
        total_r10 = total_n = 0
        for s in seqs:
            m = all_results.get(en, {}).get(s, {})
            n = m.get("n", 0)
            r10 = m.get("r10", 0.0)
            if n > 0:
                total_r10 += r10 * n
                total_n   += n
        avg_r10 = total_r10 / total_n if total_n > 0 else float("nan")
        r10_row += f"  {avg_r10:>14.1f}%" if np.isfinite(avg_r10) else f"  {'—':>16}"
    lines.append(r10_row)
    lines.append("=" * len(header))

    # Experiment key
    lines.append("")
    lines.append("Experiments:")
    for en in exp_names:
        desc, _ = EXPERIMENTS[en]
        lines.append(f"  {en:<22} {desc}")

    text = "\n".join(lines)
    print("\n" + text + "\n")

    if save_path:
        save_path.write_text(text)
        print(f"Saved → {save_path}")


def main():
    parser = argparse.ArgumentParser(description="GPS-off playground")
    parser.add_argument("--exp",  nargs="+", default=None,
                        help="Experiment names to run (default: all)")
    parser.add_argument("--seq",  nargs="+", default=None,
                        help="Sequence IDs to test (default: all)")
    parser.add_argument("--save", action="store_true",
                        help="Save comparison table to evaluation/results/")
    args = parser.parse_args()

    seqs = args.seq or sorted(SEQ2ZONE.keys())
    exps = args.exp or list(EXPERIMENTS.keys())

    bad = [e for e in exps if e not in EXPERIMENTS]
    if bad:
        print(f"Unknown experiments: {bad}")
        print(f"Available: {list(EXPERIMENTS.keys())}")
        sys.exit(1)

    print(f"\nSequences : {seqs}")
    print(f"Experiments: {exps}\n")

    all_results: dict[str, dict[str, dict]] = {}
    for en in exps:
        desc, _ = EXPERIMENTS[en]
        print(f"\n{'─'*60}")
        print(f"  [{en}]  {desc}")
        print(f"{'─'*60}")
        all_results[en] = run_experiment(en, seqs)

    save_path = None
    if args.save:
        tag = "_".join(exps) if len(exps) <= 3 else f"{len(exps)}exps"
        save_path = RESULTS_DIR / f"gps_off_playground_{tag}.txt"

    print_comparison(all_results, seqs, save_path=save_path)


if __name__ == "__main__":
    main()
