"""
Spotter hyperparameter grid search.

Loads the Spotter engine ONCE per dataset, then sweeps all parameter
combinations across every configured model variant.  Results are printed
as a ranked table and saved as JSON.

Configure the block below, then:
    python spotter_grid_search.py
"""

# ══════════════════════════════════════════════════════════════════════════════
#  CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

DATASET    = "ZED"      # "Mapillary" | "MGL" | "ORC" | "ZED"
ZED_SEQ    = "10"       # ZED sequence folder (ignored for other datasets)
ZED_CAMERA = "left"     # "left" | "right"
CITY       = "Barcelona"    # Mapillary only
LOC        = "avignon"      # MGL only
SEQUENCE   = "gygkNE2o14yUOCPX0hUo0g"  # MGL Mapillary sequence ID
SEQ        = "2014-05-19-13-20-57"      # ORC sequence
CAMERA     = None                       # ORC camera (None = default)

# Which model variants to run.
# "all" runs all five; or pass a subset list.
MODELS = "all"  # "all" | list of: "single" "gps_on" "gps_on_nokf" "gps_off" "gps_off_nokf"

NUM_FRAMES = "all"   # frames to subsample per run (None = all, but much slower)

# ── Grid axes ─────────────────────────────────────────────────────────────────
# Each list is one axis; the full Cartesian product is evaluated.
PERCENTILE_EXIT_VALUES    = [50, 70, 100]           # calibration threshold percentile
EARLY_EXIT_VALUES         = [1, 3]            # min candidates before LightGlue stops
GLOBAL_PREFILTER_K_VALUES = [5, 20, 40, None]       # NetVLAD shortlist size
MAX_CONF_VALUES           = [0.20]   # PnP confidence gate (lower = stricter)
SEARCH_RADIUS_VALUES      = [10, 20, 38.0]         # base search radius in metres
PNP_MARGIN_VALUES         = [22.0]   # jump-filter margin in metres

# ── Output ────────────────────────────────────────────────────────────────────
SAVE_DIR = None   # None → auto: <seq>/results/  |  or explicit Path string

# ══════════════════════════════════════════════════════════════════════════════

import sys
import itertools
import json
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent        # features/
_REPO = _HERE.parent
for _p in [str(_REPO), str(_HERE),
           str(_HERE / "models"), str(_HERE / "datasets")]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import spotter_wrapper
from spotter_wrapper import spotter_sequential_run
from spotter import Spotter
from utils import (
    extract_metrics,
    load_sequence as _load_seq_mapillary,
    load_sequence_mgl,
    load_sequence_orc, median_gps_noise_orc,
    load_sequence_zed,
    get_zed_gsv_dir,
)

# ── All model variants ────────────────────────────────────────────────────────
_ALL_VARIANTS = [
    # (label,          mode,      use_kf)
    ("single",         "single",  False),
    ("gps_on",         "gps_on",  True),
    ("gps_on_nokf",    "gps_on",  False),
    ("gps_off",        "gps_off", True),
    ("gps_off_nokf",   "gps_off", False),
]


def _resolve_variants():
    if MODELS == "all":
        return _ALL_VARIANTS
    return [v for v in _ALL_VARIANTS if v[0] in MODELS]


def _patch_loader(dataset, base_path, seq_id=None, camera=None):
    # The second positional arg to load_sequence is `verbose`. Forward it explicitly
    # so that verbose=False suppresses per-run sequence loading messages.
    if dataset == "Mapillary":
        spotter_wrapper.load_sequence = lambda p, _=True, **k: _load_seq_mapillary(p, **k)
    elif dataset == "MGL":
        spotter_wrapper.load_sequence = (
            lambda p, _=True, **k: load_sequence_mgl(p, sequence_id=seq_id, **k)
        )
    elif dataset == "ORC":
        _sd, _cam = base_path, camera
        spotter_wrapper.load_sequence = (
            lambda p, _=True, **k: load_sequence_orc(_sd, camera=_cam, **k)
        )
    elif dataset == "ZED":
        _sd, _cam = base_path, camera or "left"
        spotter_wrapper.load_sequence = (
            lambda p, v=True, **k: load_sequence_zed(_sd, camera=_cam, verbose=v, **k)
        )


def _build_engine(base_path, features_folder=None):
    engine = Spotter(
        features_folder=features_folder or str(base_path / "features"),
        building_restriction=False,
        use_netvlad=True,
        detection_threhold=0.1,
        filter_threshold=0.1,
        force_cpu=False,
    )
    engine.load_database()
    return engine


def _run_combo(engine, base_path, prior_noise_m, variant, combo):
    label, mode, use_kf = variant
    pexit, eec, gpk, max_conf, sr_m, pnp_m = combo

    # "single" = independent per-frame with GPS prior, no state chaining, no KF.
    # spotter_sequential_run with mode="gps_on" and use_kf=False achieves this:
    # each frame gets a fresh GPS prior; the jump filter guards the GPS→pred gap.
    _seq_mode = "gps_on" if mode == "single" else mode
    _use_kf   = False     if mode == "single" else use_kf

    t0 = time.perf_counter()
    result = spotter_sequential_run(
        base_path,
        num_frames=None if NUM_FRAMES == "all" else NUM_FRAMES,
        mode=_seq_mode,
        prior_noise_m=prior_noise_m,
        building_restriction=False,
        eval=False,
        plot=False,
        log=False,
        verbose=False,
        max_conf=max_conf,
        search_radius_meters=sr_m,
        global_prefilter_k=gpk,
        use_kf=_use_kf,
        engine=engine,
        percentile_exit=pexit,
        early_exit_candidates=eec,
        pnp_margin_m=pnp_m,
    )
    elapsed = time.perf_counter() - t0

    n_total = result.get("frames_total", 0)
    n_ok    = result.get("frames_localized", 0)
    metrics = extract_metrics(result)
    fps     = n_total / elapsed if elapsed > 0 else 0.0

    return {
        "variant":               label,
        "mode":                  mode,
        "use_kf":                use_kf,
        "percentile_exit":       pexit,
        "early_exit_candidates": eec,
        "global_prefilter_k":    gpk,
        "max_conf":              max_conf,
        "search_radius_m":       sr_m,
        "pnp_margin_m":          pnp_m,
        "mean_error_m":          metrics.get("mean_error_m"),
        "median_error_m":        metrics.get("median_error_m"),
        "R@3m":                  metrics.get("R@3m", 0.0),
        "R@5m":                  metrics.get("R@5m", 0.0),
        "R@10m":                 metrics.get("R@10m", 0.0),
        "success_rate":          n_ok / n_total * 100 if n_total else 0.0,
        "fps":                   fps,
        "elapsed_s":             elapsed,
    }


def _print_table(rows, title=""):
    if not rows:
        print("  (no results)")
        return
    rows = sorted(rows, key=lambda r: r["mean_error_m"] if r["mean_error_m"] is not None else 1e9)
    c = 10
    hdr = (f"{'pexit':>{c}} {'eec':>{c}} {'gpk':>{c}} {'max_conf':>{c}} "
           f"{'sr_m':>{c}} {'pnp_m':>{c}} "
           f"{'mean_err':>{c}} {'R@3m':>{c}} {'R@5m':>{c}} {'R@10m':>{c}} "
           f"{'rate%':>{c}} {'fps':>{c}}")
    bar = "=" * len(hdr)
    if title:
        print(f"\n{bar}\n  {title}\n{bar}")
    else:
        print(f"\n{bar}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows[:10]:
        me = f"{r['mean_error_m']:.1f}" if r["mean_error_m"] is not None else "  —"
        print(f"{r['percentile_exit']:>{c}} {r['early_exit_candidates']:>{c}} "
              f"{str(r['global_prefilter_k']):>{c}} {r['max_conf']:>{c}.2f} "
              f"{r['search_radius_m']:>{c}.1f} {r['pnp_margin_m']:>{c}.1f} "
              f"{me:>{c}} {r['R@3m']:>{c}.1f} {r['R@5m']:>{c}.1f} {r['R@10m']:>{c}.1f} "
              f"{r['success_rate']:>{c}.1f} {r['fps']:>{c}.2f}")
    print(bar)
    best = rows[0]
    print(f"  Best → pexit={best['percentile_exit']}  eec={best['early_exit_candidates']}  "
          f"gpk={best['global_prefilter_k']}  max_conf={best['max_conf']}  "
          f"sr={best['search_radius_m']}m  pnp={best['pnp_margin_m']}m  "
          f"mean_err={best['mean_error_m']:.1f}m  R@5m={best['R@5m']:.1f}%")


def run_grid_search(dataset, base_path, prior_noise_m, features_folder=None, out_dir=None):
    variants = _resolve_variants()
    grid = list(itertools.product(
        PERCENTILE_EXIT_VALUES,
        EARLY_EXIT_VALUES,
        GLOBAL_PREFILTER_K_VALUES,
        MAX_CONF_VALUES,
        SEARCH_RADIUS_VALUES,
        PNP_MARGIN_VALUES,
    ))
    n_combos = len(grid)
    n_total  = len(variants) * n_combos

    print(f"\n{'='*70}")
    print(f"  Spotter grid search — {dataset}  prior_noise={prior_noise_m:.1f}m")
    print(f"  {len(variants)} variant(s) × {n_combos} combos = {n_total} runs")
    print(f"  (NUM_FRAMES={NUM_FRAMES})")
    print(f"{'='*70}\n")

    print("Loading Spotter engine (once for all runs)…")
    engine = _build_engine(base_path, features_folder)
    print("Engine ready.\n")

    all_results = {}
    run_idx = 0
    t_global = time.perf_counter()

    for variant in variants:
        label, mode, use_kf = variant
        rows = []
        print(f"\n{'─'*60}")
        print(f"  Variant: {label}  (mode={mode}  use_kf={use_kf})")
        print(f"{'─'*60}")

        for combo in grid:
            run_idx += 1
            pexit, eec, gpk, max_conf, sr_m, pnp_m = combo
            print(f"  [{run_idx}/{n_total}] pexit={pexit} eec={eec} gpk={gpk} "
                  f"max_conf={max_conf} sr={sr_m}m pnp={pnp_m}m … ", end="", flush=True)

            try:
                row = _run_combo(engine, base_path, prior_noise_m, variant, combo)
                me  = f"{row['mean_error_m']:.1f}m" if row["mean_error_m"] is not None else "—"
                print(f"mean={me}  R@5m={row['R@5m']:.1f}%  "
                      f"rate={row['success_rate']:.0f}%  fps={row['fps']:.2f}")
                rows.append(row)
            except Exception as exc:
                print(f"ERROR: {exc}")

        all_results[label] = rows
        _print_table(rows, title=f"{label}  TOP-10")

    elapsed_total = time.perf_counter() - t_global
    print(f"\nTotal grid search time: {elapsed_total/60:.1f} min")

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        save_path = out_dir / f"gridsearch_{dataset}_{Path(base_path).name}.json"
        with open(save_path, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"Results saved → {save_path}")

    return all_results


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":

    if DATASET == "Mapillary":
        _base = Path(f"../data/Mapillary/{CITY}")
        _patch_loader("Mapillary", _base)
        _out  = Path(SAVE_DIR) if SAVE_DIR else _base / "results"
        run_grid_search("Mapillary", _base, prior_noise_m=10.0, out_dir=_out)

    elif DATASET == "MGL":
        _base = Path(f"../data/MGL/{LOC}")
        _patch_loader("MGL", _base, seq_id=SEQUENCE)
        _out  = Path(SAVE_DIR) if SAVE_DIR else _base / "results"
        run_grid_search("MGL", _base, prior_noise_m=10.0, out_dir=_out)

    elif DATASET == "ORC":
        from datasets.orc import ORC_ROOT, DEFAULT_CAMERA as _DEF_CAM
        _cam     = CAMERA or _DEF_CAM
        _seq_dir = ORC_ROOT / SEQ
        _noise   = median_gps_noise_orc(_seq_dir, _cam)
        _feats   = None
        print(f"ORC  sequence='{SEQ}'  camera={_cam}  GPS noise={_noise:.1f}m")
        _patch_loader("ORC", _seq_dir, camera=_cam)
        _out = Path(SAVE_DIR) if SAVE_DIR else _seq_dir / "results"
        run_grid_search("ORC", _seq_dir, prior_noise_m=_noise, out_dir=_out)

    elif DATASET == "ZED":
        _zed_root = Path("../data/zed")
        _base     = _zed_root / ZED_SEQ
        _gsv_dir  = get_zed_gsv_dir(_base)
        _feats    = str(_gsv_dir / "features")
        _entries  = load_sequence_zed(_base, camera=ZED_CAMERA, verbose=True)
        _noise    = float(np.median([e["gps_accuracy_m"] for e in _entries]))
        print(f"ZED  seq='{ZED_SEQ}'  camera={ZED_CAMERA}  GPS noise={_noise:.1f}m")
        _patch_loader("ZED", _base, camera=ZED_CAMERA)
        _out = Path(SAVE_DIR) if SAVE_DIR else _base / "results"
        run_grid_search("ZED", _base, prior_noise_m=_noise,
                        features_folder=_feats, out_dir=_out)

    else:
        raise ValueError(f"Unknown DATASET '{DATASET}'.")
