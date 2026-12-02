# Spotter

Visual localization from geo-referenced building-facade landmarks (SuperPoint + LightGlue + PnP), usable with or
without GPS. Paper: [`docs/2608.23290v1.pdf`](docs/2608.23290v1.pdf). Research code; the repo layout follows
**Fig. 2 of the paper**.

```
spotter/                  the package (pip install -e . --no-deps)
├── offline/              Fig. 2 top: build the geo-referenced facade database
│   ├── build.py          orchestrator: sampling -> segmentation -> features -> geo-referencing  (GSV_exploitation)
│   ├── georef.py         MapAnything depth -> 3D landmarks, altitude optimisation
│   └── add_netvlad.py    add NetVLAD global descriptors to existing database pickles
├── online/               Fig. 2 bottom: per-frame localization
│   ├── engine.py         Spotter: cascaded retrieval -> LightGlue matching -> SQPnP   (to be split, see below)
│   ├── tracker.py        sequential logic for live use: prior -> engine -> jump gate -> KF -> adaptive radius
│   ├── runners.py        offline sequence runners (spotter_single_run / spotter_sequential_run)
│   ├── kalman.py         2D Kalman filter + PnP-quality measurement noise
│   └── gate.py           jump-gate acceptance test
├── io/                   frames.py (V4L2 / recorded), gps.py (SensorServer), zed_sequence.py (recorded ZED dataset), utils.py
├── geo.py geometry.py    UTM / haversine, camera + 3D geometry helpers
├── metrics.py            APE / recall evaluation          viz.py   plotting helpers
├── netvlad.py            NetVLAD wrapper (needs modules/Hierarchical-Localization)
└── paths.py              repo-relative locations (data/, modules/, config/) — nothing depends on the cwd
apps/                     thin entry points: live.py, build_database.py
experiments/              paper-only code (not part of the package)
├── run_zed.py            run Spotter / ZED baselines over the recorded sequences, save trajectories + maps
├── zed_dataset/          stats, GT annotator, coverage map, track viewer
├── evaluation/           eval.py (Table II aggregation), report, APE interpolation, trajectory plots
├── figures/              paper figures
└── ablations/            grid search, GPS-off experiments
config/  docs/            calibrations (ZED SN16094143.conf, Viture viture_luma_pro.json), api_keys.env(.example), paper PDF
data/  modules/           NOT in git: databases + sequences; LightGlue, mapinmeters, Hierarchical-Localization,
                          map-anything, lang_segment_anything
```

## Run (from anywhere)
```bash
source .venv/bin/activate
python -m experiments.run_zed                  # Spotter on data/zed/<seq>  (edit MODEL / ZED_SEQ at the top)
python apps/live.py --help                     # live camera / recorded-sequence replay
source .venv-build/bin/activate                # offline build env (requirements-build.txt)
python apps/build_database.py --help
```

## Config
- `config/spotter.yaml`: every tunable of the live runner (search radius, gate, Kalman, VIO, matching ...; `spotter/params.py` lists them with ranges and tooltips). Edit it, or change values live in the dev UI (Config menu) and press Save; command-line flags (`--radius`, `--prefilter-k`, `--vio-sigma`, `--spatial-filter`) override it. `--config` selects another file.
- `config/api_keys.env` (gitignored; copy from `api_keys.env.example`): one `NAME=value` per service, read through
  `spotter.apikeys.get_api_key`. Currently `GOOGLE_CLOUD_API_KEY` (Street View Static + Geocoding, used by the DB build).
- `config/viture_luma_pro.json`: Viture camera intrinsics + radtan distortion (from the Kalibr calibration in SmartGaze3).

## Environments
- `.venv` — runtime: `requirements.txt` (+ `pip install -e . --no-deps`)
- `.venv-build` — offline DB build: adds MapAnything + LangSAM, see `requirements-build.txt`

## Status
- [x] Pruned to Spotter + the self-recorded ZED dataset (baselines, ORC/MGL/Mapillary removed; see b8d9868)
- [x] ZED SDK removed; recorded ZED data is read from CSV + PNG (`spotter/io/zed_sequence.py`)
- [x] Restructured to the Fig. 2 layout (mechanical move: no function bodies changed)
- [x] Live runner written (`apps/live.py`) — untested end-to-end
- [ ] Parity run on a recorded sequence, `gps_on` and `gps_off` (needs `data/`) -> save as golden reference
- [ ] Split `online/engine.py` into `database/`, `retrieval.py`, `matching.py`, `pose.py`, `engine.py`
- [ ] Unify `online/runners.py` and `online/tracker.py` into one sequential tracker
