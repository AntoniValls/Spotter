# Features Module

This module benchmarks visual localization models — **Spotter** (our method) against baselines (OSMLoc, OrienterNet, ORB-SLAM3, etc.) across multiple datasets (Mapillary, MGL, ORC, and self-recorded sequences).

---

## Directory Structure

```
features/
├── localization.py          # Unified entry point — set DATASET + MODEL and run
├── utils.py                 # Shared utilities (geo, camera, evaluation, loaders)
│
├── models/                  # One file per localization model
│   ├── spotter.py           # Core Spotter engine (SuperPoint + LightGlue + PnP)
│   ├── spotter_wrapper.py   # High-level runners for Spotter
│   ├── orienternet_wrapper.py
│   ├── osmloc.py            # OSMLoc — covers MGL, ORC, and Mapillary datasets
│   └── mapanything_wrapper.py
│
├── datasets/                # Dataset-specific loaders and wrappers
│   ├── orc.py               # Oxford RobotCar (intrinsics, INS loader, GSV pipeline)
│   └── mgl.py               # MGL — Map-Guided Localization dataset
│
├── descriptors/             # Feature extraction tools
│   ├── netvlad.py           # NetVLAD global descriptor wrapper (hloc backbone)
│   └── add_netvlad_to_pkls.py  # Batch-add NetVLAD descriptors to existing pkl files
│
└── scripts/                 # One-shot / data preparation scripts
    ├── ORC_compare.py       # Side-by-side comparison of methods on ORC
    ├── ORC_orbslam3.py      # ORB-SLAM3 stereo runner on ORC
    ├── mapillary_retrieve.py # Download a Mapillary sequence (images + metadata)
    └── gsv_exploit.py       # Build a GSV reference database for Spotter
```

---

## Quick Start

Configure `DATASET`, `MODEL`, and `MODE` at the top of `localization.py`, then:

```bash
cd features && python localization.py
```

**DATASET** options: `"Mapillary"` | `"MGL"` | `"ORC"`

**MODEL** options: `"Spotter"` | `"OrienterNet"` | `"OSMLoc"` | `"NoiseSweep"` | `"GridSearch"`

**MODE** options (Spotter / OrienterNet only): `"single"` | `"gps_on"` | `"gps_off"`

---

## Models

### Spotter (`models/spotter.py` + `models/spotter_wrapper.py`)

Our localization engine. Matches SuperPoint keypoints from a query image against a GSV reference database using LightGlue, then solves PnP for position + orientation.

Key features:
- Global descriptor prefilter (mean-pooled SuperPoint, cosine similarity)
- Heading filter (disabled automatically at intersections)
- Optional building restriction via OSM footprints
- Sequential mode: propagates position prior across frames for GPS-denied operation

| Runner | Description |
|---|---|
| `spotter_single_run()` | Localize every frame independently — recommended with GPS |
| `spotter_sequential_run()` | Trajectory run with state propagation — recommended GPS-denied |
| `spotter_grid_search()` | Hyperparameter sweep over calibration thresholds |

### OrienterNet (`models/orienternet_wrapper.py`)

Wraps [OrienterNet](https://github.com/facebookresearch/OrienterNet) — matches a perspective image against an OSM-derived tile. Supports sequential belief accumulation via `RigidAligner`.

### OSMLoc (`models/osmloc.py`)

Wraps [OSMLoc](https://github.com/facebookresearch/OSMLoc) — cross-view geo-localization using OSM map tiles. Supports all three datasets through custom DataModules:

| Dataset | Notes |
|---|---|
| MGL | Uses native `MapillaryDataModule`; requires `dump.json` + `tiles.pkl` per scene |
| ORC | Custom `ORCDataModule` reading INS CSV; run `--prepare` once to download OSM tiles |
| Mapillary | Custom `MapillarySpotterDataModule` reading `metadata.json`; run `--prepare` once |

Standalone usage:
```bash
cd features
python models/osmloc.py --dataset orc --prepare   # download tiles once
python models/osmloc.py --dataset orc
python models/osmloc.py --dataset mapillary --city Barcelona
python models/osmloc.py --dataset mgl --scenes berlin paris
```

Requires `modules/OSMLoc/checkpoints/osmloc_small.ckpt` — download from Google Drive (see file header).

---

## Datasets

### Oxford RobotCar (`datasets/orc.py`)

Exposes `ORC_ROOT`, `ORC_INTRINSICS`, `DEFAULT_CAMERA`, `_ins_path()`, `_images_dir()`.
Used by Spotter, OrienterNet, OSMLoc, and ORB-SLAM3 runners.

### MGL (`datasets/mgl.py`)

Exposes bounding boxes and GSV pipeline helpers for the 13 MGL cities.

---

## Descriptors

### NetVLAD (`descriptors/netvlad.py`)

Wraps hloc's VGG16-NetVLAD-Pitts30K model for 4096-D global descriptors. Used by Spotter as an optional global prefilter when descriptors are stored in the pkl database.

```bash
# Batch-add NetVLAD to an existing feature database
cd /path/to/repo && python features/descriptors/add_netvlad_to_pkls.py \
    --features_dir data/Barcelona/features
```

---

## Scripts

| Script | Description |
|---|---|
| `scripts/ORC_compare.py` | Plot side-by-side trajectory comparison of Spotter, OrienterNet, OSMLoc on ORC |
| `scripts/ORC_orbslam3.py` | Run ORB-SLAM3 stereo on an ORC sequence and evaluate against INS ground truth |
| `scripts/mapillary_retrieve.py` | Download a Mapillary sequence: images + metadata JSON + GPS CSV |
| `scripts/gsv_exploit.py` | Build the GSV reference database for a city (download → segment → extract) |

---

## Shared Utilities (`utils.py`)

| Function / Class | Description |
|---|---|
| `haversine_distance()` | Great-circle distance between two lat/lon points (metres) |
| `load_sequence()` | Load Mapillary metadata JSON for a city (perspective images only) |
| `load_sequence_mgl()` | Load MGL sequence from `dump.json` |
| `load_sequence_orc()` | Load ORC sequence from INS CSV |
| `median_gps_noise_orc()` | Estimate GPS noise from INS trajectory for prior calibration |
| `AdaptiveThresholds` | Adjusts search radius and score thresholds based on success/failure streaks |
| `filter_results()` | Accept/reject a localization result using score and jump-distance thresholds |
| `evaluate()` | Compute and save position/orientation error metrics (R@Xm, R@Xdeg, mean error) |
| `extract_metrics()` | Extract a metrics dict from a result without saving to disk |

---

## Evaluation Metrics

- **Position error** (metres): R@1m, R@3m, R@5m, R@10m, mean, median
- **Orientation error** (degrees): R@1°, R@3°, R@5°, R@10°, mean, median
- **Segment success rate** (%): fraction of trajectory segments with ≥1 successful localization
- **FPS**: processing throughput

Results are saved as JSON under `data/<dataset>/<sequence>/results/`.
