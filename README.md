# Spotter

Visual localization from geo-referenced building-facade landmarks (SuperPoint + LightGlue + PnP),
usable with or without GPS. Paper: [`features/docs/2608.23290v1.pdf`](features/docs/2608.23290v1.pdf).

This repo was extracted from `PCPP-IRI/features/` (the navigation pipeline stays there).
The module documentation is in [`features/README.md`](features/README.md).

## Layout
```
features/   Spotter engine, baselines, datasets, evaluation, scripts   (verbatim from PCPP-IRI)
core/       geo.py        lat/lon <-> UTM helpers (+ OSM segmentation)
inout/      utils.py      pkl database / image loading helpers
viz/        features_viz.py  plotting helpers
config/     SN16094143.conf  ZED-2i calibration, only needed to read the recorded ZED paper dataset
```
Entry points are run from inside `features/` (paths like `../data/...` are relative to it):
`cd features && python localization.py`.

## External pieces (not in git)
`modules/LightGlue`, `modules/lang_segment_anything` (optional), `modules/mapinmeters`,
`data/` (GSV feature databases, sequences) — see `.gitignore`.

## Status / TODO
- [x] Extract features module into its own repo (imports verified statically; not yet run end-to-end here)
- [ ] Re-create the Python env and external modules on this laptop, run a sequence to confirm parity
- [ ] Replace ZED dependencies (`features/grab_and_play/playback.py`, optional pyzed path in `scripts/ORC_compare.py`; capture script intentionally not migrated) with Viture
- [ ] Real-time runner
