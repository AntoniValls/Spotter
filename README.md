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
│   ├── tracker.py        sequential logic for live use: prior -> engine -> jump gate -> KF (+ VIO motion model) -> adaptive radius
│   ├── live.py           the live runner: loads the database, runs the tracker (own process), opens the dev UI
│   ├── runners.py        offline sequence runners (spotter_single_run / spotter_sequential_run)
│   ├── kalman.py         2D Kalman filter + PnP-quality measurement noise
│   └── gate.py           jump-gate acceptance test
├── io/                   frames.py (V4L2 / recorded), gps.py (SensorServer), vio.py (VIO poses), zed_sequence.py, utils.py
├── devui/                dev UI (Dear ImGui): live view + F11 dockable panels (Camera, Trajectory, Playback, Data, Config)
├── params.py             every tunable of the live runner: defaults, ranges, tooltips (-> config/spotter.yaml)
├── geo.py geometry.py    UTM / haversine, camera + 3D geometry helpers
├── metrics.py            APE / recall evaluation          viz.py   plotting helpers
├── netvlad.py            NetVLAD wrapper (needs modules/Hierarchical-Localization)
└── paths.py              repo-relative locations (data/, modules/, config/) — nothing depends on the cwd
apps/                     thin entry points: live.py, build_database.py
vio/                      offline Sqrt-VINS replay tool (C++): recording -> VIO poses CSV (build steps below)
experiments/              paper-only code (not part of the package)
├── run_zed.py            run Spotter / ZED baselines over the recorded sequences, save trajectories + maps
├── zed_dataset/          stats, GT annotator, coverage map, track viewer
├── evaluation/           eval.py (Table II aggregation), report, APE interpolation, trajectory plots
├── figures/              paper figures
└── ablations/            grid search, GPS-off experiments
config/  docs/            spotter.yaml (parameters), viture_luma_pro.json (camera), vio/ (VIO calibration),
                          api_keys.env(.example), paper PDF
data/  modules/           NOT in git: databases + poses; third-party code (LightGlue, Hierarchical-Localization,
                          mapinmeters, map-anything, lang_segment_anything, sqrt_vins)
```

## Installation on a new machine
Tested on Ubuntu 22.04, Python 3.10, an NVIDIA GPU (RTX 4060, 8 GB). `data/`, `modules/` and the API key are not in
git, so a fresh clone needs steps 2-4 below before anything runs.

**1. Clone**
```bash
sudo apt install git python3-venv python3-dev
git clone git@github.com:AntoniValls/Spotter.git && cd Spotter     # private repo: your GitHub access is needed
git checkout develop                                               # the branch with the live runner and dev UI
```

**2. Third-party code into `modules/`** (the commits used here; newer ones are untested)
```bash
mkdir -p modules && cd modules
git clone https://github.com/cvg/LightGlue.git                 && git -C LightGlue checkout 5a650c4
git clone https://github.com/cvg/Hierarchical-Localization.git && git -C Hierarchical-Localization checkout c13273b   # NetVLAD
git clone https://github.com/gustavovelascoh/mapinmeters.git   && git -C mapinmeters checkout c872947                # map extents
cd ..
```
Only for building databases (step 6): `map-anything` (facebookresearch/map-anything @ 3d10cf7) and
`lang_segment_anything` (luca-medeiros/lang-segment-anything @ 918043e), cloned the same way into `modules/`.

**3. Runtime environment** (`.venv`)
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126   # pick the cuXXX index for your driver
pip install -r requirements.txt
pip install -e modules/LightGlue          # SuperPoint + LightGlue (also installs kornia)
pip install -e . --no-deps                # the spotter package itself
pip install -r requirements-ui.txt        # the dev UI window (imgui-bundle 1.5.2): a wheel on Linux x86-64 + Python 3.10-3.12, built from source elsewhere (Jetson: see below)
python -c "import spotter, lightglue; print('core ok')" && python apps/live.py --help
python -c "import imgui_bundle; print('dev UI ok')"
```
If the last line fails, the runner still works: it falls back to the headless text report (`--no-display`) until the UI
package installs. Model weights (SuperPoint, LightGlue, NetVLAD) download on first use, so the first run needs internet.

**4. Data** (not in git). Copy it from the machine where it was built, or rebuild it (step 6):
```bash
rsync -av user@old-machine:~/Documents/Spotter/data/ data/      # gsv_images/<area>/{features,images,...}, vio/*.csv, zed/
```
Recordings (e.g. Viture sequences with `frames.txt`, `img/`, `imu.txt`) live wherever you keep them; pass the folder
with `--sequence`.

**5. Run the live runner**
```bash
python apps/live.py --features data/gsv_images/<area>/features --mode gps_off \
    --sequence <recording-dir> --start <lat>,<lon> [--vio data/vio/<recording>.csv]
```
`--start` is the true start position (GPS-free mode has no other way to know it). The window opens at once with the
trajectory on OpenStreetMap and the camera; **F11** toggles the dockable dev UI (Camera, Trajectory, Playback, Data,
and the Config panels), **Space** pauses, **.** steps one frame, **Esc** quits. `--no-display` runs headless with a
text report (also what happens without a display). All parameters: `config/spotter.yaml` (see Config below). The GPS-free
mode downloads the OSM road graph once and caches it in `data/osm_cache` (Overpass is flaky: it retries and falls back to
a mirror; `--spatial-filter euclidean` avoids the download).

The paper experiments are separate: `python -m experiments.run_zed` (edit `MODEL` / `ZED_SEQ` at the top; needs `data/zed/<seq>`).

**6. Optional: build a database for a new area** (needs a Google Cloud key with Street View Static + Geocoding)
```bash
python3 -m venv .venv-build && source .venv-build/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
grep -v '^opencv-python$' requirements.txt | grep -v '^#' | pip install -r /dev/stdin
pip install -e modules/LightGlue -e modules/map-anything -e modules/lang_segment_anything
pip install -r requirements-build.txt && pip install -e . --no-deps
cp config/api_keys.env.example config/api_keys.env      # then put GOOGLE_CLOUD_API_KEY=... in it
python apps/build_database.py --area <name> --lat <lat> --lon <lon> --radius 0.15      # all three stages
```
Stages can run alone (`--download`, `--segment`, `--extract`; only `--download` needs `--lat/--lon`). If the GPU runs out
of memory (MapAnything needs about 5 GB with SuperPoint and NetVLAD), run `--extract` as its own command.

**7. Optional: VIO poses from a recording** (the motion model for GPS-free mode; builds the C++ tool in `vio/`)
```bash
sudo apt install build-essential cmake libeigen3-dev libopencv-dev libboost-system-dev libboost-filesystem-dev \
                 libboost-thread-dev libboost-date-time-dev
# the Sqrt-VINS estimator is third-party LGPL code, taken from SmartGaze3's vendor/ folder (it has the BgVio front end):
mkdir -p modules/sqrt_vins && cp -r <SmartGaze3>/vendor/sqrt_vins/{ov_core,ov_srvins,LICENSE,ReadMe.md} modules/sqrt_vins/
cmake -S vio -B vio/build && cmake --build vio/build -j
vio/build/vio_replay <recording-dir> config/vio/estimator_config.yaml data/vio/<recording>.csv
```
The calibration in `config/vio/` is the `default` Viture glasses set from SmartGaze3; use the one of your glasses.

### Jetson Orin (aarch64): what is different
Reported working on an Orin with **JetPack 7.2** (`/etc/nv_tegra_release` says `R39`), Ubuntu 24.04, CUDA 13.2, Python 3.12, headless
over ssh at about 5-6 FPS, and with the dev UI window built from source (see below). `./run_mataro.sh` at the repo root runs the Mataro
recording GPS-free; edit its recording path if yours differs.
Steps 1-3 and 5 above apply; these differ:

- **PyTorch must be the build for the Orin.** The generic wheel (`torch ...+cu126`) starts with the warning *"No published PyTorch CUDA
  builds ... support this GPU"* and, worse, **SuperPoint returns 0 keypoints on the GPU** with no error, so the run later crashes in LightGlue
  (`IndexError: max(): Expected reduction dim 1 to have non-zero size`). On JetPack 7.2 (CUDA 13.2) a community guide
  ([field notes](https://github.com/iuliaferoli/jetson-jp7.2-install), not official) uses the `cu132` index:
  ```bash
  export CUDA_HOME=/usr/local/cuda-13.2 PATH=/usr/local/cuda-13.2/bin:$PATH LD_LIBRARY_PATH=/usr/local/cuda-13.2/lib64:$LD_LIBRARY_PATH
  pip uninstall -y torch torchvision torchaudio && pip cache purge
  pip install --pre torch       --extra-index-url https://download.pytorch.org/whl/cu132
  pip install --pre torchvision --extra-index-url https://download.pytorch.org/whl/cu132
  python -c "import torch; x=torch.randn(1024,1024,device='cuda'); print(torch.__version__, torch.cuda.get_device_capability(0), (x@x).sum())"
  ```
  That check must print `+cu132`, `(8, 7)` and a number, with no warning (`torch.cuda.is_available()` alone proves nothing). After it,
  SuperPoint gives about the same number of keypoints on `cuda` as on `cpu`. A later `pip install -r requirements.txt` can replace this build
  with the generic one; re-check `torch.__version__`. If `import torch` reports a missing `libnvpl` or `libcudss`, the guide installs them from
  NVIDIA's apt repo. For JetPack 6 (`R36`) the route differs (Python 3.10, NVIDIA's `jp6/cu126` index): not tried here.
- **NetVLAD weights may not download.** `cvg-data.inf.ethz.ch` can time out from the board (`TimeoutError` while loading
  `VGG16-NetVLAD-Pitts30K`). Copy the file from a machine that has it (555 MB):
  ```bash
  ssh nvidia@<jetson> "mkdir -p ~/.cache/torch/hub/netvlad"
  scp ~/.cache/torch/hub/netvlad/VGG16-NetVLAD-Pitts30K.mat nvidia@<jetson>:~/.cache/torch/hub/netvlad/
  ```
- **The dev UI window builds from source on the Orin, and works.** `imgui-bundle` 1.5.2 has no aarch64 wheel, so
  `pip install -r requirements-ui.txt` compiles it, and stops at *"Xinerama headers not found"* until the X11 development packages are installed:
  ```bash
  sudo apt install libxinerama-dev libxcursor-dev libxi-dev libxrandr-dev libgl1-mesa-dev
  CMAKE_BUILD_PARALLEL_LEVEL=2 nohup pip install -v -r requirements-ui.txt > ui_build.log 2>&1 &   # detached: survives an ssh drop
  tail -f ui_build.log
  ```
  The compile is slow (the last stage is link-time optimization, eight `lto1-ltrans` processes using all cores; on a 16 GB board memory stayed
  below 5 GB) and prints nothing in pip's normal output, so use `-v` and do not interrupt it. The window needs the board's screen: from ssh run
  `DISPLAY=:0 ./run_mataro.sh`. Without the package the runner still works: it prints the text report (`--no-display`, the default over ssh).
- **Paths:** write `~/Documents/...` with the slash; `~Documents/...` is not expanded by the shell.

**Troubleshooting**
- *Out of GPU memory while building a database*: run `--extract` as its own command (see step 6).
- *Overpass 502 "server at capacity"*: wait, or set `OVERPASS_URL=https://host/api,https://host2/api` (comma-separated mirrors).
- *`pip install -r requirements-ui.txt` fails*: `imgui-bundle==1.5.2` has wheels only for Linux x86-64 with Python 3.10-3.12 (check
  `python --version` and `uname -m`); on other platforms pip compiles it and needs the X11 development packages (Jetson: see the section above).
  Everything else works without it, headless.
- *The window does not open over ssh*: there is no display; use `--no-display`.

## Config
- `config/spotter.yaml`: every tunable of the live runner (search radius, gate, Kalman, VIO, matching ...; `spotter/params.py` lists them with ranges and tooltips). Edit it, or change values live in the dev UI (Config menu) and press Save; command-line flags (`--radius`, `--prefilter-k`, `--vio-sigma`, `--spatial-filter`) override it. `--config` selects another file.
- `config/api_keys.env` (gitignored; copy from `api_keys.env.example`): one `NAME=value` per service, read through
  `spotter.apikeys.get_api_key`. Currently `GOOGLE_CLOUD_API_KEY` (Street View Static + Geocoding, used by the DB build).
- `config/viture_luma_pro.json`: Viture camera intrinsics + radtan distortion (from the Kalibr calibration in SmartGaze3).

## Status
- [x] Pruned to Spotter + the self-recorded ZED dataset (baselines, ORC/MGL/Mapillary removed; see b8d9868)
- [x] ZED SDK removed; recorded ZED data is read from CSV + PNG (`spotter/io/zed_sequence.py`)
- [x] Restructured to the Fig. 2 layout (mechanical move: no function bodies changed)
- [x] Live runner + dev UI (`apps/live.py`), run end-to-end on a recorded Viture sequence with the Mataro database
- [ ] Parity run on a recorded sequence, `gps_on` and `gps_off` (needs `data/`) -> save as golden reference
- [ ] Split `online/engine.py` into `database/`, `retrieval.py`, `matching.py`, `pose.py`, `engine.py`
- [ ] Unify `online/runners.py` and `online/tracker.py` into one sequential tracker
