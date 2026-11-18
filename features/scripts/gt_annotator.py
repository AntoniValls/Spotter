#!/usr/bin/env python3
"""
ZED Ground Truth Annotator
===========================
For each keypoint in GT.txt, scrub through frames to find the matching one.
Then interpolate to generate gt_manual.csv for every frame.

Usage:
    python features/scripts/gt_annotator.py --seq 09
    open http://localhost:5000

Workflow:
  1. For each keypoint shown on the map, use <- -> (or A/D) to scrub frames
     until the image matches that location.
  2. Press Enter (or click Assign) to confirm and move to the next keypoint.
  3. When all keypoints are assigned, click "Interpolate & Save".

Output: data/zed/{seq}/gt_manual.csv  (frame_id, gt_lat, gt_lon)
"""

import argparse
import csv
import os
import signal
import socket
import threading
from pathlib import Path

from flask import Flask, jsonify, request, send_file

app = Flask(__name__)

# ── Repo root detection ───────────────────────────────────────────────────────
def _find_root(start: Path) -> Path:
    p = start.resolve()
    for _ in range(6):
        if (p / "data" / "zed").exists():
            return p
        p = p.parent
    raise RuntimeError("Cannot find repo root (data/zed not found)")

_ROOT     = _find_root(Path(__file__).parent)
DATA_ROOT = _ROOT / "data" / "zed"

# ── Global state ──────────────────────────────────────────────────────────────
SEQUENCE   = None
FRAMES     = []    # list of {frame_id, image, gps_lat, gps_lon}
KEYPOINTS  = []    # list of {lat, lon, name} from GT.txt for this sequence
ASSIGNS    = {}    # keypoint_idx (int) -> frame_idx (int)
ANNOT_FILE = None


# ── Data helpers ──────────────────────────────────────────────────────────────

def load_frames(seq: str):
    rows = []
    with open(DATA_ROOT / seq / "data.csv") as f:
        for row in csv.DictReader(f):
            rows.append({
                "frame_id": int(row["frame_id"]),
                "image":    row["image_left"],
                "gps_lat":  float(row["gps_lat"]) if row.get("gps_lat") else None,
                "gps_lon":  float(row["gps_lon"]) if row.get("gps_lon") else None,
            })
    return rows


def load_keypoints(seq: str):
    points, in_seq = [], False
    with open(DATA_ROOT / "GT.txt") as f:
        for line in f:
            parts = line.strip().split("\t")
            if not parts or parts[0] == "type":
                continue
            if len(parts) >= 4 and parts[3] == seq:
                in_seq = True
            elif len(parts) >= 4 and parts[3] and in_seq:
                break
            if in_seq and parts[0] == "T":
                points.append({
                    "lat":  float(parts[1]),
                    "lon":  float(parts[2]),
                    "name": parts[3] if len(parts) > 3 else "",
                })
    return points


def load_assignments(seq: str):
    path = DATA_ROOT / seq / "gt_assigns.csv"
    assigns = {}
    if path.exists():
        with open(path) as f:
            for row in csv.DictReader(f):
                assigns[int(row["keypoint_idx"])] = int(row["frame_idx"])
    return assigns


def save_assignments(seq: str, assigns: dict):
    path = DATA_ROOT / seq / "gt_assigns.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["keypoint_idx", "frame_idx"])
        for ki in sorted(assigns.keys()):
            w.writerow([ki, assigns[ki]])


def interpolate_and_save(seq: str, frames: list, keypoints: list, assigns: dict):
    """
    Build gt_manual.csv for every frame by linear interpolation between
    assigned keypoint frames.  Before the first / after the last assigned
    keypoint the position is extended (nearest neighbour).
    """
    if not assigns:
        return 0

    # Sort by frame_idx so interpolation is in temporal order
    sorted_assigns = sorted(assigns.items(), key=lambda kv: kv[1])
    # (frame_idx, lat, lon) anchors
    anchors = [(fi, keypoints[ki]["lat"], keypoints[ki]["lon"])
               for ki, fi in sorted_assigns]

    all_fids = [f["frame_id"] for f in frames]
    result   = {}

    for fid in all_fids:
        # Find surrounding anchors
        lo = max(((f, la, lo) for f, la, lo in anchors if f <= fid), key=lambda x: x[0], default=None)
        hi = min(((f, la, lo) for f, la, lo in anchors if f >= fid), key=lambda x: x[0], default=None)

        if lo is None:
            result[fid] = {"lat": hi[1], "lon": hi[2]}
        elif hi is None:
            result[fid] = {"lat": lo[1], "lon": lo[2]}
        elif lo[0] == hi[0]:
            result[fid] = {"lat": lo[1], "lon": lo[2]}
        else:
            t = (fid - lo[0]) / (hi[0] - lo[0])
            result[fid] = {
                "lat": lo[1] + t * (hi[1] - lo[1]),
                "lon": lo[2] + t * (hi[2] - lo[2]),
            }

    path = DATA_ROOT / seq / "gt_manual.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame_id", "gt_lat", "gt_lon"])
        for fid in sorted(result.keys()):
            w.writerow([fid, f"{result[fid]['lat']:.8f}", f"{result[fid]['lon']:.8f}"])

    return len(result)


# ── Flask routes ──────────────────────────────────────────────────────────────

@app.route("/")
def index():
    if KEYPOINTS:
        clat = sum(k["lat"] for k in KEYPOINTS) / len(KEYPOINTS)
        clon = sum(k["lon"] for k in KEYPOINTS) / len(KEYPOINTS)
    else:
        clat, clon = 0.0, 0.0
    html = HTML_TEMPLATE
    html = html.replace("__SEQ__",        SEQUENCE)
    html = html.replace("__N_FRAMES__",   str(len(FRAMES)))
    html = html.replace("__N_KP__",       str(len(KEYPOINTS)))
    html = html.replace("__CENTER_LAT__", str(clat))
    html = html.replace("__CENTER_LON__", str(clon))
    html = html.replace("__ANNOT_FILE__", str(ANNOT_FILE))
    return html


@app.route("/api/data")
def api_data():
    return jsonify({
        "sequence":   SEQUENCE,
        "n_frames":   len(FRAMES),
        "keypoints":  KEYPOINTS,
        "assigns":    {str(k): v for k, v in ASSIGNS.items()},
        "annot_file": str(ANNOT_FILE),
    })


@app.route("/api/image/<int:frame_idx>")
def api_image(frame_idx):
    img_path = DATA_ROOT / SEQUENCE / FRAMES[frame_idx]["image"]
    return send_file(str(img_path), mimetype="image/png")


@app.route("/api/assign", methods=["POST"])
def api_assign():
    body     = request.get_json()
    kp_idx   = int(body["keypoint_idx"])
    fr_idx   = int(body["frame_idx"])
    ASSIGNS[kp_idx] = fr_idx
    save_assignments(SEQUENCE, ASSIGNS)
    return jsonify({"ok": True, "assigned": len(ASSIGNS), "total": len(KEYPOINTS)})


@app.route("/api/unassign", methods=["POST"])
def api_unassign():
    kp_idx = int(request.get_json()["keypoint_idx"])
    ASSIGNS.pop(kp_idx, None)
    save_assignments(SEQUENCE, ASSIGNS)
    return jsonify({"ok": True})


@app.route("/api/interpolate", methods=["POST"])
def api_interpolate():
    n = interpolate_and_save(SEQUENCE, FRAMES, KEYPOINTS, ASSIGNS)
    return jsonify({"ok": True, "frames_written": n, "path": str(ANNOT_FILE)})


@app.route("/shutdown", methods=["POST"])
def shutdown():
    def _kill():
        import time; time.sleep(0.4)
        os.kill(os.getpid(), signal.SIGINT)
    threading.Thread(target=_kill, daemon=True).start()
    return jsonify({"ok": True})


# ── HTML ──────────────────────────────────────────────────────────────────────

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>GT Annotator - seq __SEQ__</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<style>
* { box-sizing:border-box; margin:0; padding:0; }
body { font-family:monospace; background:#1a1a1a; color:#ddd; height:100vh;
       display:flex; flex-direction:column; }

/* top bar */
#topbar { display:flex; align-items:center; gap:10px; padding:5px 12px;
          background:#111; border-bottom:1px solid #333; flex-shrink:0; font-size:12px; }
#topbar h1 { font-size:14px; color:#aaa; white-space:nowrap; }
#prog-wrap  { flex:1; background:#333; height:7px; border-radius:4px; overflow:hidden; min-width:60px; }
#prog-bar   { height:100%; background:#4caf50; transition:width .2s; }
#prog-text  { color:#888; white-space:nowrap; }
#save-path  { color:#555; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; max-width:300px; }
.tbtn { padding:3px 10px; border-radius:3px; cursor:pointer; font-family:monospace;
        font-size:12px; border:1px solid; }
#btn-interp { background:#1a4060; border-color:#3a7ab0; color:#9cf; }
#btn-interp:hover { background:#255080; }
#btn-shut   { background:#401a1a; border-color:#b03a3a; color:#f99; }
#btn-shut:hover { background:#602020; }

/* layout */
#main { display:flex; flex:1; overflow:hidden; }

/* left: keypoint list */
#sidebar { width:220px; overflow-y:auto; background:#141414;
           border-right:1px solid #333; flex-shrink:0; }
.kp-item { padding:7px 10px; cursor:pointer; border-bottom:1px solid #222;
           font-size:11px; line-height:1.5; }
.kp-item:hover { background:#1e1e1e; }
.kp-item.active { background:#1a2a1a; border-left:3px solid #4caf50; }
.kp-item.done   { color:#4caf50; }
.kp-item.active.done { background:#1a2a1a; }
.kp-num  { font-weight:bold; color:#888; }
.kp-coord { color:#555; font-size:10px; }
.kp-frame { color:#4caf50; }

/* center: image */
#img-panel { flex:1; display:flex; flex-direction:column; border-right:1px solid #333; }
#img-wrap  { flex:1; display:flex; align-items:center; justify-content:center; background:#000; overflow:hidden; }
#frame-img { max-width:100%; max-height:100%; object-fit:contain; }
#img-ctrl  { background:#111; border-top:1px solid #333; padding:7px 12px;
             display:flex; align-items:center; gap:8px; font-size:13px; }
#img-ctrl button { background:#2a2a2a; color:#ccc; border:1px solid #444;
                   padding:3px 12px; cursor:pointer; border-radius:3px; font-family:monospace; font-size:13px; }
#img-ctrl button:hover { background:#3a3a3a; }
#frame-num { color:#aaa; min-width:80px; text-align:center; }
#frame-input { width:70px; background:#222; border:1px solid #444; color:#ddd;
               padding:3px 6px; font-family:monospace; font-size:13px; text-align:center; }
#btn-assign { background:#1a4020; border:1px solid #4caf50; color:#9f9;
              padding:3px 14px; cursor:pointer; border-radius:3px; font-family:monospace; font-size:13px; }
#btn-assign:hover { background:#255030; }
#btn-undo { background:#2a1a1a; border:1px solid #855; color:#f99;
            padding:3px 10px; cursor:pointer; border-radius:3px; font-family:monospace; font-size:13px; }

/* right: map */
#map { width:380px; flex-shrink:0; }
</style>
</head>
<body>

<div id="topbar">
  <h1>seq __SEQ__</h1>
  <div id="prog-wrap"><div id="prog-bar" style="width:0%"></div></div>
  <span id="prog-text">0 / __N_KP__ keypoints</span>
  <span id="save-path">-> __ANNOT_FILE__</span>
  <button id="btn-interp" class="tbtn" onclick="interpolateAndSave()">Interpolate &amp; Save All</button>
  <button id="btn-shut"   class="tbtn" onclick="shutdown()">Stop server</button>
</div>

<div id="main">

  <!-- keypoint list -->
  <div id="sidebar" id="kp-list"></div>

  <!-- image viewer -->
  <div id="img-panel">
    <div id="img-wrap"><img id="frame-img" src="" alt=""></div>
    <div id="img-ctrl">
      <button onclick="stepFrame(-10)">&#171;10</button>
      <button onclick="stepFrame(-1)">&#8249;</button>
      <span id="frame-num">0 / __N_FRAMES__</span>
      <button onclick="stepFrame(1)">&#8250;</button>
      <button onclick="stepFrame(10)">10&#187;</button>
      &nbsp;|&nbsp;
      <input id="frame-input" type="number" min="0" max="__N_FRAMES__" value="0"
             onchange="jumpToFrame(parseInt(this.value))" title="Type frame number">
      &nbsp;
      <button id="btn-assign" onclick="assignCurrent()">Assign &#8594;</button>
      <button id="btn-undo"   onclick="undoCurrent()">Undo</button>
    </div>
  </div>

  <!-- map -->
  <div id="map"></div>

</div>

<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<script>
const N_FRAMES = __N_FRAMES__;
const N_KP     = __N_KP__;

let keypoints = [], assigns = {}, curKp = 0, curFrame = 0;

// ── map ───────────────────────────────────────────────────────────────────────
const map = L.map("map", {center:[__CENTER_LAT__, __CENTER_LON__], zoom:17});
L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png",
  {attribution:"(c) OpenStreetMap", maxZoom:21, maxNativeZoom:19}).addTo(map);

const routeLine  = L.polyline([], {color:"#3a8fd0", weight:2, opacity:.6}).addTo(map);
const kpLayer    = L.layerGroup().addTo(map);
let   activeKpMarker = null;

function renderMap() {
  kpLayer.clearLayers();
  if (keypoints.length) routeLine.setLatLngs(keypoints.map(k => [k.lat, k.lon]));

  keypoints.forEach((kp, i) => {
    const isCur  = i === curKp;
    const isDone = assigns[i] !== undefined;
    const color  = isCur ? "#fff" : isDone ? "#4caf50" : "#888";
    const radius = isCur ? 8 : 5;
    const marker = L.circleMarker([kp.lat, kp.lon], {
      radius, color, fillColor: color, fillOpacity: isCur ? 1 : 0.6,
      weight: isCur ? 3 : 1,
    }).addTo(kpLayer);
    marker.bindTooltip(`KP ${i+1}` + (isDone ? ` → frame ${assigns[i]}` : ""), {permanent:false});
    if (isCur) {
      map.panTo([kp.lat, kp.lon], {animate:true, duration:0.2});
      activeKpMarker = marker;
    }
  });
}

// ── sidebar ───────────────────────────────────────────────────────────────────
function renderSidebar() {
  const el = document.getElementById("sidebar");
  el.innerHTML = "";
  keypoints.forEach((kp, i) => {
    const done = assigns[i] !== undefined;
    const div  = document.createElement("div");
    div.className = "kp-item" + (i===curKp?" active":"") + (done?" done":"");
    div.innerHTML =
      '<span class="kp-num">KP ' + (i+1) + '</span>' +
      (done ? ' <span class="kp-frame">frame ' + assigns[i] + '</span>' : '') +
      '<br><span class="kp-coord">' + kp.lat.toFixed(6) + ', ' + kp.lon.toFixed(6) + '</span>';
    div.onclick = () => selectKp(i);
    el.appendChild(div);
  });
  // Scroll active item into view
  const active = el.querySelector(".active");
  if (active) active.scrollIntoView({block:"nearest"});
}

function updateProgress() {
  const n = Object.keys(assigns).length;
  document.getElementById("prog-bar").style.width = (n/N_KP*100) + "%";
  document.getElementById("prog-text").textContent = n + " / " + N_KP + " keypoints";
}

// ── frame navigation ──────────────────────────────────────────────────────────
function showFrame(idx) {
  curFrame = Math.max(0, Math.min(N_FRAMES - 1, idx));
  document.getElementById("frame-img").src = "/api/image/" + curFrame;
  document.getElementById("frame-num").textContent = curFrame + " / " + (N_FRAMES-1);
  document.getElementById("frame-input").value = curFrame;
}

function stepFrame(delta) { showFrame(curFrame + delta); }
function jumpToFrame(n)   { showFrame(n); }

// ── keypoint selection ────────────────────────────────────────────────────────
function selectKp(i) {
  curKp = i;
  // Jump to assigned frame if exists, else try to guess (spread evenly)
  if (assigns[i] !== undefined) {
    showFrame(assigns[i]);
  } else {
    // Start from the last assigned frame (or 0 if nothing assigned yet)
    let startFrame = 0;
    for (let j = i - 1; j >= 0; j--) {
      if (assigns[j] !== undefined) { startFrame = assigns[j]; break; }
    }
    showFrame(startFrame);
  }
  renderSidebar();
  renderMap();
}

function assignCurrent() {
  assigns[curKp] = curFrame;
  fetch("/api/assign", {
    method:"POST", headers:{"Content-Type":"application/json"},
    body: JSON.stringify({keypoint_idx: curKp, frame_idx: curFrame})
  });
  updateProgress();
  renderSidebar();
  renderMap();
  // Advance to next unassigned keypoint
  for (let i = curKp + 1; i < N_KP; i++) {
    if (assigns[i] === undefined) { selectKp(i); return; }
  }
  // All done — stay on last
  renderSidebar();
}

function undoCurrent() {
  delete assigns[curKp];
  fetch("/api/unassign", {
    method:"POST", headers:{"Content-Type":"application/json"},
    body: JSON.stringify({keypoint_idx: curKp})
  });
  updateProgress();
  renderSidebar();
  renderMap();
}

// ── export ────────────────────────────────────────────────────────────────────
function interpolateAndSave() {
  if (Object.keys(assigns).length === 0) { alert("No keypoints assigned yet."); return; }
  fetch("/api/interpolate", {method:"POST"})
    .then(r => r.json())
    .then(d => alert("Saved " + d.frames_written + " frames to:\\n" + d.path));
}

function shutdown() {
  if (!confirm("Stop the annotation server?")) return;
  fetch("/shutdown", {method:"POST"}).catch(()=>{});
  document.body.innerHTML = '<p style="color:#888;padding:40px;font-family:monospace">Server stopped. Close this tab.</p>';
}

// ── keyboard ──────────────────────────────────────────────────────────────────
document.addEventListener("keydown", e => {
  if (document.activeElement === document.getElementById("frame-input")) return;
  if (e.key === "ArrowLeft"  || e.key === "a") { e.preventDefault(); stepFrame(-1); }
  if (e.key === "ArrowRight" || e.key === "d") { e.preventDefault(); stepFrame(1); }
  if (e.key === "ArrowLeft"  && e.shiftKey)    { e.preventDefault(); stepFrame(-10); }
  if (e.key === "ArrowRight" && e.shiftKey)    { e.preventDefault(); stepFrame(10); }
  if (e.key === "Enter")   assignCurrent();
  if (e.key === "u" || e.key === "U") undoCurrent();
  if ((e.ctrlKey||e.metaKey) && e.key==="z") { e.preventDefault(); undoCurrent(); }
  if (e.key === "ArrowUp")   { e.preventDefault(); selectKp(Math.max(0, curKp-1)); }
  if (e.key === "ArrowDown") { e.preventDefault(); selectKp(Math.min(N_KP-1, curKp+1)); }
});

// ── init ──────────────────────────────────────────────────────────────────────
fetch("/api/data").then(r => r.json()).then(d => {
  keypoints = d.keypoints;
  assigns   = {};
  for (const [k,v] of Object.entries(d.assigns)) assigns[parseInt(k)] = v;

  // Find first unassigned keypoint
  let start = 0;
  for (let i = 0; i < N_KP; i++) {
    if (assigns[i] === undefined) { start = i; break; }
    start = i;
  }

  updateProgress();
  selectKp(start);
});
</script>
</body>
</html>
"""


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    global SEQUENCE, FRAMES, KEYPOINTS, ASSIGNS, ANNOT_FILE

    parser = argparse.ArgumentParser(description="ZED GT Annotator")
    parser.add_argument("--seq",  required=True, help="Sequence ID, e.g. 09")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()

    SEQUENCE   = args.seq
    FRAMES     = load_frames(SEQUENCE)
    KEYPOINTS  = load_keypoints(SEQUENCE)
    ASSIGNS    = load_assignments(SEQUENCE)
    ANNOT_FILE = DATA_ROOT / SEQUENCE / "gt_manual.csv"

    n_done = len(ASSIGNS)
    print(f"\n{'='*60}")
    print(f"  Sequence  : {SEQUENCE}")
    print(f"  Frames    : {len(FRAMES)}")
    print(f"  Keypoints : {len(KEYPOINTS)}  |  Assigned: {n_done}  |  Remaining: {len(KEYPOINTS)-n_done}")
    print(f"  Save path : {ANNOT_FILE}")
    print(f"{'='*60}")

    port = args.port
    while True:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                break
        print(f"  Port {port} in use, trying {port + 1}...")
        port += 1

    print(f"\n  Open http://localhost:{port} in your browser\n")
    app.run(host="0.0.0.0", port=port, debug=False)


if __name__ == "__main__":
    main()
