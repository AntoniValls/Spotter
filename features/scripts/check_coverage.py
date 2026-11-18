"""
Visual coverage checker: ZED GPS tracks vs GSV panorama database.

Generates  data/zed/coverage.html  — open in a browser.

Layers (all togglable):
  • One polyline per ZED sequence  (GT positions, GPS fallback)
  • GSV panoramas per zone         (circle markers, coloured by zone)
"""

import sys
import pickle
import os
from pathlib import Path

_HERE = Path(__file__).resolve().parent   # features/scripts/
_FEAT = _HERE.parent                       # features/
_REPO = _FEAT.parent                       # repo root
for _p in [str(_REPO), str(_FEAT), str(_FEAT / "datasets"), str(_FEAT / "models")]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

import folium
from folium import FeatureGroup, LayerControl, Element
from utils import load_sequence_zed

# ── Config ────────────────────────────────────────────────────────────────────
ZED_DATA_DIR = _REPO / "data" / "zed"
GSV_ROOT     = ZED_DATA_DIR / "gsv_images"
OUT_HTML     = ZED_DATA_DIR / "coverage.html"

# Colour palette for ZED sequences (cycles if >20 sequences)
_SEQ_PALETTE = [
    "#e6194b","#3cb44b","#4363d8","#f58231","#911eb4",
    "#42d4f4","#f032e6","#bfef45","#fabed4","#469990",
    "#dcbeff","#9a6324","#fffac8","#800000","#aaffc3",
    "#808000","#ffd8b1","#000075","#a9a9a9","#ffffff",
]

# Colours for GSV zones
_ZONE_COLORS = {
    "guinardo": "#d62728",
    "gracia":   "#1f77b4",
    "poblenou": "#2ca02c",
}
_DEFAULT_ZONE_COLOR = "#ff7f0e"

# ── Load ZED sequences ────────────────────────────────────────────────────────
seq_dirs = sorted(
    d for d in ZED_DATA_DIR.iterdir()
    if d.is_dir() and d.name.isdigit()
)

all_lats, all_lons = [], []
seq_tracks = {}  # seq_name → list of (lat, lon)

for seq_dir in seq_dirs:
    try:
        entries = load_sequence_zed(seq_dir, camera="left", verbose=False)
    except Exception as e:
        print(f"  [skip] {seq_dir.name}: {e}")
        continue
    track = []
    for e in entries:
        lat = e.get("gt_lat") or e.get("latitude")
        lon = e.get("gt_lon") or e.get("longitude")
        if lat is not None and lon is not None:
            track.append((lat, lon))
    if track:
        seq_tracks[seq_dir.name] = track
        all_lats += [p[0] for p in track]
        all_lons += [p[1] for p in track]

# ── Load GSV panoramas ────────────────────────────────────────────────────────
gsv_zones = {}  # zone_name → list of (lat, lon, heading, pano_id)

for zone_dir in sorted(GSV_ROOT.iterdir()):
    if not zone_dir.is_dir():
        continue
    feat_dir = zone_dir / "features"
    if not feat_dir.is_dir():
        continue
    seen_panos = set()
    points = []
    for pkl_path in feat_dir.glob("*.pkl"):
        try:
            with open(pkl_path, "rb") as fh:
                data = pickle.load(fh)
            info = data.get("image_info", {})
            lat     = info.get("lat")
            lon     = info.get("lon")
            heading = info.get("heading", 0)
            pano_id = info.get("pano_id", pkl_path.stem)
        except Exception:
            # Fall back to parsing the filename
            # features_image_LAT_LON_HEADING_DATE.pkl
            parts = pkl_path.stem.split("_")
            try:
                lat     = float(parts[2])
                lon     = float(parts[3])
                heading = int(parts[4])
                pano_id = pkl_path.stem
            except Exception:
                continue

        if lat is None or lon is None:
            continue
        if pano_id not in seen_panos:
            seen_panos.add(pano_id)
            points.append((lat, lon, heading, pano_id))
            all_lats.append(lat)
            all_lons.append(lon)

    if points:
        gsv_zones[zone_dir.name] = points
        print(f"  GSV zone '{zone_dir.name}': {len(seen_panos)} unique panoramas "
              f"({len(points)} entries)")

if not all_lats:
    print("No data found. Check ZED_DATA_DIR and GSV_ROOT paths.")
    sys.exit(1)

# ── Build Folium map ──────────────────────────────────────────────────────────
center_lat = sum(all_lats) / len(all_lats)
center_lon = sum(all_lons) / len(all_lons)

fmap = folium.Map(location=[center_lat, center_lon], zoom_start=15,
                  tiles="OpenStreetMap")
folium.TileLayer("CartoDB dark_matter", name="CartoDB (dark)").add_to(fmap)
folium.TileLayer("OpenStreetMap", name="OpenStreetMap").add_to(fmap)

# ── ZED sequence tracks ───────────────────────────────────────────────────────
for i, (seq_name, track) in enumerate(sorted(seq_tracks.items())):
    color = _SEQ_PALETTE[i % len(_SEQ_PALETTE)]
    fg = FeatureGroup(name=f"ZED seq {seq_name}", show=True)
    folium.PolyLine(
        track, color=color, weight=2.5, opacity=0.85,
        tooltip=f"ZED {seq_name} ({len(track)} frames)"
    ).add_to(fg)
    # Start / end markers
    folium.CircleMarker(track[0],  radius=5, color=color, fill=True,
                        fill_opacity=1.0, tooltip=f"{seq_name} start").add_to(fg)
    folium.CircleMarker(track[-1], radius=5, color="#ffffff", fill=True,
                        fill_opacity=1.0, tooltip=f"{seq_name} end").add_to(fg)
    fg.add_to(fmap)
    print(f"  ZED seq {seq_name}: {len(track)} frames")

# ── GSV panorama layers ───────────────────────────────────────────────────────
for zone_name, points in sorted(gsv_zones.items()):
    color = _ZONE_COLORS.get(zone_name, _DEFAULT_ZONE_COLOR)
    fg = FeatureGroup(name=f"GSV {zone_name} ({len(points)})", show=True)
    for lat, lon, heading, pano_id in points:
        folium.CircleMarker(
            [lat, lon], radius=3,
            color=color, fill=True, fill_color=color, fill_opacity=0.7,
            tooltip=f"{zone_name} | hdg={heading}° | {pano_id[:12]}…"
        ).add_to(fg)
    fg.add_to(fmap)

# ── Legend ────────────────────────────────────────────────────────────────────
legend_rows = ""
for i, seq_name in enumerate(sorted(seq_tracks)):
    c = _SEQ_PALETTE[i % len(_SEQ_PALETTE)]
    legend_rows += (f'<tr><td><span style="color:{c};font-size:16px">━</span></td>'
                    f'<td style="padding:1px 6px">ZED {seq_name}</td></tr>')
for zone_name in sorted(gsv_zones):
    c = _ZONE_COLORS.get(zone_name, _DEFAULT_ZONE_COLOR)
    legend_rows += (f'<tr><td><span style="color:{c};font-size:16px">●</span></td>'
                    f'<td style="padding:1px 6px">GSV {zone_name}</td></tr>')

legend_html = (
    '<div style="position:fixed;bottom:20px;left:10px;z-index:9999;'
    'background:rgba(255,255,255,0.93);padding:8px 12px;'
    'border-radius:7px;box-shadow:0 2px 8px rgba(0,0,0,0.25);'
    'font-family:monospace;font-size:11px;">'
    '<b>Coverage legend</b>'
    f'<table style="border-collapse:collapse;margin-top:4px">{legend_rows}</table>'
    '</div>'
)
fmap.get_root().html.add_child(Element(legend_html))

LayerControl(collapsed=False).add_to(fmap)

fmap.save(str(OUT_HTML))
print(f"\nSaved → {OUT_HTML}")
