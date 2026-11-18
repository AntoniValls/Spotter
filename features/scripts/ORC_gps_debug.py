"""
Debug script: visualize GPS, INS and GSV features coverage for an ORC sequence.

Plots:
  1. GPS trajectory coloured by accuracy (RMS of lat/lon sigma)
  2. INS trajectory coloured by ins_status
  3. GPS accuracy over time
  4. Number of GPS satellites over time
  5. GPS + INS overlaid
  6. GSV features coverage (nodes + trajectory)
  7. Distance to nearest GSV node over time
"""

import sys
import re
from pathlib import Path

_FEAT = Path(__file__).resolve().parent.parent   # features/
_REPO = _FEAT.parent
for _p in [str(_REPO), str(_FEAT), str(_FEAT / "datasets")]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.colors import Normalize, BoundaryNorm
from matplotlib.lines import Line2D
from scipy.spatial import cKDTree

# ── CONFIG ─────────────────────────────────────────────────────────────────────
from datasets.orc import ORC_ROOT
SEQ = "2014-05-19-13-20-57"
# ───────────────────────────────────────────────────────────────────────────────

seq_dir     = ORC_ROOT / SEQ
gps_csv     = seq_dir / "gps" / SEQ / "gps" / "gps.csv"
ins_csv     = seq_dir / "gps" / SEQ / "gps" / "ins.csv"
feat_dir    = seq_dir / "features"

if not gps_csv.exists():
    raise FileNotFoundError(f"GPS CSV not found: {gps_csv}")
if not ins_csv.exists():
    raise FileNotFoundError(f"INS CSV not found: {ins_csv}")

# ── Load GPS / INS ─────────────────────────────────────────────────────────────
gps = pd.read_csv(gps_csv).sort_values("timestamp").reset_index(drop=True)
ins = pd.read_csv(ins_csv).sort_values("timestamp").reset_index(drop=True)

t0_gps = gps["timestamp"].iloc[0]
gps["t_s"] = (gps["timestamp"] - t0_gps) / 1e6
t0_ins = ins["timestamp"].iloc[0]
ins["t_s"] = (ins["timestamp"] - t0_ins) / 1e6

gps["accuracy_m"] = np.sqrt(gps["latitude_sigma"] ** 2 + gps["longitude_sigma"] ** 2)

# ── Parse GSV feature nodes ────────────────────────────────────────────────────
# Filename: features_image_{lat}_{lon}_{heading}_{date}.pkl
# Negative lon starts with '-', so split carefully with regex.
_pat = re.compile(r"features_image_([+-]?\d+\.\d+)_([+-]?\d+\.\d+)_(\d+)_")
nodes: dict[tuple, set] = {}   # (lat, lon) → set of headings
if feat_dir.exists():
    for p in feat_dir.iterdir():
        m = _pat.match(p.name)
        if m:
            lat, lon, hdg = float(m.group(1)), float(m.group(2)), int(m.group(3))
            nodes.setdefault((lat, lon), set()).add(hdg)

node_lats = np.array([k[0] for k in nodes])
node_lons = np.array([k[1] for k in nodes])
node_n_hdg = np.array([len(v) for v in nodes.values()])

print(f"GPS rows       : {len(gps)}")
print(f"INS rows       : {len(ins)}")
print(f"GSV nodes      : {len(nodes)}  ({sum(node_n_hdg)} feature files)")
print(f"GPS accuracy_m — min={gps['accuracy_m'].min():.2f}  "
      f"median={gps['accuracy_m'].median():.2f}  "
      f"max={gps['accuracy_m'].max():.2f}")
print(f"GPS satellites — min={gps['num_satellites'].min()}  "
      f"max={gps['num_satellites'].max()}")
print(f"INS statuses   : {ins['ins_status'].value_counts().to_dict()}")

# ── Distance from each GPS point to nearest GSV node ──────────────────────────
_DEG2M_LAT = 111_320.0
_ref_lat = gps["latitude"].mean()
_DEG2M_LON = 111_320.0 * np.cos(np.radians(_ref_lat))

if len(nodes) > 0:
    node_xy = np.column_stack([node_lats * _DEG2M_LAT, node_lons * _DEG2M_LON])
    gps_xy  = np.column_stack([gps["latitude"].values * _DEG2M_LAT,
                                gps["longitude"].values * _DEG2M_LON])
    tree = cKDTree(node_xy)
    gps["dist_to_node_m"], _ = tree.query(gps_xy)
else:
    gps["dist_to_node_m"] = np.nan

print(f"Dist GPS→node  — median={gps['dist_to_node_m'].median():.1f}m  "
      f"max={gps['dist_to_node_m'].max():.1f}m  "
      f"% within 30m: {(gps['dist_to_node_m'] < 30).mean()*100:.0f}%")

# ── Figure: 3 rows × 3 cols ────────────────────────────────────────────────────
fig = plt.figure(figsize=(18, 13))
fig.suptitle(f"ORC GPS/INS/Features debug — {SEQ}", fontsize=13, fontweight="bold")

gs = fig.add_gridspec(3, 3, hspace=0.40, wspace=0.35)

ax_gps_traj  = fig.add_subplot(gs[0, 0])   # GPS traj coloured by accuracy
ax_ins_traj  = fig.add_subplot(gs[0, 1])   # INS traj coloured by status
ax_both_traj = fig.add_subplot(gs[0, 2])   # GPS + INS overlay
ax_acc_t     = fig.add_subplot(gs[1, 0])   # accuracy over time
ax_sats_t    = fig.add_subplot(gs[1, 1])   # satellite count over time
ax_dist_t    = fig.add_subplot(gs[1, 2])   # dist to nearest node over time
ax_feat      = fig.add_subplot(gs[2, :])   # features coverage (full width)

# ── 1. GPS trajectory coloured by accuracy ─────────────────────────────────────
norm_acc = Normalize(vmin=gps["accuracy_m"].quantile(0.05),
                     vmax=gps["accuracy_m"].quantile(0.95))
cmap_acc = cm.get_cmap("RdYlGn_r")

for i in range(len(gps) - 1):
    ax_gps_traj.plot(
        [gps["longitude"].iloc[i], gps["longitude"].iloc[i + 1]],
        [gps["latitude"].iloc[i],  gps["latitude"].iloc[i + 1]],
        color=cmap_acc(norm_acc(gps["accuracy_m"].iloc[i])),
        linewidth=1.5,
    )
sm_acc = plt.cm.ScalarMappable(cmap=cmap_acc, norm=norm_acc)
sm_acc.set_array([])
plt.colorbar(sm_acc, ax=ax_gps_traj, label="RMS σ (m)", pad=0.02)
ax_gps_traj.set_title("GPS trajectory (colour = accuracy)")
ax_gps_traj.set_xlabel("Longitude")
ax_gps_traj.set_ylabel("Latitude")
ax_gps_traj.ticklabel_format(useOffset=False)
ax_gps_traj.set_aspect("equal", adjustable="datalim")

# ── 2. INS trajectory coloured by status ───────────────────────────────────────
statuses     = ins["ins_status"].unique()
status_cmap  = cm.get_cmap("tab10")
status_color = {s: status_cmap(i / max(len(statuses) - 1, 1))
                for i, s in enumerate(statuses)}

prev_status = None
seg_lon, seg_lat = [], []

def _flush_seg(ax, lons, lats, color):
    if len(lons) > 1:
        ax.plot(lons, lats, color=color, linewidth=1.2)

for _, row in ins.iterrows():
    s = row["ins_status"]
    if s != prev_status:
        _flush_seg(ax_ins_traj, seg_lon, seg_lat, status_color.get(prev_status, "grey"))
        seg_lon, seg_lat = [], []
        prev_status = s
    seg_lon.append(row["longitude"])
    seg_lat.append(row["latitude"])
_flush_seg(ax_ins_traj, seg_lon, seg_lat, status_color.get(prev_status, "grey"))

ax_ins_traj.legend(
    handles=[Line2D([0], [0], color=status_color[s], linewidth=2, label=s) for s in statuses],
    fontsize=6, loc="best")
ax_ins_traj.set_title("INS trajectory (colour = status)")
ax_ins_traj.set_xlabel("Longitude")
ax_ins_traj.set_ylabel("Latitude")
ax_ins_traj.ticklabel_format(useOffset=False)
ax_ins_traj.set_aspect("equal", adjustable="datalim")

# ── 3. GPS + INS overlaid ──────────────────────────────────────────────────────
ax_both_traj.plot(ins["longitude"], ins["latitude"], color="#aaaaaa",
                  linewidth=0.8, label="INS", zorder=1)
sc = ax_both_traj.scatter(gps["longitude"], gps["latitude"],
                           c=gps["accuracy_m"], cmap="RdYlGn_r",
                           norm=norm_acc, s=6, zorder=2, label="GPS")
plt.colorbar(sc, ax=ax_both_traj, label="GPS accuracy_m", pad=0.02)
ax_both_traj.set_title("GPS + INS overlay")
ax_both_traj.set_xlabel("Longitude")
ax_both_traj.set_ylabel("Latitude")
ax_both_traj.ticklabel_format(useOffset=False)
ax_both_traj.set_aspect("equal", adjustable="datalim")
ax_both_traj.legend(fontsize=8, loc="best")

# ── 4. GPS accuracy over time ──────────────────────────────────────────────────
ax_acc_t.plot(gps["t_s"], gps["latitude_sigma"],  label="lat σ (m)", linewidth=1)
ax_acc_t.plot(gps["t_s"], gps["longitude_sigma"], label="lon σ (m)", linewidth=1)
ax_acc_t.plot(gps["t_s"], gps["accuracy_m"], label="RMS σ (m)",
              color="black", linestyle="--", linewidth=1.4)
ax_acc_t.set_xlabel("Time (s)")
ax_acc_t.set_ylabel("Sigma (m)")
ax_acc_t.set_title("GPS accuracy over time")
ax_acc_t.legend(fontsize=8)
ax_acc_t.grid(True, alpha=0.3)

# ── 5. Satellite count over time ───────────────────────────────────────────────
ax_sats_t.step(gps["t_s"], gps["num_satellites"], where="post",
               color="steelblue", linewidth=1.3)
ax_sats_t.set_xlabel("Time (s)")
ax_sats_t.set_ylabel("# satellites")
ax_sats_t.set_title("GPS satellite count")
ax_sats_t.grid(True, alpha=0.3)
ax_sats_t.axhline(4, color="orange", linestyle="--", linewidth=1, label="≥4 threshold")
ax_sats_t.legend(fontsize=8)

# ── 6. Distance to nearest GSV node over time ──────────────────────────────────
THRESHOLDS = [10, 20, 30, 50]
cmap_dist  = cm.get_cmap("RdYlGn_r")
norm_dist  = BoundaryNorm([0, 10, 20, 30, 50, gps["dist_to_node_m"].max() + 1],
                          cmap_dist.N)

ax_dist_t.fill_between(gps["t_s"], gps["dist_to_node_m"], alpha=0.25, color="steelblue")
ax_dist_t.plot(gps["t_s"], gps["dist_to_node_m"], linewidth=0.8, color="steelblue")
for th, ls in zip(THRESHOLDS, [":", "--", "-.", "-"]):
    ax_dist_t.axhline(th, color="tomato", linestyle=ls, linewidth=0.9,
                      label=f"{th} m")
ax_dist_t.set_xlabel("Time (s)")
ax_dist_t.set_ylabel("Distance (m)")
ax_dist_t.set_title("Distance GPS → nearest GSV node")
ax_dist_t.legend(fontsize=7, title="thresholds", loc="upper right")
ax_dist_t.grid(True, alpha=0.3)

# ── 7. GSV features coverage map ──────────────────────────────────────────────
# GPS trajectory coloured by distance to nearest node
if len(nodes) > 0:
    norm_d = Normalize(vmin=0, vmax=min(60, gps["dist_to_node_m"].quantile(0.95)))
    sc_cov = ax_feat.scatter(
        gps["longitude"], gps["latitude"],
        c=gps["dist_to_node_m"], cmap="RdYlGn_r", norm=norm_d,
        s=4, zorder=2, label="GPS (colour = dist to node)",
    )
    plt.colorbar(sc_cov, ax=ax_feat, label="dist to nearest GSV node (m)",
                 pad=0.01, fraction=0.015)
else:
    ax_feat.plot(gps["longitude"], gps["latitude"], color="grey",
                 linewidth=1, label="GPS trajectory")

# GSV node dots sized by number of headings covered
if len(nodes) > 0:
    ax_feat.scatter(
        node_lons, node_lats,
        s=node_n_hdg * 1.5,   # bigger dot = more headings
        c="steelblue", alpha=0.35, zorder=1,
        label=f"GSV nodes ({len(nodes):,})",
    )

ax_feat.set_title(
    f"GSV features coverage  —  {len(nodes):,} nodes  "
    f"({sum(node_n_hdg):,} files, resolved from: {feat_dir})",
    fontsize=9,
)
ax_feat.set_xlabel("Longitude")
ax_feat.set_ylabel("Latitude")
ax_feat.ticklabel_format(useOffset=False)
ax_feat.set_aspect("equal", adjustable="datalim")
ax_feat.legend(fontsize=8, loc="best")

# ── Save ───────────────────────────────────────────────────────────────────────
out = seq_dir / "results" / "gps_debug.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=150, bbox_inches="tight")
print(f"\nSaved → {out}")
plt.show()
