#!/usr/bin/env python3
"""
Generate a self-contained HTML progress report for the PCPP-IRI project.

Usage (from repo root):
    python -m experiments.evaluation.report
    python -m experiments.evaluation.report --output reports/progress.html
    python -m experiments.evaluation.report --zed-root data/zed --open
"""
import argparse
import base64
import csv
import json
import os
import sys
import webbrowser
from pathlib import Path
from datetime import datetime

# ── configuration ────────────────────────────────────────────────────────────

from spotter.paths import ZED_ROOT

# Human-readable names for model directories / JSON stems
MODEL_LABELS = {
    "SpotterSingle":    "Spotter (Single)",
    "SpotterGPS+":      "Spotter (GPS on)",
    "SpotterGPS-":      "Spotter (GPS off)",
    "OrienterNetGPS+":  "OrienterNet (GPS on)",
    "OrienterNetGPS-":  "OrienterNet (GPS off)",
    "OrienterNetBrute": "OrienterNet (Brute)",
    "OSMLocGPS+":       "OSMLoc (GPS on)",
    "OSMLocGPS-":       "OSMLoc (GPS off)",
    "OSMLocBrute":      "OSMLoc (Brute)",
    "DPVO":             "DPVO (VO)",
    "ORBSLAM3":         "ORBSLAM3 (VO)",
    "MASt3R-SLAM":      "MASt3R-SLAM (VO)",
    "TartanVO":         "TartanVO (VO)",
    "ZEDVIO":           "ZED VIO",
    "ZEDFused":         "ZED Fused GPS",
}

# Map model stem → results subdir (for trajectory/metric pngs)
MODEL_TO_SUBDIR = {
    "SpotterSingle":    "spotter_single",
    "SpotterGPS+":      "spotter_gps_on",
    "SpotterGPS-":      "spotter_gps_off",
    "OrienterNetGPS+":  "orienternet",
    "OrienterNetGPS-":  "orienternet",
    "OrienterNetBrute": "orienternet",
    "OSMLocGPS+":       "osmloc",
    "OSMLocGPS-":       "osmloc",
    "OSMLocBrute":      "osmloc",
    "DPVO":             "dpvo",
    "ORBSLAM3":         "orbslam3",
    "MASt3R-SLAM":      "mast3r_slam",
    "TartanVO":         "tartanvo",
    "ZEDVIO":           None,
    "ZEDFused":         None,
}

ZONE_COLORS = {
    "gracia":   "#4C72B0",
    "guinardo": "#55A868",
    "poblenou": "#C44E52",
}

# ── helpers ───────────────────────────────────────────────────────────────────

def b64_img(path: Path) -> str | None:
    """Return a base64 data URI for a PNG/JPG, or None if file missing."""
    if path is None or not path.exists():
        return None
    ext = path.suffix.lower().lstrip(".")
    mime = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg"}.get(ext, "image/png")
    data = base64.b64encode(path.read_bytes()).decode()
    return f"data:{mime};base64,{data}"


def seq_stats(seq_dir: Path) -> dict:
    csv_path = seq_dir / "data.csv"
    stats = {"frames": 0, "duration_s": 0, "gps_acc_median": None}
    if not csv_path.exists():
        return stats
    rows = list(csv.DictReader(open(csv_path)))
    stats["frames"] = len(rows)
    if len(rows) >= 2:
        t0 = int(rows[0].get("zed_timestamp_ns", 0))
        t1 = int(rows[-1].get("zed_timestamp_ns", 0))
        stats["duration_s"] = round((t1 - t0) / 1e9, 1)
    accs = []
    for r in rows:
        try:
            accs.append(float(r["gps_accuracy_m"]))
        except (ValueError, KeyError):
            pass
    if accs:
        accs.sort()
        stats["gps_acc_median"] = round(accs[len(accs) // 2], 1)
    return stats


def load_metrics(results_dir: Path) -> dict:
    """Return {model_stem: metrics_dict} for all trajectory JSONs in results_dir."""
    out = {}
    for jf in sorted(results_dir.glob("*_trajectory.json")):
        stem = jf.stem.replace("_trajectory", "")
        try:
            data = json.loads(jf.read_text())
        except Exception:
            continue
        frames_data = data.get("frames", {})
        errors = [v["error_d"] for v in frames_data.values()
                  if isinstance(v, dict) and "error_d" in v]
        if not errors:
            out[stem] = {"n": 0}
            continue
        errors_sorted = sorted(errors)
        n = len(errors_sorted)
        median = errors_sorted[n // 2]
        mean = sum(errors_sorted) / n

        def recall(thresh):
            return round(100 * sum(1 for e in errors_sorted if e <= thresh) / n, 1)

        out[stem] = {
            "n":        n,
            "mean_m":   round(mean, 2),
            "median_m": round(median, 2),
            "R1":       recall(1),
            "R3":       recall(3),
            "R5":       recall(5),
            "fps":      round(data.get("fps") or 0, 1),
            "success":  round(data.get("segment_success_rate") or 0, 1),
        }

        # also try the richer evaluation_metrics.json if available
        subdir = MODEL_TO_SUBDIR.get(stem)
        if subdir:
            em = results_dir / subdir / "evaluation_metrics.json"
            if em.exists():
                try:
                    em_data = json.loads(em.read_text())
                    out[stem].update({
                        "mean_m":   round(em_data.get("APE_mean_m",   mean), 2),
                        "median_m": round(em_data.get("APE_median_m", median), 2),
                        "R1":       round(em_data.get("R@1m", recall(1)), 1),
                        "R3":       round(em_data.get("R@3m", recall(3)), 1),
                        "R5":       round(em_data.get("R@5m", recall(5)), 1),
                        "fps":      round(em_data.get("fps") or 0, 1),
                        "success":  round(em_data.get("process_rate_all") or 0, 1),
                    })
                except Exception:
                    pass
    return out


def collect_images(seq: str, results_dir: Path) -> dict:
    imgs = {}
    comp = results_dir / "comparison.png"
    imgs["comparison"] = b64_img(comp)
    for stem, subdir in MODEL_TO_SUBDIR.items():
        if subdir is None:
            continue
        traj = results_dir / subdir / "trajectory_comparison.png"
        imgs[stem] = b64_img(traj)
    return imgs

# ── HTML building blocks ──────────────────────────────────────────────────────

def metric_cell(val, unit="", lower_better=True, thresholds=None):
    """Coloured <td> for a numeric metric."""
    if val is None or val == 0:
        return "<td class='na'>—</td>"
    if thresholds and lower_better:
        good, ok = thresholds
        cls = "good" if val <= good else ("ok" if val <= ok else "bad")
    elif thresholds:
        good, ok = thresholds
        cls = "good" if val >= good else ("ok" if val >= ok else "bad")
    else:
        cls = ""
    return f"<td class='{cls}'>{val}{unit}</td>"


def render_seq_table(sequences: list) -> str:
    rows = ""
    for s in sequences:
        zone = s["zone"]
        color = ZONE_COLORS.get(zone, "#888")
        dur = s["duration_s"]
        mm, ss = divmod(int(dur), 60)
        rows += f"""
        <tr>
          <td><b>{s['seq']}</b></td>
          <td><span class="zone-dot" style="background:{color}"></span>{zone}</td>
          <td>{s['frames']:,}</td>
          <td>{mm}:{ss:02d}</td>
          <td>{s['gps_acc_median'] or '—'} m</td>
          <td>{'✓' if s['has_gt'] else '—'}</td>
          <td>{'✓' if s['has_images'] else '—'}</td>
          <td>{'✓' if s['has_results'] else '—'}</td>
        </tr>"""
    return f"""
    <table class="seq-table">
      <thead><tr>
        <th>Seq</th><th>Zone</th><th>Frames</th><th>Duration</th>
        <th>GPS Acc.</th><th>GT.txt</th><th>Images</th><th>Results</th>
      </tr></thead>
      <tbody>{rows}</tbody>
    </table>"""


def render_metrics_table(all_results: dict, sequences: list) -> str:
    """Cross-sequence summary: one row per model, columns per sequence + average."""
    seq_ids = [s["seq"] for s in sequences]

    # Collect all model stems that appear in any sequence
    all_models = []
    seen = set()
    for stem in MODEL_LABELS:
        for seq in sequences:
            if stem in seq.get("metrics", {}):
                if stem not in seen:
                    all_models.append(stem)
                    seen.add(stem)
                break

    header = "<th>Model</th>" + "".join(f"<th>Seq {s}</th>" for s in seq_ids) + "<th>Avg median (m)</th>"

    rows = ""
    for stem in all_models:
        label = MODEL_LABELS.get(stem, stem)
        cells = ""
        medians = []
        for seq_info in sequences:
            m = seq_info.get("metrics", {}).get(stem)
            if m and m.get("n", 0) > 0:
                v = m["median_m"]
                medians.append(v)
                cls = "good" if v <= 5 else ("ok" if v <= 15 else "bad")
                cells += f"<td class='{cls}'>{v}</td>"
            else:
                cells += "<td class='na'>—</td>"
        if medians:
            avg = round(sum(medians) / len(medians), 2)
            cls = "good" if avg <= 5 else ("ok" if avg <= 15 else "bad")
            avg_cell = f"<td class='{cls}'><b>{avg}</b></td>"
        else:
            avg_cell = "<td class='na'>—</td>"
        rows += f"<tr><td class='model-name'>{label}</td>{cells}{avg_cell}</tr>"

    return f"""
    <div class="scroll-x">
    <table class="metrics-table">
      <thead><tr>{header}</tr></thead>
      <tbody>{rows}</tbody>
    </table>
    </div>
    <p class="legend">Median position error (m). <span class="good-eg">≤5 m</span> · <span class="ok-eg">≤15 m</span> · <span class="bad-eg">&gt;15 m</span></p>"""


def render_seq_detail(seq_info: dict) -> str:
    seq = seq_info["seq"]
    zone = seq_info["zone"]
    color = ZONE_COLORS.get(zone, "#888")
    metrics = seq_info.get("metrics", {})
    imgs = seq_info.get("imgs", {})

    # metrics mini-table
    met_rows = ""
    for stem, m in metrics.items():
        if not m or m.get("n", 0) == 0:
            continue
        label = MODEL_LABELS.get(stem, stem)
        met_rows += f"""
        <tr>
          <td>{label}</td>
          {metric_cell(m['mean_m'],   ' m', thresholds=(5,15))}
          {metric_cell(m['median_m'], ' m', thresholds=(5,15))}
          {metric_cell(m['R1'],  '%', lower_better=False, thresholds=(20,5))}
          {metric_cell(m['R5'],  '%', lower_better=False, thresholds=(50,20))}
          {metric_cell(m.get('success', 0), '%', lower_better=False, thresholds=(50,20))}
          <td>{m.get('n', '—')}</td>
        </tr>"""

    met_table = f"""
    <table class="detail-table">
      <thead><tr>
        <th>Model</th><th>Mean (m)</th><th>Median (m)</th>
        <th>R@1m</th><th>R@5m</th><th>Success%</th><th>Frames</th>
      </tr></thead>
      <tbody>{met_rows if met_rows else '<tr><td colspan="7" class="na">No results yet</td></tr>'}</tbody>
    </table>"""

    # comparison overview image
    comp_img = ""
    if imgs.get("comparison"):
        comp_img = f'<img src="{imgs["comparison"]}" class="comp-img" alt="comparison">'

    return f"""
    <details class="seq-detail">
      <summary>
        <span class="zone-dot" style="background:{color}"></span>
        <b>Sequence {seq}</b> — {zone}
        &nbsp;·&nbsp; {seq_info['frames']:,} frames
        &nbsp;·&nbsp; {int(seq_info['duration_s']//60)}:{int(seq_info['duration_s']%60):02d}
      </summary>
      <div class="detail-body">
        {comp_img}
        {met_table}
      </div>
    </details>"""


def generate_html(sequences: list, out_path: Path) -> None:
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    n_seqs = len(sequences)
    total_frames = sum(s["frames"] for s in sequences)
    total_dur = sum(s["duration_s"] for s in sequences)
    zones = sorted(set(s["zone"] for s in sequences))
    seqs_with_results = sum(1 for s in sequences if s["has_results"])

    zone_badges = " ".join(
        '<span class="badge" style="background:{}">{}</span>'.format(ZONE_COLORS.get(z, "#888"), z)
        for z in zones)

    seq_table   = render_seq_table(sequences)
    cross_table = render_metrics_table({}, sequences)
    details     = "\n".join(render_seq_detail(s) for s in sequences)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PCPP-IRI — Progress Report</title>
<style>
  :root {{
    --bg: #f8f9fa; --card: #ffffff; --border: #dee2e6;
    --good: #d4edda; --ok: #fff3cd; --bad: #f8d7da;
    --good-fg: #155724; --ok-fg: #856404; --bad-fg: #721c24;
    --accent: #0d6efd; --font: 'Segoe UI', system-ui, sans-serif;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: var(--font); background: var(--bg); color: #212529; line-height: 1.5; }}
  h1, h2, h3 {{ font-weight: 600; }}
  a {{ color: var(--accent); }}

  /* layout */
  .page {{ max-width: 1400px; margin: 0 auto; padding: 2rem 1.5rem; }}
  header {{ border-bottom: 2px solid var(--accent); padding-bottom: 1rem; margin-bottom: 2rem; }}
  header h1 {{ font-size: 1.9rem; }}
  header .sub {{ color: #6c757d; font-size: 0.9rem; margin-top: .2rem; }}
  section {{ margin-bottom: 2.5rem; }}
  section h2 {{ font-size: 1.25rem; border-left: 4px solid var(--accent);
               padding-left: .6rem; margin-bottom: 1rem; }}

  /* stat cards */
  .stats {{ display: flex; gap: 1rem; flex-wrap: wrap; margin-bottom: 1.5rem; }}
  .stat-card {{ background: var(--card); border: 1px solid var(--border);
               border-radius: .5rem; padding: .9rem 1.3rem; min-width: 140px; flex: 1; }}
  .stat-card .val {{ font-size: 2rem; font-weight: 700; color: var(--accent); }}
  .stat-card .lbl {{ font-size: .8rem; color: #6c757d; text-transform: uppercase; letter-spacing: .05em; }}

  /* badges */
  .badge {{ display: inline-block; padding: .15rem .55rem; border-radius: 1rem;
            color: #fff; font-size: .78rem; font-weight: 600; margin: .1rem; }}

  /* zone dot */
  .zone-dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%;
               margin-right: .35rem; vertical-align: middle; }}

  /* tables */
  table {{ border-collapse: collapse; width: 100%; font-size: .85rem; }}
  th, td {{ border: 1px solid var(--border); padding: .4rem .65rem; text-align: center; }}
  th {{ background: #e9ecef; font-weight: 600; white-space: nowrap; }}
  td:first-child, th:first-child {{ text-align: left; }}
  .seq-table {{ margin-bottom: 1rem; }}
  .metrics-table th, .metrics-table td {{ white-space: nowrap; }}
  .scroll-x {{ overflow-x: auto; }}
  .model-name {{ font-size: .82rem; white-space: nowrap; }}

  /* metric colouring */
  .good {{ background: var(--good); color: var(--good-fg); }}
  .ok   {{ background: var(--ok);   color: var(--ok-fg);   }}
  .bad  {{ background: var(--bad);  color: var(--bad-fg);  }}
  .na   {{ color: #adb5bd; font-style: italic; }}

  /* legend */
  .legend {{ font-size: .8rem; color: #6c757d; margin-top: .4rem; }}
  .good-eg {{ background: var(--good); color: var(--good-fg); padding: 0 .3rem; border-radius: 3px; }}
  .ok-eg   {{ background: var(--ok);   color: var(--ok-fg);   padding: 0 .3rem; border-radius: 3px; }}
  .bad-eg  {{ background: var(--bad);  color: var(--bad-fg);  padding: 0 .3rem; border-radius: 3px; }}

  /* detail accordion */
  .seq-detail {{ border: 1px solid var(--border); border-radius: .5rem;
                 margin-bottom: .6rem; background: var(--card); overflow: hidden; }}
  .seq-detail summary {{ padding: .7rem 1rem; cursor: pointer; user-select: none;
                          list-style: none; display: flex; align-items: center; gap: .4rem; }}
  .seq-detail summary::-webkit-details-marker {{ display: none; }}
  .seq-detail summary::before {{ content: '▶'; font-size: .7rem; margin-right: .3rem; transition: transform .2s; }}
  .seq-detail[open] summary::before {{ transform: rotate(90deg); }}
  .seq-detail summary:hover {{ background: #f1f3f5; }}
  .detail-body {{ padding: 1rem; border-top: 1px solid var(--border); }}
  .comp-img {{ max-width: 100%; border-radius: .4rem; margin-bottom: 1rem;
               border: 1px solid var(--border); display: block; }}
  .detail-table {{ margin-top: .5rem; }}

  footer {{ text-align: center; color: #adb5bd; font-size: .8rem; padding-top: 2rem;
            border-top: 1px solid var(--border); margin-top: 2rem; }}
</style>
</head>
<body>
<div class="page">

<header>
  <h1>PCPP-IRI — Visual Localization Progress Report</h1>
  <div class="sub">Generated {now} &nbsp;·&nbsp; ZED camera dataset &nbsp;·&nbsp; Zones: {zone_badges}</div>
</header>

<!-- ── OVERVIEW ── -->
<section>
  <h2>Overview</h2>
  <div class="stats">
    <div class="stat-card"><div class="val">{n_seqs}</div><div class="lbl">Sequences recorded</div></div>
    <div class="stat-card"><div class="val">{total_frames:,}</div><div class="lbl">Total frames</div></div>
    <div class="stat-card"><div class="val">{int(total_dur//60)} min</div><div class="lbl">Total footage</div></div>
    <div class="stat-card"><div class="val">{len(zones)}</div><div class="lbl">Urban zones</div></div>
    <div class="stat-card"><div class="val">{seqs_with_results}</div><div class="lbl">Seqs with results</div></div>
  </div>
</section>

<!-- ── SEQUENCES ── -->
<section>
  <h2>Recorded Sequences</h2>
  {seq_table}
</section>

<!-- ── CROSS-SEQUENCE RESULTS ── -->
<section>
  <h2>Results Summary — Median Position Error (m) per Sequence</h2>
  {cross_table}
</section>

<!-- ── PER-SEQUENCE DETAILS ── -->
<section>
  <h2>Per-Sequence Details</h2>
  {details}
</section>

<footer>PCPP-IRI · IRI (CSIC-UPC) · Report auto-generated by <code>scripts/report.py</code></footer>
</div>
</body>
</html>"""

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    print(f"Report saved → {out_path}  ({out_path.stat().st_size // 1024} KB)")

# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Generate PCPP-IRI HTML progress report")
    parser.add_argument("--zed-root", default="data/zed", help="Path to data/zed/")
    parser.add_argument("--output",   default="reports/progress_report.html")
    parser.add_argument("--open",     action="store_true", help="Open in browser after generating")
    args = parser.parse_args()

    zed_root = Path(args.zed_root)
    if not zed_root.exists():
        sys.exit(f"ERROR: ZED root not found: {zed_root}")

    seq2zone: dict = {}
    z_file = zed_root / "seq2zone.json"
    if z_file.exists():
        seq2zone = json.loads(z_file.read_text())

    sequences = []
    for seq_id in sorted(seq2zone.keys() if seq2zone else
                         [d.name for d in zed_root.iterdir() if d.is_dir() and d.name.isdigit()]):
        seq_dir = zed_root / seq_id
        if not seq_dir.is_dir():
            continue

        stats = seq_stats(seq_dir)
        results_dir = seq_dir / "results"

        has_images = (seq_dir / "frames" / "left").exists() or (seq_dir / "images" / "left").exists()
        has_results = results_dir.exists() and any(results_dir.glob("*_trajectory.json"))
        has_gt = (seq_dir / "GT.txt").exists()

        metrics = load_metrics(results_dir) if results_dir.exists() else {}
        imgs    = collect_images(seq_id, results_dir) if results_dir.exists() else {}

        sequences.append({
            "seq":          seq_id,
            "zone":         seq2zone.get(seq_id, "unknown"),
            "frames":       stats["frames"],
            "duration_s":   stats["duration_s"],
            "gps_acc_median": stats["gps_acc_median"],
            "has_gt":       has_gt,
            "has_images":   has_images,
            "has_results":  has_results,
            "metrics":      metrics,
            "imgs":         imgs,
        })

    if not sequences:
        sys.exit("No sequences found.")

    print(f"Found {len(sequences)} sequences: {', '.join(s['seq'] for s in sequences)}")

    out_path = Path(args.output)
    generate_html(sequences, out_path)

    if args.open:
        webbrowser.open(out_path.resolve().as_uri())


if __name__ == "__main__":
    main()
