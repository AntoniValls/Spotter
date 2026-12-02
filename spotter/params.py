"""Every tunable of the live runner in one place: default, range, tooltip, and when a change takes effect.

The same list drives (a) the tracker/engine, which read the values every frame, (b) the dev-UI config panels
(widgets are generated from it, like SmartGaze3's config sections) and (c) config/spotter.yaml (load/save).

apply:  "live"    - takes effect on the next frame
        "restart" - takes effect when the recording is restarted (Playback panel)
        "reload"  - takes effect at the next program start (the database is built once)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from spotter.paths import CONFIG

DEFAULT_PATH = CONFIG / "spotter.yaml"


@dataclass(frozen=True)
class P:
    key: str
    default: Any
    label: str
    tip: str
    panel: str                       # dev-UI panel: "Tracker", "VIO", "Engine"
    group: str                       # collapsing header inside the panel (also the YAML section)
    lo: Optional[float] = None
    hi: Optional[float] = None
    step: float = 0.1                # drag speed
    apply: str = "live"
    choices: Optional[Sequence[str]] = None
    fmt: str = "%.2f"

    @property
    def kind(self) -> str:
        if self.choices is not None:
            return "choice"
        return {bool: "bool", int: "int", float: "float"}[type(self.default)]


SPEC: List[P] = [
    # ── Tracker / Search ──────────────────────────────────────────────────────────────────────────
    P("search_radius_m", 15.0, "Search radius (m)", "References within this distance of the prior are matched. "
      "The paper uses 15 with GPS and 38 without. Multiplied by the adaptive factor below.", "Tracker", "Search", 1, 200, 0.5, fmt="%.1f"),
    P("radius_shrink", 0.85, "Radius factor on success", "Adaptive factor after an accepted frame (< 1 shrinks the radius).", "Tracker", "Search", 0.3, 1.0, 0.01),
    P("radius_grow", 1.30, "Radius factor on failure", "Adaptive factor after a rejected frame (> 1 widens the radius).", "Tracker", "Search", 1.0, 3.0, 0.01),
    P("radius_min_scale", 0.5, "Adaptive factor, min", "Lower clamp of the adaptive factor.", "Tracker", "Search", 0.1, 1.0, 0.01),
    P("radius_max_scale", 2.0, "Adaptive factor, max", "Upper clamp of the adaptive factor.", "Tracker", "Search", 1.0, 6.0, 0.05),
    P("heading_tolerance_deg", 120.0, "Heading tolerance (deg)", "Discard references facing more than this away from the travel "
      "direction. Needs a heading (gps_on).", "Tracker", "Search", 10, 180, 1.0, fmt="%.0f"),
    # ── Tracker / Candidates ──────────────────────────────────────────────────────────────────────
    P("prefilter_k", 0, "NetVLAD prefilter (refs)", "References kept for LightGlue after ranking by global descriptor. "
      "0 = paper setting (40 without GPS, 20 with GPS).", "Tracker", "Candidates", 0, 200, 1),
    P("prefilter_gap", 0.03, "Prefilter gap", "Cut the NetVLAD ranking at the first similarity gap larger than this.", "Tracker", "Candidates", 0.0, 0.5, 0.005, fmt="%.3f"),
    P("prefilter_min_keep", 5, "Prefilter, min kept", "Always keep at least this many references.", "Tracker", "Candidates", 1, 50, 1),
    P("top_k", 40, "Top-K matches / ref", "Matches kept per reference image, best first.", "Tracker", "Candidates", 5, 500, 1),
    P("nearby_images", True, "Aggregate nearby refs", "Also use the references next to the best one for PnP.", "Tracker", "Candidates"),
    P("nearby_max_images", 8, "Nearby refs, max", "How many nearby references to aggregate.", "Tracker", "Candidates", 0, 32, 1),
    # ── Tracker / Gate ────────────────────────────────────────────────────────────────────────────
    P("pnp_margin_m", 22.0, "Jump gate margin (m)", "A PnP position farther than the gate from the prior is rejected. "
      "Margin added to the distance the walker can cover.", "Tracker", "Gate", 1, 200, 0.5, fmt="%.1f"),
    P("max_walk_mps", 2.5, "Max walking speed (m/s)", "Walking speed bound used by the gate and the random-walk noise.", "Tracker", "Gate", 0.5, 10, 0.05),
    P("gate_speed_factor", 1.5, "Gate speed factor", "The gate assumes speed x this (capped at the max).", "Tracker", "Gate", 1.0, 5.0, 0.05),
    P("gate_vio_sigmas", 3.0, "VIO gate, sigmas", "With VIO the gate is margin + this x the filter's position std.", "Tracker", "Gate", 0.0, 10, 0.1),
    # ── Tracker / Kalman ──────────────────────────────────────────────────────────────────────────
    P("kf_init_sigma_m", 20.0, "Initial std (m)", "Position uncertainty of the filter at the start.", "Tracker", "Kalman", 1, 200, 0.5, fmt="%.1f"),
    P("sigma_q_scale", 1.0, "Process noise scale", "Scales the random-walk process noise (without VIO).", "Tracker", "Kalman", 0.0, 10, 0.05),
    P("kf_pnp_scale", 3.0, "PnP noise scale", "PnP position std = scale x reprojection rmse / sqrt(inliers).", "Tracker", "Kalman", 0.1, 20, 0.1),
    P("kf_pnp_sigma_min", 2.0, "PnP std, min (m)", "Lower clamp of the PnP position std.", "Tracker", "Kalman", 0.1, 50, 0.1),
    P("kf_pnp_sigma_max", 50.0, "PnP std, max (m)", "Upper clamp of the PnP position std.", "Tracker", "Kalman", 1, 500, 1.0, fmt="%.1f"),
    # ── VIO ───────────────────────────────────────────────────────────────────────────────────────
    P("vio_sigma_m", 0.4, "VIO drift (m/sqrt(m))", "Position std grows as this x sqrt(distance walked). Lower = the filter "
      "trusts the VIO more.", "VIO", "Motion model", 0.0, 5.0, 0.01),
    P("vio_fix_spacing_m", 1.0, "Alignment fix spacing (m)", "One accepted PnP fix is stored per this much VIO distance.", "VIO", "Alignment", 0.1, 20, 0.1),
    P("vio_window_s", 90.0, "Alignment window (s)", "Only fixes from the last seconds are used to fit the yaw.", "VIO", "Alignment", 5, 600, 1.0, fmt="%.0f"),
    P("vio_min_fixes", 6, "Alignment, min fixes", "Fixes needed before the yaw is fitted.", "VIO", "Alignment", 3, 100, 1),
    P("vio_min_baseline_m", 10.0, "Alignment, min baseline (m)", "Distance the walker must cover before the yaw is trusted.", "VIO", "Alignment", 1, 200, 0.5, fmt="%.1f"),
    P("vio_max_rms_m", 15.0, "Alignment, max residual (m)", "The fit is rejected when the robust residual is larger.", "VIO", "Alignment", 1, 100, 0.5, fmt="%.1f"),
    P("vio_huber_m", 8.0, "Alignment, outlier scale (m)", "Fixes farther than this from the fit are down-weighted.", "VIO", "Alignment", 1, 50, 0.5, fmt="%.1f"),
    # ── Engine / Matching ─────────────────────────────────────────────────────────────────────────
    P("filter_threshold", 0.1, "LightGlue threshold", "Match confidence threshold of LightGlue.", "Engine", "Matching", 0.0, 1.0, 0.01),
    P("detection_threshold", 0.1, "SuperPoint threshold", "Keypoint detection threshold of SuperPoint.", "Engine", "Matching", 0.0, 1.0, 0.005, fmt="%.3f"),
    P("max_keypoints", 1024, "Keypoints / query", "Maximum SuperPoint keypoints on the query image.", "Engine", "Matching", 64, 4096, 16),
    P("pnp_reproj_error", 12.0, "PnP RANSAC threshold (px)", "Reprojection error under which a match counts as an inlier.", "Engine", "Matching", 1, 50, 0.1, fmt="%.1f"),
    P("pnp_iterations", 150, "PnP RANSAC iterations", "SQPnP RANSAC iterations.", "Engine", "Matching", 10, 2000, 10),
    P("early_exit_candidates", 1, "Early exit, candidates", "Stop matching once this many references are strong.", "Engine", "Matching", 1, 20, 1),
    P("percentile_exit", 70, "Early exit, percentile", "Match-count percentile of the database that defines 'strong'. "
      "Recalibrates when the recording is restarted.", "Engine", "Matching", 1, 99, 1, apply="restart"),
    # ── Engine / Database (built once at start-up) ────────────────────────────────────────────────
    P("spatial_filter", "graph", "Spatial filter", "graph: references reachable along the street graph; euclidean: references within "
      "the search radius (no graph, no OSM download).", "Engine", "Database", apply="reload", choices=("graph", "euclidean")),
    P("neighbour_radius_m", 20.0, "Neighbour radius (m)", "References closer than this count as neighbours.", "Engine", "Database", 1, 100, 0.5, apply="reload", fmt="%.1f"),
    P("neighbour_max_heading_deg", 45.0, "Neighbour heading (deg)", "Neighbours must face within this angle.", "Engine", "Database", 5, 180, 1.0, apply="reload", fmt="%.0f"),
    P("gsv_graph_radius_m", 18.0, "Graph connection radius (m)", "Panoramas closer than this are linked in the street graph.", "Engine", "Database", 5, 60, 0.5, apply="reload", fmt="%.1f"),
    P("osm_area", 750, "OSM area (m)", "Radius of the OSM road download for the street graph.", "Engine", "Database", 100, 3000, 10, apply="reload"),
]
_BY_KEY = {p.key: p for p in SPEC}


class Params:
    """Current values (attribute access: `params.search_radius_m`), with load/save to YAML."""

    def __init__(self, values: Optional[Dict[str, Any]] = None, path: Union[str, Path, None] = None):
        self._v: Dict[str, Any] = {p.key: p.default for p in SPEC}
        self.path = Path(path) if path else DEFAULT_PATH
        if values:
            self.update(values)
        self._saved = dict(self._v)

    def __getattr__(self, key: str):
        try:
            return self.__dict__["_v"][key]
        except KeyError:
            raise AttributeError(key) from None

    # ── values ─────────────────────────────────────────────────────────────
    def spec(self, key: str) -> P:
        return _BY_KEY[key]

    def set(self, key: str, value: Any) -> None:
        p = _BY_KEY[key]
        if p.kind == "bool":
            value = bool(value)
        elif p.kind == "int":
            value = int(round(float(value)))
        elif p.kind == "float":
            value = float(value)
        elif value not in p.choices:
            raise ValueError(f"{key}: {value!r} not in {list(p.choices)}")
        self._v[key] = value

    def update(self, values: Dict[str, Any]) -> None:
        for k, v in values.items():
            if k in _BY_KEY:
                self.set(k, v)
            else:
                print(f"[params] unknown parameter '{k}' ignored")

    def to_dict(self) -> Dict[str, Any]:
        return dict(self._v)

    def is_default(self, key: str) -> bool:
        return self._v[key] == _BY_KEY[key].default

    def reset(self, key: Optional[str] = None) -> Dict[str, Any]:
        """Back to the defaults (one key or all). Returns what changed."""
        changed = {}
        for p in SPEC if key is None else [_BY_KEY[key]]:
            if self._v[p.key] != p.default:
                self._v[p.key] = p.default
                changed[p.key] = p.default
        return changed

    # ── file ───────────────────────────────────────────────────────────────
    @property
    def dirty(self) -> bool:
        """Values differ from what is saved in the file."""
        return self._v != self._saved

    @classmethod
    def load(cls, path: Union[str, Path, None] = None) -> "Params":
        path = Path(path) if path else DEFAULT_PATH
        params = cls(path=path)
        if path.exists():
            params.apply_file()
        return params

    def apply_file(self) -> Dict[str, Any]:
        """(Re)read the file into the current values; returns the keys that changed."""
        import yaml
        before = dict(self._v)
        data = yaml.safe_load(self.path.read_text()) or {}
        flat = {}
        for group_values in data.values():
            if isinstance(group_values, dict):
                flat.update(group_values)
        self._v = {p.key: p.default for p in SPEC}
        self.update(flat)
        self._saved = dict(self._v)
        return {k: v for k, v in self._v.items() if before.get(k) != v}

    def save(self, path: Union[str, Path, None] = None) -> Path:
        import yaml
        path = Path(path) if path else self.path
        out: Dict[str, Dict[str, Any]] = {}
        for p in SPEC:
            out.setdefault(f"{p.panel}/{p.group}", {})[p.key] = self._v[p.key]
        header = ("# Spotter live-runner parameters (spotter/params.py lists every one with its range and tooltip).\n"
                  "# Edit here or in the dev UI (Config menu -> Save). Command-line flags override these.\n")
        path.write_text(header + yaml.safe_dump(out, sort_keys=False, default_flow_style=False))
        self._saved = dict(self._v)
        return path
