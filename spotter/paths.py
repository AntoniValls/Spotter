"""Repo-relative locations, independent of the current working directory."""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA = REPO_ROOT / "data"
MODULES = REPO_ROOT / "modules"
CONFIG = REPO_ROOT / "config"
TMP = REPO_ROOT / "tmp"          # scratch outputs (debug plots, ...); gitignored
ZED_ROOT = DATA / "zed"
ZED_CALIBRATION = CONFIG / "SN16094143.conf"
VITURE_CALIBRATION = CONFIG / "viture_luma_pro.json"

# Third-party code cloned into modules/ that is not pip-installed.
# (LightGlue, map-anything and lang_segment_anything are installed editable.)
_MODULE_DIRS = ("mapinmeters", "Hierarchical-Localization", "lang_segment_anything", "map-anything")


def add_module_paths() -> None:
    for name in _MODULE_DIRS:
        p = MODULES / name
        if p.is_dir() and str(p) not in sys.path:
            sys.path.append(str(p))
