"""Spotter: visual localization from geo-referenced building-facade landmarks.

Layout follows Fig. 2 of the paper:
    spotter.offline   geo-referenced facade database construction (top of Fig. 2)
    spotter.online    cascaded retrieval -> matching -> PnP -> KF -> jump gate (bottom of Fig. 2)
    spotter.io        frame / GPS sources and file formats
"""
from spotter.paths import add_module_paths as _add_module_paths

_add_module_paths()
