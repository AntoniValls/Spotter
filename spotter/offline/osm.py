"""Overpass (OpenStreetMap) access for the database build and the GPS-free road graph.

The public Overpass servers often answer 502/504 ("at capacity") for a while, and the server itself asks
clients to retry with exponential backoff. `osm_retry` therefore:
  * rotates through several Overpass endpoints (a failure moves to the next one at once; the backoff wait
    only applies after every endpoint has failed), and
  * keeps osmnx's response cache in an absolute folder (data/osm_cache), so a query that succeeded once is
    never sent again, whichever directory the script is started from.

Set OVERPASS_URL to a comma-separated list of endpoints (each ending in /api) to override the defaults.
"""
from __future__ import annotations

import os
import time

import osmnx as ox
import requests
from osmnx._errors import ResponseStatusCodeError

from spotter.paths import DATA

DEFAULT_ENDPOINTS = [
    "https://overpass-api.de/api",
    "https://maps.mail.ru/osm/tools/overpass/api",
]
ENDPOINTS = [u.strip().rstrip("/") for u in os.environ.get("OVERPASS_URL", "").split(",") if u.strip()] \
    or DEFAULT_ENDPOINTS

ox.settings.cache_folder = str(DATA / "osm_cache")
ox.settings.use_cache = True


def osm_retry(fn, *args, cycles: int = 4, wait_s: float = 10.0, **kwargs):
    """Call an osmnx function; on a server/network error try the next endpoint, and after a full pass over
    all endpoints wait wait_s * 2**pass seconds before the next pass."""
    n = len(ENDPOINTS)
    for i in range(cycles * n):
        ox.settings.overpass_url = ENDPOINTS[i % n]
        try:
            return fn(*args, **kwargs)
        except (ResponseStatusCodeError, requests.exceptions.RequestException) as e:
            if i == cycles * n - 1:
                raise
            delay = wait_s * 2 ** (i // n) if (i + 1) % n == 0 else 0
            print(f"[osm] {ENDPOINTS[i % n]}: {type(e).__name__}: {str(e).splitlines()[0][:80]} - "
                  f"{'retry in %.0fs' % delay if delay else 'trying next endpoint'}")
            time.sleep(delay)
