"""Retry wrapper for OpenStreetMap (Overpass) requests used by the database build.

The public Overpass servers often answer 502/504 ("at capacity") for a while. osmnx caches successful
responses on disk, so retrying only repeats the request that failed. Set OVERPASS_URL (e.g. a mirror
such as https://overpass.kumi.systems/api) to use a different server.
"""
from __future__ import annotations

import os
import time

import osmnx as ox
import requests
from osmnx._errors import ResponseStatusCodeError

if os.environ.get("OVERPASS_URL"):
    ox.settings.overpass_url = os.environ["OVERPASS_URL"]


def osm_retry(fn, *args, attempts: int = 6, wait_s: float = 10.0, **kwargs):
    """Call an osmnx function, retrying transient server/network errors with exponential backoff."""
    for i in range(attempts):
        try:
            return fn(*args, **kwargs)
        except (ResponseStatusCodeError, requests.exceptions.RequestException) as e:
            if i == attempts - 1:
                raise
            delay = wait_s * 2 ** i
            print(f"[osm] {type(e).__name__}: {str(e).splitlines()[0][:100]} "
                  f"- retry {i + 1}/{attempts - 1} in {delay:.0f}s")
            time.sleep(delay)
