"""API keys for external services, read from the environment or config/api_keys.env.

File format (config/api_keys.env, gitignored): one ``NAME=value`` per line, ``#`` comments allowed.
An environment variable with the same name takes precedence over the file.
Add a new service by adding a line to the file and calling ``get_api_key("NAME")``.
"""
from __future__ import annotations

import os
from functools import lru_cache

from spotter.paths import CONFIG

API_KEYS_FILE = CONFIG / "api_keys.env"


@lru_cache(maxsize=1)
def _read_file() -> dict[str, str]:
    keys: dict[str, str] = {}
    if API_KEYS_FILE.is_file():
        for line in API_KEYS_FILE.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            name, value = line.split("=", 1)
            keys[name.strip()] = value.strip().strip("'\"")
    return keys


def get_api_key(name: str) -> str:
    """Return the key called ``name``; raise a helpful error if it is missing or empty."""
    value = os.environ.get(name) or _read_file().get(name, "")
    if not value:
        raise KeyError(
            f"API key {name} is not set. Add `{name}=<key>` to {API_KEYS_FILE} "
            f"(see config/api_keys.env.example) or export it as an environment variable.")
    return value
