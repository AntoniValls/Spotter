#!/usr/bin/env python3
"""Build the geo-referenced facade database.

Run in the build environment (.venv-build, see requirements-build.txt):
    python apps/build_database.py --help
"""
from spotter.offline.build import main

if __name__ == "__main__":
    main()
