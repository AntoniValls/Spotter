#!/usr/bin/env bash
# GPS-free run on the Mataro recording with the repo's virtual environment.
#   ./run_mataro.sh                  run as is
#   ./run_mataro.sh --no-display     any extra argument is passed on (a later flag overrides the ones below)
set -e
cd "$(dirname "$(readlink -f "$0")")"       # the repo folder, wherever this is started from

exec .venv/bin/python apps/live.py \
    --features data/gsv_images/mataro/features \
    --mode gps_off \
    --sequence "$HOME/Documents/Datasets/mataro/seq1" \
    --start "41.53117199820508, 2.4366167286824023" \
    "$@"
