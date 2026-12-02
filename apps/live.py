#!/usr/bin/env python3
"""Real-time Spotter loop with the dev UI (see spotter/online/live.py for the options).

Live camera + phone GPS (gps_on):
    python apps/live.py --features data/<city>/features \
        --device 0 --hfov 90 --gps-url ws://<phone-ip>:8080/sensor/connect?type=android.sensor.location

GPS-free (start position needed, as offline GT frame 0):
    ... --mode gps_off --start 41.4036,2.1744 --device /dev/video2

Replay a recorded sequence through the same loop:
    ... --sequence data/<seq> --mode gps_on [--realtime]

The trajectory on the OSM map and the camera are always shown; F11 opens the dev UI panels, Esc quits.
"""
from spotter.online.live import main

if __name__ == "__main__":
    main()
