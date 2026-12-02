from __future__ import annotations

import numpy as np
from imgui_bundle import imgui

from spotter.devui.gl import Texture
from spotter.devui.section import Section

GREEN = (0.2, 0.9, 0.2, 1.0)
ORANGE = (1.0, 0.55, 0.1, 0.55)
RED = (1.0, 0.1, 0.1, 1.0)


class TrajectoryView(Section):
    """Filtered trajectory (green line, broken where frames were rejected), raw PnP fixes (orange) and the
    current position on OpenStreetMap tiles with the database viewpoints (grey)."""
    menu, display_name, name, default_active = "View", "Trajectory", "trajectory", True
    default_size = (680, 700)
    always_update = True            # keeps accumulating the track while its window is closed (live view uses it)
    MAX_RAW_DOTS = 800

    def __init__(self):
        super().__init__()
        self.tex = Texture()
        self._n = 0
        self.segments = [[]]        # lists of map-pixel points; a rejected frame starts a new segment
        self.raw = []
        self.cur = None

    def release(self) -> None:
        self.tex.release()

    def update(self, ui) -> None:
        for rec in ui.records[self._n:]:
            if rec.get("raw_lat") is not None:
                self.raw.append(ui.tmap._px(rec["raw_lat"], rec["raw_lon"]))
            if rec["success"]:
                self.cur = ui.tmap._px(rec["lat"], rec["lon"])
                self.segments[-1].append(self.cur)
            elif self.segments[-1]:
                self.segments.append([])
        self._n = len(ui.records)

    def draw_content(self, ui, avail) -> None:
        side = min(avail.x, avail.y)
        if side <= 0:
            return
        if self.tex.id is None:                      # the OSM image is static: upload once
            self.tex.update(ui.tmap.base)
        self.tex.show(int(side), int(side))
        p0 = imgui.get_item_rect_min()
        k = int(side) / ui.tmap.size
        P = lambda p: imgui.ImVec2(p0.x + p[0] * k, p0.y + p[1] * k)
        dl = imgui.get_window_draw_list()
        c_raw = imgui.get_color_u32(imgui.ImVec4(*ORANGE))
        for p in self.raw[-self.MAX_RAW_DOTS:]:
            dl.add_circle_filled(P(p), 2.0, c_raw)
        c_line = imgui.get_color_u32(imgui.ImVec4(*GREEN))
        for seg in self.segments:
            if len(seg) > 1:
                dl.add_polyline([P(p) for p in seg], c_line, 0, 3.0)
        if self.cur is not None:
            dl.add_circle_filled(P(self.cur), 8.0, imgui.get_color_u32(imgui.ImVec4(*RED)))
            dl.add_circle(P(self.cur), 8.0, imgui.get_color_u32(imgui.ImVec4(1, 1, 1, 1)), 0, 2.0)
        dl.add_text(imgui.ImVec2(p0.x + 8, p0.y + 6), imgui.get_color_u32(imgui.ImVec4(0.1, 0.1, 0.1, 1)),
                    "grey: GSV viewpoints   orange: raw PnP   green: filtered")
