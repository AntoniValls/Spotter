from __future__ import annotations

from imgui_bundle import imgui

from spotter.devui.gl import Texture
from spotter.devui.section import Section


class CameraView(Section):
    menu, display_name, name, default_active = "View", "Camera", "camera", True
    default_size = (640, 420)

    def __init__(self):
        super().__init__()
        self.tex = Texture()

    def release(self) -> None:
        self.tex.release()

    def draw_content(self, ui, avail) -> None:
        snap = ui.latest
        if snap is None:
            imgui.text(ui.shared.status)
            return
        h, w = snap.preview.shape[:2]
        s = min(avail.x / w, avail.y / h)
        if s <= 0:
            return
        if ui.new_frame or self.tex.id is None:
            self.tex.update(snap.preview)
        self.tex.show(w * s, h * s)
        r = snap.r
        p0 = imgui.get_item_rect_min()
        ok = r["success"]
        txt = "OK" if ok else "FAIL: " + str(r["reason"])[:60]
        col = imgui.get_color_u32(imgui.ImVec4(0.2, 1.0, 0.2, 1) if ok else imgui.ImVec4(1.0, 0.55, 0.1, 1))
        dl = imgui.get_window_draw_list()
        dl.add_text(imgui.ImVec2(p0.x + 9, p0.y + 7), imgui.get_color_u32(imgui.ImVec4(0, 0, 0, 1)), txt)
        dl.add_text(imgui.ImVec2(p0.x + 8, p0.y + 6), col, txt)
