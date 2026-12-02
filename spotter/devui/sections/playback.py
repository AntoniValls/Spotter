from __future__ import annotations

from imgui_bundle import imgui

from spotter.devui.section import Section

BTN_W, BTN_H, GAP = 40.0, 28.0, 8.0          # as in SmartGaze3's playback panel


def _v(x: float, y: float):
    return imgui.ImVec2(x, y)


def _restart_glyph(dl, c, col) -> None:       # |<
    dl.add_rect_filled(_v(c.x - 7, c.y - 7), _v(c.x - 4, c.y + 7), col)
    dl.add_triangle_filled(_v(c.x + 7, c.y - 7), _v(c.x + 7, c.y + 7), _v(c.x - 2, c.y), col)


def _step_glyph(dl, c, col) -> None:          # >|
    dl.add_triangle_filled(_v(c.x - 7, c.y - 7), _v(c.x - 7, c.y + 7), _v(c.x + 2, c.y), col)
    dl.add_rect_filled(_v(c.x + 4, c.y - 7), _v(c.x + 7, c.y + 7), col)


def _play_pause_glyph(dl, c, show_play, col) -> None:
    if show_play:                              # >
        dl.add_triangle_filled(_v(c.x - 5, c.y - 7), _v(c.x - 5, c.y + 7), _v(c.x + 7, c.y), col)
    else:                                      # ||
        dl.add_rect_filled(_v(c.x - 6, c.y - 7), _v(c.x - 2, c.y + 7), col)
        dl.add_rect_filled(_v(c.x + 2, c.y - 7), _v(c.x + 6, c.y + 7), col)


class PlaybackView(Section):
    """|<  restart    || / >  pause / resume    >|  one frame (while paused). The tracker process obeys."""
    menu, display_name, name, default_active = "Tracker", "Playback", "playback", True
    default_size = (230, 78)

    def draw_content(self, ui, avail) -> None:
        sh = ui.shared
        paused = sh.paused
        can_restart = bool(sh.caps.get("restart"))        # recorded sequences only
        row_w = BTN_W * 3 + GAP * 2
        imgui.set_cursor_pos_x(imgui.get_cursor_pos_x() + (avail.x - row_w) * 0.5)

        imgui.begin_disabled(not can_restart)
        if imgui.button("##pb_restart", _v(BTN_W, BTN_H)):
            sh.restart()
        r0, r1 = imgui.get_item_rect_min(), imgui.get_item_rect_max()
        imgui.end_disabled()

        imgui.same_line(0, GAP)
        if imgui.button("##pb_toggle", _v(BTN_W, BTN_H)):
            sh.set_paused(not paused)
        t0, t1 = imgui.get_item_rect_min(), imgui.get_item_rect_max()

        imgui.same_line(0, GAP)
        imgui.begin_disabled(not paused)
        if imgui.button("##pb_step", _v(BTN_W, BTN_H)):
            sh.step()
        s0, s1 = imgui.get_item_rect_min(), imgui.get_item_rect_max()
        imgui.end_disabled()

        dl = imgui.get_window_draw_list()
        text, dim = imgui.get_color_u32(imgui.Col_.text.value), imgui.get_color_u32(imgui.Col_.text_disabled.value)
        mid = lambda a, b: _v((a.x + b.x) * 0.5, (a.y + b.y) * 0.5)
        _restart_glyph(dl, mid(r0, r1), text if can_restart else dim)
        _play_pause_glyph(dl, mid(t0, t1), paused, text)
        _step_glyph(dl, mid(s0, s1), text if paused else dim)
