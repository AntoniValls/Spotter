"""Dev-UI look: near-black backgrounds, one teal accent, no grey. Edit the palette here."""
from __future__ import annotations

from imgui_bundle import imgui

FONT = "fonts/Roboto/Roboto-Regular.ttf"      # ships with imgui-bundle; "fonts/Inconsolata-Medium.ttf" is monospaced
FONT_SIZE = 17.0
FONT_SIZE_SMALL = 14.0                        # Config panels

# palette (r, g, b, a). Backgrounds are black with a faint blue tint; widgets and borders are dark teal,
# each interaction state one step brighter, so a widget is visible on the background without any grey.
BLACK = (0.0, 0.0, 0.0, 1.0)
BG = (0.010, 0.014, 0.020, 1.0)
POPUP = (0.0, 0.006, 0.012, 0.98)
EDGE = (0.05, 0.24, 0.30, 1.0)                # borders, separators
WIDGET = (0.020, 0.095, 0.125, 1.0)           # frames, buttons
WIDGET_HOVER = (0.04, 0.20, 0.27, 1.0)
WIDGET_ACTIVE = (0.07, 0.34, 0.45, 1.0)
HEADER = (0.03, 0.13, 0.17, 1.0)              # collapsing headers: a bit more present than widgets
TITLE_FOCUS = (0.02, 0.10, 0.14, 1.0)         # title bar of the focused window
ACCENT = (0.15, 0.85, 0.95, 1.0)              # check marks, plot lines, selection
TEXT = (0.95, 0.95, 0.95, 1.0)                # neutral white: no colour cast on the letters
TEXT_DIM = (0.66, 0.66, 0.66, 1.0)              # secondary text: neutral, readable on black

# status colours, one set for every panel (text on the dark UI; the map overlays keep their own, they sit on light tiles)
GOOD = imgui.ImVec4(0.30, 0.92, 0.62, 1.0)    # ok / localized / running
WARN = imgui.ImVec4(1.00, 0.74, 0.22, 1.0)    # paused / rejected frame / value changed from its default
BAD = imgui.ImVec4(1.00, 0.36, 0.40, 1.0)     # error
INFO = imgui.ImVec4(0.86, 0.86, 0.86, 1.0)    # finished / neutral notes


def _c(col, rgba) -> None:
    imgui.get_style().set_color_(col.value, imgui.ImVec4(*rgba))


def apply() -> None:
    C = imgui.Col_
    st = imgui.get_style()
    st.window_rounding = st.child_rounding = st.popup_rounding = 2.0
    st.frame_rounding = st.grab_rounding = st.scrollbar_rounding = st.tab_rounding = 2.0
    st.window_border_size = 1.0
    st.frame_border_size = 0.0

    for col, rgba in [
        (C.text, TEXT), (C.text_disabled, TEXT_DIM),
        (C.window_bg, BG), (C.child_bg, (0, 0, 0, 0)), (C.popup_bg, POPUP),
        (C.border, EDGE), (C.border_shadow, (0, 0, 0, 0)),
        (C.frame_bg, WIDGET), (C.frame_bg_hovered, WIDGET_HOVER), (C.frame_bg_active, WIDGET_ACTIVE),
        (C.title_bg, BLACK), (C.title_bg_active, TITLE_FOCUS), (C.title_bg_collapsed, BLACK),
        (C.menu_bar_bg, BLACK),
        (C.scrollbar_bg, BLACK), (C.scrollbar_grab, WIDGET_HOVER), (C.scrollbar_grab_hovered, WIDGET_ACTIVE),
        (C.scrollbar_grab_active, ACCENT),
        (C.check_mark, ACCENT), (C.slider_grab, WIDGET_ACTIVE), (C.slider_grab_active, ACCENT),
        (C.button, WIDGET), (C.button_hovered, WIDGET_HOVER), (C.button_active, WIDGET_ACTIVE),
        (C.header, HEADER), (C.header_hovered, WIDGET_HOVER), (C.header_active, WIDGET_ACTIVE),
        (C.separator, EDGE), (C.separator_hovered, ACCENT), (C.separator_active, ACCENT),
        (C.resize_grip, (0.05, 0.24, 0.30, 0.6)), (C.resize_grip_hovered, WIDGET_ACTIVE), (C.resize_grip_active, ACCENT),
        (C.tab, BLACK), (C.tab_hovered, WIDGET_HOVER), (C.tab_selected, HEADER), (C.tab_selected_overline, ACCENT),
        (C.tab_dimmed, BLACK), (C.tab_dimmed_selected, TITLE_FOCUS),
        (C.docking_preview, (0.15, 0.85, 0.95, 0.30)), (C.docking_empty_bg, BLACK),
        (C.plot_lines, ACCENT), (C.plot_lines_hovered, (WARN.x, WARN.y, WARN.z, 1.0)),
        (C.plot_histogram, ACCENT), (C.plot_histogram_hovered, (WARN.x, WARN.y, WARN.z, 1.0)),
        (C.table_header_bg, HEADER), (C.table_border_strong, EDGE), (C.table_border_light, (0.03, 0.13, 0.17, 1.0)),
        (C.table_row_bg, (0, 0, 0, 0)), (C.table_row_bg_alt, (0.02, 0.07, 0.09, 0.7)),
        (C.text_selected_bg, (0.15, 0.85, 0.95, 0.30)), (C.drag_drop_target, ACCENT),
        (C.nav_highlight, ACCENT), (C.nav_windowing_highlight, ACCENT),
        (C.nav_windowing_dim_bg, (0, 0, 0, 0.6)), (C.modal_window_dim_bg, (0, 0, 0, 0.7)),
    ]:
        _c(col, rgba)
