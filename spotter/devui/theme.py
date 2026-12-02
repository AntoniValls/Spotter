"""Dev-UI look: near-black backgrounds, one teal accent, no grey. Edit the palette here."""
from __future__ import annotations

from imgui_bundle import imgui

FONT = "fonts/Roboto/Roboto-Regular.ttf"      # ships with imgui-bundle; "fonts/Inconsolata-Medium.ttf" is monospaced
FONT_SIZE = 17.0

# palette (r, g, b, a). Backgrounds are black with a faint blue tint; widgets and borders are dark teal.
BLACK = (0.0, 0.0, 0.0, 1.0)
BG = (0.012, 0.015, 0.02, 1.0)
POPUP = (0.0, 0.004, 0.008, 0.98)
EDGE = (0.03, 0.17, 0.22, 1.0)                # borders, separators
WIDGET = (0.015, 0.075, 0.10, 1.0)
WIDGET_HOVER = (0.03, 0.16, 0.22, 1.0)
WIDGET_ACTIVE = (0.05, 0.27, 0.36, 1.0)
ACCENT = (0.12, 0.80, 0.90, 1.0)              # check marks, plot lines, selection
TEXT = (0.84, 0.96, 1.0, 1.0)
TEXT_DIM = (0.20, 0.50, 0.56, 1.0)            # disabled text: dim teal, not grey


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
        (C.title_bg, BLACK), (C.title_bg_active, (0.0, 0.05, 0.07, 1.0)), (C.title_bg_collapsed, BLACK),
        (C.menu_bar_bg, BLACK),
        (C.scrollbar_bg, BLACK), (C.scrollbar_grab, WIDGET_HOVER), (C.scrollbar_grab_hovered, WIDGET_ACTIVE),
        (C.scrollbar_grab_active, ACCENT),
        (C.check_mark, ACCENT), (C.slider_grab, WIDGET_ACTIVE), (C.slider_grab_active, ACCENT),
        (C.button, WIDGET), (C.button_hovered, WIDGET_HOVER), (C.button_active, WIDGET_ACTIVE),
        (C.header, WIDGET), (C.header_hovered, WIDGET_HOVER), (C.header_active, WIDGET_ACTIVE),
        (C.separator, EDGE), (C.separator_hovered, ACCENT), (C.separator_active, ACCENT),
        (C.resize_grip, (0.03, 0.17, 0.22, 0.5)), (C.resize_grip_hovered, WIDGET_ACTIVE), (C.resize_grip_active, ACCENT),
        (C.tab, BLACK), (C.tab_hovered, WIDGET_HOVER), (C.tab_selected, WIDGET), (C.tab_selected_overline, ACCENT),
        (C.tab_dimmed, BLACK), (C.tab_dimmed_selected, (0.0, 0.05, 0.07, 1.0)),
        (C.docking_preview, (0.12, 0.80, 0.90, 0.30)), (C.docking_empty_bg, BLACK),
        (C.plot_lines, ACCENT), (C.plot_lines_hovered, (1.0, 0.75, 0.2, 1.0)),
        (C.plot_histogram, ACCENT), (C.plot_histogram_hovered, (1.0, 0.75, 0.2, 1.0)),
        (C.table_header_bg, (0.0, 0.05, 0.07, 1.0)), (C.table_border_strong, EDGE), (C.table_border_light, (0.02, 0.10, 0.13, 1.0)),
        (C.table_row_bg, (0, 0, 0, 0)), (C.table_row_bg_alt, (0.01, 0.045, 0.06, 0.6)),
        (C.text_selected_bg, (0.12, 0.80, 0.90, 0.30)), (C.drag_drop_target, ACCENT),
        (C.nav_highlight, ACCENT), (C.nav_windowing_highlight, ACCENT),
        (C.nav_windowing_dim_bg, (0, 0, 0, 0.6)), (C.modal_window_dim_bg, (0, 0, 0, 0.7)),
    ]:
        _c(col, rgba)
