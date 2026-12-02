"""Base class of a dev-UI panel ("section"), after SmartGaze3's develop::ISection.

A section has a menu group and a display name (the menu bar lists one checkbox per section), an `active`
flag (the window is open), `update` (cheap, runs when active) and `draw_content` (the widgets). Its
`active` flag and the open/closed state of its collapsing headers are saved with the layout.
"""
from __future__ import annotations

from typing import Dict

from imgui_bundle import imgui


class Section:
    menu = "View"                  # menu-bar group
    display_name = "Section"       # window title and menu entry
    name = "section"               # key in the saved settings
    default_active = False
    default_size = (520, 420)      # first-use window size (px); the saved layout takes over afterwards
    always_update = False          # update() also while the window is closed (e.g. it accumulates data)

    def __init__(self):
        self.active = self.default_active
        self._open: Dict[str, bool] = {}

    # --- to override -----------------------------------------------------------------------------------
    def update(self, ui) -> None:
        """Pull what this panel needs from `ui` (called every UI frame while active)."""

    def draw_content(self, ui, avail) -> None:
        """Widgets of the panel; `avail` is the content region (ImVec2)."""

    # --- provided --------------------------------------------------------------------------------------
    def draw(self, ui) -> None:
        """Dev-UI mode: the panel as a dockable window."""
        imgui.set_next_window_size(imgui.ImVec2(*self.default_size), imgui.Cond_.first_use_ever.value)
        expanded, opened = imgui.begin(self.display_name, self.active)
        self.active = opened
        if expanded:
            self.draw_content(ui, imgui.get_content_region_avail())
        imgui.end()

    def reset(self) -> None:
        """The run was restarted: drop what this panel accumulated."""

    def release(self) -> None:
        """Free GL resources (called once, with the GL context still alive, when the UI closes)."""

    def collapsing(self, label: str, default_open: bool = True) -> bool:
        """Collapsing header whose open/closed state survives restarts."""
        imgui.set_next_item_open(self._open.get(label, default_open), imgui.Cond_.once.value)
        opened = imgui.collapsing_header(label)
        self._open[label] = bool(opened)
        return bool(opened)

    def serialize(self) -> dict:
        return {"active": self.active, "open": self._open}

    def deserialize(self, d: dict) -> None:
        self.active = bool(d.get("active", self.active))
        self._open = dict(d.get("open", {}))
