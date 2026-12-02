"""Developer UI of the live runner, after SmartGaze3's DevelopLayer.

Two modes, switched with F11:
  * live  - the trajectory on the OSM map next to the camera frame, full window (always available);
  * dev   - a dockable workspace: menu bar, one window per section (Camera, Trajectory, Data, ...).
            Windows are dockable; the layout is saved in config/devui.ini and each section's open state in
            config/devui.json, so it comes back as you left it.
Esc quits. New panels: subclass `Section` (spotter/devui/section.py) and add it to
`spotter/devui/sections/__init__.py:default_sections`.
"""
from __future__ import annotations

import json
from typing import List, Optional

import numpy as np
from imgui_bundle import hello_imgui, imgui

from spotter.devui.osm_map import TrajectoryMap
from spotter.devui.section import Section
from spotter.devui.sections import default_sections
from spotter.devui import theme
from spotter.devui.state import SharedState
from spotter.paths import CONFIG

INI_PATH = CONFIG / "devui.ini"
SETTINGS_PATH = CONFIG / "devui.json"


class UIContext:
    """What the sections read: shared state, the accumulated per-frame records, the map."""

    def __init__(self, shared: SharedState, tmap: TrajectoryMap):
        self.shared, self.tmap = shared, tmap
        self.latest = None
        self.new_frame = False
        self.records: List[dict] = []
        self._last_index = None
        self._gen = 0
        self.just_reset = False          # True for the frame in which a restart was received
        self.font_small = None           # smaller font for dense panels (Config); set when the fonts are loaded

    def pull(self) -> None:
        self.shared.pump()
        self.just_reset = self.shared.generation != self._gen
        if self.just_reset:
            self._gen = self.shared.generation
            self.records = []
            self._last_index = None
        self.records.extend(self.shared.records_since(len(self.records)))
        self.latest = self.shared.latest()
        idx = self.latest.index if self.latest else None
        self.new_frame = idx != self._last_index
        self._last_index = idx


class DevUI:
    def __init__(self, shared: SharedState, tmap: TrajectoryMap, sections: Optional[List[Section]] = None):
        self.ui = UIContext(shared, tmap)
        self.sections = sections if sections is not None else default_sections()
        self.dev = False                  # False: live view, True: dev workspace
        self._font = None
        self._need_layout = not INI_PATH.exists()
        self._frames = 0
        self.max_frames: Optional[int] = None
        self._load_settings()

    # ── settings ───────────────────────────────────────────────────────────
    def _load_settings(self) -> None:
        try:
            d = json.loads(SETTINGS_PATH.read_text())
        except (OSError, ValueError):
            return
        for s in self.sections:
            if s.name in d.get("sections", {}):
                s.deserialize(d["sections"][s.name])

    def _save_settings(self) -> None:
        try:
            SETTINGS_PATH.write_text(json.dumps({"sections": {s.name: s.serialize() for s in self.sections}}, indent=2))
        except OSError as e:
            print("[devui] could not save settings:", e)

    # ── run ────────────────────────────────────────────────────────────────
    def run(self, start_dev: bool = False, max_frames: Optional[int] = None, screenshot: Optional[str] = None):
        self.dev, self.max_frames = start_dev, max_frames
        p = hello_imgui.RunnerParams()
        p.app_window_params.window_title = "Spotter"
        p.app_window_params.window_geometry.size = (1600, 900)
        p.imgui_window_params.default_imgui_window_type = hello_imgui.DefaultImGuiWindowType.no_default_window
        p.imgui_window_params.enable_viewports = False
        p.fps_idling.enable_idling = False                       # data arrives asynchronously: keep redrawing
        p.ini_folder_type = hello_imgui.IniFolderType.absolute_path
        p.ini_filename = str(INI_PATH)
        p.ini_filename_use_app_window_title = False
        p.callbacks.post_init = lambda: setattr(imgui.get_io(), "config_flags",
                                                imgui.get_io().config_flags | imgui.ConfigFlags_.docking_enable.value)
        p.imgui_window_params.background_color = imgui.ImVec4(0, 0, 0, 1)
        p.callbacks.load_additional_fonts = self._load_fonts
        p.callbacks.setup_imgui_style = theme.apply
        p.callbacks.show_gui = self._gui
        p.callbacks.before_exit = self._before_exit
        hello_imgui.run(p)
        if screenshot:
            import cv2
            cv2.imwrite(screenshot, cv2.cvtColor(hello_imgui.final_app_window_screenshot(), cv2.COLOR_RGB2BGR))

    def _load_fonts(self) -> None:
        """Roboto instead of ImGui's built-in bitmap font; the built-in one stays if the file is missing."""
        try:
            self._font = hello_imgui.load_font(theme.FONT, theme.FONT_SIZE)
            self.ui.font_small = hello_imgui.load_font(theme.FONT, theme.FONT_SIZE_SMALL)
        except Exception as e:
            print("[devui] font not loaded, using the default one:", e)
            hello_imgui.imgui_default_settings.load_default_font_with_font_awesome_icons()

    def _before_exit(self) -> None:
        self._save_settings()
        for s in self.sections:
            s.release()
        self.ui.shared.stop.set()                                # tell the tracker thread to stop

    # ── frame ──────────────────────────────────────────────────────────────
    def _gui(self) -> None:
        if self._font is not None:
            imgui.push_font(self._font)
        try:
            self._frame()
        finally:
            if self._font is not None:
                imgui.pop_font()

    def _frame(self) -> None:
        ui = self.ui
        ui.pull()
        if ui.just_reset:
            for s in self.sections:
                s.reset()
        for s in self.sections:
            if s.active or s.always_update:
                s.update(ui)

        if imgui.is_key_pressed(imgui.Key.f11, False):
            self.dev = not self.dev
        if not imgui.get_io().want_text_input:                   # playback shortcuts, as in SmartGaze3
            if imgui.is_key_pressed(imgui.Key.space, False):
                ui.shared.set_paused(not ui.shared.paused)
            if imgui.is_key_pressed(imgui.Key.period, True):     # holding '.' keeps stepping
                ui.shared.step()
        if imgui.is_key_pressed(imgui.Key.escape, False):
            hello_imgui.get_runner_params().app_shall_exit = True

        if self.dev:
            self._draw_dev()
        else:
            self._draw_live()

        self._frames += 1
        if self.max_frames is not None and self._frames >= self.max_frames:
            hello_imgui.get_runner_params().app_shall_exit = True

    def _draw_live(self) -> None:
        """Camera frame and trajectory map filling the window (SmartGaze3's 'fullscreen' main view)."""
        vp = imgui.get_main_viewport()
        imgui.set_next_window_pos(vp.pos)
        imgui.set_next_window_size(vp.size)
        flags = (imgui.WindowFlags_.no_decoration.value | imgui.WindowFlags_.no_move.value
                 | imgui.WindowFlags_.no_saved_settings.value | imgui.WindowFlags_.no_bring_to_front_on_focus.value
                 | imgui.WindowFlags_.no_nav_focus.value | imgui.WindowFlags_.no_scrollbar.value)
        imgui.push_style_var(imgui.StyleVar_.window_padding.value, imgui.ImVec2(0, 0))
        imgui.begin("##live", None, flags)
        imgui.pop_style_var()
        avail = imgui.get_content_region_avail()
        side = min(avail.y, avail.x * 0.45)
        cam, traj = self._section("camera"), self._section("trajectory")
        imgui.begin_child("##live_cam", imgui.ImVec2(avail.x - side, avail.y))
        cam.draw_content(self.ui, imgui.get_content_region_avail())
        imgui.end_child()
        imgui.same_line(0, 0)
        imgui.begin_child("##live_traj", imgui.ImVec2(side, avail.y))
        traj.draw_content(self.ui, imgui.get_content_region_avail())
        imgui.end_child()
        snap = self.ui.latest
        hint = ("F11: dev UI    Space: pause    .: step    Esc: quit" + (f"    {snap.fps:.1f} FPS" if snap else "")
                + ("    PAUSED" if self.ui.shared.paused else ""))
        imgui.get_window_draw_list().add_text(imgui.ImVec2(vp.pos.x + 10, vp.pos.y + vp.size.y - 22),
                                              imgui.get_color_u32(imgui.ImVec4(1, 1, 1, 0.8)), hint)
        imgui.end()

    def _draw_dev(self) -> None:
        if imgui.begin_main_menu_bar():
            if imgui.begin_menu("File"):
                if imgui.menu_item("Live view", "F11", False)[0]:
                    self.dev = False
                if imgui.menu_item("Quit", "Esc", False)[0]:
                    hello_imgui.get_runner_params().app_shall_exit = True
                imgui.end_menu()
            menus = []
            for s in self.sections:
                if s.menu not in menus:
                    menus.append(s.menu)
            for m in menus:
                if imgui.begin_menu(m):
                    for s in self.sections:
                        if s.menu == m:
                            s.active = imgui.menu_item(s.display_name, "", s.active)[1]
                    imgui.end_menu()
            imgui.end_main_menu_bar()

        dock_id = imgui.dock_space_over_viewport(0, imgui.get_main_viewport(),
                                                 imgui.DockNodeFlags_.passthru_central_node.value)
        if self._need_layout:
            self._default_layout(dock_id)
            self._need_layout = False
        for s in self.sections:
            if s.active:
                s.draw(self.ui)

    def _default_layout(self, dock_id: int) -> None:
        """First run only (no saved layout): camera and data on the left, trajectory on the right."""
        try:
            di = imgui.internal
            vp = imgui.get_main_viewport()
            di.dock_builder_remove_node_child_nodes(dock_id)
            di.dock_builder_set_node_size(dock_id, vp.work_size)
            left = di.dock_builder_split_node(dock_id, imgui.Dir.left, 0.38)
            top = di.dock_builder_split_node(left.id_at_dir, imgui.Dir.up, 0.45)
            pb = di.dock_builder_split_node(top.id_at_dir, imgui.Dir.down, 0.22)
            di.dock_builder_dock_window("Camera", pb.id_at_opposite_dir)
            di.dock_builder_dock_window("Playback", pb.id_at_dir)
            di.dock_builder_dock_window("Data", top.id_at_opposite_dir)
            di.dock_builder_dock_window("Trajectory", left.id_at_opposite_dir)
            di.dock_builder_finish(dock_id)
        except Exception as e:                                       # layout is a nicety, never fatal
            print("[devui] default layout not applied:", e)

    def _section(self, name: str) -> Section:
        return next(s for s in self.sections if s.name == name)
