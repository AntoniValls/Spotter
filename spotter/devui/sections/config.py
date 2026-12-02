"""Config panels generated from spotter.params.SPEC, after SmartGaze3's config sections.

One panel per area (Tracker, VIO, Engine): a collapsing header per group, a drag widget per value with its
range, a hover tooltip, and live apply (the change is sent to the tracker process at once). A parameter that
differs from its default is shown in amber; right-click a widget to reset it. Save writes config/spotter.yaml.
"""
from __future__ import annotations

from imgui_bundle import imgui

from spotter.devui import theme
from spotter.devui.section import Section
from spotter.params import SPEC

AMBER = theme.WARN                            # value changed from its default / unsaved changes
APPLY_NOTE = {"live": "", "restart": "\n(takes effect when the recording is restarted)",
              "reload": "\n(saved in the file, takes effect at the next program start)"}


class ParamsView(Section):
    menu = "Config"
    default_size = (500, 600)

    def __init__(self, panel: str):
        super().__init__()
        self.panel = panel
        self.display_name = f"{panel} config"
        self.name = f"config_{panel.lower()}"
        self._msg = ""
        self.groups = list(dict.fromkeys(p.group for p in SPEC if p.panel == panel))

    def draw_content(self, ui, avail) -> None:
        small = ui.font_small                                   # these panels are dense: smaller letters
        if small is not None:
            imgui.push_font(small)
        try:
            self._content(ui, avail)
        finally:
            if small is not None:
                imgui.pop_font()

    def _content(self, ui, avail) -> None:
        params = ui.shared.params
        if params is None:
            imgui.text("no parameters available")
            return
        imgui.push_item_width(avail.x * 0.45)
        for group in self.groups:
            if not self.collapsing(group, True):
                continue
            imgui.push_id(group)
            imgui.indent()
            for p in SPEC:
                if p.panel == self.panel and p.group == group:
                    self._widget(ui, params, p)
            imgui.unindent()
            imgui.pop_id()
        imgui.pop_item_width()

        imgui.new_line()
        imgui.separator()
        if imgui.button("Save config"):
            self._msg = f"saved to {params.save()}"
        imgui.set_item_tooltip(f"Write every parameter to {params.path}")
        imgui.same_line()
        if imgui.button("Reload file"):
            try:
                ui.shared.send_params(params.apply_file())
                self._msg = f"reloaded {params.path.name}"
            except OSError as e:
                self._msg = f"cannot read {params.path}: {e}"
        imgui.set_item_tooltip("Discard the changes made here and read the file again")
        imgui.same_line()
        if imgui.button("Defaults"):
            ui.shared.send_params(params.reset())
            self._msg = "all parameters reset to their defaults (not saved yet)"
        imgui.set_item_tooltip("Reset every parameter to its built-in default")
        if params.dirty:
            imgui.text_colored(AMBER, "unsaved changes")
        else:
            imgui.text_disabled(self._msg or f"saved: {params.path.name}")

    def _widget(self, ui, params, p) -> None:
        v = getattr(params, p.key)
        modified = not params.is_default(p.key)
        if modified:
            imgui.push_style_color(imgui.Col_.text.value, AMBER)
        changed, nv = False, v
        if p.kind == "float":
            changed, nv = imgui.drag_float(p.label, v, p.step, p.lo, p.hi, p.fmt, imgui.SliderFlags_.always_clamp.value)
        elif p.kind == "int":
            changed, nv = imgui.drag_int(p.label, v, p.step, int(p.lo), int(p.hi), "%d", imgui.SliderFlags_.always_clamp.value)
        elif p.kind == "bool":
            changed, nv = imgui.checkbox(p.label, v)
        else:
            changed, i = imgui.combo(p.label, list(p.choices).index(v), list(p.choices))
            nv = p.choices[i]
        if modified:
            imgui.pop_style_color()
        imgui.set_item_tooltip(p.tip + APPLY_NOTE[p.apply] + (f"\ndefault: {p.default}" if modified else ""))
        if imgui.begin_popup_context_item("##ctx"):
            if imgui.menu_item("Reset to default", "", False)[0]:
                changed, nv = True, p.default
            imgui.end_popup()
        if p.apply != "live":
            imgui.same_line()
            imgui.text_disabled("[restart]" if p.apply == "restart" else "[next start]")
        if changed:
            params.set(p.key, nv)
            ui.shared.send_params({p.key: getattr(params, p.key)})
