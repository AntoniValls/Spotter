from __future__ import annotations

from pathlib import Path

import numpy as np
from imgui_bundle import imgui

from spotter.devui.section import Section


def _ll(a, b):
    return f"{a:.6f}, {b:.6f}" if a is not None and b is not None else "--"


class DataView(Section):
    """Numbers of the latest frame and short histories."""
    menu, display_name, name, default_active = "Tracker", "Data", "data", True
    default_size = (560, 640)
    HISTORY = 300

    def draw_content(self, ui, avail) -> None:
        snap = ui.latest
        if snap is None:
            imgui.text(f"{ui.shared.status}")
            if ui.shared.error:
                imgui.text_colored(imgui.ImVec4(1, 0.3, 0.3, 1), "tracker stopped: " + ui.shared.error)
            return
        r = snap.r
        ok = r["success"]
        T = r.get("timings_ms", {})
        green, orange = imgui.ImVec4(0.3, 1, 0.3, 1), imgui.ImVec4(1, 0.6, 0.15, 1)

        if self.collapsing("Status"):
            imgui.text_colored(green if ok else orange, "OK" if ok else "FAIL")
            imgui.same_line()
            imgui.text(str(r["reason"]))
            imgui.text(f"frame {snap.index}   t = {snap.ts_ms / 1000:.2f} s   {snap.fps:.1f} FPS   "
                       f"localized {snap.n_success}/{snap.n_frames}   search radius x{snap.radius_scale:.2f}")
            for k, v in ui.shared.info.items():
                imgui.text_disabled(f"{k}: {v}")
            if ui.shared.finished:
                imgui.text_colored(imgui.ImVec4(0.6, 0.8, 1, 1), "source finished")
            if ui.shared.error:
                imgui.text_colored(imgui.ImVec4(1, 0.3, 0.3, 1), "tracker stopped: " + ui.shared.error)

        if self.collapsing("Position"):
            imgui.text(f"proposed  (PnP)   {_ll(r.get('prop_lat'), r.get('prop_lon'))}")
            imgui.text(f"corrected (KF)    {_ll(r.get('lat'), r.get('lon'))}")
            imgui.text(f"prior             {_ll(*r.get('prior', (None, None)))}")
            if r.get("yaw") is not None:
                compass = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][int(((r["yaw"] + 22.5) % 360) // 45)]
                imgui.text(f"camera heading  {r['yaw']:.0f} deg {compass}   (PnP, clockwise from north)")
            if "jump_m" in r:
                imgui.text(f"jump {r['jump_m']:.1f} m   limit {r['jump_thr_m']:.1f} m")

        if self.collapsing("Matching"):
            ref = r.get("reference_file")
            imgui.text(f"reference  {Path(str(ref)).stem.replace('features_image_', '')[:60] if ref else '--'}")
            imgui.text(f"matches {r.get('matches', '--')}  (best ref {r.get('reference_matches', '--')})   "
                       f"inliers {r.get('inliers', '--')}   rmse {r.get('reproj_rmse_px', float('nan')):.2f} px")

        if "vio_active" in r and ui.shared.info.get("VIO"):
            if self.collapsing("VIO"):
                imgui.text_colored(green if r["vio_active"] else orange,
                                   "ACTIVE (motion model)" if r["vio_active"] else "not active (random walk)")
                th = r.get("vio_theta_deg")
                imgui.text(f"yaw to UTM {th:.1f} deg" if th is not None else "yaw to UTM: not aligned yet")
                imgui.text(f"alignment fixes {r.get('vio_fixes')}   residual "
                           f"{r['vio_rms_m']:.1f} m" if r.get("vio_rms_m") is not None else
                           f"alignment fixes {r.get('vio_fixes')}")

        if self.collapsing("Timings"):
            rows = [("total", T.get("total")), ("preprocess", T.get("preprocess")), ("engine", T.get("engine"))]
            rows += sorted(((k.replace("engine.", "  "), v) for k, v in T.items()
                            if k.startswith("engine.") and k.endswith("_ms") and v and v > 0.5),
                           key=lambda kv: -kv[1])
            if imgui.begin_table("##timings", 2, imgui.TableFlags_.row_bg.value | imgui.TableFlags_.sizing_stretch_prop.value):
                for k, v in rows:
                    if v is None:
                        continue
                    imgui.table_next_row()
                    imgui.table_next_column(); imgui.text(k)
                    imgui.table_next_column(); imgui.text(f"{v:.1f} ms")
                imgui.end_table()
            recs = ui.records[-self.HISTORY:]
            if len(recs) > 2:
                tot = np.array([x.get("timings_ms", {}).get("total", 0.0) for x in recs], np.float32)
                fps = np.array([x.get("fps", 0.0) for x in recs], np.float32)
                w = imgui.get_content_region_avail().x
                imgui.plot_lines("##tot", tot, overlay_text=f"frame time {tot[-1]:.0f} ms", graph_size=imgui.ImVec2(w, 60))
                imgui.plot_lines("##fps", fps, overlay_text=f"FPS {fps[-1]:.1f}", graph_size=imgui.ImVec2(w, 60))
