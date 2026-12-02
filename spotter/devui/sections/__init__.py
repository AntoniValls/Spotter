from spotter.devui.sections.camera import CameraView
from spotter.devui.sections.config import ParamsView
from spotter.devui.sections.data import DataView
from spotter.devui.sections.playback import PlaybackView
from spotter.devui.sections.trajectory import TrajectoryView


def default_sections():
    """Order = order of the menu entries. Add new panels here."""
    return [CameraView(), TrajectoryView(), PlaybackView(), DataView(),
            ParamsView("Tracker"), ParamsView("VIO"), ParamsView("Engine")]
