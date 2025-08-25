"""Camera source implementations for the camera recorder."""

from .single_source import SingleSource, WebcamSource, RecordingMode
from .multicam import BaseMulticam, MultiWebcamSource
from .multicam_device import MultiCamDevice, MultiCamDeviceConfig

__all__ = [
    "SingleSource",
    "WebcamSource", 
    "RecordingMode",
    "BaseMulticam",
    "MultiWebcamSource",
    "MultiCamDevice",
    "MultiCamDeviceConfig",
]