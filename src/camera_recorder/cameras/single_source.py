from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum

import numpy as np
from jaxtyping import UInt8
from simplecv.camera_parameters import PinholeParameters
from simplecv.configs.base_config import InstantiateConfig

from camera_recorder.webcam_videostream import WebcamVideoStream


class RecordingMode(Enum):
    """Defines how the camera handles recording and data retrieval."""
    REALTIME_STREAM = "realtime"    # Streams frames during recording (webcams)
    FILE_DOWNLOAD = "file"          # Downloads files after recording (multiCam devices)


@dataclass
class SingleSourceConfig(InstantiateConfig):
    camera_index: int = 0


class SingleSource(ABC):
    config: SingleSourceConfig
    recording_mode: RecordingMode = RecordingMode.REALTIME_STREAM
    supports_delayed_start: bool = False

    def __init__(self, cfg: SingleSourceConfig) -> None:
        self.config = cfg
        self.pinhole_params: PinholeParameters | None = None
        self.is_recording: bool = False
        self.camera = self.start()

    @abstractmethod
    def start(self):
        raise NotImplementedError

    @abstractmethod
    def read(self) -> UInt8[np.ndarray, "H W 3"]:
        raise NotImplementedError

    @abstractmethod
    def stop(self) -> None:
        raise NotImplementedError

    def start_recording(self, delay_seconds: float = 0) -> None:
        """
        Start recording with optional delay for synchronization.
        
        Args:
            delay_seconds: Delay in seconds before starting recording.
                          Ignored for cameras that don't support delayed start.
        """
        if not self.supports_delayed_start and delay_seconds > 0:
            print(f"Warning: {self.__class__.__name__} does not support delayed start. Starting immediately.")
        
        self.is_recording = True

    def stop_recording(self) -> None:
        """Stop recording and return to streaming mode."""
        self.is_recording = False

    def set_pinhole_params(self, pinhole_params: PinholeParameters) -> None:
        self.pinhole_params = pinhole_params


@dataclass
class WebcamSourceConfig(SingleSourceConfig):
    _target: type = field(default_factory=lambda: WebcamSource)
    camera_index: int = 0


class WebcamSource(SingleSource):
    config: WebcamSourceConfig
    recording_mode: RecordingMode = RecordingMode.REALTIME_STREAM
    supports_delayed_start: bool = False

    def start(self) -> WebcamVideoStream:
        camera: WebcamVideoStream = WebcamVideoStream(self.config.camera_index).start()
        return camera

    def read(self) -> UInt8[np.ndarray, "H W 3"]:
        """
        Returns: list of grayscale images (y8)
        """
        try:
            bgr = self.camera.read()
            assert bgr is not None, "Webcam frame is None"
        except Exception as e:
            print(f"Error: {e}, Stopping stream")
            self.stop()
            return None

        return bgr

    def stop(self):
        self.camera.stop()
        self.camera.stream.release()
