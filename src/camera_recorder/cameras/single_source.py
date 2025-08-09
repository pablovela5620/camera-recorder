from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np
from jaxtyping import UInt8
from simplecv.camera_parameters import PinholeParameters
from simplecv.configs.base_config import InstantiateConfig

from camera_recorder.webcam_videostream import WebcamVideoStream


@dataclass
class SingleSourceConfig(InstantiateConfig):
    camera_index: int = 0


class SingleSource(ABC):
    config: SingleSourceConfig

    def __init__(self, cfg: SingleSourceConfig) -> None:
        self.config = cfg
        self.pinhole_params: PinholeParameters | None = None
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

    def set_pinhole_params(self, pinhole_params: PinholeParameters) -> None:
        self.pinhole_params = pinhole_params


@dataclass
class WebcamSourceConfig(SingleSourceConfig):
    _target: type = field(default_factory=lambda: WebcamSource)
    camera_index: int = 0


class WebcamSource(SingleSource):
    config: WebcamSourceConfig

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
