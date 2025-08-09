from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from jaxtyping import UInt8
from simplecv.camera_parameters import PinholeParameters

from camera_recorder.cameras.single_source import SingleSource


@dataclass
class MultiCamConfig:
    source_list: list[SingleSource]


class BaseMulticam(ABC):
    config: MultiCamConfig

    def __init__(self, cfg: MultiCamConfig) -> None:
        self.config = cfg
        self.cameras: list[SingleSource] = cfg.source_list

    @abstractmethod
    def read(self) -> list[UInt8[np.ndarray, "H W 3"]]:
        raise NotImplementedError

    @abstractmethod
    def stop(self) -> None:
        raise NotImplementedError

    def set_pinhole_params(self, pinhole_params: PinholeParameters) -> None:
        self.pinhole_params = pinhole_params


class MultiWebcamSource(BaseMulticam):
    config: MultiCamConfig

    def read(self) -> list[UInt8[np.ndarray, "H W 3"]]:
        """
        Returns: list of grayscale images (y8)
        """
        try:
            bgr_list: list[UInt8[np.ndarray, "H W 3"]] = []
            for camera in self.cameras:
                bgr_list.append(camera.read())

        except Exception as e:
            print(f"Error: {e}, Stopping 415 stream")
            self.stop()
            return None

        return bgr_list

    def stop(self) -> None:
        for camera in self.cameras:
            camera.stop()
