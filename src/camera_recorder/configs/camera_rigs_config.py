from camera_recorder.cameras.multicam import MultiCamConfig, MultiWebcamSource
from camera_recorder.cameras.single_source import WebcamSource, WebcamSourceConfig


def living_room_rig() -> MultiWebcamSource:
    camera_sources: list[WebcamSource] = [
        WebcamSource(WebcamSourceConfig(camera_index=0)),
        WebcamSource(WebcamSourceConfig(camera_index=2)),
    ]
    return MultiWebcamSource(MultiCamConfig(source_list=camera_sources))
