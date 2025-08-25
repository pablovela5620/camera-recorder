from camera_recorder.cameras.multicam import MultiCamConfig, MultiWebcamSource
from camera_recorder.cameras.single_source import WebcamSource, WebcamSourceConfig
from camera_recorder.cameras.multicam_device import MultiCamDevice, MultiCamDeviceConfig
from camera_recorder.discovery import discover_and_create_rig


def living_room_rig() -> MultiWebcamSource:
    camera_sources: list[WebcamSource] = [
        WebcamSource(WebcamSourceConfig(camera_index=0)),
        WebcamSource(WebcamSourceConfig(camera_index=2)),
    ]
    return MultiWebcamSource(MultiCamConfig(source_list=camera_sources))


def kitchen_rig() -> MultiWebcamSource:
    camera_sources: list[WebcamSource] = [
        WebcamSource(WebcamSourceConfig(camera_index=0)),
        WebcamSource(WebcamSourceConfig(camera_index=1)),
    ]
    return MultiWebcamSource(MultiCamConfig(source_list=camera_sources))


def test_ios_multicam_rig() -> MultiWebcamSource:
    """Test rig with multiple iOS multiCam devices."""
    camera_sources = [
        MultiCamDevice(MultiCamDeviceConfig(
            host="192.168.1.100", 
            port=8080, 
            device_name="iPhone_1"
        )),
        MultiCamDevice(MultiCamDeviceConfig(
            host="192.168.1.101", 
            port=8080, 
            device_name="iPhone_2"
        )),
        MultiCamDevice(MultiCamDeviceConfig(
            host="192.168.1.102", 
            port=8080, 
            device_name="iPhone_3"
        )),
    ]
    return MultiWebcamSource(MultiCamConfig(source_list=camera_sources))


def mixed_rig() -> MultiWebcamSource:
    """Test rig with both webcams and iOS multiCam devices."""
    camera_sources = [
        WebcamSource(WebcamSourceConfig(camera_index=0)),
        MultiCamDevice(MultiCamDeviceConfig(
            host="192.168.1.100", 
            port=8080, 
            device_name="iPhone_1"
        )),
        MultiCamDevice(MultiCamDeviceConfig(
            host="192.168.1.101", 
            port=8080, 
            device_name="iPhone_2"
        )),
    ]
    return MultiWebcamSource(MultiCamConfig(source_list=camera_sources))


def auto_discovery_rig():
    """Auto-discover multiCam devices on the network and create a rig."""
    return discover_and_create_rig()
