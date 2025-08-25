"""MultiCam device discovery using Bonjour/mDNS."""

import time
from typing import List, Dict, Tuple
from dataclasses import dataclass

from zeroconf import ServiceBrowser, ServiceListener, Zeroconf


@dataclass
class DiscoveredDevice:
    """Information about a discovered multiCam device."""
    name: str
    host: str
    port: int
    device_id: str


class MultiCamServiceListener(ServiceListener):
    """Service listener for multiCam device discovery."""
    
    def __init__(self):
        self.devices: Dict[str, DiscoveredDevice] = {}
        
    def update_service(self, zc: Zeroconf, type_: str, name: str) -> None:
        """Called when a service is updated."""
        self.add_service(zc, type_, name)
    
    def remove_service(self, zc: Zeroconf, type_: str, name: str) -> None:
        """Called when a service is removed."""
        if name in self.devices:
            print(f"MultiCam device removed: {self.devices[name].name}")
            del self.devices[name]
    
    def add_service(self, zc: Zeroconf, type_: str, name: str) -> None:
        """Called when a service is added or updated."""
        info = zc.get_service_info(type_, name)
        if info:
            # Extract device information
            device_name = info.name.replace(f".{type_}", "")
            host = info.parsed_scoped_addresses()[0] if info.parsed_scoped_addresses() else None
            port = info.port
            
            # Get device ID from TXT records if available
            device_id = device_name
            if info.properties:
                device_id = info.properties.get(b'device_id', device_name.encode()).decode()
            
            if host:
                device = DiscoveredDevice(
                    name=device_name,
                    host=host,
                    port=port,
                    device_id=device_id
                )
                self.devices[name] = device
                print(f"✅ Found multiCam device: {device_name} at {host}:{port}")
            else:
                print(f"⚠️  Found multiCam device {device_name} but couldn't resolve address")


def discover_multicam_devices(timeout: float = 5.0) -> List[DiscoveredDevice]:
    """
    Discover multiCam devices on the local network using Bonjour/mDNS.
    
    Args:
        timeout: Time to wait for device discovery in seconds
        
    Returns:
        List of discovered devices
    """
    print(f"🔍 Discovering multiCam devices for {timeout}s...")
    
    zeroconf = Zeroconf()
    listener = MultiCamServiceListener()
    
    # multiCam devices advertise as "_multicam._tcp.local."
    service_type = "_multicam._tcp.local."
    browser = ServiceBrowser(zeroconf, service_type, listener)
    
    try:
        time.sleep(timeout)
        
        devices = list(listener.devices.values())
        print(f"📱 Discovery complete: found {len(devices)} device(s)")
        
        return devices
        
    finally:
        browser.cancel()
        zeroconf.close()


def create_devices_from_discovery(discovered_devices: List[DiscoveredDevice]) -> List:
    """
    Create MultiCamDevice instances from discovered devices.
    
    Args:
        discovered_devices: List of devices from discovery
        
    Returns:
        List of MultiCamDevice instances
    """
    # Import here to avoid circular import
    from camera_recorder.cameras.multicam_device import MultiCamDevice, MultiCamDeviceConfig
    
    devices = []
    for device in discovered_devices:
        config = MultiCamDeviceConfig(
            host=device.host,
            port=device.port,
            device_name=device.name
        )
        multicam_device = MultiCamDevice(config)
        devices.append(multicam_device)
        
    return devices


def discover_and_create_rig():
    """
    Discover multiCam devices and create a camera rig automatically.
    
    Returns:
        MultiWebcamSource with discovered devices, or None if no devices found
    """
    from camera_recorder.cameras.multicam import MultiCamConfig, MultiWebcamSource
    
    # Discover devices
    discovered = discover_multicam_devices(timeout=5.0)
    
    if not discovered:
        print("❌ No multiCam devices found")
        return None
    
    # Create device instances
    devices = create_devices_from_discovery(discovered)
    
    # Create rig
    rig = MultiWebcamSource(MultiCamConfig(source_list=devices))
    print(f"🎬 Created auto-discovery rig with {len(devices)} multiCam devices")
    
    return rig