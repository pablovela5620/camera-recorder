# Camera Recorder
Multi-camera recording system with synchronized video streams and real-time Rerun visualization

<p align="center">
  <img src="https://via.placeholder.com/720x400/2E8B57/FFFFFF?text=Multi-Camera+Recording+Demo" alt="Multi-camera recording demo" width="720" />
</p>

## Install
Make sure you have the [Pixi](https://pixi.sh/latest/#installation) package manager installed
```bash
git clone https://github.com/pablovela5620/camera-recorder.git
cd camera-recorder
pixi shell
```
This will drop you into the activated environment (currently only macOS/Linux)

## Quick Start
### Test Available Cameras
Before recording, discover which cameras are available on your system:
```bash
pixi run test-cameras
```
This opens Rerun and shows live feeds from all detected cameras for 5 seconds.

### Start Recording with Default Camera Setup
```bash
pixi run record
```
This uses the default `living_room_rig()` configuration with cameras at indices 0 and 2.

### Development Mode (with runtime type checking)
```bash
pixi shell -e dev
pixi run -e dev test-cameras  # Test cameras with type checking
pixi run -e dev record        # Record with type checking
```

## Camera Rig Configuration

The system uses a three-layer architecture for flexible camera management. To set up your own camera rig:

### 1. Test Your Camera Indices
Use the built-in camera test tool to identify available cameras:
```bash
pixi run test-cameras
```

This command:
- Scans camera indices 0-9 (configurable with `--max-camera-index`)
- Opens Rerun with live feeds from all detected cameras
- Shows resolution and frame rate information
- Runs for 5 seconds by default (`--test-duration-seconds`)

For more options:
```bash
python tools/test_cameras.py --help
```

Alternatively, you can manually test camera indices with Python:
```python
import cv2

# Test different camera indices
for i in range(10):
    cap = cv2.VideoCapture(i)
    if cap.isOpened():
        print(f"Camera {i}: Available")
        ret, frame = cap.read()
        if ret:
            print(f"  Resolution: {frame.shape[1]}x{frame.shape[0]}")
        cap.release()
    else:
        print(f"Camera {i}: Not available")
```

### 2. Create Your Camera Rig
Edit [`src/camera_recorder/configs/camera_rigs_config.py`](src/camera_recorder/configs/camera_rigs_config.py) to define your setup:

```python
def my_custom_rig() -> MultiWebcamSource:
    """Example: 3-camera setup with built-in webcam + 2 USB cameras"""
    camera_sources: list[WebcamSource] = [
        WebcamSource(WebcamSourceConfig(camera_index=0)),  # Built-in webcam
        WebcamSource(WebcamSourceConfig(camera_index=1)),  # USB camera 1
        WebcamSource(WebcamSourceConfig(camera_index=2)),  # USB camera 2
    ]
    return MultiWebcamSource(MultiCamConfig(source_list=camera_sources))

def single_camera_rig() -> MultiWebcamSource:
    """Example: Single camera setup"""
    camera_sources: list[WebcamSource] = [
        WebcamSource(WebcamSourceConfig(camera_index=0)),
    ]
    return MultiWebcamSource(MultiCamConfig(source_list=camera_sources))
```

### 3. Update the Recording Configuration
Modify [`src/camera_recorder/apis/record_cameras.py`](src/camera_recorder/apis/record_cameras.py) to use your rig:
```python
def record_cameras(cfg: RecordConfig) -> None:
    match cfg.camera_sources:
        case "multiwebcam":
            camera_sources: MultiWebcamSource = my_custom_rig()  # Change this line
        case _:
            raise ValueError(f"Unknown camera source: {cfg}")
```

### 4. Adding New Camera Types
To support different camera sources (e.g., IP cameras, recorded videos), implement the `SingleSource` interface:

```python
@dataclass
class IPCameraSourceConfig(SingleSourceConfig):
    ip_address: str
    port: int = 8080

class IPCameraSource(SingleSource):
    def start(self):
        url = f"http://{self.config.ip_address}:{self.config.port}/video"
        return cv2.VideoCapture(url)
    
    def read(self) -> UInt8[np.ndarray, "H W 3"]:
        ret, frame = self.camera.read()
        if not ret:
            raise RuntimeError("Failed to read from IP camera")
        return frame
    
    def stop(self) -> None:
        if self.camera:
            self.camera.release()
```

## Available Tasks

### See all available tasks
```bash
pixi task list
```

### Camera Testing
```bash
pixi run test-cameras                    # Test all cameras (5 second duration)
pixi run test-cameras --max-camera-index 5  # Test only cameras 0-4
pixi run test-cameras --test-duration-seconds 10  # Test for 10 seconds
```

### Recording
```bash
pixi run record                          # Start recording with default rig
```

### Code Quality (Dev Environment)
```bash
pixi run -e dev check-all               # Run all checks (linting + formatting)
pixi run -e dev fix-all                 # Fix all linting and formatting issues
```

## Key Features

### Real-time H.264 Encoding
- Streams encoded video to Rerun for efficient visualization
- Configurable resolution (default: max 640px width with aspect ratio preservation)
- 30 FPS target encoding rate

### Synchronized Multi-Camera Capture
- Threaded camera capture for minimal latency
- Frame-based synchronization across all cameras
- Real-time timing using elapsed duration

### Type-Safe Configuration
- JAXTyping annotations for all image arrays
- Runtime type checking in development mode
- Dataclass-based configuration with Tyro CLI generation

## Development

### Environment Setup
```bash
pixi shell -e dev    # Development with beartype + ruff
pixi shell           # Production environment
```

### Code Quality
```bash
pixi run -e dev check-all               # Run all checks (linting + formatting)
pixi run -e dev fix-all                 # Fix all linting and formatting issues
```

### Architecture Patterns
- **Array Annotations**: All image arrays use JAXTyping with descriptive dimensions
- **Camera Abstraction**: `SingleSource` → `MultiCamConfig` → `record_cameras()`
- **Real-time Processing**: Threaded capture with synchronized encoding

## Integration with SimpleCV

This project builds on [SimpleCV](https://github.com/pablovela5620/simplecv) foundations:
- Camera parameter structures (`PinholeParameters`)
- Transformation matrix notation (`cam_T_world`)
- Rerun visualization patterns
- Type-safe configuration with beartype

### Transformation Matrix Notation
Following SimpleCV conventions:
```python
cam_points = cam_T_world @ world_points  # world → camera transform
world_points = world_T_cam @ cam_points  # camera → world transform
```

## Key Files Reference

- [`src/camera_recorder/apis/record_cameras.py`](src/camera_recorder/apis/record_cameras.py) - Main recording pipeline with timing
- [`src/camera_recorder/apis/test_cameras.py`](src/camera_recorder/apis/test_cameras.py) - Camera discovery and testing
- [`src/camera_recorder/cameras/multicam.py`](src/camera_recorder/cameras/multicam.py) - Multi-camera coordination pattern
- [`src/camera_recorder/webcam_videostream.py`](src/camera_recorder/webcam_videostream.py) - Threaded camera capture
- [`tools/record_cameras.py`](tools/record_cameras.py) - CLI entry point for recording
- [`tools/test_cameras.py`](tools/test_cameras.py) - CLI entry point for camera testing

## Troubleshooting

### Camera Issues
- **"Camera not found"**: Check camera indices with the test script above
- **Permission denied**: Ensure camera permissions are granted to terminal/IDE
- **Poor frame rate**: Try reducing resolution or number of cameras

### Rerun Visualization
- **Slow playback**: Check that you're using `duration=` not packet timestamps
- **Streams out of sync**: Ensure all cameras use the same `elapsed_time_s`
- **High memory usage**: Consider reducing capture resolution

### Development
- **Type errors**: Run in dev environment for beartype validation
- **Import errors**: Ensure you're in pixi shell with dependencies installed
