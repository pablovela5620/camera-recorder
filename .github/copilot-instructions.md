# Camera Recorder Copilot Instructions

## Architecture Overview

Camera Recorder is a multi-camera recording system that captures synchronized video streams and logs them to Rerun for real-time visualization. Built on SimpleCV foundations with typed array operations and real-time video encoding.

**Core Components:**
- `src/camera_recorder/cameras/` - Camera abstraction layer (single → multi-camera)
- `src/camera_recorder/apis/` - High-level recording workflows with H.264 encoding
- `src/camera_recorder/configs/` - Camera rig configurations (camera indices, setups)
- `tools/` - CLI entry points using tyro for type-safe configuration

## Key Design Patterns

### Array Type Annotations with JAXTyping
**Critical**: All image arrays must specify exact shape and dtype using jaxtyping:
```python
from jaxtyping import UInt8
bgr_list: list[UInt8[np.ndarray, "original_h original_w 3"]] = camera_sources.read()
resized_frames: list[UInt8[np.ndarray, "new_h new_w 3"]] = [resize_with_aspect_ratio(frame, max_width=640) for frame in rgb_list]
```
- Use descriptive dimension names (`original_h`, `new_h`) to track transformations
- Annotate every intermediate array variable for self-documenting code

### Camera Architecture Pattern
Three-layer abstraction for scalable camera management:
```python
# Layer 1: Hardware abstraction
WebcamVideoStream -> WebcamSource(SingleSource)

# Layer 2: Multi-camera coordination  
MultiWebcamSource(BaseMulticam) -> coordinates multiple SingleSource instances

# Layer 3: Recording workflows
record_cameras() -> orchestrates capture, encoding, and Rerun logging
```

### Real-time Video Encoding with PyAV
H.264 encoding pipeline for Rerun video streams:
```python
container = av.open("/dev/null", "w", format="h264")  # AnnexB H.264 stream
stream = container.add_stream("libx264", rate=30)
stream.max_b_frames = 0  # Required: Rerun doesn't support b-frames yet
```

### Rerun Timing for Synchronized Playback
**Critical**: Use duration-based timing for proper video playback speed:
```python
elapsed_time_s = time.time() - start_time
rr.set_time("time", duration=elapsed_time_s)  # NOT packet timestamps
rr.log(f"video_stream_{i}", rr.VideoStream.from_fields(sample=bytes(packet)))
```
- Set time once per frame iteration, NOT per packet
- All camera streams use same timestamp for synchronization
- Use `duration=` (elapsed time) instead of deprecated `ns=` or packet timestamps

### Runtime Type Checking with Beartype
Environment-conditional beartype activation for development:
```python
if os.environ.get("PIXI_ENVIRONMENT_NAME") == "dev":
    from beartype.claw import beartype_this_package
    beartype_this_package()
```
- Full runtime validation only in dev environment (`pixi shell -e dev`)
- Zero overhead in production/default environments

## Development Workflow

### Environment Setup
```bash
pixi shell -e dev    # Development environment (includes beartype, ruff)
pixi shell           # Default environment (production-like)
pixi run record      # Start camera recording
```

**Critical**: Always use dev environment for development:
- `pixi run -e dev` for commands with type checking
- `pixi shell -e dev` for interactive development
- Beartype runtime checking only activates in dev environment
- **Always test code using dev environment**: `pixi run -e dev test-cameras`, `pixi run -e dev record`

### Camera Rig Configuration
Define camera setups in `src/camera_recorder/configs/camera_rigs_config.py`:
```python
def living_room_rig() -> MultiWebcamSource:
    camera_sources: list[WebcamSource] = [
        WebcamSource(WebcamSourceConfig(camera_index=0)),  # Built-in webcam
        WebcamSource(WebcamSourceConfig(camera_index=2)),  # External USB camera
    ]
    return MultiWebcamSource(MultiCamConfig(source_list=camera_sources))
```
- Camera indices correspond to OpenCV VideoCapture device IDs
- Test camera availability with `cv2.VideoCapture(index).isOpened()`

### Frame Rate Considerations
The system uses real-time capture (not fixed FPS):
- `camera_sources.read()` returns most recent frames from threaded capture
- Rerun timing based on actual elapsed time, not assumed 30 FPS
- Encoder set to 30 FPS but actual capture rate depends on hardware performance

### Adding New Camera Sources
1. Implement `SingleSource` subclass with `start()`, `read()`, `stop()` methods
2. Add to multi-camera configuration in `configs/camera_rigs_config.py`
3. Ensure JAXTyping annotations match expected output format

### Testing Code Changes
**Critical**: Always test in the dev environment to catch type errors early:
```bash
pixi run -e dev test-cameras --test-duration-seconds 2  # Quick camera test
pixi run -e dev record                                  # Test recording pipeline
pixi run -e dev check-all                               # Run all code quality checks
pixi run -e dev fix-all                                 # Fix linting and formatting issues
```
- Dev environment enables beartype runtime type checking
- Catches JAXTyping annotation errors at runtime
- Use shorter test durations for faster iteration
- Always run `check-all` before committing code

## Integration Points

- **SimpleCV**: Camera parameter structures and transformation matrices
- **Rerun SDK**: Real-time 3D visualization and video logging  
- **PyAV**: H.264 encoding for efficient video streaming
- **OpenCV**: Camera capture and image processing
- **Tyro**: CLI generation from dataclasses

## Key Files for Reference

- `src/camera_recorder/apis/record_cameras.py` - Main recording pipeline with timing
- `src/camera_recorder/cameras/multicam.py` - Multi-camera coordination pattern
- `src/camera_recorder/webcam_videostream.py` - Threaded camera capture
- `tools/record_cameras.py` - CLI entry point using tyro
