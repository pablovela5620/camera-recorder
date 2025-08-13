# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Development Commands

### Environment Management
- `pixi shell -e dev` - Enter development environment (includes beartype runtime type checking + ruff)
- `pixi shell` - Enter production environment (default)

### Testing & Recording
- `pixi run test-cameras` - Test available cameras with Rerun visualization (5 second duration)
- `pixi run -e dev test-cameras --test-duration-seconds 2` - Quick camera test with type checking
- `pixi run record` - Start camera recording with default living room rig
- `pixi run -e dev record` - Record with runtime type checking enabled

### Code Quality (Dev Environment Only)
- `pixi run -e dev check-all` - Run all linting and format checks
- `pixi run -e dev fix-all` - Auto-fix all linting and formatting issues

**Critical**: Always use dev environment (`-e dev`) for development and testing to enable beartype runtime type checking.

## Architecture Overview

This is a multi-camera recording system with synchronized H.264 video streams logged to Rerun for real-time visualization. Built on SimpleCV foundations with strict type safety using JAXTyping.

### Three-Layer Camera Architecture

```python
# Layer 1: Hardware abstraction
WebcamVideoStream -> WebcamSource(SingleSource)

# Layer 2: Multi-camera coordination  
MultiWebcamSource(BaseMulticam) -> coordinates multiple SingleSource instances

# Layer 3: Recording workflows
record_cameras() -> orchestrates capture, encoding, and Rerun logging
```

### Key Design Patterns

**JAXTyping Array Annotations**: All image arrays must specify exact shape and dtype:
```python
from jaxtyping import UInt8
bgr_list: list[UInt8[np.ndarray, "original_h original_w 3"]] = camera_sources.read()
resized_frames: list[UInt8[np.ndarray, "new_h new_w 3"]] = [resize_with_aspect_ratio(frame, max_width=640) for frame in rgb_list]
```
Use descriptive dimension names to track transformations through the pipeline.

**Rerun Timing for Video Playback**: Use duration-based timing for synchronized video streams:
```python
elapsed_time_s = time.time() - start_time
rr.set_time("time", duration=elapsed_time_s)  # NOT packet timestamps
rr.log(f"video_stream_{i}", rr.VideoStream.from_fields(sample=bytes(packet)))
```

**H.264 Encoding with PyAV**: Required configuration for Rerun compatibility:
```python
container = av.open("/dev/null", "w", format="h264")  # AnnexB H.264 stream
stream = container.add_stream("libx264", rate=30)
stream.max_b_frames = 0  # REQUIRED: Rerun doesn't support b-frames yet
```

### Camera Configuration

Camera rigs are defined in `src/camera_recorder/configs/camera_rigs_config.py`. Camera indices correspond to OpenCV VideoCapture device IDs. Test availability with `pixi run test-cameras` before configuring new rigs.

## Key File Structure

- `src/camera_recorder/apis/record_cameras.py` - Main recording pipeline with timing and H.264 encoding
- `src/camera_recorder/apis/test_cameras.py` - Camera discovery and testing with Rerun visualization
- `src/camera_recorder/cameras/multicam.py` - Multi-camera coordination using BaseMulticam pattern
- `src/camera_recorder/cameras/single_source.py` - SingleSource abstract interface and WebcamSource implementation
- `src/camera_recorder/webcam_videostream.py` - Threaded camera capture for minimal latency
- `src/camera_recorder/configs/camera_rigs_config.py` - Camera rig definitions
- `tools/record_cameras.py` - CLI entry point using tyro for type-safe configuration
- `tools/test_cameras.py` - CLI entry point for camera testing

## Runtime Type Checking

The codebase uses beartype for runtime validation of JAXTyping annotations:
- Only active in dev environment (`pixi shell -e dev`)
- Zero overhead in production/default environments
- Critical for catching type annotation errors during development

## Integration Dependencies

- **SimpleCV**: Camera parameter structures, transformation matrices, Rerun utilities
- **Rerun SDK**: Real-time 3D visualization and video logging  
- **PyAV**: H.264 encoding for efficient video streaming
- **OpenCV**: Camera capture and image processing
- **JAXTyping**: Array shape and dtype annotations
- **Beartype**: Runtime type checking (dev environment only)
- **Tyro**: CLI generation from dataclasses