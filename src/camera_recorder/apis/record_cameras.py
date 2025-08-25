import time
from dataclasses import dataclass
from typing import Literal

import av
import cv2
import numpy as np
import rerun as rr
from jaxtyping import UInt8
from simplecv.rerun_log_utils import RerunTyroConfig

from camera_recorder.cameras.multicam import MultiWebcamSource
from camera_recorder.cameras.single_source import RecordingMode
from camera_recorder.configs.camera_rigs_config import (
    kitchen_rig, 
    test_ios_multicam_rig, 
    mixed_rig, 
    auto_discovery_rig
)
from camera_recorder.synchronization import SynchronizedRecordingCoordinator


def resize_with_aspect_ratio(image: np.ndarray, max_width: int | None = None, max_height: int | None = None) -> np.ndarray:
    """
    Resize image while maintaining aspect ratio within the given maximum dimensions.

    Args:
        image: Input image
        max_width: Maximum width allowed (optional)
        max_height: Maximum height allowed (optional)

    Note:
        At least one of max_width or max_height must be specified.

    Returns:
        Resized image that fits within max dimensions while preserving aspect ratio
    """
    if max_width is None and max_height is None:
        raise ValueError("At least one of max_width or max_height must be specified")

    h, w = image.shape[:2]

    # Calculate scaling factors based on provided constraints
    scales = []
    if max_width is not None:
        scales.append(max_width / w)
    if max_height is not None:
        scales.append(max_height / h)

    scale = min(scales)  # Use the smaller scale to ensure all constraints are met

    # Only resize if the image is larger than max dimensions
    if scale < 1.0:
        new_width = int(w * scale)
        new_height = int(h * scale)
        return cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)

    return image  # Return original if already smaller than max dimensions


def setup_encoding_pipeline(resized_frames: list[np.ndarray]) -> tuple[av.container.Container, list[av.stream.Stream]]:
    """
    Setup H.264 encoding pipeline for multiple camera streams.

    Args:
        resized_frames: List of frames from all cameras to determine dimensions

    Returns:
        Tuple of (container, list of streams) - one stream per camera
    """
    av.logging.set_level(av.logging.VERBOSE)
    container = av.open("/dev/null", "w", format="h264")  # Use AnnexB H.264 stream

    streams = []
    for i, frame in enumerate(resized_frames):
        stream = container.add_stream("libx264", rate=30)
        stream.width = frame.shape[1]
        stream.height = frame.shape[0]
        # TODO(#10090): Rerun Video Streams don't support b-frames yet.
        # Note that b-frames are generally not recommended for low-latency streaming and may make logging more complex.
        stream.max_b_frames = 0
        streams.append(stream)

        # Log the video stream setup for each camera
        rr.log(f"video_stream_{i}", rr.VideoStream(codec=rr.VideoCodec.H264), static=True)

    return container, streams


@dataclass
class RecordConfig:
    rr_config: RerunTyroConfig
    camera_sources: Literal["multiwebcam", "ios_multicam", "mixed", "auto_discovery"] = "multiwebcam"
    use_rerun: bool = True  # Whether to stream to Rerun visualizer
    save_mp4: bool = False  # Whether to save streams as MP4 files
    output_dir: str = "./recordings"  # Directory for saved MP4 files


def record_cameras(cfg: RecordConfig) -> None:
    match cfg.camera_sources:
        case "multiwebcam":
            camera_sources: MultiWebcamSource = kitchen_rig()
        case "ios_multicam":
            camera_sources: MultiWebcamSource = test_ios_multicam_rig()
        case "mixed":
            camera_sources: MultiWebcamSource = mixed_rig()
        case "auto_discovery":
            camera_sources: MultiWebcamSource = auto_discovery_rig()
            if camera_sources is None:
                raise ValueError("No multiCam devices found during auto-discovery")
        case _:
            raise ValueError(f"Unknown camera source: {cfg.camera_sources}")

    # Initialize synchronization coordinator
    sync_coordinator = SynchronizedRecordingCoordinator(camera_sources.cameras)
    
    # Start synchronized recording
    print("\nStarting synchronized recording...")
    if not sync_coordinator.start_synchronized_recording(delay_seconds=3.0):
        print("Failed to start synchronized recording")
        return
    
    # Wait for recording to start
    print("Waiting for recording to begin...")
    if not sync_coordinator.wait_for_recording_start(timeout=30.0):
        print("Timeout waiting for recording to start, proceeding anyway...")
    
    status = sync_coordinator.get_status_summary()
    print(f"Recording status: {status['status']}")
    print(f"   - Cameras: {status['camera_count']} total")
    print(f"   - Realtime: {status['realtime_count']}, File download: {status['file_download_count']}")
    
    realtime_cameras = sync_coordinator.get_realtime_cameras()
    file_download_cameras = sync_coordinator.get_file_download_cameras()

    idx = 0
    container = None
    streams = None
    start_time = time.time()  # Record the actual start time

    # Setup MP4 output if requested
    mp4_writers = []
    if cfg.save_mp4:
        from pathlib import Path
        output_path = Path(cfg.output_dir)
        output_path.mkdir(exist_ok=True)
        print(f"MP4 files will be saved to: {output_path.absolute()}")

    try:
        while True:
            # Only read from realtime cameras during recording
            # File download cameras will provide their frames after recording stops
            if realtime_cameras:
                # Create a temporary rig with only realtime cameras for streaming
                realtime_bgr_list = []
                for camera in realtime_cameras:
                    frame = camera.read()
                    if frame is not None:
                        realtime_bgr_list.append(frame)
                
                bgr_list = realtime_bgr_list
            else:
                # No realtime cameras, read from all (will show placeholders)
                # Skip placeholder frames to avoid black screens in Rerun
                bgr_list = []
                if cfg.use_rerun:
                    print("No realtime cameras available - skipping Rerun visualization")
            
            if not bgr_list:
                time.sleep(0.033)  # ~30 FPS
                continue
            
            rgb_list = [cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) for bgr in bgr_list]
            resized_frames = [resize_with_aspect_ratio(frame, max_width=640) for frame in rgb_list]

            # Setup - runs only on first iteration
            if idx == 0:
                if cfg.use_rerun:
                    container, streams = setup_encoding_pipeline(resized_frames)
                
                if cfg.save_mp4:
                    # Initialize MP4 writers
                    for i, frame in enumerate(resized_frames):
                        camera_name = f"camera_{i}"
                        if i < len(camera_sources.cameras):
                            cam = camera_sources.cameras[i]
                            if hasattr(cam.config, 'device_name'):
                                camera_name = cam.config.device_name
                            elif hasattr(cam.config, 'camera_index'):
                                camera_name = f"webcam_{cam.config.camera_index}"
                        
                        mp4_path = output_path / f"{camera_name}_{int(time.time())}.mp4"
                        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                        writer = cv2.VideoWriter(str(mp4_path), fourcc, 30.0, (frame.shape[1], frame.shape[0]))
                        mp4_writers.append((writer, mp4_path, camera_name))
                        print(f"Recording {camera_name} to: {mp4_path}")

            # Use actual elapsed time for realistic timing
            elapsed_time_s = time.time() - start_time

            for i, resized_frame in enumerate(resized_frames):
                # Save to MP4 if requested
                if cfg.save_mp4 and i < len(mp4_writers):
                    writer, _, _ = mp4_writers[i]
                    # Convert RGB back to BGR for OpenCV
                    bgr_frame = cv2.cvtColor(resized_frame, cv2.COLOR_RGB2BGR)
                    writer.write(bgr_frame)
                
                # Stream to Rerun if requested
                if cfg.use_rerun and streams is not None:
                    frame = av.VideoFrame.from_ndarray(resized_frame, format="rgb24")
                    for packet in streams[i].encode(frame):
                        if packet.pts is None:
                            continue
                        # Set time specifically for this video stream using duration
                        rr.set_time("time", duration=elapsed_time_s)
                        rr.log(f"video_stream_{i}", rr.VideoStream.from_fields(sample=bytes(packet)))

            idx += 1

    except KeyboardInterrupt:
        print("\nRecording stopped by user")
        
        # Use synchronization coordinator to stop all cameras
        if not sync_coordinator.stop_synchronized_recording():
            print("Some cameras may not have stopped properly")
        
        # Show final status
        final_status = sync_coordinator.get_status_summary()
        print(f"Final status: {final_status}")
        
        # Close MP4 writers
        if cfg.save_mp4 and mp4_writers:
            print("Finalizing MP4 files...")
            for writer, mp4_path, camera_name in mp4_writers:
                writer.release()
                print(f"Saved {camera_name}: {mp4_path}")
        
        camera_sources.stop()
        
        # Flush Rerun streams if enabled
        if cfg.use_rerun and streams is not None:
            for i, stream in enumerate(streams):
                for packet in stream.encode():
                    if packet.pts is None:
                        continue
                    rr.log(f"video_stream_{i}", rr.VideoStream.from_fields(sample=bytes(packet)))
        
        # Post-recording processing for file download cameras
        if file_download_cameras:
            print(f"\nProcessing {len(file_download_cameras)} file download cameras...")
            
            from pathlib import Path
            download_dir = Path("./downloads") 
            download_dir.mkdir(exist_ok=True)
            
            for i, camera in enumerate(file_download_cameras):
                if hasattr(camera, 'has_video_file') and camera.has_video_file():
                    try:
                        # Save downloaded video file
                        camera_name = getattr(camera.config, 'device_name', f'camera_{i}')
                        output_path = download_dir / f"{camera_name}_recording.mov"
                        
                        if camera.save_video_to_file(output_path):
                            print(f"Saved {camera_name} video: {output_path}")
                            
                            # Optional: Extract sample frames for verification
                            processor = camera.get_video_processor()
                            if processor:
                                with processor:
                                    info = processor.get_video_info()
                                    print(f"   {info['frame_count']} frames, {info['fps']:.1f} FPS, {info['duration_seconds']:.1f}s")
                                    
                                    # Extract a frame at 1 second for verification
                                    frame = processor.get_frame_at_time(1.0)
                                    if frame is not None:
                                        print(f"   Sample frame extracted: {frame.shape}")
                        else:
                            print(f"Failed to save {camera_name} video")
                            
                    except Exception as e:
                        print(f"Error processing {camera_name}: {e}")
                else:
                    camera_name = getattr(camera.config, 'device_name', f'camera_{i}')
                    print(f"No video file available from {camera_name}")
            
            print("Post-recording processing complete")
        
        print("\nRecording session finished!")
        if file_download_cameras:
            print(f"   Downloaded videos saved to: {download_dir.absolute()}")
