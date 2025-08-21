import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

import av
import cv2
import numpy as np
import rerun as rr
from av.container.output import OutputContainer
from jaxtyping import UInt8
from simplecv.rerun_log_utils import RerunTyroConfig

from camera_recorder.cameras.multicam import MultiWebcamSource
from camera_recorder.configs.camera_rigs_config import living_room_rig


def resize_with_aspect_ratio(
    image: np.ndarray, max_width: int | None = None, max_height: int | None = None
) -> np.ndarray:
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


def setup_encoding_pipeline(
    resized_frames: list[UInt8[np.ndarray, "new_h new_w 3"]], fps: int = 30
) -> tuple[av.container.Container, list[av.stream.Stream]]:
    """
    Setup H.264 encoding pipeline for multiple camera streams.

    Args:
        resized_frames: List of resized frames from all cameras to determine dimensions

    Returns:
        Tuple of (container, list of streams) - one stream per camera
    """
    av.logging.set_level(av.logging.VERBOSE)
    container: OutputContainer = av.open("/dev/null", "w", format="h264")  # Use AnnexB H.264 stream

    streams = []
    for i, frame in enumerate(resized_frames):
        stream = container.add_stream("libx264", rate=fps)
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
    camera_sources: Literal["multiwebcam"] = "multiwebcam"
    save_dir: Path | None = None
    max_width: int = 640


def _timestamp_rrd_path(save_dir: Path) -> Path:
    """Create .rrd path like YYYY-mm-dd_HH-MM-SS_rr{rr.__version__}.rrd under save_dir.

    If a file already exists with this name, append a numeric suffix to avoid clobbering.
    """
    timestamp: str = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    rr_version: str = rr.__version__.replace(".", "_")
    base_name: str = f"{timestamp}_rr_{rr_version}.rrd"

    candidate = save_dir / base_name
    if not candidate.exists():
        return candidate

    suffix = 1
    while True:
        candidate = save_dir / f"{timestamp}_rr{rr_version}-{suffix}.rrd"
        if not candidate.exists():
            return candidate
        suffix += 1


def record_cameras(cfg: RecordConfig) -> None:
    match cfg.camera_sources:
        case "multiwebcam":
            camera_sources: MultiWebcamSource = living_room_rig()
        case _:
            raise ValueError(f"Unknown camera source: {cfg}")

    if cfg.save_dir is not None:
        save_dir = Path(cfg.save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        rrd_path = _timestamp_rrd_path(save_dir)
        rr.set_sinks(
            # Connect to a local viewer using the default URL
            rr.GrpcSink(),
            # Write data to a unique .rrd file in the chosen directory
            rr.FileSink(str(rrd_path)),
        )

    idx = 0
    container = None
    streams = None
    start_time = time.time()  # Record the actual start time

    try:
        while True:
            bgr_list: list[UInt8[np.ndarray, "original_h original_w 3"]] = camera_sources.read()
            rgb_list = [cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) for bgr in bgr_list]
            resized_frames: list[UInt8[np.ndarray, "new_h new_w 3"]] = [
                resize_with_aspect_ratio(frame, max_width=cfg.max_width) for frame in rgb_list
            ]

            # Setup script - runs only on first iteration
            if idx == 0:
                container, streams = setup_encoding_pipeline(resized_frames)

            # Use actual elapsed time for realistic timing
            elapsed_time_s = time.time() - start_time

            for i, resized_frame in enumerate(resized_frames):
                frame = av.VideoFrame.from_ndarray(resized_frame, format="rgb24")
                for packet in streams[i].encode(frame):
                    if packet.pts is None:
                        continue
                    # Set time specifically for this video stream using duration
                    rr.set_time("time", duration=elapsed_time_s)
                    rr.log(f"video_stream_{i}", rr.VideoStream.from_fields(sample=bytes(packet)))

                # rr.log(f"camera_{i}", rr.Image(resized_frame, color_model=rr.ColorModel.BGR).compress())

            idx += 1

    except KeyboardInterrupt:
        camera_sources.stop()
        if cfg.save_dir is not None:
            print(f"Saved RRD to {rrd_path}")
        # Flush all streams
        if streams is not None:
            for i, stream in enumerate(streams):
                for packet in stream.encode():
                    if packet.pts is None:
                        continue
                    rr.log(f"video_stream_{i}", rr.VideoStream.from_fields(sample=bytes(packet)))
