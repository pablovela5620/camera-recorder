"""Video file processing utilities for multiCam devices."""

import tempfile
import os
from typing import Iterator, Optional, Tuple
from pathlib import Path

import cv2
import numpy as np
from jaxtyping import UInt8


class VideoFileProcessor:
    """Process downloaded video files from multiCam devices."""
    
    def __init__(self, video_data: bytes, device_name: str):
        """
        Initialize with video data bytes.
        
        Args:
            video_data: Raw video file bytes from multiCam device
            device_name: Name of the device for temporary file naming
        """
        self.video_data = video_data
        self.device_name = device_name
        self.temp_file: Optional[Path] = None
        self.video_capture: Optional[cv2.VideoCapture] = None
        self.frame_count = 0
        self.fps = 30.0
        self.width = 0
        self.height = 0
        
    def __enter__(self):
        """Context manager entry - create temporary file."""
        # Create temporary file
        temp_dir = Path(tempfile.gettempdir()) / "camera_recorder_videos"
        temp_dir.mkdir(exist_ok=True)
        
        self.temp_file = temp_dir / f"{self.device_name}_{os.getpid()}.mov"
        
        # Write video data to temporary file
        with open(self.temp_file, 'wb') as f:
            f.write(self.video_data)
        
        # Open with OpenCV
        self.video_capture = cv2.VideoCapture(str(self.temp_file))
        
        if not self.video_capture.isOpened():
            raise ValueError(f"Could not open video file for {self.device_name}")
        
        # Get video properties
        self.frame_count = int(self.video_capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = self.video_capture.get(cv2.CAP_PROP_FPS)
        self.width = int(self.video_capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.video_capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"Loaded video: {self.device_name}")
        print(f"  - Frames: {self.frame_count}")
        print(f"  - FPS: {self.fps:.1f}")
        print(f"  - Resolution: {self.width}x{self.height}")
        
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - cleanup resources."""
        if self.video_capture:
            self.video_capture.release()
        
        if self.temp_file and self.temp_file.exists():
            try:
                os.remove(self.temp_file)
            except OSError:
                pass
    
    def get_frame_at_time(self, time_seconds: float) -> Optional[UInt8[np.ndarray, "H W 3"]]:
        """
        Get frame at specific time in video.
        
        Args:
            time_seconds: Time in seconds from start of video
            
        Returns:
            BGR frame array or None if time is out of bounds
        """
        if not self.video_capture:
            return None
        
        frame_number = int(time_seconds * self.fps)
        if frame_number >= self.frame_count:
            return None
        
        self.video_capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ret, frame = self.video_capture.read()
        
        if ret:
            return frame
        return None
    
    def get_all_frames(self) -> Iterator[UInt8[np.ndarray, "H W 3"]]:
        """
        Generator that yields all frames from the video.
        
        Yields:
            BGR frame arrays
        """
        if not self.video_capture:
            return
        
        self.video_capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        
        while True:
            ret, frame = self.video_capture.read()
            if not ret:
                break
            yield frame
    
    def get_frame_times(self) -> np.ndarray:
        """
        Get array of frame timestamps in seconds.
        
        Returns:
            Array of timestamps for each frame
        """
        return np.arange(self.frame_count) / self.fps
    
    def get_video_info(self) -> dict:
        """Get video metadata."""
        return {
            "device_name": self.device_name,
            "frame_count": self.frame_count,
            "fps": self.fps,
            "width": self.width,
            "height": self.height,
            "duration_seconds": self.frame_count / self.fps if self.fps > 0 else 0
        }


class MultiCamFileManager:
    """Manage downloaded files from multiple multiCam devices."""
    
    def __init__(self):
        self.downloaded_files: dict[str, bytes] = {}  # device_name -> video_data
        self.processors: dict[str, VideoFileProcessor] = {}
        
    def add_video_file(self, device_name: str, video_data: bytes) -> None:
        """Add a downloaded video file."""
        self.downloaded_files[device_name] = video_data
        print(f"Added video file for {device_name}: {len(video_data)} bytes")
    
    def get_processor(self, device_name: str) -> Optional[VideoFileProcessor]:
        """Get video processor for a device."""
        if device_name in self.downloaded_files:
            if device_name not in self.processors:
                self.processors[device_name] = VideoFileProcessor(
                    self.downloaded_files[device_name], 
                    device_name
                )
            return self.processors[device_name]
        return None
    
    def get_synchronized_frames(self, time_seconds: float) -> dict[str, UInt8[np.ndarray, "H W 3"]]:
        """
        Get frames from all videos at a specific time.
        
        Args:
            time_seconds: Time offset from start of recording
            
        Returns:
            Dictionary of device_name -> frame
        """
        frames = {}
        
        for device_name in self.downloaded_files:
            processor = self.get_processor(device_name)
            if processor:
                with processor:
                    frame = processor.get_frame_at_time(time_seconds)
                    if frame is not None:
                        frames[device_name] = frame
        
        return frames
    
    def cleanup(self) -> None:
        """Clean up all processors."""
        for processor in self.processors.values():
            try:
                processor.__exit__(None, None, None)
            except:
                pass
        self.processors.clear()
        self.downloaded_files.clear()


def save_video_file(video_data: bytes, output_path: Path) -> bool:
    """
    Save video data to file.
    
    Args:
        video_data: Raw video bytes
        output_path: Where to save the file
        
    Returns:
        True if successful
    """
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'wb') as f:
            f.write(video_data)
        print(f"Saved video file: {output_path} ({len(video_data)} bytes)")
        return True
    except Exception as e:
        print(f"Failed to save video file {output_path}: {e}")
        return False