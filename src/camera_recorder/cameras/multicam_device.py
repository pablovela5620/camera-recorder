import json
import socket
import time
from dataclasses import dataclass, field
from typing import Optional
import threading
import queue
from pathlib import Path

import numpy as np
from jaxtyping import UInt8

from camera_recorder.cameras.single_source import SingleSource, SingleSourceConfig, RecordingMode
from camera_recorder.video_processing import VideoFileProcessor


@dataclass
class MultiCamDeviceConfig(SingleSourceConfig):
    """Configuration for MultiCam device connection."""
    _target: type = field(default_factory=lambda: MultiCamDevice)
    host: str = "192.168.1.100"  # IP address of the multiCam device
    port: int = 8080
    device_name: str = "multiCam_device"


class MultiCamDevice(SingleSource):
    """SingleSource implementation for multiCam iOS devices."""
    
    config: MultiCamDeviceConfig
    recording_mode: RecordingMode = RecordingMode.FILE_DOWNLOAD
    supports_delayed_start: bool = True

    def __init__(self, cfg: MultiCamDeviceConfig) -> None:
        self.config = cfg
        self.pinhole_params = None
        self.is_recording = False
        self.socket: Optional[socket.socket] = None
        self.connected = False
        self.last_file_id: Optional[str] = None
        self.downloaded_frames: queue.Queue = queue.Queue()
        self.current_frame: Optional[UInt8[np.ndarray, "H W 3"]] = None
        
        # File download and processing
        self.downloaded_video_data: Optional[bytes] = None
        self.video_processor: Optional[VideoFileProcessor] = None
        self.recording_start_time: Optional[float] = None
        self.post_recording_mode = False  # True after recording stops and files are downloaded
        
        # Initialize connection
        self.camera = self.start()

    def start(self):
        """Initialize connection to multiCam device."""
        try:
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.socket.settimeout(10)  # 10 second timeout
            self.socket.connect((self.config.host, self.config.port))
            self.connected = True
            print(f"Connected to multiCam device at {self.config.host}:{self.config.port}")
            
            # Send initial status check
            status_command = {
                "command": "DEVICE_STATUS",
                "timestamp": time.time(),
                "deviceId": "camera_recorder"
            }
            if self._send_command(status_command):
                print("Device status check successful")
            
            return self.socket
        except Exception as e:
            print(f"Failed to connect to multiCam device {self.config.host}:{self.config.port}: {e}")
            self.connected = False
            return None

    def read(self) -> UInt8[np.ndarray, "H W 3"]:
        """
        Read frame from multiCam device.
        For FILE_DOWNLOAD mode, this returns a placeholder frame during recording
        and actual frames after download.
        """
        if not self.connected:
            return self._create_placeholder_frame("Disconnected")
        
        if not self.is_recording and not self.post_recording_mode:
            return self._create_placeholder_frame("Not Recording")
        
        # During recording, return placeholder frames
        if self.is_recording:
            if self.current_frame is not None:
                return self.current_frame
            return self._create_placeholder_frame(f"Recording on {self.config.device_name}")
        
        # Post-recording mode: return frames from downloaded video
        if self.post_recording_mode and self.downloaded_video_data:
            # For now, return a placeholder indicating file is ready
            # Real frame access will be implemented in the record_cameras.py integration
            return self._create_placeholder_frame(f"Video Ready: {self.config.device_name}")
        
        return self._create_placeholder_frame("No Data")

    def start_recording(self, delay_seconds: float = 0) -> None:
        """Start recording on the multiCam device with optional delay."""
        if not self.connected:
            print("Cannot start recording: not connected to device")
            return
        
        current_time = time.time()
        
        command = {
            "command": "START_RECORDING",
            "timestamp": current_time + delay_seconds if delay_seconds > 0 else current_time,
            "deviceId": "camera_recorder"
        }
        
        if delay_seconds > 0:
            print(f"Scheduling recording start in {delay_seconds}s at timestamp {command['timestamp']}")
        else:
            print("Starting recording immediately")
        
        if self._send_command(command):
            self.is_recording = True
            self.last_file_id = None
            self.recording_start_time = time.time()
            self.post_recording_mode = False
            self.downloaded_video_data = None
            print(f"Recording started on {self.config.device_name}")
        else:
            print(f"Failed to start recording on {self.config.device_name}")

    def stop_recording(self) -> None:
        """Stop recording and get file ID."""
        if not self.connected or not self.is_recording:
            print("Cannot stop recording: not connected or not recording")
            return
        
        command = {
            "command": "STOP_RECORDING",
            "timestamp": time.time(),
            "deviceId": "camera_recorder"
        }
        response = self._send_command_with_response(command, timeout=60.0, expect_fileId=True)
        if response and ("Recording stopped" in response.get("status", "") or response.get("isRecording") is False):
            self.is_recording = False
            self.last_file_id = response.get("fileId")  # Note: fileId not file_id
            print(f"Recording stopped on {self.config.device_name}, file_id: {self.last_file_id}")
            print(f"Response: {response}")
            
            # Automatically download the video file
            if self.last_file_id:
                print(f"Auto-downloading video from {self.config.device_name}...")
                self.downloaded_video_data = self.download_video(self.last_file_id)
                if self.downloaded_video_data:
                    self.post_recording_mode = True
                    print(f"Downloaded {len(self.downloaded_video_data)} bytes from {self.config.device_name}")
        else:
            print(f"Failed to stop recording on {self.config.device_name}")
            if response:
                print(f"Response: {response}")

    def download_video(self, file_id: Optional[str] = None) -> Optional[bytes]:
        """Download video file from multiCam device."""
        if not self.connected:
            print("Cannot download: not connected to device")
            return None
        
        if file_id is None:
            file_id = self.last_file_id
        
        if file_id is None:
            print("No file ID available for download")
            return None
        
        print(f"Downloading video file {file_id} from {self.config.device_name}")
        
        # Send GET_VIDEO command
        command = {
            "command": "GET_VIDEO",
            "timestamp": time.time(),
            "deviceId": "camera_recorder",
            "fileId": file_id
        }
        # For GET_VIDEO, we don't use the JSON response parser since it returns binary data
        # Send command directly and handle binary file transfer protocol
        if not self._send_command(command):
            print("Failed to send GET_VIDEO command")
            return None
        
        try:
            import struct
            
            # Read header size (4 bytes, big-endian uint32)
            header_size_data = self.socket.recv(4)
            if len(header_size_data) != 4:
                print("Failed to read header size")
                return None
            
            header_size = struct.unpack('>I', header_size_data)[0]
            print(f"Header size: {header_size} bytes")
            
            # Read JSON header
            header_data = self.socket.recv(header_size)
            if len(header_data) != header_size:
                print("Failed to read complete header")
                return None
            
            header = json.loads(header_data.decode('utf-8'))
            print(f"File header: {header}")
            
            # Check if file is ready
            if header.get("status") != "ready":
                print(f"File not ready: {header}")
                return None
            
            # Read file data
            file_size = header['fileSize']
            print(f"Downloading {file_size} bytes...")
            
            video_data = b""
            remaining = file_size
            
            while remaining > 0:
                chunk_size = min(8192, remaining)
                chunk = self.socket.recv(chunk_size)
                if not chunk:
                    break
                video_data += chunk
                remaining -= len(chunk)
                
                if len(video_data) % 100000 == 0:  # Progress indicator
                    print(f"Downloaded {len(video_data)}/{file_size} bytes ({100*len(video_data)/file_size:.1f}%)")
            
            if len(video_data) != file_size:
                print(f"Warning: received {len(video_data)} bytes, expected {file_size}")
                return None
            
            print(f"Successfully downloaded {len(video_data)} bytes")
            return video_data
            
        except Exception as e:
            print(f"Error during file download: {e}")
            return None

    def stop(self) -> None:
        """Close connection to multiCam device."""
        if self.socket:
            try:
                self.socket.close()
            except:
                pass
        self.connected = False
        self.socket = None
        print(f"Disconnected from {self.config.device_name}")

    def _send_command(self, command: dict) -> bool:
        """Send command to multiCam device."""
        if not self.socket:
            return False
        
        try:
            message = json.dumps(command) + "\n"
            self.socket.send(message.encode('utf-8'))
            return True
        except Exception as e:
            print(f"Error sending command: {e}")
            return False

    def _send_command_with_response(self, command: dict, timeout: float = 30.0, expect_fileId: bool = False) -> Optional[dict]:
        """Send command and wait for JSON response."""
        if not self._send_command(command):
            return None
        
        try:
            # Set timeout for response (especially important for STOP_RECORDING)
            original_timeout = self.socket.gettimeout()
            self.socket.settimeout(timeout)
            
            # For STOP_RECORDING, we need to wait for the actual "Recording stopped" response
            start_time = time.time()
            
            while time.time() - start_time < timeout:
                # Receive response
                response_data = ""
                while True:
                    chunk = self.socket.recv(1024).decode('utf-8')
                    if not chunk:
                        break
                    response_data += chunk
                    # Check for complete JSON object
                    if response_data.count('{') == response_data.count('}') and response_data.strip():
                        break
                
                if not response_data.strip():
                    continue
                
                # Parse all JSON objects in the response
                remaining_data = response_data.strip()
                responses = []
                
                while remaining_data:
                    # Find first complete JSON object
                    brace_count = 0
                    json_end = -1
                    for i, char in enumerate(remaining_data):
                        if char == '{':
                            brace_count += 1
                        elif char == '}':
                            brace_count -= 1
                            if brace_count == 0:
                                json_end = i + 1
                                break
                    
                    if json_end > 0:
                        json_text = remaining_data[:json_end]
                        remaining_data = remaining_data[json_end:]
                        
                        try:
                            response = json.loads(json_text)
                            responses.append(response)
                            print(f"Received response: {response}")
                            
                            # If we're expecting a fileId (STOP_RECORDING), wait for the right response
                            if expect_fileId:
                                if "Recording stopped" in response.get("status", "") and response.get("fileId"):
                                    self.socket.settimeout(original_timeout)
                                    return response
                            else:
                                # Return the first valid response for other commands
                                self.socket.settimeout(original_timeout)
                                return response
                                
                        except Exception as e:
                            print(f"JSON parse error: {e}")
                            break
                    else:
                        break
                
                # If we have responses but not the one we need, continue waiting
                if not expect_fileId and responses:
                    self.socket.settimeout(original_timeout)
                    return responses[0]
            
            # Restore original timeout
            self.socket.settimeout(original_timeout)
            return None
            
        except Exception as e:
            print(f"Error receiving response: {e}")
            # Restore original timeout on error
            try:
                self.socket.settimeout(original_timeout)
            except:
                pass
            return None

    def _create_placeholder_frame(self, text: str) -> UInt8[np.ndarray, "H W 3"]:
        """Create a placeholder frame with text overlay."""
        # Create a simple 640x480 black frame
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Add some visual indication (simple colored rectangle)
        frame[200:280, 200:440] = [64, 64, 64]  # Gray rectangle
        
        # Store text info (could be expanded to actually render text)
        self._placeholder_text = text
        
        return frame

    def get_downloaded_video_data(self) -> Optional[bytes]:
        """Get the downloaded video data."""
        return self.downloaded_video_data

    def has_video_file(self) -> bool:
        """Check if device has a downloaded video file ready."""
        return self.post_recording_mode and self.downloaded_video_data is not None

    def get_video_processor(self) -> Optional[VideoFileProcessor]:
        """Get video processor for downloaded file."""
        if not self.has_video_file():
            return None
        
        if self.video_processor is None:
            self.video_processor = VideoFileProcessor(
                self.downloaded_video_data, 
                self.config.device_name
            )
        return self.video_processor

    def get_frame_at_time(self, time_seconds: float) -> Optional[UInt8[np.ndarray, "H W 3"]]:
        """Get frame from downloaded video at specific time offset."""
        processor = self.get_video_processor()
        if processor:
            with processor:
                return processor.get_frame_at_time(time_seconds)
        return None

    def save_video_to_file(self, output_path: Path) -> bool:
        """Save downloaded video to file."""
        if not self.has_video_file():
            return False
        
        from camera_recorder.video_processing import save_video_file
        return save_video_file(self.downloaded_video_data, output_path)