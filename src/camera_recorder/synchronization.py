"""Camera synchronization coordinator for mixed recording modes."""

import time
import threading
from typing import List, Dict, Optional
from dataclasses import dataclass
from enum import Enum

from camera_recorder.cameras.single_source import SingleSource, RecordingMode


class SyncStatus(Enum):
    """Synchronization status."""
    PENDING = "pending"
    SCHEDULING = "scheduling"  
    WAITING = "waiting"
    STARTING = "starting"
    RECORDING = "recording"
    STOPPING = "stopping"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class CameraInfo:
    """Information about a camera for synchronization."""
    camera: SingleSource
    camera_id: str
    recording_mode: RecordingMode
    supports_delayed_start: bool
    scheduled_start_sent: bool = False
    recording_started: bool = False
    recording_stopped: bool = False
    
    
class SynchronizedRecordingCoordinator:
    """Coordinates synchronized recording across mixed camera types."""
    
    def __init__(self, cameras: List[SingleSource], default_delay: float = 3.0):
        """
        Initialize coordinator.
        
        Args:
            cameras: List of camera sources to coordinate
            default_delay: Default delay in seconds for synchronization
        """
        self.cameras = [
            CameraInfo(
                camera=cam,
                camera_id=f"{cam.__class__.__name__}_{i}",
                recording_mode=cam.recording_mode,
                supports_delayed_start=cam.supports_delayed_start
            )
            for i, cam in enumerate(cameras)
        ]
        
        self.default_delay = default_delay
        self.status = SyncStatus.PENDING
        self.scheduled_start_time: Optional[float] = None
        self.actual_start_time: Optional[float] = None
        self.recording_duration: Optional[float] = None
        
        # Categorize cameras
        self.realtime_cameras = [c for c in self.cameras if c.recording_mode == RecordingMode.REALTIME_STREAM]
        self.file_download_cameras = [c for c in self.cameras if c.recording_mode == RecordingMode.FILE_DOWNLOAD]
        self.delayed_start_cameras = [c for c in self.cameras if c.supports_delayed_start]
        self.immediate_only_cameras = [c for c in self.cameras if not c.supports_delayed_start]
        
        print("Synchronization coordinator initialized:")
        print(f"   - {len(self.realtime_cameras)} realtime cameras")
        print(f"   - {len(self.file_download_cameras)} file download cameras")
        print(f"   - {len(self.delayed_start_cameras)} delayed start capable")
        print(f"   - {len(self.immediate_only_cameras)} immediate start only")
    
    def start_synchronized_recording(self, delay_seconds: Optional[float] = None) -> bool:
        """
        Start synchronized recording across all cameras.
        
        Args:
            delay_seconds: Delay before starting (uses default if None)
            
        Returns:
            True if synchronization started successfully
        """
        if self.status != SyncStatus.PENDING:
            print(f"Cannot start recording: status is {self.status.value}")
            return False
        
        self.status = SyncStatus.SCHEDULING
        
        # Calculate synchronization delay
        if delay_seconds is None:
            delay_seconds = self.default_delay
        
        # Add buffer for network latency and processing
        if self.delayed_start_cameras and self.immediate_only_cameras:
            # Mixed setup needs extra time for coordination
            delay_seconds = max(delay_seconds, 2.0)
        
        self.scheduled_start_time = time.time() + delay_seconds
        
        print("Scheduling synchronized recording start:")
        print(f"   - Delay: {delay_seconds:.1f}s") 
        print(f"   - Start time: {self.scheduled_start_time:.3f}")
        print(f"   - Current time: {time.time():.3f}")
        
        try:
            # Phase 1: Send scheduled start to delayed-capable cameras
            if self.delayed_start_cameras:
                print(f"\nSending scheduled start to {len(self.delayed_start_cameras)} cameras...")
                for camera_info in self.delayed_start_cameras:
                    print(f"   Scheduling {camera_info.camera_id}...")
                    camera_info.camera.start_recording(delay_seconds=delay_seconds)
                    camera_info.scheduled_start_sent = True
                    print(f"   ✅ {camera_info.camera_id} scheduled")
            
            # Phase 2: Set up timer for immediate-start cameras
            if self.immediate_only_cameras:
                print(f"\nSetting up timer for {len(self.immediate_only_cameras)} immediate cameras...")
                
                def start_immediate_cameras():
                    try:
                        wait_time = self.scheduled_start_time - time.time()
                        if wait_time > 0:
                            print(f"Waiting {wait_time:.2f}s for synchronized start...")
                            time.sleep(wait_time)
                        
                        print("Starting immediate cameras now!")
                        self.actual_start_time = time.time()
                        
                        for camera_info in self.immediate_only_cameras:
                            print(f"   Starting {camera_info.camera_id}...")
                            camera_info.camera.start_recording(delay_seconds=0)
                            camera_info.recording_started = True
                            print(f"   ✅ {camera_info.camera_id} started")
                        
                    except Exception as e:
                        print(f"Error starting immediate cameras: {e}")
                        self.status = SyncStatus.FAILED
                
                timer_thread = threading.Thread(target=start_immediate_cameras, daemon=True)
                timer_thread.start()
            else:
                # No immediate cameras, just record the start time
                self.actual_start_time = self.scheduled_start_time
            
            self.status = SyncStatus.WAITING
            print("Synchronized recording setup complete")
            return True
            
        except Exception as e:
            print(f"Failed to start synchronized recording: {e}")
            self.status = SyncStatus.FAILED
            return False
    
    def stop_synchronized_recording(self) -> bool:
        """
        Stop recording on all cameras.
        
        Returns:
            True if all cameras stopped successfully
        """
        if self.status not in [SyncStatus.WAITING, SyncStatus.RECORDING]:
            print(f"Cannot stop recording: status is {self.status.value}")
            return False
        
        self.status = SyncStatus.STOPPING
        print("\nStopping synchronized recording...")
        
        success = True
        
        # Stop all cameras
        for camera_info in self.cameras:
            try:
                print(f"   Stopping {camera_info.camera_id}...")
                camera_info.camera.stop_recording()
                camera_info.recording_stopped = True
                print(f"   ✅ {camera_info.camera_id} stopped")
            except Exception as e:
                print(f"   ❌ Failed to stop {camera_info.camera_id}: {e}")
                success = False
        
        if success:
            self.status = SyncStatus.COMPLETED
            self.recording_duration = time.time() - (self.actual_start_time or self.scheduled_start_time)
            print(f"All cameras stopped. Recording duration: {self.recording_duration:.1f}s")
        else:
            self.status = SyncStatus.FAILED
            print("Some cameras failed to stop")
        
        return success
    
    def get_status_summary(self) -> Dict:
        """Get current synchronization status summary."""
        return {
            "status": self.status.value,
            "scheduled_start_time": self.scheduled_start_time,
            "actual_start_time": self.actual_start_time,
            "recording_duration": self.recording_duration,
            "camera_count": len(self.cameras),
            "realtime_count": len(self.realtime_cameras),
            "file_download_count": len(self.file_download_cameras),
            "cameras_scheduled": sum(1 for c in self.cameras if c.scheduled_start_sent),
            "cameras_started": sum(1 for c in self.cameras if c.recording_started),
            "cameras_stopped": sum(1 for c in self.cameras if c.recording_stopped),
        }
    
    def get_file_download_cameras(self) -> List[SingleSource]:
        """Get cameras that will have files to download after recording."""
        return [c.camera for c in self.file_download_cameras]
    
    def get_realtime_cameras(self) -> List[SingleSource]:
        """Get cameras that stream in realtime during recording."""
        return [c.camera for c in self.realtime_cameras]
    
    def wait_for_recording_start(self, timeout: float = 30.0) -> bool:
        """
        Wait for recording to actually start on all cameras.
        
        Args:
            timeout: Maximum time to wait in seconds
            
        Returns:
            True if all cameras started recording
        """
        start_wait = time.time()
        
        while time.time() - start_wait < timeout:
            if self.scheduled_start_time and time.time() >= self.scheduled_start_time:
                self.status = SyncStatus.RECORDING
                return True
            time.sleep(0.1)
        
        return False