import time
from dataclasses import dataclass

import cv2
import numpy as np
import rerun as rr
from jaxtyping import UInt8
from simplecv.rerun_log_utils import RerunTyroConfig


@dataclass
class TestCamerasConfig:
    rr_config: RerunTyroConfig
    max_camera_index: int = 10
    test_duration_seconds: float = 5.0
    display_resolution: bool = True


def test_cameras(cfg: TestCamerasConfig) -> None:
    """
    Test available cameras and log their feeds to Rerun for visualization.

    Args:
        cfg: Configuration for camera testing including Rerun settings
    """
    rr.init("camera-test", spawn=True)

    # First, discover available cameras
    available_cameras = []
    print("🔍 Discovering available cameras...")

    for i in range(cfg.max_camera_index):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                h, w = frame.shape[:2]
                available_cameras.append({"index": i, "resolution": (w, h), "capture": cap})
                print(f"✅ Camera {i}: Available ({w}x{h})")
            else:
                cap.release()
                print(f"❌ Camera {i}: Opens but can't read frames")
        else:
            print(f"⚫ Camera {i}: Not available")

    if not available_cameras:
        print("❌ No cameras found!")
        return

    print(f"\n🎥 Found {len(available_cameras)} cameras. Testing for {cfg.test_duration_seconds} seconds...")

    # Log camera information to Rerun
    for cam_info in available_cameras:
        rr.log(
            f"camera_{cam_info['index']}/info",
            rr.TextLog(f"Camera {cam_info['index']}: {cam_info['resolution'][0]}x{cam_info['resolution'][1]}"),
        )

    start_time = time.time()
    frame_count = 0

    try:
        while time.time() - start_time < cfg.test_duration_seconds:
            elapsed_time_s = time.time() - start_time
            rr.set_time("time", duration=elapsed_time_s)

            for cam_info in available_cameras:
                cap = cam_info["capture"]
                ret, frame = cap.read()

                if ret:
                    # Convert BGR to RGB for Rerun
                    rgb_frame: UInt8[np.ndarray, "H W 3"] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                    # Log the frame to Rerun
                    rr.log(f"camera_{cam_info['index']}/feed", rr.Image(rgb_frame))

                    # Optionally log resolution info
                    if cfg.display_resolution:
                        h, w = rgb_frame.shape[:2]
                        rr.log(f"camera_{cam_info['index']}/resolution", rr.TextLog(f"{w}x{h}"))

            frame_count += 1

            # Limit to reasonable frame rate to avoid overwhelming Rerun
            time.sleep(0.033)  # ~30 FPS

    except KeyboardInterrupt:
        print("\n⏹️  Test interrupted by user")

    finally:
        # Clean up camera resources
        for cam_info in available_cameras:
            cam_info["capture"].release()

        print("\n📊 Test completed:")
        print(f"   Duration: {elapsed_time_s:.1f} seconds")
        print(f"   Frames captured: {frame_count}")
        print(f"   Average FPS: {frame_count / elapsed_time_s:.1f}")
        print(f"   Cameras tested: {len(available_cameras)}")

        # Log summary to Rerun
        rr.log(
            "test_summary",
            rr.TextLog(
                f"Test completed: {len(available_cameras)} cameras, {frame_count} frames, {frame_count / elapsed_time_s:.1f} FPS avg"
            ),
        )
