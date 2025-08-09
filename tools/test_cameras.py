import tyro

from camera_recorder.apis.test_cameras import TestCamerasConfig, test_cameras

# Example usage
if __name__ == "__main__":
    test_cameras(
        tyro.cli(
            TestCamerasConfig,
            description="Test available cameras and visualize feeds in Rerun",
        )
    )
