import tyro

from camera_recorder.apis.record_cameras import RecordConfig, record_cameras

# Example usage
if __name__ == "__main__":
    record_cameras(
        tyro.cli(
            RecordConfig,
            description="Record cameras",
        )
    )
