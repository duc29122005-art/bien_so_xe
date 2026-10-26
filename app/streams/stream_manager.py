from __future__ import annotations

from app.core.config import CameraConfig, Settings
from app.streams.rtsp_reader import RTSPReader


class StreamManager:
    def __init__(self, cameras: list[CameraConfig], settings: Settings, reader_factory=RTSPReader):
        self.readers = {c.id: reader_factory(c, settings) for c in cameras}

    def start(self) -> None:
        for reader in self.readers.values():
            if reader.camera.enabled:
                reader.start()

    def stop(self) -> None:
        for reader in self.readers.values():
            reader.stop()

    def get(self, camera_id: str) -> RTSPReader | None:
        return self.readers.get(camera_id)

    def statuses(self) -> list[dict]:
        return [reader.status() for reader in self.readers.values()]

