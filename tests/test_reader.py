import time
from app.core.config import CameraConfig, Settings
from app.streams.rtsp_reader import RTSPReader


class BrokenCapture:
    def __init__(self, source): pass
    def isOpened(self): return False
    def release(self): pass


def test_connection_failure_is_isolated():
    camera = CameraConfig(id="broken", name="Broken", nvr_id="n", rtsp_url="bad")
    settings = Settings(reconnect_initial_seconds=0.05, reconnect_max_seconds=0.1)
    reader = RTSPReader(camera, settings, BrokenCapture)
    reader.start()
    time.sleep(0.12)
    reader.stop()
    assert not reader.stats.online
    assert reader.stats.reconnects >= 1

