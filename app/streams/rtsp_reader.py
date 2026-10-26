"""Isolated OpenCV/FFmpeg reader with reconnect and bounded buffering."""
from __future__ import annotations

import logging
import os
import random
import threading
import time
from dataclasses import dataclass
from typing import Callable

import cv2

from app.core.config import CameraConfig, Settings
from app.core.logging import safe_source
from app.streams.frame_buffer import LatestFrameBuffer

log = logging.getLogger(__name__)


@dataclass(slots=True)
class ReaderStats:
    state: str = "offline"
    online: bool = False
    frames_received: int = 0
    reconnects: int = 0
    last_frame_at: float | None = None
    last_error: str | None = None
    started_at: float | None = None


class RTSPReader:
    def __init__(self, camera: CameraConfig, settings: Settings, capture_factory: Callable | None = None):
        self.camera = camera
        self.buffer = LatestFrameBuffer(settings.frame_buffer_size)
        self.stats = ReaderStats()
        self._settings = settings
        self._capture_factory = capture_factory or self._open_capture
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._capture = None

    def start(self) -> None:
        if not self.camera.enabled:
            self.stats.state = "disabled"
            return
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self.stats.started_at = time.monotonic()
        self._thread = threading.Thread(target=self._run, name=f"reader-{self.camera.id}", daemon=True)
        self._thread.start()

    def stop(self, timeout: float | None = None) -> bool:
        self._stop.set()
        if self._thread:
            self._thread.join(self._settings.shutdown_timeout_seconds if timeout is None else timeout)
            if self._thread.is_alive():
                log.error("camera_id=%s decoder thread did not stop within timeout", self.camera.id)
                return False
        self.stats.online = False
        self.stats.state = "offline"
        return True

    def _open_capture(self, source: str):
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
        params = [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, self._settings.open_timeout_ms,
            cv2.CAP_PROP_READ_TIMEOUT_MSEC, self._settings.read_timeout_ms,
        ]
        try:
            return cv2.VideoCapture(source, cv2.CAP_FFMPEG, params)
        except (TypeError, cv2.error):
            return cv2.VideoCapture(source, cv2.CAP_FFMPEG)

    def _run(self) -> None:
        backoff = self._settings.reconnect_initial_seconds
        frame_id = 0
        while not self._stop.is_set():
            self.stats.state = "connecting" if self.stats.reconnects == 0 else "reconnecting"
            capture = self._capture_factory(self.camera.rtsp_url)
            self._capture = capture
            if not capture.isOpened():
                self._disconnect("open failed")
                self._wait(backoff)
                backoff = min(backoff * 2, self._settings.reconnect_max_seconds)
                continue
            self.stats.online = True
            self.stats.state = "online"
            self.stats.last_error = None
            backoff = self._settings.reconnect_initial_seconds
            failures = 0
            frame_interval = 0.0
            if self.camera.replay_realtime and not self.camera.rtsp_url.lower().startswith(("rtsp://", "rtsps://")):
                fps = float(capture.get(cv2.CAP_PROP_FPS))
                if 0 < fps <= 120:
                    frame_interval = 1.0 / fps
            next_frame_due = time.monotonic()
            while not self._stop.is_set():
                ok, image = capture.read()
                if not ok:
                    failures += 1
                    if failures >= self._settings.read_failure_limit:
                        break
                    self._wait(0.02)
                    continue
                failures = 0
                if frame_interval:
                    if self._stop.wait(max(0.0, next_frame_due - time.monotonic())):
                        break
                    next_frame_due = max(next_frame_due + frame_interval, time.monotonic())
                frame_id += 1
                self.buffer.put(self.camera.id, frame_id, image)
                self.stats.frames_received += 1
                self.stats.last_frame_at = time.time()
            capture.release()
            if not self._stop.is_set():
                self._disconnect("stream ended or read failed")
                self._wait(backoff)
                backoff = min(backoff * 2, self._settings.reconnect_max_seconds)
        self._capture = None

    def _disconnect(self, reason: str) -> None:
        self.stats.online = False
        self.stats.state = "offline"
        self.stats.last_error = reason
        self.stats.reconnects += 1
        log.warning("camera_id=%s source=%s %s", self.camera.id, safe_source(self.camera.rtsp_url), reason)

    def _wait(self, seconds: float) -> None:
        jitter = (2 * random.random() - 1) * self._settings.reconnect_jitter_fraction
        self._stop.wait(max(0, seconds * (1 + jitter)))

    def status(self) -> dict:
        elapsed = max(time.monotonic() - (self.stats.started_at or time.monotonic()), 0.001)
        return {
            "camera_id": self.camera.id,
            "name": self.camera.name,
            "nvr_id": self.camera.nvr_id,
            "source_type": self.camera.source_type,
            "enabled": self.camera.enabled,
            "online": self.stats.online,
            "state": self.stats.state,
            "frames_received": self.stats.frames_received,
            "received_fps": round(self.stats.frames_received / elapsed, 2),
            "dropped_frames": self.buffer.dropped,
            "reconnect_count": self.stats.reconnects,
            "last_frame_at": self.stats.last_frame_at,
            "last_error": self.stats.last_error,
        }

