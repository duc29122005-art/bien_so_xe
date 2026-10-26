"""Bounded latest-frame buffer; old frames are discarded under load."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import time
from threading import Condition
from typing import Any


@dataclass(frozen=True, slots=True)
class Frame:
    camera_id: str
    frame_id: int
    timestamp: datetime
    captured_monotonic: float
    image: Any


class LatestFrameBuffer:
    def __init__(self, capacity: int = 2):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self._frames: deque[Frame] = deque(maxlen=capacity)
        self._condition = Condition()
        self.dropped = 0

    def put(self, camera_id: str, frame_id: int, image: Any) -> Frame:
        frame = Frame(camera_id, frame_id, datetime.now(timezone.utc), time.monotonic(), image)
        with self._condition:
            if len(self._frames) == self._frames.maxlen:
                self.dropped += 1
            self._frames.append(frame)
            self._condition.notify_all()
        return frame

    def latest(self) -> Frame | None:
        with self._condition:
            return self._frames[-1] if self._frames else None

    def get_after(self, frame_id: int) -> Frame | None:
        with self._condition:
            if not self._frames or self._frames[-1].frame_id <= frame_id:
                return None
            return self._frames[-1]

    def get_latest(self, timeout: float | None = None) -> Frame | None:
        with self._condition:
            if not self._frames:
                self._condition.wait(timeout)
            if not self._frames:
                return None
            latest = self._frames[-1]
            self._frames.clear()
            return latest

    def __len__(self) -> int:
        with self._condition:
            return len(self._frames)

