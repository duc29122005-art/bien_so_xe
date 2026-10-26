"""Fair latest-frame micro-batch selector. One inference worker owns it."""
from __future__ import annotations

import time
from collections.abc import Sequence

from app.streams.frame_buffer import Frame


class BatchScheduler:
    def __init__(self, readers: Sequence, max_batch_size: int = 8, max_frame_age_seconds: float = 0.7):
        if max_batch_size < 1 or max_frame_age_seconds <= 0:
            raise ValueError("invalid scheduler limits")
        self.readers = list(readers)
        self.max_batch_size = max_batch_size
        self.max_frame_age_seconds = max_frame_age_seconds
        self._last_frame = {reader.camera.id: 0 for reader in readers}
        self._next_due = {reader.camera.id: float("-inf") for reader in readers}
        self._cursor = 0
        self.dropped_stale = {reader.camera.id: 0 for reader in readers}

    def collect(self, now: float | None = None) -> list[Frame]:
        now = time.monotonic() if now is None else now
        count = len(self.readers)
        if not count:
            return []
        batch: list[Frame] = []
        for offset in range(count):
            reader = self.readers[(self._cursor + offset) % count]
            camera_id = reader.camera.id
            frame = reader.buffer.get_after(self._last_frame[camera_id])
            if frame is None:
                continue
            if now - frame.captured_monotonic > self.max_frame_age_seconds:
                self._last_frame[camera_id] = frame.frame_id
                self.dropped_stale[camera_id] += 1
                continue
            if now < self._next_due[camera_id]:
                continue
            if len(batch) >= self.max_batch_size:
                continue
            self._last_frame[camera_id] = frame.frame_id
            interval = 1 / reader.camera.target_fps
            next_due = self._next_due[camera_id]
            if next_due == float("-inf"):
                next_due = now + interval
            else:
                while next_due <= now:
                    next_due += interval
            self._next_due[camera_id] = next_due
            batch.append(frame)
        self._cursor = (self._cursor + max(1, self.max_batch_size)) % count
        return batch
