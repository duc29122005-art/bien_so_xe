from types import SimpleNamespace
import numpy as np
import pytest

from app.inference.scheduler import BatchScheduler
from app.streams.frame_buffer import LatestFrameBuffer


def reader(camera_id: str):
    item = SimpleNamespace()
    item.camera = SimpleNamespace(id=camera_id, target_fps=100)
    item.buffer = LatestFrameBuffer(1)
    return item


def test_scheduler_is_fair_and_keeps_mapping():
    readers = [reader(str(i)) for i in range(5)]
    scheduler = BatchScheduler(readers, 2, 1)
    for index, item in enumerate(readers):
        frame = item.buffer.put(item.camera.id, index + 1, np.full((2, 2), index))
        object.__setattr__(frame, "captured_monotonic", 10.0)
    batches = scheduler.collect(10.1) + scheduler.collect(10.2) + scheduler.collect(10.3)
    assert {frame.camera_id for frame in batches} == {"0", "1", "2", "3", "4"}
    assert len(batches) == 5


def test_scheduler_discards_stale():
    item = reader("old")
    frame = item.buffer.put("old", 1, np.zeros((2, 2)))
    object.__setattr__(frame, "captured_monotonic", 1.0)
    scheduler = BatchScheduler([item], 1, 0.5)
    assert scheduler.collect(2.0) == []
    assert scheduler.dropped_stale["old"] == 1


def test_scheduler_deadline_does_not_accumulate_submit_drift():
    item = reader("camera")
    item.camera.target_fps = 5
    scheduler = BatchScheduler([item], 1, 1)
    for frame_id, now in ((1, 10.0), (2, 10.21), (3, 10.41)):
        frame = item.buffer.put("camera", frame_id, np.zeros((2, 2)))
        object.__setattr__(frame, "captured_monotonic", now)
        assert scheduler.collect(now)[0].frame_id == frame_id
    assert scheduler._next_due["camera"] == pytest.approx(10.6)
