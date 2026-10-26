import time
from types import SimpleNamespace

import numpy as np

from app.inference.scheduler import BatchScheduler
from app.inference.worker import DetectionResult, DetectionResultStore, SharedInferenceWorker
from app.streams.frame_buffer import LatestFrameBuffer


def eventually(condition, timeout=1):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(.005)
    assert condition()


def reader(camera_id):
    return SimpleNamespace(
        camera=SimpleNamespace(id=camera_id, target_fps=1000, source_type="mock"),
        buffer=LatestFrameBuffer(1),
    )


class FakeDetector:
    device = "cpu"

    def __init__(self, error=False):
        self.error = error
        self.calls = 0

    def predict(self, images):
        self.calls += 1
        if self.error:
            raise RuntimeError("inference failed")
        return [[] for _ in images]

    def synchronize(self):
        return None


def test_worker_loads_once_maps_multi_camera_and_shutdown():
    readers = [reader("a"), reader("b"), reader("offline")]
    readers[0].buffer.put("a", 11, np.zeros((20, 30, 3), np.uint8))
    readers[1].buffer.put("b", 22, np.zeros((40, 50, 3), np.uint8))
    scheduler = BatchScheduler(readers, 3, 1)
    detector = FakeDetector()
    loads = []

    def factory():
        loads.append(1)
        return detector

    worker = SharedInferenceWorker(scheduler, factory, batch_timeout_ms=5)
    worker.start()
    eventually(lambda: worker.metrics["a"].processed == 1 and worker.metrics["b"].processed == 1)
    assert len(loads) == 1
    assert worker.results.latest("a").frame_seq == 11
    assert worker.results.latest("a").frame_width == 30
    assert worker.results.latest("b").frame_seq == 22
    assert worker.results.latest("offline") is None
    assert worker.stop()
    assert worker.state == "stopped"


def test_worker_empty_detections_and_inference_exception():
    item = reader("a")
    item.buffer.put("a", 1, np.zeros((20, 30, 3), np.uint8))
    worker = SharedInferenceWorker(BatchScheduler([item], 1, 1), lambda: FakeDetector(), batch_timeout_ms=5)
    worker.start()
    eventually(lambda: worker.results.latest("a") is not None)
    assert worker.results.latest("a").detections == ()
    assert worker.stop()

    item.buffer.put("a", 2, np.zeros((20, 30, 3), np.uint8))
    failed = SharedInferenceWorker(BatchScheduler([item], 1, 1), lambda: FakeDetector(error=True), batch_timeout_ms=5)
    failed.start()
    eventually(lambda: failed.inference_errors > 0)
    assert failed.thread.is_alive()
    assert failed.stop()


def test_result_store_rejects_older_frame():
    store = DetectionResultStore()
    common = dict(
        camera_id="a", receive_timestamp=__import__("datetime").datetime.now(), arrival_monotonic=1,
        frame_width=10, frame_height=10, detections=(), inference_latency_ms=1,
    )
    assert store.publish(DetectionResult(frame_seq=2, **common))
    assert not store.publish(DetectionResult(frame_seq=1, **common))
    assert store.latest("a").frame_seq == 2


def test_worker_model_load_failure_is_explicit():
    def fail():
        raise FileNotFoundError("checkpoint missing")

    worker = SharedInferenceWorker(BatchScheduler([], 1, 1), fail, batch_timeout_ms=5)
    worker.start()
    assert worker.ready.wait(1)
    assert worker.state == "failed"
    assert "FileNotFoundError" in worker.error
    assert worker.stop()


def test_worker_reports_cuda_oom_without_silent_fallback():
    class OOMDetector(FakeDetector):
        device = "0"

        def predict(self, images):
            raise RuntimeError("CUDA out of memory")

    item = reader("gpu-camera")
    item.buffer.put("gpu-camera", 1, np.zeros((20, 30, 3), np.uint8))
    worker = SharedInferenceWorker(BatchScheduler([item], 1, 1), OOMDetector, batch_timeout_ms=5)
    worker.start()
    eventually(lambda: worker.inference_errors == 1)
    assert "CUDA out of memory" in worker.error
    assert worker.detector.device == "0"
    assert worker.results.latest("gpu-camera") is None
    assert worker.stop()


def test_reset_metrics_uses_one_epoch_for_every_camera():
    worker = SharedInferenceWorker(BatchScheduler([reader("a"), reader("b")], 1, 1), FakeDetector)
    worker.metrics["a"].started_at = 1
    worker.metrics["b"].started_at = 2
    worker.reset_metrics()
    assert worker.metrics["a"].started_at == worker.metrics["b"].started_at
