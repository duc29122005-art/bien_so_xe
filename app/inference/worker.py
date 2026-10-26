"""Single-owner shared detector worker for fair multi-camera inference."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from collections import deque
import threading
import time
from typing import Callable

from app.inference.detector import Detection, YOLODetector
from app.inference.scheduler import BatchScheduler
from app.inference.annotated_store import AnnotatedFrameStore


@dataclass(frozen=True, slots=True)
class DetectionResult:
    camera_id: str
    frame_seq: int
    receive_timestamp: datetime
    arrival_monotonic: float
    frame_width: int
    frame_height: int
    detections: tuple[Detection, ...]
    inference_latency_ms: float


@dataclass(slots=True)
class CameraInferenceMetrics:
    submitted: int = 0
    processed: int = 0
    last_processed_at: float | None = None
    started_at: float = field(default_factory=time.monotonic)
    detections: int = 0


class DetectionResultStore:
    """Keeps only newest result per camera; older inference cannot overwrite it."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._latest: dict[str, DetectionResult] = {}

    def publish(self, result: DetectionResult) -> bool:
        with self._lock:
            current = self._latest.get(result.camera_id)
            if current is not None and current.frame_seq >= result.frame_seq:
                return False
            self._latest[result.camera_id] = result
            return True

    def latest(self, camera_id: str) -> DetectionResult | None:
        with self._lock:
            return self._latest.get(camera_id)

    def all(self) -> dict[str, DetectionResult]:
        with self._lock:
            return dict(self._latest)


class SharedInferenceWorker:
    def __init__(
        self,
        scheduler: BatchScheduler,
        detector_factory: Callable[[], YOLODetector],
        *,
        batch_timeout_ms: int = 30,
        result_store: DetectionResultStore | None = None,
        annotated_store: AnnotatedFrameStore | None = None,
        annotation_fps: float | None = None,
        poll_interval_ms: int = 5,
    ) -> None:
        if batch_timeout_ms < 1:
            raise ValueError("batch_timeout_ms must be positive")
        if annotation_fps is not None and annotation_fps <= 0:
            raise ValueError("annotation_fps must be positive")
        if poll_interval_ms < 1:
            raise ValueError("poll_interval_ms must be positive")
        self.scheduler = scheduler
        self.detector_factory = detector_factory
        self.batch_timeout_seconds = batch_timeout_ms / 1000
        self.poll_interval_seconds = min(batch_timeout_ms, poll_interval_ms) / 1000
        self.results = result_store or DetectionResultStore()
        self.annotated_frames = annotated_store or AnnotatedFrameStore()
        self.annotation_interval = 0.0 if annotation_fps is None else 1.0 / annotation_fps
        self._last_annotation_at = {reader.camera.id: float("-inf") for reader in scheduler.readers}
        self.metrics = {reader.camera.id: CameraInferenceMetrics() for reader in scheduler.readers}
        self.stop_signal = threading.Event()
        self.ready = threading.Event()
        self.thread: threading.Thread | None = None
        self.detector: YOLODetector | None = None
        self.state = "stopped"
        self.error: str | None = None
        self.inference_errors = 0
        self.total_batches = 0
        self.total_frames = 0
        self.last_batch_size = 0
        self.last_inference_latency_ms = 0.0
        self.inference_latencies_ms: deque[float] = deque(maxlen=1000)
        self.frame_ages_ms: deque[float] = deque(maxlen=1000)
        self.batch_sizes: deque[int] = deque(maxlen=1000)
        self.scheduler_collect_ms: deque[float] = deque(maxlen=1000)
        self.annotation_ms: deque[float] = deque(maxlen=1000)
        self.end_to_end_ms: deque[float] = deque(maxlen=1000)
        self.idle_wait_count = 0
        self.idle_wait_ms = 0.0
        self.annotation_skipped = 0
        self._readers = {reader.camera.id: reader for reader in scheduler.readers}
        self._metrics_epoch = 0
        self._metrics_lock = threading.Lock()

    def start(self) -> None:
        if self.thread and self.thread.is_alive():
            return
        self.stop_signal.clear()
        self.ready.clear()
        self.state = "starting"
        self.thread = threading.Thread(target=self._run, name="shared-yolo-inference", daemon=True)
        self.thread.start()

    def stop(self, timeout: float = 10) -> bool:
        self.stop_signal.set()
        thread = self.thread
        if thread is not None:
            thread.join(timeout)
            if thread.is_alive():
                return False
        if self.state != "failed":
            self.state = "stopped"
        return True

    def _run(self) -> None:
        try:
            self.detector = self.detector_factory()
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            self.state = "failed"
            self.ready.set()
            return
        self.state = "running"
        self.ready.set()
        while not self.stop_signal.is_set():
            collect_started = time.perf_counter()
            batch = self.scheduler.collect()
            collect_ms = (time.perf_counter() - collect_started) * 1000
            if not batch:
                wait_started = time.perf_counter()
                self.stop_signal.wait(self.poll_interval_seconds)
                with self._metrics_lock:
                    self.idle_wait_count += 1
                    self.idle_wait_ms += (time.perf_counter() - wait_started) * 1000
                continue
            with self._metrics_lock:
                metrics_epoch = self._metrics_epoch
                for frame in batch:
                    self.metrics[frame.camera_id].submitted += 1
            inference_started_monotonic = time.monotonic()
            frame_ages = [max(0.0, (inference_started_monotonic - frame.captured_monotonic) * 1000) for frame in batch]
            try:
                self.detector.synchronize()
                started = time.perf_counter()
                outputs = self.detector.predict([frame.image for frame in batch])
                self.detector.synchronize()
                if len(outputs) != len(batch):
                    raise RuntimeError("detector batch/result size mismatch")
            except Exception as exc:
                with self._metrics_lock:
                    self.inference_errors += 1
                    self.error = f"{type(exc).__name__}: {exc}"
                continue
            latency_ms = (time.perf_counter() - started) * 1000
            with self._metrics_lock:
                record_metrics = metrics_epoch == self._metrics_epoch
                if record_metrics:
                    self.total_batches += 1
                    self.total_frames += len(batch)
                    self.last_batch_size = len(batch)
                    self.last_inference_latency_ms = latency_ms
                    self.inference_latencies_ms.append(latency_ms)
                    self.frame_ages_ms.extend(frame_ages)
                    self.batch_sizes.append(len(batch))
                    self.scheduler_collect_ms.append(collect_ms)
            completed = time.monotonic()
            for frame, detections in zip(batch, outputs):
                height, width = frame.image.shape[:2]
                result = DetectionResult(
                    camera_id=frame.camera_id,
                    frame_seq=frame.frame_id,
                    receive_timestamp=frame.timestamp,
                    arrival_monotonic=frame.captured_monotonic,
                    frame_width=width,
                    frame_height=height,
                    detections=tuple(detections),
                    inference_latency_ms=latency_ms,
                )
                published = self.results.publish(result)
                if published:
                    reader = self._readers[frame.camera_id]
                    should_annotate = completed - self._last_annotation_at[frame.camera_id] >= self.annotation_interval
                    annotation_ms = None
                    if should_annotate:
                        annotation_started = time.perf_counter()
                        self.annotated_frames.encode_and_publish(
                            camera_id=frame.camera_id, source_type=reader.camera.source_type,
                            frame_seq=frame.frame_id, arrival_monotonic=frame.captured_monotonic,
                            image=frame.image, detections=tuple(detections), inference_latency_ms=latency_ms,
                        )
                        annotation_ms = (time.perf_counter() - annotation_started) * 1000
                        self._last_annotation_at[frame.camera_id] = completed
                    with self._metrics_lock:
                        if metrics_epoch == self._metrics_epoch:
                            if annotation_ms is not None:
                                self.annotation_ms.append(annotation_ms)
                            else:
                                self.annotation_skipped += 1
                            self.end_to_end_ms.append((time.monotonic() - frame.captured_monotonic) * 1000)
                            metric = self.metrics[frame.camera_id]
                            metric.processed += 1
                            metric.detections += len(detections)
                            metric.last_processed_at = completed

    def snapshot_metrics(self) -> dict:
        with self._metrics_lock:
            now = time.monotonic()
            cameras = {}
            for camera_id, metric in self.metrics.items():
                elapsed = max(now - metric.started_at, 0.001)
                cameras[camera_id] = {
                    "submitted": metric.submitted,
                    "processed": metric.processed,
                    "actual_ai_fps": metric.processed / elapsed,
                    "stale_dropped": self.scheduler.dropped_stale[camera_id],
                    "detections": metric.detections,
                }
            elapsed = max(now - min((m.started_at for m in self.metrics.values()), default=now), 0.001)
            latencies = sorted(self.inference_latencies_ms)
            p95_index = max(0, int(len(latencies) * 0.95) - 1)
            p50_index = max(0, int(len(latencies) * 0.50) - 1)
            frame_ages = sorted(self.frame_ages_ms)
            age_p95_index = max(0, int(len(frame_ages) * 0.95) - 1)
            annotations = sorted(self.annotation_ms)
            annotation_p95_index = max(0, int(len(annotations) * 0.95) - 1)
            end_to_end = sorted(self.end_to_end_ms)
            e2e_p95_index = max(0, int(len(end_to_end) * 0.95) - 1)
            return {
                "state": self.state, "error": self.error, "inference_errors": self.inference_errors,
                "total_inference_fps": self.total_frames / elapsed,
                "last_batch_size": self.last_batch_size,
                "last_inference_latency_ms": self.last_inference_latency_ms,
                "average_inference_latency_ms": sum(latencies) / len(latencies) if latencies else 0.0,
                "p50_inference_latency_ms": latencies[p50_index] if latencies else 0.0,
                "p95_inference_latency_ms": latencies[p95_index] if latencies else 0.0,
                "average_frame_age_ms": sum(frame_ages) / len(frame_ages) if frame_ages else 0.0,
                "p95_frame_age_ms": frame_ages[age_p95_index] if frame_ages else 0.0,
                "average_batch_size": sum(self.batch_sizes) / len(self.batch_sizes) if self.batch_sizes else 0.0,
                "average_scheduler_collect_ms": sum(self.scheduler_collect_ms) / len(self.scheduler_collect_ms) if self.scheduler_collect_ms else 0.0,
                "average_annotation_ms": sum(annotations) / len(annotations) if annotations else 0.0,
                "p95_annotation_ms": annotations[annotation_p95_index] if annotations else 0.0,
                "p95_end_to_end_ms": end_to_end[e2e_p95_index] if end_to_end else 0.0,
                "idle_wait_count": self.idle_wait_count,
                "idle_wait_ms": self.idle_wait_ms,
                "annotation_skipped": self.annotation_skipped,
                "cameras": cameras,
            }

    def reset_metrics(self) -> None:
        """Start a clean measurement window after stream/model warm-up."""
        with self._metrics_lock:
            now = time.monotonic()
            self._metrics_epoch += 1
            for metric in self.metrics.values():
                metric.submitted = 0
                metric.processed = 0
                metric.last_processed_at = None
                metric.detections = 0
                metric.started_at = now
            for camera_id in self.scheduler.dropped_stale:
                self.scheduler.dropped_stale[camera_id] = 0
            self.total_batches = 0
            self.total_frames = 0
            self.last_batch_size = 0
            self.last_inference_latency_ms = 0.0
            self.inference_latencies_ms.clear()
            self.frame_ages_ms.clear()
            self.batch_sizes.clear()
            self.scheduler_collect_ms.clear()
            self.annotation_ms.clear()
            self.end_to_end_ms.clear()
            self.idle_wait_count = 0
            self.idle_wait_ms = 0.0
            self.annotation_skipped = 0
            self.inference_errors = 0
            self.error = None
