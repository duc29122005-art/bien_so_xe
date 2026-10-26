"""Thread-safe one-frame-per-camera annotated JPEG cache."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import threading
import time

import cv2
import numpy as np

from app.inference.detector import Detection


@dataclass(frozen=True, slots=True)
class AnnotatedFrame:
    camera_id: str
    source_type: str
    frame_seq: int
    arrival_monotonic: float
    image_width: int
    image_height: int
    jpeg: bytes
    detections: tuple[Detection, ...]
    inference_latency_ms: float
    updated_at: datetime


def render_detections(image: np.ndarray, detections: tuple[Detection, ...]) -> np.ndarray:
    """Copy and annotate the exact inferred frame; never mutate reader memory."""
    rendered = image.copy()
    for detection in detections:
        x1, y1, x2, y2 = map(int, detection.bbox)
        cv2.rectangle(rendered, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"License_Plate {detection.confidence:.2f}"
        cv2.putText(rendered, label, (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 255, 0), 2)
    return rendered


class AnnotatedFrameStore:
    def __init__(self, *, max_width: int = 1280, jpeg_quality: int = 80) -> None:
        self.max_width = max_width
        self.jpeg_quality = jpeg_quality
        self._lock = threading.Lock()
        self._latest: dict[str, AnnotatedFrame] = {}

    def encode_and_publish(
        self, *, camera_id: str, source_type: str, frame_seq: int,
        arrival_monotonic: float, image: np.ndarray, detections: tuple[Detection, ...],
        inference_latency_ms: float,
    ) -> bool:
        rendered = render_detections(image, detections)
        height, width = rendered.shape[:2]
        if self.max_width > 0 and width > self.max_width:
            scale = self.max_width / width
            rendered = cv2.resize(rendered, (self.max_width, max(1, round(height * scale))), interpolation=cv2.INTER_AREA)
        ok, encoded = cv2.imencode(".jpg", rendered, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
        if not ok:
            return False
        record = AnnotatedFrame(
            camera_id=camera_id, source_type=source_type, frame_seq=frame_seq,
            arrival_monotonic=arrival_monotonic, image_width=width, image_height=height,
            jpeg=encoded.tobytes(), detections=detections, inference_latency_ms=inference_latency_ms,
            updated_at=datetime.now(timezone.utc),
        )
        with self._lock:
            current = self._latest.get(camera_id)
            if current is not None and current.frame_seq >= frame_seq:
                return False
            self._latest[camera_id] = record
        return True

    def latest(self, camera_id: str) -> AnnotatedFrame | None:
        with self._lock:
            return self._latest.get(camera_id)

    def is_fresh(self, camera_id: str, max_age_seconds: float) -> bool:
        frame = self.latest(camera_id)
        return frame is not None and time.monotonic() - frame.arrival_monotonic <= max_age_seconds

    def __len__(self) -> int:
        with self._lock:
            return len(self._latest)

    def camera_ids(self) -> set[str]:
        with self._lock:
            return set(self._latest)
