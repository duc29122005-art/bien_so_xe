"""Ultralytics YOLO adapter for batched license-plate detection."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np


@dataclass(frozen=True, slots=True)
class Detection:
    bbox: tuple[float, float, float, float]
    confidence: float
    class_id: int


def clip_bbox(bbox: Sequence[float], image_width: int, image_height: int) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = (float(value) for value in bbox)
    return (
        max(0.0, min(x1, float(image_width))),
        max(0.0, min(y1, float(image_height))),
        max(0.0, min(x2, float(image_width))),
        max(0.0, min(y2, float(image_height))),
    )


def valid_geometry(detection: Detection, image_width: int, image_height: int) -> bool:
    """Notebook-compatible weak filter supporting one-line and two-line plates."""
    x1, y1, x2, y2 = detection.bbox
    width, height = x2 - x1, y2 - y1
    if width <= 5 or height <= 5:
        return False
    ratio = width / height
    return 0.45 <= ratio <= 8.0 and width / image_width >= 0.005 and height / image_height >= 0.005


def _tolist(value: Any) -> list:
    if hasattr(value, "cpu"):
        value = value.cpu()
    return value.tolist()


class YOLODetector:
    """Loads one YOLO instance and preserves input/output batch ordering."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        device: str = "auto",
        confidence: float = 0.25,
        image_size: int = 960,
        iou: float = 0.40,
        max_detections: int = 100,
        geometry_filter: bool = True,
        half: bool = False,
        model_factory: Callable[[str], Any] | None = None,
    ) -> None:
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"YOLO checkpoint not found: {path}")
        if model_factory is None:
            from ultralytics import YOLO
            model_factory = YOLO
        self.model = model_factory(str(path))
        self.model_path = path
        self.device = self._resolve_device(device)
        self.confidence = confidence
        self.image_size = image_size
        self.iou = iou
        self.max_detections = max_detections
        self.geometry_filter = geometry_filter
        self.half = half
        self.names = dict(self.model.names)

    @staticmethod
    def _resolve_device(device: str) -> str:
        import torch
        if device != "auto":
            normalized = device.lower().strip()
            requests_cuda = normalized.startswith("cuda") or normalized.isdigit()
            if requests_cuda and not torch.cuda.is_available():
                raise RuntimeError(f"CUDA device '{device}' requested but CUDA is unavailable")
            return device
        return "0" if torch.cuda.is_available() else "cpu"

    def synchronize(self) -> None:
        """Synchronize CUDA so caller-side latency includes completed GPU work."""
        normalized = self.device.lower().strip()
        if normalized.startswith("cuda") or normalized.isdigit():
            import torch
            torch.cuda.synchronize()

    def predict(self, images: Sequence[np.ndarray]) -> list[list[Detection]]:
        if not images:
            return []
        if any(not isinstance(image, np.ndarray) or image.ndim < 2 or image.size == 0 for image in images):
            raise ValueError("Every detector input must be a non-empty NumPy image")
        try:
            predict_args = dict(
                source=list(images), conf=self.confidence, imgsz=self.image_size,
                iou=self.iou, device=self.device, max_det=self.max_detections, verbose=False,
            )
            if self.half:
                predict_args["half"] = True
            results = self.model.predict(**predict_args)
        except Exception as exc:
            raise RuntimeError(f"YOLO batch inference failed: {type(exc).__name__}") from exc
        if len(results) != len(images):
            raise RuntimeError(f"YOLO returned {len(results)} results for {len(images)} images")
        return [self._parse_result(result, image) for result, image in zip(results, images)]

    def _parse_result(self, result: Any, image: np.ndarray) -> list[Detection]:
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []
        height, width = image.shape[:2]
        detections = []
        for bbox, confidence, class_id in zip(_tolist(boxes.xyxy), _tolist(boxes.conf), _tolist(boxes.cls)):
            clipped = clip_bbox(bbox, width, height)
            detection = Detection(clipped, float(confidence), int(class_id))
            if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
                continue
            if self.geometry_filter and not valid_geometry(detection, width, height):
                continue
            detections.append(detection)
        return detections
