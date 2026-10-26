"""Validated, atomic JSON storage for manual license-plate labels."""
from __future__ import annotations

import json
import math
import os
import shutil
from pathlib import Path
import threading
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class AnnotationUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    status: Literal["unlabeled", "no_plate", "labeled"]
    scene_tags: list[str] = Field(default_factory=list)
    plate_boxes: list[tuple[float, float, float, float]] = Field(default_factory=list)

    @model_validator(mode="after")
    def status_matches_boxes(self):
        if self.status in {"unlabeled", "no_plate"} and self.plate_boxes:
            raise ValueError(f"{self.status} must not contain plate boxes")
        if self.status == "labeled" and not self.plate_boxes:
            raise ValueError("labeled status requires at least one plate box")
        return self


class AnnotationStore:
    def __init__(self, dataset_dir: Path, *, manifest: Path | None = None, ground_truth: Path | None = None):
        self.dataset_dir = dataset_dir.resolve()
        self.ground_truth_path = ground_truth or self.dataset_dir / "ground_truth.json"
        self.manifest_path = manifest or self.dataset_dir / "manifest.json"
        self._lock = threading.RLock()
        self._manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self._predictions = {(row["raw_image"], row["profile"]["image_size"], row["profile"]["confidence"]): row
                             for row in self._manifest}
        dimensions = {row["raw_image"]: (row["image_width"], row["image_height"]) for row in self._manifest}
        mapping = {}
        for row in self._manifest:
            identity = (row["camera_id"], row.get("frame_seq"), row["image_width"], row["image_height"])
            if row["raw_image"] in mapping and mapping[row["raw_image"]] != identity:
                raise ValueError("Inconsistent camera/frame mapping in manifest")
            mapping[row["raw_image"]] = identity
        raw = json.loads(self.ground_truth_path.read_text(encoding="utf-8"))
        self.instructions = raw.get("instructions", "")
        self._frames = []
        for frame in raw["frames"]:
            item = dict(frame)
            if "status" not in item:
                item["status"] = "labeled" if item.get("reviewed") and item.get("plate_boxes") else (
                    "no_plate" if item.get("reviewed") else "unlabeled"
                )
            item.pop("reviewed", None)
            item.setdefault("scene_tags", [])
            item.setdefault("plate_boxes", [])
            identity = mapping.get(item["raw_image"])
            if identity is None or item["camera_id"] != identity[0] or (
                identity[1] is not None and item["frame_seq"] != identity[1]
            ):
                raise ValueError("Ground truth camera/frame mapping differs from manifest")
            AnnotationUpdate(**{key: item[key] for key in ("status", "scene_tags", "plate_boxes")})
            item["image_width"], item["image_height"] = dimensions[item["raw_image"]]
            self._validate_boxes(item["plate_boxes"], item["image_width"], item["image_height"])
            self._frames.append(item)
        self._by_name = {frame["raw_image"]: frame for frame in self._frames}
        if len(self._by_name) != len(self._frames) or set(self._by_name) != set(mapping):
            raise ValueError("Ground truth must contain every manifest frame exactly once")

    @staticmethod
    def _validate_boxes(boxes, width, height):
        for box in boxes:
            x1, y1, x2, y2 = box
            if (not all(math.isfinite(value) for value in box) or x1 < 0 or y1 < 0
                    or x2 > width or y2 > height or x2 - x1 < 2 or y2 - y1 < 2):
                raise ValueError(f"Invalid bounding box for {width}x{height}: {box}")

    def list_frames(self, camera_id: str | None = None) -> list[dict]:
        with self._lock:
            return [dict(frame) for frame in self._frames if camera_id is None or frame["camera_id"] == camera_id]

    def get(self, raw_image: str) -> dict:
        with self._lock:
            if raw_image not in self._by_name:
                raise KeyError(raw_image)
            return dict(self._by_name[raw_image])

    def image_path(self, raw_image: str) -> Path:
        if Path(raw_image).name != raw_image or raw_image not in self._by_name:
            raise KeyError(raw_image)
        path = (self.dataset_dir / raw_image).resolve()
        if path.parent != self.dataset_dir or not path.is_file():
            raise KeyError(raw_image)
        return path

    def predictions(self, raw_image: str, image_size: int, confidence: float) -> list[dict]:
        row = self._predictions.get((raw_image, image_size, confidence))
        return [] if row is None else list(row["detections"])

    def save(self, raw_image: str, update: AnnotationUpdate) -> dict:
        with self._lock:
            frame = self._by_name.get(raw_image)
            if frame is None:
                raise KeyError(raw_image)
            width, height = frame["image_width"], frame["image_height"]
            self._validate_boxes(update.plate_boxes, width, height)
            previous = dict(frame)
            frame.update(update.model_dump())
            try:
                self._write_atomic()
            except OSError:
                frame.clear()
                frame.update(previous)
                raise
            return dict(frame)

    def progress(self) -> dict:
        with self._lock:
            cameras: dict[str, dict[str, int]] = {}
            for frame in self._frames:
                stats = cameras.setdefault(frame["camera_id"], {"total": 0, "completed": 0, "unlabeled": 0,
                                                                 "no_plate": 0, "labeled": 0})
                stats["total"] += 1
                stats[frame["status"]] += 1
                stats["completed"] += frame["status"] != "unlabeled"
            total = sum(item["total"] for item in cameras.values())
            completed = sum(item["completed"] for item in cameras.values())
            return {"total": total, "completed": completed, "remaining": total - completed, "cameras": cameras}

    def _write_atomic(self) -> None:
        payload = {"instructions": self.instructions, "frames": [
            {key: frame[key] for key in ("raw_image", "camera_id", "frame_seq", "status", "scene_tags", "plate_boxes")}
            for frame in self._frames
        ]}
        temporary = self.ground_truth_path.with_suffix(".json.tmp")
        # ponytail: one local worker; use file locking before supporting multiple writers.
        try:
            with temporary.open("w", encoding="utf-8") as stream:
                json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.flush()
                os.fsync(stream.fileno())
            backup = self.ground_truth_path.with_suffix(".json.bak")
            backup_tmp = backup.with_suffix(".bak.tmp")
            shutil.copyfile(self.ground_truth_path, backup_tmp)
            os.replace(backup_tmp, backup)
            os.replace(temporary, self.ground_truth_path)
        finally:
            temporary.unlink(missing_ok=True)
