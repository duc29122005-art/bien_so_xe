"""Capture real RTSP frames once, then compare detector profiles on identical pixels."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.config import load_cameras, load_settings
from app.inference.annotated_store import render_detections
from app.inference.detector import YOLODetector
from app.streams.stream_manager import StreamManager


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--interval", type=float, default=2)
    parser.add_argument("--timeout", type=float, default=50)
    parser.add_argument("--output", type=Path, default=Path("data/debug/gpu_quality"))
    parser.add_argument("--device", default="0")
    parser.add_argument("--profile-set", choices=("all", "acceptance"), default="all")
    args = parser.parse_args()
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.mkdir(parents=True, exist_ok=True)
    model_path = ROOT / "models/license-plate-finetune-v1m.pt"
    model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
    settings = load_settings(ROOT / "config/settings.yaml")
    cameras = [c for c in load_cameras(ROOT / "config/cameras.yaml").cameras if c.enabled]
    if not cameras or any(c.source_type != "rtsp" for c in cameras):
        raise SystemExit("Quality comparison requires configured RTSP sources")
    streams = StreamManager(cameras, settings)
    frames = []
    streams.start()
    try:
        deadline = time.monotonic() + args.timeout
        while time.monotonic() < deadline:
            if all(reader.buffer.latest() is not None for reader in streams.readers.values()):
                break
            time.sleep(.25)
        for round_index in range(args.rounds):
            if round_index:
                time.sleep(args.interval)
            for camera in cameras:
                frame = streams.readers[camera.id].buffer.latest()
                if frame is not None:
                    image = frame.image.copy()
                    height, width = image.shape[:2]
                    raw_name = f"{camera.id}_r{round_index + 1}_f{frame.frame_id}_raw.jpg"
                    if not cv2.imwrite(str(output / raw_name), image):
                        raise RuntimeError(f"Failed to save {raw_name}")
                    frames.append((camera.id, round_index + 1, frame.frame_id, frame.timestamp, raw_name, width, height))
    finally:
        streams.stop()
    if len(frames) != len(cameras) * args.rounds:
        raise SystemExit(f"Only captured {len(frames)}/{len(cameras) * args.rounds} RTSP frames")

    profiles = ((960, .25), (1280, .10), (1600, .10)) if args.profile_set == "acceptance" else (
        (960, .10), (960, .25), (1280, .10), (1280, .25), (1600, .10), (1600, .25)
    )
    manifest = []
    for image_size, confidence in profiles:
        detector = YOLODetector(model_path, device=args.device, confidence=confidence, image_size=image_size)
        detector.synchronize()
        started = time.perf_counter()
        profile_outputs = []
        for offset in range(0, len(frames), 4):
            images = [cv2.imread(str(output / item[4])) for item in frames[offset:offset + 4]]
            profile_outputs.extend(detector.predict(images))
        detector.synchronize()
        latency_ms = (time.perf_counter() - started) * 1000
        for (camera_id, round_index, frame_seq, timestamp, raw_name, width, height), detections in zip(frames, profile_outputs):
            image = cv2.imread(str(output / raw_name))
            annotated_name = f"{camera_id}_r{round_index}_f{frame_seq}_{image_size}_c{confidence:.2f}.jpg"
            cv2.imwrite(str(output / annotated_name), render_detections(image, tuple(detections)))
            manifest.append({
                "camera_id": camera_id, "frame_seq": frame_seq, "source_type": "rtsp",
                "image_width": width, "image_height": height,
                "capture_timestamp": timestamp.isoformat(), "evaluated_at": datetime.now(timezone.utc).isoformat(),
                "profile": {"image_size": image_size, "confidence": confidence, "iou": .40},
                "model_sha256": model_hash, "device": detector.device,
                "profile_total_latency_ms": latency_ms,
                "profile_average_latency_ms": latency_ms / len(frames),
                "raw_image": raw_name, "annotated_image": annotated_name,
                "detections": [{"bbox": d.bbox, "confidence": d.confidence, "class_id": d.class_id} for d in detections],
                "manual_label_status": "unreviewed",
            })
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"result=OK source_type=rtsp frames={len(frames)} evaluations={len(manifest)} output={output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
