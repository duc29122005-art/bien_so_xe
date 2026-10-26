"""Run one real checkpoint inference and save a debug image."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import load_cameras, load_settings
from app.inference.detector import YOLODetector
from app.streams.stream_manager import StreamManager


def main() -> int:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="Offline image path")
    source.add_argument("--camera-id", help="Capture one frame from configured RTSP camera")
    parser.add_argument("--config", type=Path, default=Path("config/cameras.yaml"))
    parser.add_argument("--capture-timeout", type=float, default=45)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "data/debug/yolo_detection.jpg")
    parser.add_argument("--confidence", type=float)
    parser.add_argument("--image-size", type=int)
    args = parser.parse_args()
    settings = load_settings(PROJECT_ROOT / "config/settings.yaml")
    if args.input is not None:
        input_path = args.input if args.input.is_absolute() else PROJECT_ROOT / args.input
        image = cv2.imread(str(input_path))
        source_label = f"offline:{input_path.name}"
        if image is None:
            raise SystemExit(f"Cannot read input image: {input_path}")
    else:
        config_path = args.config if args.config.is_absolute() else PROJECT_ROOT / args.config
        cameras = {camera.id: camera for camera in load_cameras(config_path).cameras}
        camera = cameras.get(args.camera_id)
        if camera is None:
            raise SystemExit(f"Unknown camera_id: {args.camera_id}")
        manager = StreamManager([camera], settings)
        manager.start()
        try:
            deadline = time.monotonic() + args.capture_timeout
            frame = None
            while time.monotonic() < deadline:
                frame = manager.get(camera.id).buffer.latest()
                if frame is not None:
                    break
                time.sleep(0.05)
            if frame is None:
                raise SystemExit(f"No frame received from camera_id={camera.id}")
            image = frame.image.copy()
            source_label = f"rtsp:{camera.id}:frame_seq={frame.frame_id}"
        finally:
            manager.stop()
    detector = YOLODetector(
        PROJECT_ROOT / settings.detector_model_path,
        device=settings.detector_device,
        confidence=settings.detector_confidence if args.confidence is None else args.confidence,
        image_size=settings.detector_image_size if args.image_size is None else args.image_size,
        iou=settings.detector_iou,
        max_detections=settings.detector_max_detections,
        geometry_filter=settings.detector_geometry_filter,
    )
    detections = detector.predict([image])[0]
    debug = image.copy()
    for detection in detections:
        x1, y1, x2, y2 = map(int, detection.bbox)
        cv2.rectangle(debug, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(debug, f"plate {detection.confidence:.2f}", (x1, max(20, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 0), 2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), debug):
        raise SystemExit(f"Cannot write output image: {args.output}")
    print(f"source={source_label} device={detector.device} detections={len(detections)} output={args.output}")
    for index, detection in enumerate(detections, 1):
        print(f"detection={index} bbox={tuple(round(x, 1) for x in detection.bbox)} confidence={detection.confidence:.4f} class_id={detection.class_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
