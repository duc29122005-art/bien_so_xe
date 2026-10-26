"""Verify six real sources reach the shared detector and save cache evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import load_settings
from app.services.alpr_service import ALPRService


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("config/cameras.yaml"))
    parser.add_argument("--timeout", type=float, default=75)
    parser.add_argument("--output", type=Path, default=Path("data/debug/rtsp_viewer"))
    parser.add_argument("--require-rtsp", action="store_true")
    args = parser.parse_args()
    config = args.config if args.config.is_absolute() else PROJECT_ROOT / args.config
    output = args.output if args.output.is_absolute() else PROJECT_ROOT / args.output
    settings = load_settings(PROJECT_ROOT / "config/settings.yaml").model_copy(update={
        "camera_config": config,
        "detector_model_path": PROJECT_ROOT / "models/license-plate-finetune-v1m.pt",
    })
    service = ALPRService(settings)
    if args.require_rtsp and any(camera.source_type != "rtsp" for camera in service.camera_file.cameras):
        raise SystemExit("Refusing smoke test: every configured source must be RTSP")
    service.start()
    started = time.monotonic()
    try:
        deadline = started + args.timeout
        camera_ids = {camera.id for camera in service.camera_file.cameras if camera.enabled}
        while time.monotonic() < deadline:
            if camera_ids.issubset(service.inference.annotated_frames.camera_ids()):
                break
            time.sleep(.25)
        frames = service.inference.annotated_frames
        missing = sorted(camera_id for camera_id in camera_ids if frames.latest(camera_id) is None)
        if missing:
            print(f"result=FAILED missing={','.join(missing)} worker={service.inference.state}")
            return 1
        output.mkdir(parents=True, exist_ok=True)
        evidence = []
        for camera_id in sorted(camera_ids):
            frame = frames.latest(camera_id)
            filename = f"{camera_id}_frame_{frame.frame_seq}.jpg"
            (output / filename).write_bytes(frame.jpeg)
            evidence.append({
                "camera_id": camera_id, "source_type": frame.source_type, "frame_seq": frame.frame_seq,
                "width": frame.image_width, "height": frame.image_height,
                "detections": [{"bbox": detection.bbox, "confidence": detection.confidence,
                                "class_id": detection.class_id} for detection in frame.detections],
                "inference_latency_ms": frame.inference_latency_ms,
                "updated_at": frame.updated_at.isoformat(), "jpeg_file": filename,
                "jpeg_sha256": hashlib.sha256(frame.jpeg).hexdigest(),
            })
            print(f"camera_id={camera_id} source_type={frame.source_type} frame_seq={frame.frame_seq} detections={len(frame.detections)} latency_ms={frame.inference_latency_ms:.2f}")
        metrics = service.inference.snapshot_metrics()
        manifest = {
            "created_at": evidence[-1]["updated_at"], "device": service.inference.detector.device,
            "elapsed_seconds": time.monotonic() - started, "worker_metrics": metrics, "frames": evidence,
        }
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"result=OK cameras={len(evidence)} device={manifest['device']} total_ai_fps={metrics['total_inference_fps']:.3f} output={output}")
        return 0
    finally:
        service.stop()


if __name__ == "__main__":
    raise SystemExit(main())
