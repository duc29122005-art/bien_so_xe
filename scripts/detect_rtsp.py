"""Run shared YOLO inference against configured RTSP/video cameras."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import load_cameras, load_settings
from app.inference.detector import YOLODetector
from app.inference.scheduler import BatchScheduler
from app.inference.worker import SharedInferenceWorker
from app.streams.stream_manager import StreamManager

PROFILES = {
    "notebook": {"image_size": 1600, "confidence": 0.10, "iou": 0.40},
    "balanced": {"image_size": 1280, "confidence": 0.10, "iou": 0.40},
    "fast": {"image_size": 960, "confidence": 0.25, "iou": 0.40},
}


def project_path(path: Path) -> Path:
    if path.is_absolute() or path.exists():
        return path
    return PROJECT_ROOT / path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/cameras.yaml"))
    parser.add_argument("--model", type=Path, default=Path("models/license-plate-finetune-v1m.pt"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--profile", choices=PROFILES, default="balanced")
    parser.add_argument("--camera-count", type=int, default=6)
    parser.add_argument("--duration", type=float, default=30)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--target-fps", type=float, default=5)
    parser.add_argument("--startup-timeout", type=float, default=45)
    parser.add_argument("--metrics-interval", type=float, default=5)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--half", action="store_true")
    args = parser.parse_args()
    if args.camera_count < 1 or args.batch_size < 1 or args.target_fps <= 0 or args.duration <= 0:
        parser.error("camera-count, batch-size, target-fps and duration must be positive")

    settings = load_settings(PROJECT_ROOT / "config/settings.yaml")
    cameras = [camera for camera in load_cameras(project_path(args.config)).cameras if camera.enabled]
    cameras = [camera.model_copy(update={"target_fps": args.target_fps}) for camera in cameras[:args.camera_count]]
    if not cameras:
        raise SystemExit("No enabled cameras selected")
    profile = PROFILES[args.profile]
    streams = StreamManager(cameras, settings)
    scheduler = BatchScheduler(list(streams.readers.values()), args.batch_size, settings.max_frame_age_seconds)
    worker = SharedInferenceWorker(
        scheduler,
        lambda: YOLODetector(
            project_path(args.model), device=args.device,
            confidence=profile["confidence"], image_size=profile["image_size"], iou=profile["iou"],
            max_detections=settings.detector_max_detections,
            geometry_filter=settings.detector_geometry_filter,
            half=args.half,
        ),
        batch_timeout_ms=settings.batch_timeout_ms,
        annotation_fps=settings.viewer_fps,
        poll_interval_ms=settings.scheduler_poll_ms,
    )
    streams.start()
    worker.start()
    started = time.monotonic()
    gpu_samples = []
    try:
        worker.ready.wait(120)
        if worker.state == "failed":
            print(f"inference_state=failed error={worker.error}")
            return 2
        startup_deadline = time.monotonic() + args.startup_timeout
        while time.monotonic() < startup_deadline:
            if all(status["online"] and status["frames_received"] for status in streams.statuses()):
                break
            time.sleep(0.25)
        worker.reset_metrics()
        benchmark_started = time.monotonic()
        deadline = benchmark_started + args.duration
        while time.monotonic() < deadline:
            time.sleep(min(args.metrics_interval, max(0.01, deadline - time.monotonic())))
            metrics = worker.snapshot_metrics()
            try:
                sample = subprocess.run(
                    ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=3, check=True,
                ).stdout.strip().split(",")
                gpu_samples.append({"utilization_percent": float(sample[0]), "memory_used_mib": float(sample[1])})
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
            statuses = {status["camera_id"]: status for status in streams.statuses()}
            for camera_id, camera_metrics in metrics["cameras"].items():
                status = statuses[camera_id]
                print(
                    f"camera_id={camera_id} state={status['state']} received={status['frames_received']} "
                    f"submitted={camera_metrics['submitted']} processed={camera_metrics['processed']} "
                    f"dropped={status['dropped_frames']} stale={camera_metrics['stale_dropped']} "
                    f"ai_fps={camera_metrics['actual_ai_fps']:.3f}"
                )
            print(
                f"worker={metrics['state']} total_ai_fps={metrics['total_inference_fps']:.3f} "
                f"batch_size={metrics['last_batch_size']} latency_ms={metrics['last_inference_latency_ms']:.2f} "
                f"latency_avg_ms={metrics['average_inference_latency_ms']:.2f} "
                f"latency_p95_ms={metrics['p95_inference_latency_ms']:.2f} "
                f"errors={metrics['inference_errors']}"
            )
        final = worker.snapshot_metrics()
        final_statuses = streams.statuses()
        online = sum(status["online"] for status in final_statuses)
        if args.output_json:
            import psutil
            output = project_path(args.output_json)
            output.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "source_type": "rtsp" if all(camera.source_type == "rtsp" for camera in cameras) else "mixed",
                "profile": args.profile, "image_size": profile["image_size"],
                "confidence": profile["confidence"], "batch_size_configured": args.batch_size,
                "camera_count": len(cameras), "target_fps": args.target_fps,
                "device": worker.detector.device, "duration_seconds": args.duration,
                "half": args.half,
                "metrics": final, "camera_statuses": final_statuses,
                "gpu": {
                    "samples": gpu_samples,
                    "average_utilization_percent": sum(x["utilization_percent"] for x in gpu_samples) / len(gpu_samples) if gpu_samples else None,
                    "peak_memory_used_mib": max((x["memory_used_mib"] for x in gpu_samples), default=None),
                },
                "system_cpu_percent_at_end": psutil.cpu_percent(interval=0.2),
            }
            output.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        print(
            f"result=OK cameras={len(cameras)} online={online} profile={args.profile} device={worker.detector.device} "
            f"wall_seconds={time.monotonic() - started:.2f} total_ai_fps={final['total_inference_fps']:.3f} "
            f"latency_avg_ms={final['average_inference_latency_ms']:.2f} "
            f"latency_p95_ms={final['p95_inference_latency_ms']:.2f} errors={final['inference_errors']}"
        )
        return 0
    finally:
        worker.stop()
        streams.stop()


if __name__ == "__main__":
    raise SystemExit(main())
