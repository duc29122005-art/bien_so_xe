"""Measure the actual configured service after all six RTSP sources are ready."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi import FastAPI
from fastapi.testclient import TestClient
from app.api.routes_cameras import router as cameras_router
from app.api.routes_metrics import router as metrics_router
from app.api.routes_viewer import router as viewer_router
from app.core.config import load_settings
from app.services.alpr_service import ALPRService


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=300)
    parser.add_argument("--output", type=Path, default=Path("data/benchmarks/s02_final_stability300.json"))
    args = parser.parse_args()
    if args.duration <= 0:
        parser.error("duration must be positive")
    settings = load_settings()
    service = ALPRService(settings)
    samples = []
    payload = {"duration_seconds_requested": args.duration,
               "settings": {k: getattr(settings, k) for k in (
                   "max_batch_size", "detector_device", "detector_image_size", "detector_confidence",
                   "detector_iou", "detector_half", "viewer_fps", "frame_buffer_size", "scheduler_poll_ms")},
               "target_fps": {c.id: c.target_fps for c in service.camera_file.cameras},
               "model_sha256": hashlib.sha256(settings.detector_model_path.read_bytes()).hexdigest()}
    service.start()
    try:
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            statuses = service.camera_statuses()
            if len(statuses) == 6 and all(s["online"] and s["annotated_fresh"] for s in statuses):
                break
            if service.inference.state == "failed":
                raise RuntimeError("Detector startup failed")
            time.sleep(.25)
        else:
            raise RuntimeError("Six fresh RTSP sources did not become ready within 90 seconds")
        reconnects_before = {s["camera_id"]: s["reconnect_count"] for s in statuses}
        service.inference.reset_metrics()
        started = time.monotonic()
        deadline = started + args.duration
        while time.monotonic() < deadline:
            time.sleep(min(10, max(0, deadline - time.monotonic())))
            statuses = service.camera_statuses()
            sample = {"elapsed_seconds": time.monotonic() - started,
                      "all_online_fresh": all(s["online"] and s["annotated_fresh"] for s in statuses),
                      "max_buffer_length": max(len(r.buffer) for r in service.streams.readers.values()),
                      "reconnect_delta": sum(s["reconnect_count"] - reconnects_before[s["camera_id"]] for s in statuses)}
            samples.append(sample)
            print(json.dumps(sample), flush=True)
        metrics = service.inference.snapshot_metrics()
        minimum = min(c["actual_ai_fps"] for c in metrics["cameras"].values())
        app = FastAPI()
        app.state.alpr = service
        for router in (cameras_router, metrics_router, viewer_router):
            app.include_router(router)
        with TestClient(app) as client:
            http = {p: client.get(p).status_code for p in ("/viewer", "/metrics", "/cameras")}
            http.update({f"/cameras/{s['camera_id']}/snapshot": client.get(
                f"/cameras/{s['camera_id']}/snapshot").status_code for s in statuses})
        payload.update({"measurement_seconds": samples[-1]["elapsed_seconds"], "samples": samples,
                        "metrics": metrics, "minimum_camera_fps": minimum, "http": http,
                        "strict_performance_pass": minimum >= 5,
                        "stability_pass": metrics["inference_errors"] == 0 and all(
                            s["all_online_fresh"] and s["max_buffer_length"] <= settings.frame_buffer_size
                            and s["reconnect_delta"] == 0 for s in samples)})
    except Exception as exc:
        payload["failure_type"] = type(exc).__name__
        payload["samples"] = samples
    finally:
        service.stop()
        payload["shutdown_pass"] = service.inference.state == "stopped" and all(
            not r._thread or not r._thread.is_alive() for r in service.streams.readers.values())
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    passed = (payload.get("strict_performance_pass", False) and payload.get("stability_pass", False)
              and payload["shutdown_pass"] and all(code == 200 for code in payload.get("http", {}).values()))
    print(f"acceptance_pass={passed} output={args.output}", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
