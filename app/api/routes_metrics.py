from fastapi import APIRouter, Depends, Response

from app.api.dependencies import get_service
from app.services.alpr_service import ALPRService

router = APIRouter()


@router.get("/metrics")
def metrics(service: ALPRService = Depends(get_service)):
    lines = []
    for status in service.camera_statuses():
        labels = f'camera_id="{status["camera_id"]}"'
        lines.extend([
            f'alpr_camera_online{{{labels}}} {int(status["online"])}',
            f'alpr_frames_received_total{{{labels}}} {status["frames_received"]}',
            f'alpr_frames_dropped_total{{{labels}}} {status["dropped_frames"]}',
            f'alpr_rtsp_reconnects_total{{{labels}}} {status["reconnect_count"]}',
            f'alpr_ai_fps{{{labels}}} {status["ai_fps"]}',
            f'alpr_detections_latest{{{labels}}} {status["detections"]}',
            f'alpr_annotated_fresh{{{labels}}} {int(status["annotated_fresh"])}',
        ])
    worker = service.inference.snapshot_metrics()
    lines.extend([
        f'alpr_inference_fps {worker["total_inference_fps"]}',
        f'alpr_inference_latency_ms {worker["last_inference_latency_ms"]}',
        f'alpr_inference_errors_total {worker["inference_errors"]}',
    ])
    return Response("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")

