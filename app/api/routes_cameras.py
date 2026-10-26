import asyncio
from fastapi import APIRouter, Depends, HTTPException, Response
from fastapi.responses import StreamingResponse

from app.api.dependencies import get_service
from app.schemas.camera import CameraStatus
from app.services.alpr_service import ALPRService

router = APIRouter(prefix="/cameras", tags=["cameras"])


@router.get("", response_model=list[CameraStatus])
def cameras(service: ALPRService = Depends(get_service)):
    return service.camera_statuses()


@router.get("/{camera_id}", response_model=CameraStatus)
def camera(camera_id: str, service: ALPRService = Depends(get_service)):
    reader = service.streams.get(camera_id)
    if reader is None:
        raise HTTPException(404, "Camera not found")
    return next(status for status in service.camera_statuses() if status["camera_id"] == camera_id)


@router.get("/{camera_id}/snapshot")
def snapshot(camera_id: str, service: ALPRService = Depends(get_service)):
    reader = service.streams.get(camera_id)
    if reader is None:
        raise HTTPException(404, "Camera not found")
    frame = service.inference.annotated_frames.latest(camera_id)
    if not reader.stats.online or frame is None:
        raise HTTPException(503, "No online annotated frame available")
    if not service.inference.annotated_frames.is_fresh(camera_id, service.settings.viewer_stale_seconds):
        raise HTTPException(503, "Annotated frame is stale")
    return Response(
        frame.jpeg, media_type="image/jpeg",
        headers={"Cache-Control": "no-store", "X-Camera-ID": camera_id,
                 "X-Frame-Seq": str(frame.frame_seq), "X-Source-Type": frame.source_type},
    )


@router.get("/{camera_id}/stream")
async def stream(camera_id: str, service: ALPRService = Depends(get_service)):
    reader = service.streams.get(camera_id)
    if reader is None:
        raise HTTPException(404, "Camera not found")

    async def generate():
        last_seq = -1
        delay = 1 / service.settings.viewer_fps
        while True:
            frame = service.inference.annotated_frames.latest(camera_id)
            if reader.stats.online and frame is not None and frame.frame_seq > last_seq:
                if service.inference.annotated_frames.is_fresh(camera_id, service.settings.viewer_stale_seconds):
                    last_seq = frame.frame_seq
                    yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " +
                           str(len(frame.jpeg)).encode() + b"\r\n\r\n" + frame.jpeg + b"\r\n")
            await asyncio.sleep(delay)

    return StreamingResponse(generate(), media_type="multipart/x-mixed-replace; boundary=frame")

