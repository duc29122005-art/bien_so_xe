from pydantic import BaseModel


class CameraStatus(BaseModel):
    camera_id: str
    name: str
    nvr_id: str
    source_type: str
    enabled: bool
    online: bool
    state: str
    frames_received: int
    received_fps: float
    dropped_frames: int
    reconnect_count: int
    last_frame_at: float | None = None
    last_error: str | None = None
    ai_fps: float = 0
    detections: int = 0
    annotated_frame_seq: int | None = None
    annotated_at: str | None = None
    inference_latency_ms: float | None = None
    annotated_fresh: bool = False

