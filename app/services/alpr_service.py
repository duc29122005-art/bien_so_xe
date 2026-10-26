"""Application-owned services. Phase 1-2 runs capture only."""
from app.core.config import Settings, load_cameras
from app.streams.stream_manager import StreamManager
from app.inference.scheduler import BatchScheduler
from app.inference.detector import YOLODetector
from app.inference.worker import SharedInferenceWorker
from app.inference.annotated_store import AnnotatedFrameStore


class ALPRService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.camera_file = load_cameras(settings.camera_config)
        self.streams = StreamManager(self.camera_file.cameras, settings)
        self.scheduler = BatchScheduler(
            list(self.streams.readers.values()), settings.max_batch_size, settings.max_frame_age_seconds
        )
        self.inference = SharedInferenceWorker(
            self.scheduler,
            lambda: YOLODetector(
                settings.detector_model_path,
                device=settings.detector_device,
                confidence=settings.detector_confidence,
                image_size=settings.detector_image_size,
                iou=settings.detector_iou,
                max_detections=settings.detector_max_detections,
                geometry_filter=settings.detector_geometry_filter,
                half=settings.detector_half,
            ),
            batch_timeout_ms=settings.batch_timeout_ms,
            annotated_store=AnnotatedFrameStore(
                max_width=settings.viewer_max_width, jpeg_quality=settings.viewer_jpeg_quality
            ),
            annotation_fps=settings.viewer_fps,
            poll_interval_ms=settings.scheduler_poll_ms,
        )

    def camera_statuses(self) -> list[dict]:
        inference_metrics = self.inference.snapshot_metrics()["cameras"]
        statuses = []
        for status in self.streams.statuses():
            camera_id = status["camera_id"]
            annotated = self.inference.annotated_frames.latest(camera_id)
            metric = inference_metrics[camera_id]
            status.update({
                "ai_fps": metric["actual_ai_fps"],
                "detections": len(annotated.detections) if annotated else 0,
                "annotated_frame_seq": annotated.frame_seq if annotated else None,
                "annotated_at": annotated.updated_at.isoformat() if annotated else None,
                "inference_latency_ms": annotated.inference_latency_ms if annotated else None,
                "annotated_fresh": bool(status["online"] and self.inference.annotated_frames.is_fresh(
                    camera_id, self.settings.viewer_stale_seconds
                )),
            })
            statuses.append(status)
        return statuses

    def start(self) -> None:
        self.streams.start()
        self.inference.start()

    def stop(self) -> None:
        self.inference.stop()
        self.streams.stop()

