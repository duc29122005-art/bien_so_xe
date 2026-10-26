from datetime import datetime, timezone
from pathlib import Path
import time

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.core.config import CameraConfig, Settings
from app.inference.annotated_store import AnnotatedFrameStore, render_detections
from app.inference.detector import Detection
from app.main import create_app


def test_renderer_copies_image_and_draws_bbox():
    source = np.zeros((80, 120, 3), np.uint8)
    rendered = render_detections(source, (Detection((10, 12, 70, 50), .9, 0),))
    assert not np.array_equal(rendered, source)
    assert not source.any()


def test_renderer_empty_detection_does_not_change_pixels():
    source = np.full((30, 40, 3), 17, np.uint8)
    assert np.array_equal(render_detections(source, ()), source)


def test_annotated_store_keeps_one_exact_latest_frame_per_camera():
    store = AnnotatedFrameStore(max_width=100)
    image = np.zeros((50, 100, 3), np.uint8)
    old_detection = (Detection((5, 5, 30, 20), .8, 0),)
    assert store.encode_and_publish(camera_id="a", source_type="rtsp", frame_seq=1,
                                    arrival_monotonic=time.monotonic(), image=image,
                                    detections=old_detection, inference_latency_ms=10)
    assert store.encode_and_publish(camera_id="a", source_type="rtsp", frame_seq=2,
                                    arrival_monotonic=time.monotonic(), image=image,
                                    detections=(), inference_latency_ms=11)
    assert not store.encode_and_publish(camera_id="a", source_type="rtsp", frame_seq=1,
                                        arrival_monotonic=time.monotonic(), image=image,
                                        detections=old_detection, inference_latency_ms=10)
    assert len(store) == 1
    assert store.latest("a").frame_seq == 2
    assert store.latest("a").detections == ()


def test_source_provenance():
    assert CameraConfig(id="a", name="a", nvr_id="n", rtsp_url="rtsp://host/stream").source_type == "rtsp"
    assert CameraConfig(id="b", name="b", nvr_id="n", rtsp_url="video.mp4").source_type == "video_file"
    assert CameraConfig(id="c", name="c", nvr_id="n", rtsp_url="still.jpg").source_type == "offline_image"
    assert CameraConfig(id="d", name="d", nvr_id="n", rtsp_url="mock://camera").source_type == "mock"


def test_viewer_snapshot_status_and_single_pipeline(tmp_path: Path):
    config = tmp_path / "cameras.yaml"
    config.write_text("nvrs:\n  n:\n    - {id: c1, name: C1, nvr_id: n, rtsp_url: 'rtsp://host/ch1'}\n", encoding="utf-8")
    app = create_app(Settings(camera_config=config, viewer_stale_seconds=30), start_streams=False)
    with TestClient(app) as client:
        service = app.state.alpr
        pipeline_id = id(service.inference)
        reader = service.streams.get("c1")
        reader.stats.online = True
        reader.stats.state = "online"
        image = np.zeros((50, 100, 3), np.uint8)
        service.inference.annotated_frames.encode_and_publish(
            camera_id="c1", source_type="rtsp", frame_seq=7,
            arrival_monotonic=time.monotonic(), image=image,
            detections=(Detection((10, 10, 50, 30), .75, 0),), inference_latency_ms=12,
        )
        assert client.get("/viewer").status_code == 200
        assert client.get("/viewer").status_code == 200
        assert id(service.inference) == pipeline_id
        status = client.get("/cameras").json()[0]
        assert status["source_type"] == "rtsp"
        assert status["annotated_frame_seq"] == 7
        assert status["detections"] == 1
        snapshot = client.get("/cameras/c1/snapshot")
        assert snapshot.status_code == 200
        assert snapshot.headers["x-frame-seq"] == "7"
        assert snapshot.headers["x-source-type"] == "rtsp"
        assert cv2.imdecode(np.frombuffer(snapshot.content, np.uint8), cv2.IMREAD_COLOR) is not None
        reader.stats.online = False
        reader.stats.state = "offline"
        assert client.get("/cameras/c1/snapshot").status_code == 503


def test_production_camera_config_resolves_to_rtsp():
    from app.core.config import load_cameras
    cameras = load_cameras(Path("config/cameras.yaml")).cameras
    assert len(cameras) == 6
    assert all(camera.source_type == "rtsp" for camera in cameras)
