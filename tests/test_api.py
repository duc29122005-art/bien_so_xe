from pathlib import Path
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app


def test_health_and_camera_status(tmp_path: Path):
    config = tmp_path / "cameras.yaml"
    config.write_text("nvrs:\n  n1:\n    - {id: c1, name: Cam, nvr_id: n1, rtsp_url: missing.mp4}\n", encoding="utf-8")
    app = create_app(Settings(camera_config=config), start_streams=False)
    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok"}
        result = client.get("/cameras")
        assert result.status_code == 200
        assert result.json()[0]["camera_id"] == "c1"
        assert client.get("/cameras/nope").status_code == 404

