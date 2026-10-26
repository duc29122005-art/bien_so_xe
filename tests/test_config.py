from pathlib import Path
import pytest

from app.core.config import load_cameras


def test_load_and_unique_ids(tmp_path: Path):
    path = tmp_path / "cameras.yaml"
    path.write_text("nvrs:\n  n1:\n    - {id: c1, name: C1, nvr_id: n1, rtsp_url: video.mp4}\n", encoding="utf-8")
    assert load_cameras(path).cameras[0].id == "c1"
    path.write_text("nvrs:\n  n1:\n    - {id: c1, name: A, nvr_id: n1, rtsp_url: a}\n    - {id: c1, name: B, nvr_id: n1, rtsp_url: b}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unique"):
        load_cameras(path)

