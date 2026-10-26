import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.annotation.main import create_annotation_app
from app.annotation.store import AnnotationStore, AnnotationUpdate
from scripts.evaluate_detection_quality import compare_profiles, evaluate, iou


def dataset(tmp_path: Path) -> Path:
    frames = [
        {"raw_image": "a.jpg", "camera_id": "camera_01", "frame_seq": 1,
         "status": "unlabeled", "scene_tags": [], "plate_boxes": []},
        {"raw_image": "b.jpg", "camera_id": "camera_02", "frame_seq": 2,
         "status": "unlabeled", "scene_tags": [], "plate_boxes": []},
    ]
    (tmp_path / "ground_truth.json").write_text(json.dumps({"frames": frames}), encoding="utf-8")
    manifest = []
    for name, camera in (("a.jpg", "camera_01"), ("b.jpg", "camera_02")):
        (tmp_path / name).write_bytes(b"jpeg")
        for size, confidence in ((960, .25), (1280, .10), (1600, .10)):
            manifest.append({"raw_image": name, "camera_id": camera, "image_width": 100,
                             "image_height": 80, "profile": {"image_size": size, "confidence": confidence},
                             "detections": [{"bbox": [10, 10, 30, 30], "confidence": .9}] if name == "a.jpg" else []})
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return tmp_path


def test_annotation_parse_multiple_boxes_save_reload_and_progress(tmp_path):
    path = dataset(tmp_path)
    store = AnnotationStore(path)
    update = AnnotationUpdate(status="labeled", plate_boxes=[(1, 2, 20, 22), (30, 31, 60, 61)])
    store.save("a.jpg", update)
    store.save("b.jpg", AnnotationUpdate(status="no_plate"))
    reloaded = AnnotationStore(path)
    assert len(reloaded.get("a.jpg")["plate_boxes"]) == 2
    assert reloaded.get("b.jpg")["status"] == "no_plate"
    assert reloaded.progress()["completed"] == 2


def test_annotation_status_and_bbox_validation(tmp_path):
    store = AnnotationStore(dataset(tmp_path))
    with pytest.raises(ValueError):
        AnnotationUpdate(status="no_plate", plate_boxes=[(1, 1, 2, 2)])
    with pytest.raises(ValueError, match="Invalid bounding box"):
        store.save("a.jpg", AnnotationUpdate(status="labeled", plate_boxes=[(-1, 0, 20, 20)]))
    with pytest.raises(ValueError):
        AnnotationUpdate(status="labeled", plate_boxes=[])


def test_annotation_api_save_progress_and_prediction(tmp_path):
    client = TestClient(create_annotation_app(dataset(tmp_path)))
    assert client.get("/").status_code == 200
    assert len(client.get("/api/frames?camera_id=camera_01").json()) == 1
    response = client.put("/api/annotations/a.jpg", json={"status": "labeled", "scene_tags": ["small_plate"],
                                                          "plate_boxes": [[10, 10, 30, 30]]})
    assert response.status_code == 200
    assert client.get("/api/progress").json()["completed"] == 1
    assert len(client.get("/api/predictions/a.jpg?image_size=960&confidence=.25").json()) == 1


def test_iou_matching_unlabeled_exclusion_and_three_profiles():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1
    truth = [
        {"raw_image": "a.jpg", "camera_id": "camera_01", "status": "labeled", "plate_boxes": [[10, 10, 30, 30]]},
        {"raw_image": "b.jpg", "camera_id": "camera_02", "status": "unlabeled", "plate_boxes": []},
        {"raw_image": "c.jpg", "camera_id": "camera_03", "status": "no_plate", "plate_boxes": []},
    ]
    manifest = []
    for size, confidence in ((960, .25), (1280, .10), (1600, .10)):
        manifest += [
            {"raw_image": "a.jpg", "camera_id": "camera_01", "profile": {"image_size": size, "confidence": confidence},
             "detections": [{"bbox": [10, 10, 30, 30]}]},
            {"raw_image": "b.jpg", "camera_id": "camera_02", "profile": {"image_size": size, "confidence": confidence},
             "detections": [{"bbox": [0, 0, 5, 5]}]},
            {"raw_image": "c.jpg", "camera_id": "camera_03", "profile": {"image_size": size, "confidence": confidence},
             "detections": [{"bbox": [40, 40, 60, 60]}]},
        ]
    result = evaluate(manifest, truth, 960, .25)
    assert (result["tp"], result["fp"], result["fn"]) == (1, 1, 0)
    assert result["evaluated_frames"] == 2 and result["unlabeled_frames"] == 1
    assert result["precision"] == .5 and result["recall"] == 1
    assert result["cameras"]["camera_01"]["f1"] == 1
    assert result["cameras"]["camera_03"]["fp"] == 1
    assert result["cameras"]["camera_03"]["precision"] == 0
    duplicate = dict(manifest[0], detections=[{"bbox": [10, 10, 30, 30]}] * 2)
    matched = evaluate([duplicate], truth, 960, .25)
    assert (matched["tp"], matched["fp"], matched["fn"]) == (1, 1, 0)
    missed = evaluate([dict(duplicate, detections=[])], truth, 960, .25)
    assert (missed["tp"], missed["fp"], missed["fn"]) == (0, 0, 1)
    assert len(compare_profiles(manifest, truth)) == 3


def test_backup_and_failed_save_preserve_labels(tmp_path, monkeypatch):
    store = AnnotationStore(dataset(tmp_path))
    original = store.ground_truth_path.read_bytes()
    store.save("a.jpg", AnnotationUpdate(status="labeled", plate_boxes=[(10, 10, 30, 30)]))
    assert store.ground_truth_path.with_suffix(".json.bak").read_bytes() == original
    saved = store.ground_truth_path.read_bytes()
    import app.annotation.store as storage
    replace = storage.os.replace

    def fail_commit(source, target):
        if target == store.ground_truth_path:
            raise OSError("disk failure")
        return replace(source, target)

    monkeypatch.setattr(storage.os, "replace", fail_commit)
    with pytest.raises(OSError):
        store.save("a.jpg", AnnotationUpdate(status="no_plate"))
    assert store.get("a.jpg")["status"] == "labeled"
    assert store.ground_truth_path.read_bytes() == saved
    assert store.ground_truth_path.with_suffix(".json.bak").read_bytes() == saved
    assert not store.ground_truth_path.with_suffix(".json.tmp").exists()


def test_invalid_inputs_mapping_and_original_coordinates(tmp_path):
    path = dataset(tmp_path)
    client = TestClient(create_annotation_app(path))
    for box in ([-1, 0, 30, 30], [0, 0, 101, 30], [10, 10, 9, 30], [0, 0, 30, 81],
                [0, 0, 1, 10], [0, 0, 10, 1]):
        assert client.put("/api/annotations/a.jpg", json={"status": "labeled", "plate_boxes": [box]}).status_code == 422
    for payload in ({"status": "unknown"}, {"status": "labeled", "plate_boxes": []},
                    {"status": "unlabeled", "plate_boxes": [[1, 1, 10, 10]]},
                    {"status": "no_plate", "camera_id": "camera_02"}):
        assert client.put("/api/annotations/a.jpg", json=payload).status_code == 422
    with pytest.raises(ValueError):
        AnnotationUpdate(status="labeled", plate_boxes=[(float("nan"), 0, 20, 20)])
    assert client.put("/api/annotations/missing.jpg", json={"status": "no_plate"}).status_code == 404
    assert client.get("/api/images/missing.jpg").status_code == 404
    boxes = [[0, 0, 100, 80], [20.5, 10.25, 40.5, 30.25]]
    assert client.put("/api/annotations/a.jpg", json={"status": "labeled", "plate_boxes": boxes}).status_code == 200
    reloaded = AnnotationStore(path)
    assert reloaded.get("a.jpg")["plate_boxes"] == boxes
    assert reloaded.get("a.jpg")["camera_id"] == "camera_01"
    assert reloaded.get("a.jpg")["frame_seq"] == 1
    assert reloaded.get("b.jpg")["status"] == "unlabeled"
    assert reloaded.progress()["cameras"]["camera_01"]["completed"] == 1
    assert reloaded.progress()["cameras"]["camera_02"]["completed"] == 0
    truth = json.loads((path / "ground_truth.json").read_text())
    truth["frames"][0]["camera_id"] = "camera_02"
    (path / "ground_truth.json").write_text(json.dumps(truth))
    with pytest.raises(ValueError, match="mapping"):
        AnnotationStore(path)


def test_custom_paths_and_no_plate_reload(tmp_path):
    path = dataset(tmp_path)
    manifest = path / "custom_manifest.json"
    truth = path / "custom_truth.json"
    (path / "manifest.json").rename(manifest)
    (path / "ground_truth.json").rename(truth)
    client = TestClient(create_annotation_app(path, manifest=manifest, ground_truth=truth))
    assert client.put("/api/annotations/b.jpg", json={"status": "no_plate"}).status_code == 200
    reloaded = AnnotationStore(path, manifest=manifest, ground_truth=truth)
    assert reloaded.get("b.jpg")["status"] == "no_plate"
    assert reloaded.get("b.jpg")["plate_boxes"] == []
    assert reloaded.progress()["cameras"]["camera_02"]["no_plate"] == 1
