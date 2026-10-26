from types import SimpleNamespace

import numpy as np
import pytest

from app.inference.detector import YOLODetector, clip_bbox


class Boxes:
    def __init__(self, xyxy=(), conf=(), cls=()):
        self.xyxy = np.asarray(xyxy, dtype=float).reshape((-1, 4))
        self.conf = np.asarray(conf, dtype=float)
        self.cls = np.asarray(cls, dtype=float)

    def __len__(self):
        return len(self.conf)


class FakeModel:
    names = {0: "License_Plate"}

    def __init__(self, results=None, error=None):
        self.results = results
        self.error = error
        self.calls = 0

    def predict(self, **kwargs):
        self.calls += 1
        if self.error:
            raise self.error
        return self.results


def make_detector(tmp_path, model):
    checkpoint = tmp_path / "plate.pt"
    checkpoint.write_bytes(b"test-only")
    loads = []

    def factory(path):
        loads.append(path)
        return model

    detector = YOLODetector(checkpoint, model_factory=factory, geometry_filter=False)
    return detector, loads


def test_missing_checkpoint():
    with pytest.raises(FileNotFoundError):
        YOLODetector("models/missing.pt", model_factory=lambda _: None)


def test_model_loads_once_and_batch_mapping(tmp_path):
    model = FakeModel([
        SimpleNamespace(boxes=Boxes([[1, 2, 20, 12]], [.9], [0])),
        SimpleNamespace(boxes=Boxes([[3, 4, 30, 18]], [.8], [0])),
    ])
    detector, loads = make_detector(tmp_path, model)
    output = detector.predict([np.zeros((40, 50, 3)), np.zeros((40, 50, 3))])
    assert len(loads) == 1
    assert [batch[0].confidence for batch in output] == pytest.approx([.9, .8])
    assert model.calls == 1


def test_empty_and_multiple_detections(tmp_path):
    model = FakeModel([
        SimpleNamespace(boxes=Boxes()),
        SimpleNamespace(boxes=Boxes([[1, 1, 20, 10], [5, 5, 30, 20]], [.7, .6], [0, 0])),
    ])
    detector, _ = make_detector(tmp_path, model)
    output = detector.predict([np.zeros((30, 40, 3)), np.zeros((30, 40, 3))])
    assert output[0] == []
    assert len(output[1]) == 2


def test_bbox_clipping():
    assert clip_bbox((-10, -2, 120, 80), 100, 60) == (0, 0, 100, 60)


def test_detector_exception_is_wrapped(tmp_path):
    detector, _ = make_detector(tmp_path, FakeModel(error=ValueError("backend detail")))
    with pytest.raises(RuntimeError, match="YOLO batch inference failed: ValueError"):
        detector.predict([np.zeros((20, 40, 3))])


def test_cpu_fallback(monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert YOLODetector._resolve_device("auto") == "cpu"


def test_explicit_cuda_never_falls_back(monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA.*unavailable"):
        YOLODetector._resolve_device("cuda:0")
