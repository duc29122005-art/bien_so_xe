"""Create/review RTSP ground truth and calculate detection precision/recall."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def iou(a: list[float], b: list[float]) -> float:
    left, top, right, bottom = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0.0


def scores(counts: dict) -> dict:
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0}


def evaluate(manifest: list[dict], truth: list[dict], image_size: int, confidence: float,
             iou_threshold: float = .5) -> dict:
    reviewed = {row["raw_image"]: row for row in truth if row.get("status") in {"labeled", "no_plate"}}
    selected = [row for row in manifest if row["raw_image"] in reviewed and
                row["profile"]["image_size"] == image_size and row["profile"]["confidence"] == confidence]
    totals = {"tp": 0, "fp": 0, "fn": 0}
    cameras = {}
    for row in selected:
        truth_row = reviewed[row["raw_image"]]
        expected = [] if truth_row["status"] == "no_plate" else [list(box) for box in truth_row["plate_boxes"]]
        camera = cameras.setdefault(row["camera_id"], {"tp": 0, "fp": 0, "fn": 0})
        matched = set()
        for detection in row["detections"]:
            best = max(((iou(list(detection["bbox"]), box), index) for index, box in enumerate(expected)
                        if index not in matched), default=(0.0, -1))
            if best[0] >= iou_threshold:
                totals["tp"] += 1
                camera["tp"] += 1
                matched.add(best[1])
            else:
                totals["fp"] += 1
                camera["fp"] += 1
        missed = len(expected) - len(matched)
        totals["fn"] += missed
        camera["fn"] += missed
    for camera in cameras.values():
        camera.update(scores(camera))
    return {"reviewed_frames": len(reviewed), "evaluated_frames": len(selected),
            "unlabeled_frames": len(truth) - len(reviewed), **totals, **scores(totals),
            "iou_threshold": iou_threshold, "cameras": cameras}


def compare_profiles(manifest: list[dict], truth: list[dict], iou_threshold: float = .5) -> list[dict]:
    profiles = sorted({(row["profile"]["image_size"], row["profile"]["confidence"]) for row in manifest})
    return [{"image_size": size, "confidence": confidence,
             **evaluate(manifest, truth, size, confidence, iou_threshold)} for size, confidence in profiles]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/debug/gpu_quality/manifest.json"))
    parser.add_argument("--ground-truth", type=Path, default=Path("data/debug/gpu_quality/ground_truth.json"))
    parser.add_argument("--init", action="store_true")
    parser.add_argument("--image-size", type=int, default=960)
    parser.add_argument("--confidence", type=float, default=.25)
    parser.add_argument("--iou", type=float, default=.5)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--all-profiles", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if args.init:
        unique = {row["raw_image"]: row for row in manifest}
        template = {
            "instructions": "Set status to no_plate or labeled. For labeled frames fill every plate_boxes=[x1,y1,x2,y2]. Keep unlabeled frames out of metrics.",
            "frames": [{"raw_image": name, "camera_id": row["camera_id"], "frame_seq": row["frame_seq"],
                        "status": "unlabeled", "scene_tags": [], "plate_boxes": []}
                       for name, row in sorted(unique.items())],
        }
        args.ground_truth.write_text(json.dumps(template, indent=2), encoding="utf-8")
        print(f"template={args.ground_truth} frames={len(unique)}")
        return 0
    truth = json.loads(args.ground_truth.read_text(encoding="utf-8"))["frames"]
    reviewed = {row["raw_image"]: row for row in truth if row.get("status") in {"labeled", "no_plate"}}
    if not reviewed:
        print("quality_evaluation=PENDING reviewed_frames=0")
        return 2
    result = (compare_profiles(manifest, truth, args.iou) if args.all_profiles else
              evaluate(manifest, truth, args.image_size, args.confidence, args.iou))
    if args.output:
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
