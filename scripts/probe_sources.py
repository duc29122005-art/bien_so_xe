"""Probe configured sources with ffprobe without exposing URLs or credentials."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.core.config import load_cameras

FIELDS = ["camera_id", "nvr_id", "status", "codec", "resolution", "source_fps", "notes"]


def probe(source: str, timeout: float) -> dict:
    command = ["ffprobe", "-v", "error"]
    if source.lower().startswith(("rtsp://", "rtsps://")):
        command += ["-rtsp_transport", "tcp"]
    command += ["-select_streams", "v:0", "-show_entries", "stream=codec_name,width,height,avg_frame_rate", "-of", "json", "-i", source]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        return {"status": "TIMEOUT", "notes": "probe timed out"}
    if result.returncode:
        return {"status": "FAILED", "notes": "ffprobe returned nonzero"}
    try:
        stream = json.loads(result.stdout)["streams"][0]
        return {"status": "OK", "codec": stream.get("codec_name", ""), "resolution": f"{stream.get('width')}x{stream.get('height')}", "source_fps": stream.get("avg_frame_rate", "")}
    except (KeyError, IndexError, ValueError, TypeError):
        return {"status": "INVALID_OUTPUT", "notes": "cannot parse ffprobe output"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/cameras.yaml")
    parser.add_argument("--output", default="docs/benchmarks/source-probes.csv")
    parser.add_argument("--timeout", type=float, default=8)
    args = parser.parse_args()
    if shutil.which("ffprobe") is None:
        print("ffprobe not found")
        return 2
    cameras = load_cameras(Path(args.config)).cameras
    rows = []
    for camera in cameras:
        detail = probe(camera.rtsp_url, args.timeout) if camera.enabled else {"status": "DISABLED"}
        rows.append({"camera_id": camera.id, "nvr_id": camera.nvr_id, **detail})
        print(f"{camera.id}: {detail['status']}")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return 0 if all(row["status"] in ("OK", "DISABLED") for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
