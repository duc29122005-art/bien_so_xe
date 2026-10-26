"""Run the existing annotation UI without starting RTSP or YOLO."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import uvicorn
from app.annotation.main import create_annotation_app, DATASET


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DATASET / "manifest.json")
    parser.add_argument("--ground-truth", type=Path, default=DATASET / "ground_truth.json")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")
    app = create_annotation_app(args.manifest.resolve().parent,
                                manifest=args.manifest, ground_truth=args.ground_truth)
    uvicorn.run(app, host=args.host, port=args.port, workers=1)


if __name__ == "__main__":
    main()
