"""Probe an NVR channel range without printing or persisting credentials."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess


def probe(channel: int, template: str, timeout: float) -> tuple[int, str, str, str]:
    source = template.format(channel=channel)
    command = [
        "ffprobe", "-v", "error", "-rtsp_transport", "tcp",
        "-select_streams", "v:0", "-show_entries",
        "stream=codec_name,width,height,avg_frame_rate", "-of", "json", source,
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        return channel, "TIMEOUT", "", ""
    if result.returncode:
        return channel, "FAILED", "", ""
    try:
        stream = json.loads(result.stdout)["streams"][0]
        return channel, "OK", stream.get("codec_name", ""), f"{stream.get('width')}x{stream.get('height')} @ {stream.get('avg_frame_rate', '')}"
    except (KeyError, IndexError, TypeError, ValueError):
        return channel, "INVALID", "", ""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--first", type=int, default=1)
    parser.add_argument("--last", type=int, default=32)
    parser.add_argument("--timeout", type=float, default=5)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    template = os.environ.get("NVR_RTSP_TEMPLATE")
    if not template or "{channel}" not in template:
        raise SystemExit("Set NVR_RTSP_TEMPLATE with a {channel} placeholder")
    channels = range(args.first, args.last + 1)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(lambda channel: probe(channel, template, args.timeout), channels))
    for channel, status, codec, detail in results:
        print(f"channel={channel:02d} status={status} codec={codec or '-'} detail={detail or '-'}")
    working = [channel for channel, status, _, _ in results if status == "OK"]
    print(f"working_channels={','.join(map(str, working)) or 'none'}")
    return 0 if working else 1


if __name__ == "__main__":
    raise SystemExit(main())
