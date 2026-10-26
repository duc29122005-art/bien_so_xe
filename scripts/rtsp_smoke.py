"""Smoke-test multiple readers without loading AI models or printing URLs."""
from __future__ import annotations

import argparse
import time
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from app.core.config import Settings, load_cameras, load_settings
from app.streams.stream_manager import StreamManager


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config/demo-cameras.yaml")
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--startup-timeout", type=float, default=45)
    args = parser.parse_args()
    config_path = args.config if args.config.is_absolute() else Path.cwd() / args.config
    if not config_path.exists():
        config_path = PROJECT_ROOT / args.config
    settings: Settings = load_settings(PROJECT_ROOT / "config/settings.yaml")
    manager = StreamManager(load_cameras(config_path).cameras, settings)
    manager.start()
    started = time.monotonic()
    all_online_after = None
    try:
        startup_deadline = started + args.startup_timeout
        next_report = started
        while time.monotonic() < startup_deadline:
            statuses = manager.statuses()
            if all(status["online"] and status["frames_received"] > 0 for status in statuses):
                all_online_after = time.monotonic() - started
                break
            if time.monotonic() >= next_report:
                summary = " ".join(
                    f"{status['camera_id']}={status['state']}:{status['frames_received']}"
                    for status in statuses
                )
                print(f"startup elapsed={time.monotonic() - started:.1f}s {summary}", flush=True)
                next_report = time.monotonic() + 2
            time.sleep(0.25)
        deadline = time.monotonic() + args.seconds
        while time.monotonic() < deadline:
            time.sleep(min(1, max(0.01, deadline - time.monotonic())))
            for status in manager.statuses():
                print(f"camera={status['camera_id']} state={status['state']} frames={status['frames_received']} reconnects={status['reconnect_count']}")
    finally:
        manager.stop()
    if all_online_after is None:
        print("result=FAILED reason=startup_timeout")
        return 1
    print(f"result=OK cameras={len(manager.readers)} all_online_after={all_online_after:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
