# Multi-RTSP ALPR

Phase 1-2 runnable foundation: validated multi-NVR config, isolated OpenCV/FFmpeg readers, bounded latest-frame buffers, reconnect, graceful shutdown, camera/snapshot/metrics APIs, and SSE keepalive. Detection, tracking, OCR, voting, and persistent events are later phases.

## Run

```powershell
py -3.11 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
Copy-Item .env.example .env
.venv\Scripts\uvicorn app.main:app --reload
```

Set camera URLs in `.env`. Video files work as sources. Open `http://localhost:8000/docs`, `/health`, `/cameras`, `/cameras/camera_01/snapshot`, or `/metrics`.

Create a local demo video, then set `CAMERA_01_URL=data/demo.mp4`:

```powershell
.venv\Scripts\python scripts/create_demo_video.py
```

```powershell
.venv\Scripts\python -m pytest -q
docker compose up --build
```

Reader buffers discard old frames when consumers lag. Each reader reconnects independently. Default image sources reach EOF and reconnect; use video files for realistic local testing.

# bien_so_xe
