import asyncio
import json

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

router = APIRouter(tags=["events"])


@router.get("/events")
def events() -> list:
    return []


@router.get("/events/stream")
async def event_stream(request: Request):
    async def generate():
        while not await request.is_disconnected():
            yield f"event: keepalive\ndata: {json.dumps({'status': 'connected'})}\n\n"
            await asyncio.sleep(15)
    return StreamingResponse(generate(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

