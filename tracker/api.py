"""HTTP API on the Pi. For now: GET /stream, a live MJPEG debug view of the 320x240 frame.

Run:  uvicorn tracker.api:app --host 0.0.0.0 --port 8000
Open (via VS Code port forwarding): http://localhost:8000/stream

Frames are JPEG-encoded in memory (cv2.imencode) and ONLY while a client is connected.
Nothing is written to disk.
"""

import asyncio
import threading
from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from tracker.capture import Camera
from tracker.pipeline import Pipeline, load_config

BOUNDARY = "frame"
# /stream is only served to connections from the Pi itself. VS Code port forwarding
# arrives as one of these, so it works from the Mac; other devices on the network get 403.
LOCAL_HOSTS = {"127.0.0.1", "::1", "localhost"}


class StreamState:
    """Counts connected /stream clients (for logging and tests)."""

    def __init__(self):
        self._lock = threading.Lock()
        self.clients = 0

    def add(self, n: int) -> int:
        with self._lock:
            self.clients += n
            return self.clients


def encode_jpeg(img: np.ndarray, quality: int) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()


def mjpeg_part(jpeg: bytes) -> bytes:
    return (f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\n"
            f"Content-Length: {len(jpeg)}\r\n\r\n").encode() + jpeg + b"\r\n"


async def mjpeg_frames(pipe, state: StreamState, request, fps: float, quality: int,
                       max_frames: int | None = None):
    """Yield one MJPEG part per NEW pipeline frame, until the client disconnects."""
    out = np.empty_like(pipe.small)  # one buffer per client, allocated once
    period = 1.0 / fps
    last_seq = 0
    sent = 0
    n = state.add(1)
    print(f"/stream: client connected ({n} watching)")
    try:
        while max_frames is None or sent < max_frames:
            if await request.is_disconnected():
                break
            seq = pipe.copy_small(out)
            if seq and seq != last_seq:  # skip if no new frame since the last send
                # Encoding takes a few ms; run it off the event loop so the API stays responsive.
                jpeg = await run_in_threadpool(encode_jpeg, out, quality)
                yield mjpeg_part(jpeg)
                last_seq = seq
                sent += 1
            await asyncio.sleep(period)
    finally:
        n = state.add(-1)
        print(f"/stream: client disconnected ({n} watching)")


def create_app(camera_factory=Camera) -> FastAPI:
    cfg = load_config()
    pcfg = cfg.get("pipeline", {})
    scfg = cfg.get("stream", {})

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        cam = camera_factory().start()
        pipe = Pipeline(cam, pcfg.get("width", 320), pcfg.get("height", 240))
        pipe.start(pcfg.get("fps", 10))
        app.state.pipe = pipe
        app.state.stream = StreamState()
        try:
            yield
        finally:
            pipe.stop()
            cam.stop()

    app = FastAPI(title="Seeker tracker", lifespan=lifespan)

    @app.get("/stream")
    async def stream(request: Request):
        host = request.client.host if request.client else None
        if host not in LOCAL_HOSTS:
            raise HTTPException(status_code=403,
                                detail="/stream is only available via localhost (VS Code port forwarding)")
        return StreamingResponse(
            mjpeg_frames(app.state.pipe, app.state.stream, request,
                         scfg.get("fps", 5), scfg.get("jpeg_quality", 70)),
            media_type=f"multipart/x-mixed-replace; boundary={BOUNDARY}",
            headers={"Cache-Control": "no-store"},
        )

    return app


app = create_app()
