"""HTTP API on the Pi. For now: GET /stream, a live MJPEG debug view of the 320x240 frame
with the detector results (e.g. the face box) drawn on it.

Run:  python -m tracker.main   (or: uvicorn tracker.api:app --host 127.0.0.1 --port 8000)
Open (via VS Code port forwarding): http://localhost:8000/stream

Frames are JPEG-encoded in memory (cv2.imencode) and ONLY while a client is connected.
Nothing is written to disk.
"""

import asyncio
import signal
import threading
from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from tracker.pipeline import load_config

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


def install_shutdown_hook(event: threading.Event) -> None:
    """Set `event` on Ctrl+C / SIGTERM, then let uvicorn's own handler run as usual.

    Why: on Ctrl+C uvicorn waits for open connections to close before shutting down,
    but an MJPEG stream never ends by itself while the browser tab is open, so the
    server would hang forever. With this flag the streams end themselves at once.
    """
    for sig in (signal.SIGINT, signal.SIGTERM):
        previous = signal.getsignal(sig)

        def handler(signum, frame, previous=previous):
            event.set()
            if callable(previous):
                previous(signum, frame)

        try:
            signal.signal(sig, handler)
        except ValueError:
            pass  # not in the main thread (e.g. tests): nothing to hook


GREEN, GREY = (0, 200, 0), (160, 160, 160)


def draw_overlay(img: np.ndarray, results: dict) -> None:
    """Draw detector results onto `img` IN PLACE. Only ever called on a stream client's
    own copy, so the pipeline's frames (what the detectors see) stay clean."""
    p = results.get("presence")
    if p is None:
        return
    if p["present"] and p["box"]:
        x, y, w, h = p["box"]
        cv2.rectangle(img, (x, y), (x + w, y + h), GREEN, 2)
        cv2.putText(img, f"face {p['confidence']:.2f}", (x, max(12, y - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, GREEN, 1, cv2.LINE_AA)
    else:
        cv2.putText(img, "no face", (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, GREY, 1, cv2.LINE_AA)


def encode_jpeg(img: np.ndarray, quality: int) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()


def mjpeg_part(jpeg: bytes) -> bytes:
    return (f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\n"
            f"Content-Length: {len(jpeg)}\r\n\r\n").encode() + jpeg + b"\r\n"


async def mjpeg_frames(pipe, state: StreamState, request, fps: float, quality: int,
                       max_frames: int | None = None,
                       shutting_down: threading.Event | None = None):
    """Yield one MJPEG part per NEW pipeline frame, until the client disconnects
    or the server is shutting down."""
    shutting_down = shutting_down or threading.Event()
    out = np.empty_like(pipe.small)  # one buffer per client, allocated once
    period = 1.0 / fps
    last_seq = 0
    sent = 0
    n = state.add(1)
    print(f"/stream: client connected ({n} watching)")
    try:
        while max_frames is None or sent < max_frames:
            if shutting_down.is_set() or await request.is_disconnected():
                break
            seq, results = pipe.copy_small(out)
            if seq and seq != last_seq:  # skip if no new frame since the last send
                draw_overlay(out, results)  # on this client's copy only
                # Encoding takes a few ms; run it off the event loop so the API stays responsive.
                jpeg = await run_in_threadpool(encode_jpeg, out, quality)
                yield mjpeg_part(jpeg)
                last_seq = seq
                sent += 1
            await asyncio.sleep(period)
    finally:
        n = state.add(-1)
        print(f"/stream: client disconnected ({n} watching)")


def create_app(tracker_factory=None) -> FastAPI:
    cfg = load_config()
    scfg = cfg.get("stream", {})
    if tracker_factory is None:
        from tracker.main import Tracker  # imported here: tracker.main imports this module
        tracker_factory = Tracker

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # uvicorn has installed its signal handlers by now; chain ours in front.
        app.state.shutting_down = threading.Event()
        install_shutdown_hook(app.state.shutting_down)
        # The Tracker owns camera, pipeline, detectors, events and the store (tracker/main.py).
        tracker = tracker_factory().start()
        app.state.tracker = tracker
        app.state.pipe = tracker.pipeline
        app.state.stream = StreamState()
        try:
            yield
        finally:
            tracker.stop()

    app = FastAPI(title="Seeker tracker", lifespan=lifespan)

    @app.get("/stream")
    async def stream(request: Request):
        host = request.client.host if request.client else None
        if host not in LOCAL_HOSTS:
            raise HTTPException(status_code=403,
                                detail="/stream is only available via localhost (VS Code port forwarding)")
        return StreamingResponse(
            mjpeg_frames(app.state.pipe, app.state.stream, request,
                         scfg.get("fps", 5), scfg.get("jpeg_quality", 70),
                         shutting_down=app.state.shutting_down),
            media_type=f"multipart/x-mixed-replace; boundary={BOUNDARY}",
            headers={"Cache-Control": "no-store"},
        )

    return app


app = create_app()
