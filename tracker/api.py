"""HTTP API on the Pi:
  GET /stream                 live MJPEG debug view of the 320x240 frame + detector results
  GET /sessions               sessions, newest first
  GET /sessions/{id}/events   one session and its events in time order
All of them answer only to localhost (the Pi itself and the VS Code/SSH tunnel).

Run:  python -m tracker.main   (or: uvicorn tracker.api:app --host 127.0.0.1 --port 8000)
Open (via VS Code port forwarding): http://localhost:8000/stream

Frames are JPEG-encoded in memory (cv2.imencode) and ONLY while a client is connected.
Nothing is written to disk.
"""

import asyncio
import math
import signal
import threading
from contextlib import asynccontextmanager
from datetime import datetime

import cv2
import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from tracker.pipeline import load_config
from tracker.store import Store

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


GREEN, GREY, ORANGE, RED = (0, 200, 0), (160, 160, 160), (0, 160, 255), (40, 40, 230)
CYAN = (230, 220, 0)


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
    h = results.get("headpose")
    if h and h.get("ok") and p.get("points"):
        nx, ny = p["points"][2]
        length = 60  # px for a 90° turn
        end = (int(nx + length * math.sin(math.radians(h["yaw"]))),
               int(ny + length * math.sin(math.radians(h["pitch"]))))
        away = h.get("away")
        color = RED if away else ORANGE
        cv2.line(img, (int(nx), int(ny)), end, color, 2, cv2.LINE_AA)
        text = f"yaw {h['yaw']:+.0f}  pitch {h['pitch']:+.0f}  roll {h['roll']:+.0f}"
        cv2.putText(img, text + ("  OFF SCREEN" if away else ""), (6, img.shape[0] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
    e = results.get("eyes")
    if p["present"] and e and e.get("ok"):
        s = img.shape[1] / e["frame_w"]          # eye points are in full-frame pixels
        for x, y in e["points"]:
            cv2.circle(img, (int(x * s), int(y * s)), 1, CYAN, -1, cv2.LINE_AA)
        base = (f"base {e['baseline']:.2f}" if e.get("baseline") is not None
                else f"calibrating {100 * e.get('baseline_progress', 0):.0f}%")
        cv2.putText(img, f"EAR R {e['ear_right']:.2f}  L {e['ear_left']:.2f}  {base}",
                    (6, img.shape[0] - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.4, CYAN, 1, cv2.LINE_AA)
        # lid_gap (mean of both eyes) and the blink threshold in use, to watch while blinking
        parts = []
        gaps = [v for v in (e.get("lid_gap_right"), e.get("lid_gap_left")) if v is not None]
        if gaps:
            parts.append(f"gap {sum(gaps) / len(gaps):.2f}")
        b = results.get("blink") or {}
        if b.get("k") is not None:
            parts.append(f"k {b['k']:.2f} " + ("learned" if b.get("k_adapted") else "fixed"))
        if parts:
            cv2.putText(img, "  ".join(parts), (6, img.shape[0] - 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, CYAN, 1, cv2.LINE_AA)
    b = results.get("blink")
    if b is not None and "count" in b:
        closed = b.get("in_dip")                 # eyes in a dip right now: highlighted
        cv2.putText(img, f"blinks {b['count']}" + ("  *" if closed else ""), (img.shape[1] - 90, 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, RED if closed else CYAN, 1, cv2.LINE_AA)
    d = results.get("perclos")
    if d is not None and "perclos" in d:
        p = d.get("perclos")
        long_closed = d.get("closed_ms", 0) > 500       # a closure longer than a blink: red
        text = "PERCLOS " + ("-" if p is None else f"{100 * p:.0f}%")
        if long_closed:
            text += f"  closed {d['closed_ms'] / 1000:.1f}s"
        cv2.putText(img, text, (img.shape[1] - (160 if long_closed else 90), 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, RED if long_closed else CYAN, 1, cv2.LINE_AA)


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


def require_local(request: Request) -> None:
    """Session data and the camera view are private to the Pi: anything that doesn't
    arrive as a local connection (the Pi itself or the SSH/VS Code tunnel) gets 403."""
    host = request.client.host if request.client else None
    if host not in LOCAL_HOSTS:
        raise HTTPException(status_code=403,
                            detail="only available via localhost (VS Code / SSH tunnel)")


def _local_time(ts: float | None, fmt: str = "%Y-%m-%d %H:%M:%S") -> str | None:
    return None if ts is None else datetime.fromtimestamp(ts).strftime(fmt)


def session_json(s: dict, store: Store) -> dict:
    camera_events = sum(1 for e in store.events(s["id"]) if e["source"] != "session")
    return {
        "id": s["id"], "topic": s["topic"], "open": s["ended"] is None,
        "started": s["started"], "started_at": _local_time(s["started"]),
        "ended": s["ended"], "ended_at": _local_time(s["ended"]),
        "duration_s": s["duration_s"], "camera_events": camera_events,
    }


def create_app(tracker_factory=None, store: Store | None = None) -> FastAPI:
    cfg = load_config()
    scfg = cfg.get("stream", {})
    # The session endpoints read SQLite directly: they don't need the camera.
    store = store or Store(cfg.get("store", {}).get("path", "data/seeker.db"))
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

    @app.get("/stream", dependencies=[Depends(require_local)])
    async def stream(request: Request):
        return StreamingResponse(
            mjpeg_frames(app.state.pipe, app.state.stream, request,
                         scfg.get("fps", 5), scfg.get("jpeg_quality", 70),
                         shutting_down=app.state.shutting_down),
            media_type=f"multipart/x-mixed-replace; boundary={BOUNDARY}",
            headers={"Cache-Control": "no-store"},
        )

    # Plain `def` (not async): FastAPI runs these in worker threads, so a slow SQLite
    # query can never hold up /stream.
    @app.get("/sessions", dependencies=[Depends(require_local)])
    def list_sessions(limit: int = 50):
        return [session_json(s, store) for s in store.list_sessions(limit=max(1, min(limit, 1000)))]

    @app.get("/sessions/{session_id}/events", dependencies=[Depends(require_local)])
    def session_events(session_id: int):
        s = store.get_session(session_id)
        if s is None:
            raise HTTPException(status_code=404, detail=f"session {session_id} not found")
        events = [{"time": _local_time(e["ts"], "%H:%M:%S"), "ts": e["ts"], "source": e["source"],
                   "event": e["event"], "value": e["value"], "confidence": e["confidence"]}
                  for e in store.events(session_id)]
        return {"session": session_json(s, store), "events": events}

    return app


app = create_app()
