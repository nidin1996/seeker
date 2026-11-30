"""Tests for tracker/api.py: MJPEG parts, client counting and the localhost-only rule.

No camera, no web server: the generator gets a fake pipeline, and the 403 test calls the
ASGI app directly with a fake request scope.
"""

import asyncio

import cv2
import numpy as np

from tracker.api import BOUNDARY, StreamState, create_app, draw_overlay, mjpeg_frames


class FakePipe:
    """Mimics Pipeline.small / copy_small(out): a new synthetic frame on every call."""

    def __init__(self):
        self.small = np.zeros((240, 320, 3), np.uint8)
        self.seq = 0

    def copy_small(self, out):
        self.seq += 1
        out[:] = self.seq % 256
        return self.seq, {}


class FakeRequest:
    def __init__(self, disconnect_after: int | None = None):
        self.calls = 0
        self.disconnect_after = disconnect_after

    async def is_disconnected(self):
        self.calls += 1
        return self.disconnect_after is not None and self.calls > self.disconnect_after


async def collect(gen):
    return [part async for part in gen]


def run_stream(request, max_frames=None, state=None):
    state = state or StreamState()
    gen = mjpeg_frames(FakePipe(), state, request, fps=1000, quality=70, max_frames=max_frames)
    return asyncio.run(collect(gen)), state


def test_parts_are_valid_320x240_jpegs():
    parts, _ = run_stream(FakeRequest(), max_frames=3)
    assert len(parts) == 3
    for part in parts:
        head, body = part.split(b"\r\n\r\n", 1)
        assert head.startswith(f"--{BOUNDARY}\r\nContent-Type: image/jpeg".encode())
        jpeg = body[:-2]                                    # strip trailing \r\n
        assert jpeg[:2] == b"\xff\xd8"                      # JPEG start-of-image marker
        assert f"Content-Length: {len(jpeg)}".encode() in head
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        assert img.shape == (240, 320, 3)


def test_stops_when_client_disconnects_and_counts_clients():
    state = StreamState()
    parts, _ = run_stream(FakeRequest(disconnect_after=2), state=state)
    assert len(parts) == 2            # stopped encoding as soon as the client left
    assert state.clients == 0         # counter back to zero


def test_no_new_frame_means_nothing_is_encoded():
    class StillPipe(FakePipe):
        def copy_small(self, out):
            return 7, {}              # same seq every time

    async def go():
        gen = mjpeg_frames(StillPipe(), StreamState(), FakeRequest(disconnect_after=5),
                           fps=1000, quality=70)
        return await collect(gen)

    assert len(asyncio.run(go())) == 1


def test_stream_ends_when_server_shuts_down():
    import threading
    shutting_down = threading.Event()
    state = StreamState()

    async def go():
        parts = []
        gen = mjpeg_frames(FakePipe(), state, FakeRequest(), fps=1000, quality=70,
                           shutting_down=shutting_down)
        async for part in gen:          # client never disconnects...
            parts.append(part)
            if len(parts) == 2:
                shutting_down.set()     # ...but Ctrl+C arrives
        return parts

    assert len(asyncio.run(go())) == 2  # stream ended by itself, no hang
    assert state.clients == 0


def test_shutdown_hook_sets_flag_and_calls_previous_handler():
    import signal
    import threading
    called = []
    old = signal.signal(signal.SIGTERM, lambda s, f: called.append(s))
    try:
        from tracker.api import install_shutdown_hook
        event = threading.Event()
        install_shutdown_hook(event)
        signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
        assert event.is_set()
        assert called == [signal.SIGTERM]   # uvicorn's handler still runs
    finally:
        signal.signal(signal.SIGTERM, old)
        signal.signal(signal.SIGINT, signal.default_int_handler)


def call_stream(client_host: str) -> int:
    """Send GET /stream straight into the ASGI app and return the HTTP status."""
    app = create_app()
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
             "method": "GET", "scheme": "http", "path": "/stream", "raw_path": b"/stream",
             "root_path": "", "query_string": b"", "headers": [],
             "client": (client_host, 50000), "server": ("127.0.0.1", 8000)}
    status = {}

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(msg):
        if msg["type"] == "http.response.start":
            status["code"] = msg["status"]

    asyncio.run(app(scope, receive, send))
    return status["code"]


def test_stream_refuses_other_devices_on_the_network():
    assert call_stream("192.168.1.42") == 403


def test_overlay_draws_box_on_client_copy_only():
    class FacePipe(FakePipe):
        def copy_small(self, out):
            self.seq += 1
            np.copyto(out, self.small)
            return self.seq, {"presence": {"present": True, "confidence": 0.9,
                                           "box": (100, 60, 80, 100)}}

    pipe = FacePipe()
    async def go():
        gen = mjpeg_frames(pipe, StreamState(), FakeRequest(), fps=1000, quality=95, max_frames=1)
        return await collect(gen)

    part = asyncio.run(go())[0]
    jpeg = part.split(b"\r\n\r\n", 1)[1][:-2]
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert img[100, 100, 1] > 120             # green box edge on the left side of the box
    assert img[110, 140].max() < 30           # inside the box: still the black frame
    assert pipe.small.max() == 0              # the pipeline's frame was never drawn on


def test_overlay_without_face_writes_label_and_no_box():
    img = np.zeros((240, 320, 3), np.uint8)
    draw_overlay(img, {"presence": {"present": False, "confidence": 0.0, "box": None}})
    assert img[:20, :80].max() > 0            # "no face" label top-left
    assert img[40:, :].max() == 0             # nothing else drawn
    blank = np.zeros((240, 320, 3), np.uint8)
    draw_overlay(blank, {})                   # no presence detector: draw nothing
    assert blank.max() == 0
