"""Tests for tracker/api.py: MJPEG parts, client counting and the localhost-only rule.

No camera, no web server: the generator gets a fake pipeline, and the 403 test calls the
ASGI app directly with a fake request scope.
"""

import asyncio

import cv2
import numpy as np

from tracker.api import BOUNDARY, StreamState, create_app, draw_overlay, mjpeg_frames
from tracker.store import Store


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


def call(app, path: str, client_host: str = "127.0.0.1", query: bytes = b""):
    """Send one GET straight into the ASGI app (no server, no httpx). Returns (status, json)."""
    import json
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
             "method": "GET", "scheme": "http", "path": path, "raw_path": path.encode(),
             "root_path": "", "query_string": query, "headers": [],
             "client": (client_host, 50000), "server": ("127.0.0.1", 8000)}
    out = {"body": b""}

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(msg):
        if msg["type"] == "http.response.start":
            out["status"] = msg["status"]
        elif msg["type"] == "http.response.body":
            out["body"] += msg.get("body", b"")

    asyncio.run(app(scope, receive, send))
    return out["status"], (json.loads(out["body"]) if out["body"] else None)


def call_stream(client_host: str, tmp_path) -> int:
    return call(create_app(store=Store(tmp_path / "s.db")), "/stream", client_host)[0]


def test_stream_refuses_other_devices_on_the_network(tmp_path):
    assert call_stream("192.168.1.42", tmp_path) == 403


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


# --- /sessions ----------------------------------------------------------------
def sessions_app(tmp_path):
    store = Store(tmp_path / "api.db")
    s1 = store.start_session("algebra", ts=1_000.0)["id"]
    store.add_event(1_000.0, "camera", "present", session_id=s1)
    store.add_event(1_100.0, "camera", "absent", session_id=s1)
    store.stop_session(ts=1_600.0)
    s2 = store.start_session("reading", ts=2_000.0)["id"]           # still open
    store.add_event(2_000.0, "camera", "present", session_id=s2)
    return create_app(store=store), s1, s2


def test_sessions_list_newest_first_with_readable_times(tmp_path):
    from datetime import datetime
    app, s1, s2 = sessions_app(tmp_path)
    status, body = call(app, "/sessions")
    assert status == 200
    assert [s["id"] for s in body] == [s2, s1]
    old = body[1]
    assert (old["topic"], old["open"], old["duration_s"], old["camera_events"]) == \
           ("algebra", False, 600.0, 2)                           # markers not counted
    assert old["started_at"] == datetime.fromtimestamp(1_000.0).strftime("%Y-%m-%d %H:%M:%S")
    new = body[0]
    assert new["open"] is True and new["ended"] is None and new["ended_at"] is None


def test_sessions_limit(tmp_path):
    app, s1, s2 = sessions_app(tmp_path)
    status, body = call(app, "/sessions", query=b"limit=1")
    assert status == 200 and [s["id"] for s in body] == [s2]


def test_session_events_in_time_order(tmp_path):
    app, s1, _ = sessions_app(tmp_path)
    status, body = call(app, f"/sessions/{s1}/events")
    assert status == 200
    assert body["session"]["topic"] == "algebra"
    assert [(e["source"], e["event"], e["value"]) for e in body["events"]] == [
        ("session", "session_start", None), ("camera", "present", None),
        ("camera", "absent", None), ("session", "session_end", 600.0)]
    assert all(len(e["time"]) == 8 for e in body["events"])     # "HH:MM:SS"


def test_unknown_or_invalid_session_id(tmp_path):
    app, _, _ = sessions_app(tmp_path)
    status, body = call(app, "/sessions/99/events")
    assert status == 404 and body["detail"] == "session 99 not found"
    assert call(app, "/sessions/abc/events")[0] == 422


def test_session_data_is_private_to_the_pi(tmp_path):
    app, s1, _ = sessions_app(tmp_path)
    for path in ("/sessions", f"/sessions/{s1}/events", "/stream"):
        assert call(app, path, client_host="192.168.1.42")[0] == 403, path
    assert call(app, "/sessions", client_host="::1")[0] == 200   # IPv6 localhost is fine


def test_overlay_draws_head_direction_and_angles():
    img = np.zeros((240, 320, 3), np.uint8)
    points = [(140, 100), (180, 100), (160, 120), (145, 140), (175, 140)]
    draw_overlay(img, {"presence": {"present": True, "confidence": 0.9, "box": (130, 80, 60, 80),
                                    "points": points},
                       "headpose": {"ok": True, "yaw": 30.0, "pitch": 0.0, "roll": 0.0}})
    assert img[120, 175].max() > 0          # direction line to the right of the nose (yaw > 0)
    assert img[225:, :200].max() > 0        # angle text at the bottom


def test_overlay_draws_eye_points_scaled_and_ear_text():
    img = np.zeros((240, 320, 3), np.uint8)
    eye_pts = [(300, 200)] * 6 + [(340, 200)] * 6          # full-frame (640 wide) pixels
    eyes = {"ok": True, "ear_right": 0.3, "ear_left": 0.29, "baseline": None,
            "baseline_progress": 0.4, "points": eye_pts, "frame_w": 640}
    draw_overlay(img, {"presence": {"present": True, "confidence": 0.9, "box": (130, 80, 60, 80)},
                       "eyes": eyes})
    assert img[100, 150].max() > 0 and img[100, 170].max() > 0   # points at half scale
    assert img[205:222, :200].max() > 0                           # EAR line above the angles
    off = np.zeros_like(img)
    draw_overlay(off, {"presence": {"present": True, "confidence": 0.9, "box": None},
                       "eyes": {"ok": False}})
    assert off[205:222].max() == 0                               # failed fit: nothing drawn


def test_overlay_shows_blink_count_top_right():
    img = np.zeros((240, 320, 3), np.uint8)
    draw_overlay(img, {"presence": {"present": True, "confidence": 0.9, "box": None},
                       "blink": {"ok": True, "count": 7, "in_dip": False, "blink": None}})
    assert img[2:18, 230:].max() > 0                      # counter in the top-right corner
    plain = np.zeros_like(img)
    draw_overlay(plain, {"presence": {"present": True, "confidence": 0.9, "box": None}})
    assert plain[2:18, 230:].max() == 0                   # blink off: no counter


def test_overlay_shows_lid_gap_and_the_blink_k():
    img = np.zeros((240, 320, 3), np.uint8)
    eyes = {"ok": True, "ear_right": 0.3, "ear_left": 0.29, "baseline": 0.25, "points": [],
            "frame_w": 640, "lid_gap_right": 0.3, "lid_gap_left": None}
    pres = {"present": True, "confidence": 0.9, "box": None}
    draw_overlay(img, {"presence": pres, "eyes": eyes})
    assert img[190:205, :200].max() > 0              # "gap .." line above the EAR line
    with_k = np.zeros_like(img)
    draw_overlay(with_k, {"presence": pres, "eyes": {**eyes, "lid_gap_right": None},
                          "blink": {"ok": True, "count": 0, "k": 0.87, "k_adapted": True}})
    assert with_k[190:205, :200].max() > 0           # "k 0.87 learned"
    bare = np.zeros_like(img)
    draw_overlay(bare, {"presence": pres, "eyes": {**eyes, "lid_gap_right": None}})
    assert bare[190:205, :200].max() == 0            # nothing to show: no line


def test_overlay_shows_perclos_and_turns_red_on_a_long_closure():
    pres = {"present": True, "confidence": 0.9, "box": None}
    img = np.zeros((240, 320, 3), np.uint8)
    draw_overlay(img, {"presence": pres, "drowsy": {"ok": True, "count": 0, "perclos": 0.04, "closed_ms": 0.0}})
    assert img[18:34, 220:].max() > 0                    # "PERCLOS 4%" under the blink counter
    assert img[18:34, 220:, 0].max() > img[18:34, 220:, 2].max()   # cyan (BGR: blue > red)
    red = np.zeros_like(img)
    draw_overlay(red, {"presence": pres, "drowsy": {"ok": True, "count": 1, "perclos": None, "closed_ms": 1200.0}})
    patch = red[18:34, 150:]
    assert patch[:, :, 2].max() > patch[:, :, 0].max()             # red text (BGR), "closed 1.2s"
    plain = np.zeros_like(img)
    draw_overlay(plain, {"presence": pres})
    assert plain[18:34, 150:].max() == 0                 # drowsy off: nothing
