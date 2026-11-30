"""Tests for the single-slot Camera, using a fake camera (no hardware, no images)."""

import time

import numpy as np

from tracker.capture import Camera

W, H = 8, 6  # tiny synthetic frames


class FakeCapture:
    """Mimics cv2.VideoCapture: every read() returns a frame filled with its number."""

    def __init__(self, delay: float = 0.0):
        self.n = 0
        self.delay = delay
        self.released = False

    def grab(self):
        return True

    def read(self, image=None):
        if self.delay:
            time.sleep(self.delay)
        self.n += 1
        if image is None:
            image = np.empty((H, W, 3), np.uint8)
        image.fill(self.n % 256)
        return True, image

    def release(self):
        self.released = True


def make_camera(fake):
    cam = Camera(width=W, height=H, open_source=lambda: fake)
    cam._open()  # open + allocate buffers, but drive capture by hand (no thread)
    return cam


def test_no_frame_before_first_capture():
    cam = make_camera(FakeCapture())
    assert cam.get_latest() is None


def test_slot_keeps_only_newest_and_counts_dropped():
    fake = FakeCapture()
    cam = make_camera(fake)
    for _ in range(3):
        cam._capture_once()

    frame, _, seq = cam.get_latest()
    assert seq == 3
    assert (frame == fake.n % 256).all()        # newest frame, not an old one
    assert cam.stats()["dropped"] == 2          # frames 1 and 2 overwritten unread


def test_reading_twice_does_not_count_as_dropped():
    cam = make_camera(FakeCapture())
    cam._capture_once()
    cam.get_latest()
    cam.get_latest()                            # same frame again: not a drop
    cam._capture_once()
    cam.get_latest()
    assert cam.stats() == {"captured": 2, "dropped": 0, "read_errors": 0}


def test_get_latest_copies_into_callers_buffer():
    cam = make_camera(FakeCapture())
    cam._capture_once()
    out = np.zeros((H, W, 3), np.uint8)
    frame, _, _ = cam.get_latest(out)
    assert frame is out                         # reuses the caller's buffer
    assert frame is not cam._slot               # it's a copy, not the internal slot
    cam._capture_once()                         # camera moves on...
    assert (out == 1).all()                     # ...caller's copy is untouched


def test_buffers_are_reused_not_reallocated():
    cam = make_camera(FakeCapture())
    buffers = {id(cam._slot), id(cam._back)}
    for _ in range(20):
        cam._capture_once()
    assert {id(cam._slot), id(cam._back)} == buffers


def test_thread_runs_and_stops_cleanly():
    fake = FakeCapture(delay=0.001)
    with Camera(width=W, height=H, open_source=lambda: fake) as cam:
        deadline = time.monotonic() + 2
        while cam.get_latest() is None and time.monotonic() < deadline:
            time.sleep(0.005)
        assert cam.get_latest() is not None
    assert fake.released
    assert cam._thread is None
