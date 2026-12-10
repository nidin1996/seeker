"""Tests for the single-slot Camera, using a fake camera (no hardware, no images)."""

import time

import subprocess

import cv2
import numpy as np
import pytest

from tracker.capture import Camera, camera_settings, open_camera, set_controls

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


# --- settings from config.yaml (no hardware) ----------------------------------------------
class PropCapture:
    """Mimics cv2.VideoCapture's set/get; `gives` is the size the 'camera' really delivers."""

    def __init__(self, gives=None):
        self.props, self.gives, self.released = {}, gives, False

    def isOpened(self):
        return True

    def set(self, prop, value):
        self.props[prop] = value
        return True

    def get(self, prop):
        if self.gives and prop in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT):
            return self.gives[0] if prop == cv2.CAP_PROP_FRAME_WIDTH else self.gives[1]
        return self.props.get(prop, 0)

    def release(self):
        self.released = True


def test_camera_settings_merge_config_over_defaults_and_check_values():
    s = camera_settings({"camera": {"width": 1920, "height": 1080, "fourcc": "MJPG",
                                    "controls": {"exposure_dynamic_framerate": 0}}})
    assert (s["device"], s["width"], s["height"], s["fps"], s["fourcc"]) == ("/dev/video0", 1920, 1080, 30, "MJPG")
    assert s["controls"] == {"exposure_dynamic_framerate": 0}
    assert camera_settings(None)["fourcc"] == "YUYV"
    with pytest.raises(ValueError):
        camera_settings({"camera": {"fourcc": "MJPEG"}})
    with pytest.raises(ValueError):
        camera_settings({"camera": {"fps": 0}})


def test_open_camera_applies_format_size_fps_then_controls_in_order():
    calls = []
    run = lambda cmd, **kw: calls.append(cmd) or subprocess.CompletedProcess(cmd, 0, "", "")
    cap = PropCapture()
    open_camera("/dev/video9", 1920, 1080, "MJPG", 30,
                {"auto_exposure": 1, "exposure_time_absolute": 200}, run=run, capture=cap)
    assert cap.props[cv2.CAP_PROP_FOURCC] == cv2.VideoWriter_fourcc(*"MJPG")
    assert (cap.props[cv2.CAP_PROP_FRAME_WIDTH], cap.props[cv2.CAP_PROP_FRAME_HEIGHT]) == (1920, 1080)
    assert cap.props[cv2.CAP_PROP_FPS] == 30 and cap.props[cv2.CAP_PROP_BUFFERSIZE] == 2   # 1 halved the fps
    assert calls == [["v4l2-ctl", "-d", "/dev/video9", "-c", "auto_exposure=1"],      # one at a time,
                     ["v4l2-ctl", "-d", "/dev/video9", "-c", "exposure_time_absolute=200"]]   # in order


def test_open_camera_refuses_a_size_the_camera_does_not_give():
    cap = PropCapture(gives=(640, 480))
    with pytest.raises(RuntimeError, match="640x480, not the requested 1920x1080"):
        open_camera("/dev/video9", 1920, 1080, "YUYV", capture=cap)
    assert cap.released                                               # no silent fallback


def test_a_refused_control_is_reported_but_does_not_stop_the_camera(capsys):
    run = lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, "", "Permission denied")
    assert set_controls("/dev/video9", {"exposure_time_absolute": 200}, run) == \
        ["exposure_time_absolute=200: Permission denied"]
    assert "control not set" in capsys.readouterr().err
    assert set_controls("/dev/video9", {}, run) == []


def test_camera_from_config_has_the_capture_shape():
    cam = Camera.from_config({"camera": {"width": 1920, "height": 1080, "fourcc": "MJPG"}})
    assert cam.shape == (1080, 1920, 3) and cam.fourcc == "MJPG" and cam.fps == 30 and cam.buffers == 2
