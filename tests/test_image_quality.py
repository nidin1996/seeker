"""Tests for analytics/image_quality.py (light meter): synthetic frames and a fake camera.
No camera, no images saved."""

import numpy as np
import pytest

from analytics.image_quality import (METER_CONTROLS, centre, classify, describe, light_level,
                                     measure)


def frame(level, h=480, w=640, border=0):
    """BGR frame: `level` in the centre, `border` around it."""
    f = np.full((h, w, 3), border, np.uint8)
    f[h // 4: h - h // 4, w // 4: w - w // 4] = level
    return f


def test_level_is_the_centre_mean_not_the_border():
    m = light_level([frame(120, border=10), frame(140, border=250)])
    assert m == {"level": 130.0, "clipped": 0.0, "frames": 2}
    assert centre(np.zeros((480, 640))).shape == (240, 320)


def test_clipped_share_and_grey_frames():
    g = np.full((100, 100), 255, np.uint8)
    g[25:75, 25:50] = 100                                   # half the centre is not clipped
    assert light_level([g])["clipped"] == pytest.approx(0.5)


def test_no_frames_is_an_error():
    with pytest.raises(RuntimeError):
        light_level([])


def test_classify_by_boundary_and_clipping():
    assert classify(130, 0.0, None) is None                 # no boundary yet
    assert classify(130, 0.0, 80) == "bright" and classify(40, 0.0, 80) == "dim"
    assert classify(60, 0.5, 80) == "bright"                # heavy clipping only in plenty of light
    assert "light_boundary" in describe({"level": 50, "clipped": 0}, None)
    assert describe({"level": 50, "clipped": 0}, 80.0).endswith("dim (boundary 80)")


class FakeCap:
    def __init__(self, level, fail=False):
        self.level, self.fail, self.grabs, self.released = level, fail, 0, False

    def grab(self):
        self.grabs += 1
        return True

    def read(self):
        if self.fail:
            raise RuntimeError("camera unplugged")
        return True, frame(self.level)

    def release(self):
        self.released = True


def test_measure_settles_reads_30_frames_and_restores_the_camera():
    cap, restored, t = FakeCap(77), [], {"now": 0.0}

    def mono():
        t["now"] += 0.1
        return t["now"]
    m = measure("/dev/video0", {"auto_exposure": 3}, open_fn=lambda: cap, set_fn=restored.append, mono=mono)
    assert m["level"] == 77.0 and m["frames"] == 30
    assert cap.grabs >= 8 and cap.released                  # ~1 s of frames discarded first
    assert restored == [{"auto_exposure": 3}]


def test_camera_is_restored_after_an_error():
    cap, restored = FakeCap(77, fail=True), []
    with pytest.raises(RuntimeError):
        measure("/dev/video0", {"auto_exposure": 3}, open_fn=lambda: cap, set_fn=restored.append,
                mono=iter(range(100)).__next__)
    assert restored == [{"auto_exposure": 3}] and cap.released


def test_meter_uses_a_fixed_exposure_set_in_a_safe_order():
    assert list(METER_CONTROLS)[0] == "auto_exposure" and METER_CONTROLS["auto_exposure"] == 1
    assert METER_CONTROLS["exposure_time_absolute"] == 300 and METER_CONTROLS["gain"] == 0
