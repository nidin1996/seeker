"""Tests for tracker/detectors/eyes.py: synthetic points and a fake LBF, no images, no camera."""

import numpy as np
import pytest

from tracker.detectors.eyes import EyesDetector, OpenEyeBaseline, eye_aspect_ratio

FRAME = np.zeros((480, 640, 3), np.uint8)


def eye(cx, cy, width=30.0, opening=9.0):
    """6 EAR points of an eye: corners at +-width/2, lids at +-opening/2."""
    hw, ho = width / 2, opening / 2
    return [(cx - hw, cy), (cx - hw / 3, cy - ho), (cx + hw / 3, cy - ho),
            (cx + hw, cy), (cx + hw / 3, cy + ho), (cx - hw / 3, cy + ho)]


def test_ear_is_opening_over_width():
    assert eye_aspect_ratio(eye(0, 0, 30, 9)) == pytest.approx(0.3)
    assert eye_aspect_ratio(eye(0, 0, 30, 3)) == pytest.approx(0.1)


def test_ear_does_not_depend_on_distance_or_position():
    near = eye_aspect_ratio(eye(100, 100, 60, 18))
    far = eye_aspect_ratio(eye(400, 300, 20, 6))
    assert near == pytest.approx(far) == pytest.approx(0.3)


def test_ear_of_degenerate_eye_is_none():
    assert eye_aspect_ratio([(5, 5)] * 6) is None


def test_baseline_is_median_and_ignores_blinks():
    b = OpenEyeBaseline(window_s=120)
    t, done = 0.0, False
    while not done:
        ear = 0.1 if int(t * 15) % 25 == 0 else 0.3   # a closed-eye frame every ~1.7 s
        done = b.add(t, ear)
        t += 1 / 15
    assert b.value == pytest.approx(0.3)
    assert 119.9 <= t <= 120.2                          # ready after 120 s of face time


def test_baseline_does_not_count_time_without_face_or_off_screen():
    b = OpenEyeBaseline(window_s=10)
    for i in range(100):                                # 6.6 s with a face
        b.add(i / 15, 0.3)
    for i in range(100):                                # off screen: samples skipped
        b.add(10 + i / 15, 0.15, use=False)
    b.add(60.0, 0.3)                                    # 40+ s gap: not counted
    assert not b.ready and 0.6 < b.progress < 0.7
    for i in range(1, 60):
        b.add(60 + i / 15, 0.3)
    assert b.ready and b.value == pytest.approx(0.3)    # the 0.15 samples never got in


def test_baseline_reset_starts_over():
    b = OpenEyeBaseline(window_s=1)
    for i in range(20):
        b.add(i / 15, 0.3)
    assert b.ready
    b.reset()
    assert b.value is None and b.progress == 0.0


class FakeLBF:
    """Stands in for cv2.face FacemarkLBF: 68 points with both eyes set."""
    def __init__(self, opening=9.0, ok=True):
        self.calls, self.opening, self.ok = [], opening, ok

    def fit(self, gray, boxes):
        self.calls.append((gray.shape, boxes.tolist()))
        pts = np.zeros((68, 2), np.float32)
        pts[36:42] = eye(260, 200, 30, self.opening)
        pts[42:48] = eye(380, 200, 30, self.opening)
        return self.ok, [pts.reshape(1, 68, 2)]


def test_detector_fits_lbf_in_face_box_on_full_frame():
    fake = FakeLBF()
    det = EyesDetector(baseline_s=1, facemark=fake)
    out = det.process(FRAME, 0.0, {"face_box": (200, 120, 160, 190), "away": False})
    assert fake.calls == [((480, 640), [[200, 120, 160, 190]])]
    assert out["ok"] and out["ear_left"] == pytest.approx(0.3) and out["ear_right"] == pytest.approx(0.3)
    assert out["ear"] == pytest.approx(0.3) and out["baseline"] is None
    assert len(out["points"]) == 12 and out["frame_w"] == 640 and out["ms"] >= 0


def test_detector_skips_without_face_box_and_on_failed_fit():
    fake = FakeLBF()
    det = EyesDetector(facemark=fake)
    assert det.process(FRAME, 0.0, {})["ok"] is False
    assert fake.calls == []
    assert EyesDetector(facemark=FakeLBF(ok=False)).process(
        FRAME, 0.0, {"face_box": (1, 1, 50, 50)})["ok"] is False


def test_detector_baseline_ready_once_then_reset():
    det = EyesDetector(baseline_s=1, facemark=FakeLBF(opening=7.5))
    outs = [det.process(FRAME, i / 15, {"face_box": (200, 120, 160, 190)}) for i in range(20)]
    assert sum(o["baseline_new"] for o in outs) == 1
    assert outs[-1]["baseline"] == pytest.approx(0.25)
    det.reset_baseline()
    assert det.process(FRAME, 5.0, {"face_box": (200, 120, 160, 190)})["baseline"] is None


def test_off_screen_frames_do_not_feed_the_baseline():
    det = EyesDetector(baseline_s=1, facemark=FakeLBF())
    for i in range(30):
        out = det.process(FRAME, i / 15, {"face_box": (200, 120, 160, 190), "away": True})
    assert out["ok"] and out["baseline"] is None and out["baseline_progress"] == 0.0


def test_missing_model_file_gives_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="get_models"):
        EyesDetector(lbf_model=str(tmp_path / "nope.yaml"))
