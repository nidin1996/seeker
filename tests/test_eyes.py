"""Tests for tracker/detectors/eyes.py: synthetic points and a fake Face Mesh net, no camera."""

import numpy as np
import pytest

from tracker.detectors.eyes import (LEFT_EYE, LEFT_LID, RIGHT_EYE, RIGHT_LID, EyesDetector, OpenEyeBaseline,
                                   crop_matrix, eye_aspect_ratio, eye_darkness, lid_gap)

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


class FakeMesh:
    """Stands in for the cv2.dnn Face Mesh net: 468 points in 192x192 crop pixels with
    both eyes set, plus the face-score logit. Records what it was given."""
    def __init__(self, opening=9.0, face_logit=5.0):
        self.inputs, self.opening, self.face_logit = [], opening, face_logit

    def getUnconnectedOutLayersNames(self):
        return ("conv2d_21", "conv2d_31")

    def setInput(self, blob):
        self.inputs.append(blob.copy())

    def forward(self, names):
        pts = np.zeros((468, 3), np.float32)
        pts[RIGHT_EYE, :2] = eye(66, 80, 30, self.opening)
        pts[LEFT_EYE, :2] = eye(126, 80, 30, self.opening)
        for (up, low, _, _), cx in ((RIGHT_LID, 66), (LEFT_LID, 126)):   # middle of the lids
            pts[up, :2], pts[low, :2] = (cx, 80 - self.opening / 2), (cx, 80 + self.opening / 2)
        return [pts.reshape(1, 1404, 1, 1), np.array([[[[self.face_logit]]]], np.float32)]


BOX = (200, 120, 160, 128)          # face box in frame pixels: crop side 240 -> scale 0.8


def test_detector_crops_face_into_model_input_and_maps_points_back():
    frame = np.zeros((480, 640, 3), np.uint8)
    frame[:, :, 2] = 255                                # pure red in BGR
    fake = FakeMesh()
    det = EyesDetector(baseline_s=1, net=fake)
    out = det.process(frame, 0.0, {"face_box": BOX, "away": False})
    blob = fake.inputs[0]
    assert blob.shape == (1, 3, 192, 192) and blob.dtype == np.float32
    assert blob[0, 0, 96, 96] == pytest.approx(1.0)     # channel 0 = R, scaled to 0..1
    assert blob[0, 2, 96, 96] == 0.0
    assert out["ok"] and out["ear_left"] == pytest.approx(0.3) and out["ear_right"] == pytest.approx(0.3)
    assert out["ear"] == pytest.approx(0.3) and out["baseline"] is None
    assert out["face_score"] > 0.99 and out["frame_w"] == 640 and out["ms"] >= 0
    # crop centre (96, 96) = box centre (280, 184); crop px -> frame px divides by 0.8
    px, py = out["points"][0]                           # right eye outer corner, crop (51, 80)
    assert px == pytest.approx(280 + (51 - 96) / 0.8) and py == pytest.approx(184 + (80 - 96) / 0.8)
    assert len(out["points"]) == 12


def test_detector_reuses_its_buffers():
    fake = FakeMesh()
    det = EyesDetector(net=fake)
    crop, blob = det._crop, det._blob
    for i in range(3):
        det.process(FRAME, i / 15, {"face_box": BOX})
    assert det._crop is crop and det._blob is blob


def test_detector_skips_without_face_box_and_when_model_sees_no_face():
    fake = FakeMesh()
    det = EyesDetector(net=fake)
    assert det.process(FRAME, 0.0, {})["ok"] is False
    assert fake.inputs == []                            # no face box: model not run
    assert EyesDetector(net=FakeMesh(face_logit=-3.0)).process(
        FRAME, 0.0, {"face_box": BOX})["ok"] is False   # face score 0.05


def test_detector_baseline_ready_once_then_reset():
    det = EyesDetector(baseline_s=1, net=FakeMesh(opening=7.5))
    outs = [det.process(FRAME, i / 15, {"face_box": BOX}) for i in range(20)]
    assert sum(o["baseline_new"] for o in outs) == 1
    assert outs[-1]["baseline"] == pytest.approx(0.25)
    det.reset_baseline()
    assert det.process(FRAME, 5.0, {"face_box": BOX})["baseline"] is None


def test_off_screen_frames_do_not_feed_the_baseline():
    det = EyesDetector(baseline_s=1, net=FakeMesh())
    for i in range(30):
        out = det.process(FRAME, i / 15, {"face_box": BOX, "away": True})
    assert out["ok"] and out["baseline"] is None and out["baseline_progress"] == 0.0


def test_real_model_runs_if_downloaded():
    """The real Face Mesh through cv2.dnn: right output, no crash on a blank frame."""
    from tracker.detectors.eyes import DEFAULT_MESH, PROJECT_ROOT
    if not (PROJECT_ROOT / DEFAULT_MESH).exists():
        pytest.skip("models/face_landmark.tflite not downloaded")
    out = EyesDetector().process(FRAME, 0.0, {"face_box": BOX})
    assert out["ok"] is False or 0 <= out["ear"] < 2   # black frame: usually "no face"


def test_missing_model_file_gives_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="get_models"):
        EyesDetector(mesh_model=str(tmp_path / "nope.tflite"))


# --- candidate measures (lid_gap, eye_dark) and the level crop -----------------------------
def test_lid_gap_is_middle_opening_over_width():
    pts = {159: (10, 4), 145: (10, 13), 33: (-5, 8), 133: (25, 8)}
    assert lid_gap(pts, RIGHT_LID) == pytest.approx(9 / 30)
    assert lid_gap({159: (0, 0), 145: (0, 1), 33: (3, 3), 133: (3, 3)}, RIGHT_LID) is None


def test_eye_darkness_open_vs_closed_and_lighting_cancels():
    def crop(iris, skin=180):
        img = np.full((192, 192, 3), skin, np.uint8)
        if iris is not None:
            img[76:85, 60:73] = iris                    # dark iris/pupil around the eye centre
        return img
    corners = ((51, 80), (81, 80))                      # eye width 30, centre (66, 80)
    open_ = eye_darkness(crop(40), *corners)
    closed = eye_darkness(crop(None), *corners)
    assert open_ > 0.5 and abs(closed) < 0.02
    dim = eye_darkness((crop(40).astype(np.float32) * 0.5).astype(np.uint8), *corners)
    assert dim == pytest.approx(open_, abs=0.02)        # half the light: same value
    assert eye_darkness(crop(40), (0, 190), (1, 190)) is None   # eye too small


def test_crop_matrix_levels_the_eye_line_and_centres_the_face():
    box = (200, 120, 160, 128)
    tilted = ((250, 150), (310, 180))                   # eye line tilted ~26.6 degrees
    M = crop_matrix(box, tilted)
    a, b = (M[:, :2] @ np.array(p, float) + M[:, 2] for p in tilted)
    assert a[1] == pytest.approx(b[1], abs=1e-3)        # level after the warp
    assert np.linalg.norm(b - a) == pytest.approx(np.hypot(60, 30) * 0.8, rel=1e-4)   # scale 0.8
    centre = M[:, :2] @ np.array([280.0, 184.0]) + M[:, 2]
    assert centre == pytest.approx([96, 96])
    assert crop_matrix(box) == pytest.approx(np.float32([[0.8, 0, 96 - 224], [0, 0.8, 96 - 147.2]]))


def test_detector_returns_the_candidate_measures_and_maps_points_back_when_tilted():
    frame = np.full((480, 640, 3), 180, np.uint8)
    det = EyesDetector(net=FakeMesh())
    tilted = ((250, 150), (310, 180))
    out = det.process(frame, 0.0, {"face_box": BOX, "eye_line": tilted})
    assert out["lid_gap_right"] == pytest.approx(0.3) and out["lid_gap_left"] == pytest.approx(0.3)
    assert out["eye_dark_right"] == pytest.approx(0.0, abs=0.02)   # uniform frame: nothing dark
    M = crop_matrix(BOX, tilted)
    back = np.array(out["points"][0])
    assert M[:, :2] @ back + M[:, 2] == pytest.approx([51, 80], abs=1e-3)   # round trip
