"""Tests for tracker/pipeline.py with a fake camera (synthetic frames, no hardware)."""

import cv2
import numpy as np

import pytest

from tracker.pipeline import Pipeline, load_config, load_detectors, processing_size

SRC = (48, 64, 3)  # small synthetic "camera" frame (h, w, c)
W, H = 32, 24      # processing size


class FakeCamera:
    """Mimics Camera.get_latest(out): a gradient frame whose values change with seq."""

    def __init__(self):
        self.seq = 0
        rng = np.random.default_rng(0)
        self.base = rng.integers(0, 200, SRC, dtype=np.uint8)

    def advance(self):
        self.seq += 1

    def frame(self):
        return (self.base + self.seq).astype(np.uint8)

    def get_latest(self, out=None):
        if self.seq == 0:
            return None
        if out is None:
            out = self.frame()
        else:
            np.copyto(out, self.frame())
        return out, float(self.seq), self.seq


def make(reuse=True):
    cam = FakeCamera()
    return cam, Pipeline(cam, W, H, reuse=reuse, src_shape=SRC)


def test_no_frame_returns_none():
    _, pipe = make()
    assert pipe.step() is None


def test_output_shapes_and_values():
    cam, pipe = make()
    cam.advance()
    r = pipe.step()
    assert r["seq"] == 1 and r["ms"] >= 0
    assert pipe.small.shape == (H, W, 3) and pipe.small.dtype == np.uint8
    assert pipe.gray.shape == (H, W) and pipe.gray.dtype == np.uint8
    expected_small = cv2.resize(cam.frame(), (W, H), interpolation=cv2.INTER_AREA)
    np.testing.assert_array_equal(pipe.small, expected_small)
    np.testing.assert_array_equal(pipe.gray, cv2.cvtColor(expected_small, cv2.COLOR_BGR2GRAY))


def test_same_frame_is_not_processed_twice():
    cam, pipe = make()
    cam.advance()
    assert pipe.step() is not None
    assert pipe.step() is None        # no new frame yet
    cam.advance()
    assert pipe.step()["seq"] == 2


def test_reuse_writes_into_the_same_buffers():
    cam, pipe = make(reuse=True)
    frame, small, gray = pipe.frame, pipe.small, pipe.gray
    for _ in range(5):
        cam.advance()
        pipe.step()
    assert pipe.frame is frame and pipe.small is small and pipe.gray is gray
    # ...and the original arrays really hold the newest result (dst= was honoured).
    expected = cv2.resize(cam.frame(), (W, H), interpolation=cv2.INTER_AREA)
    np.testing.assert_array_equal(small, expected)


def test_alloc_mode_makes_new_arrays_each_frame():
    cam, pipe = make(reuse=False)
    cam.advance()
    pipe.step()
    first = pipe.small
    cam.advance()
    pipe.step()
    assert pipe.small is not first


def test_config_has_pipeline_settings():
    cfg = load_config()
    assert 5 <= cfg["pipeline"]["fps"] <= 10      # CLAUDE.md budget
    assert processing_size(cfg) == (320, 240)     # 640x480 / downsample 2


def test_processing_size_is_capture_size_over_downsample():
    cam = {"camera": {"width": 1920, "height": 1080}}
    assert processing_size({**cam, "pipeline": {"downsample": 3}}) == (640, 360)
    assert processing_size({**cam, "pipeline": {"downsample": 6}}) == (320, 180)
    assert processing_size({**cam, "pipeline": {"downsample": 12}}) == (160, 90)
    assert processing_size({"pipeline": {"width": 300, "height": 200}}) == (300, 200)   # older form
    with pytest.raises(ValueError):
        processing_size({"pipeline": {"downsample": 0.5}})


def test_copy_small_returns_a_copy_and_seq():
    cam, pipe = make()
    out = np.empty((H, W, 3), np.uint8)
    assert pipe.copy_small(out) == (0, {})    # no frame yet
    cam.advance()
    pipe.step()
    seq, results = pipe.copy_small(out)
    assert (seq, results) == (1, {})          # no detectors configured
    np.testing.assert_array_equal(out, pipe.small)
    assert out is not pipe.small and out is not pipe.display   # caller owns its copy


def test_background_thread_processes_and_stops():
    import time
    cam, pipe = make()
    cam.advance()
    pipe.start(fps=200)
    deadline = time.monotonic() + 2
    while pipe.last_seq == 0 and time.monotonic() < deadline:
        time.sleep(0.005)
    pipe.stop()
    assert pipe.last_seq == 1
    assert pipe._thread is None


class FakeDetector:
    """Records what it was given; reports the frame's mean value as its 'confidence'."""
    name = "fake"

    def __init__(self):
        self.seen = []

    def process(self, frame, ts, ctx=None):
        self.seen.append((frame.shape, ts))
        return {"confidence": float(frame.mean()), "ms": 0.1}


def test_detectors_run_on_small_frame_and_results_match_published_frame():
    cam = FakeCamera()
    det = FakeDetector()
    pipe = Pipeline(cam, W, H, src_shape=SRC, detectors=[det])
    out = np.empty((H, W, 3), np.uint8)
    for _ in range(3):
        cam.advance()
        r = pipe.step()
        seq, results = pipe.copy_small(out)
        assert seq == r["seq"]
        # the published results were computed from exactly the published frame
        assert results["fake"]["confidence"] == pytest.approx(float(out.mean()))
    assert det.seen == [((H, W, 3), 1.0), ((H, W, 3), 2.0), ((H, W, 3), 3.0)]


def test_load_detectors_only_loads_enabled_ones():
    assert load_detectors({"presence": {"enabled": False}}, (W, H)) == []
    assert load_detectors(None, (W, H)) == []
    with pytest.raises(ValueError):
        load_detectors({"teleport": {"enabled": True}}, (W, H))


def test_config_enables_presence_with_a_model():
    det = load_config()["detectors"]["presence"]
    assert det["enabled"] is True
    assert det["model"].endswith(".onnx")
    assert 0 < det["min_confidence"] < 1


def test_opencv_threads_option():
    import cv2
    from tracker.pipeline import apply_opencv_threads
    n = load_config()["pipeline"]["opencv_threads"]
    assert isinstance(n, int) and 1 <= n <= 4       # Pi 4 has 4 cores
    before = cv2.getNumThreads()
    try:
        assert apply_opencv_threads(2) == 2
        assert apply_opencv_threads(None) == 2      # None = leave as is
    finally:
        cv2.setNumThreads(before)


def test_on_result_callbacks_get_each_result_and_errors_dont_stop_the_pipeline(capsys):
    cam = FakeCamera()
    got = []

    def broken(result):
        raise RuntimeError("consumer bug")

    pipe = Pipeline(cam, W, H, src_shape=SRC, on_result=[broken, got.append])
    for _ in range(3):
        cam.advance()
        assert pipe.step() is not None
    assert [r["seq"] for r in got] == [1, 2, 3]   # later callbacks still run
    assert "consumer bug" in capsys.readouterr().err


def test_full_frame_reaches_detectors_but_is_not_published():
    seen = {}

    class Peek:
        name = "peek"

        def process(self, frame, ts, ctx=None):
            seen["full"] = ctx.get("_frame").shape
            return {"ok": True}

    cam = FakeCamera()
    pipe = Pipeline(cam, W, H, src_shape=SRC, detectors=[Peek()])
    cam.advance()
    r = pipe.step()
    assert seen["full"] == SRC                       # detectors see the full-resolution frame
    assert "_frame" not in r["results"] and "_frame" not in pipe.copy_small(np.empty((H, W, 3), np.uint8))[1]


# --- eye path (EyePath) -------------------------------------------------------------
class FakeFace:
    """Face path result: YuNet box in processing-size pixels + head pose."""
    name = "presence"

    def __init__(self, present=True, away=False):
        self.present, self.away = present, away

    def process(self, frame, ts, ctx=None):
        return {"present": self.present, "box": (4, 3, 8, 10) if self.present else None,
                "points": [(5, 6), (9, 7), (7, 8), (6, 10), (8, 10)] if self.present else None}


class FakeHead:
    name = "headpose"

    def process(self, frame, ts, ctx=None):
        return {"ok": True, "away": True}


class FakeEyes:
    name = "eyes"

    def __init__(self):
        self.seen = []

    def process(self, frame, ts, ctx=None):
        self.seen.append((frame.shape, ts, ctx["face_box"], ctx["away"]))
        return {"ok": True, "ear": 0.3}


def make_eye_path(present=True, max_box_age_s=0.5):
    from tracker.pipeline import EyePath
    cam = FakeCamera()
    face = Pipeline(cam, W, H, src_shape=SRC, detectors=[FakeFace(present), FakeHead()])
    eyes = FakeEyes()
    got = []
    return cam, face, eyes, EyePath(cam, face, [eyes], on_result=[got.append],
                                    max_box_age_s=max_box_age_s, src_shape=SRC), got


def test_eye_path_uses_face_box_scaled_to_full_frame():
    cam, face, eyes, path, got = make_eye_path()
    cam.advance()
    face.step()
    r = path.step()
    # box (4, 3, 8, 10) at 32x24 -> x2 at the 64x48 full frame; head away passed on
    assert eyes.seen == [(SRC, 1.0, (8, 6, 16, 20), True)]
    assert r["path"] == "eye" and r["results"]["eyes"]["ear"] == 0.3 and got == [r]
    assert path.step() is None                      # same camera frame: not processed twice
    out = np.empty((H, W, 3), np.uint8)
    assert face.copy_small(out)[1]["eyes"]["ear"] == 0.3   # eye result reaches /stream


def test_eye_path_runs_faster_than_face_path_on_the_latest_box():
    cam, face, eyes, path, _ = make_eye_path(max_box_age_s=5)   # fake frames are 1 s apart
    cam.advance()
    face.step()                                     # face path: frame 1 only
    for _ in range(3):
        cam.advance()
        path.step()                                 # eye path: frames 2, 3, 4
    assert [s[1] for s in eyes.seen] == [2.0, 3.0, 4.0]
    s = path.stats()
    assert s["frames"] == s["face_frames"] == 3 and s["ms_p50"] >= 0


def test_eye_path_skips_without_a_recent_face():
    cam, face, eyes, path, got = make_eye_path(present=False)
    cam.advance()
    face.step()
    assert path.step()["results"] == {} and eyes.seen == []

    cam, face, eyes, path, got = make_eye_path()
    cam.advance()
    face.step()                                     # face at ts 1.0
    cam.seq = 5                                     # eye frame at ts 5.0: box 4 s old
    path.step()
    assert eyes.seen == []
    assert path.stats() == {"frames": 1, "face_frames": 0, "ms_p50": None, "ms_p95": None}


def test_split_detectors_and_eyes_need_presence():
    from tracker.pipeline import split_detectors
    eyes, face = FakeEyes(), FakeFace()
    assert split_detectors([face, eyes]) == ([face], [eyes])
    with pytest.raises(ValueError, match="presence"):
        load_detectors({"eyes": {"enabled": True, "facemark": object()}}, (W, H))


def test_blink_runs_on_the_eye_path_after_eyes_and_needs_eyes():
    from tracker.pipeline import split_detectors
    loaded = load_detectors({"blink": {"enabled": True}, "eyes": {"enabled": True, "net": FakeNet()},
                             "presence": {"enabled": True}}, (320, 240))
    face, eye = split_detectors(loaded)
    assert [d.name for d in face] == ["presence"] and [d.name for d in eye] == ["eyes", "blink"]
    with pytest.raises(ValueError, match="eyes"):
        load_detectors({"blink": {"enabled": True}}, (W, H))


def test_perclos_runs_last_on_the_eye_path_and_needs_blink():
    from tracker.pipeline import split_detectors
    loaded = load_detectors({"perclos": {"enabled": True}, "blink": {"enabled": True},
                             "eyes": {"enabled": True, "net": FakeNet()}, "presence": {"enabled": True}},
                            (320, 240))
    face, eye = split_detectors(loaded)
    assert [d.name for d in eye] == ["eyes", "blink", "perclos"]
    with pytest.raises(ValueError, match="blink"):
        load_detectors({"perclos": {"enabled": True}, "eyes": {"enabled": True, "net": FakeNet()},
                        "presence": {"enabled": True}}, (320, 240))


class FakeNet:
    """Minimal stand-in for the Face Mesh net, so load_detectors needs no model file."""
    def getUnconnectedOutLayersNames(self):
        return ("a", "b")


def test_eye_path_passes_the_eye_line_scaled_to_the_full_frame():
    from tracker.pipeline import EyePath
    cam = FakeCamera()
    face = Pipeline(cam, W, H, src_shape=SRC, detectors=[FakeFace()])
    seen = {}

    class Peek:
        name = "eyes"

        def process(self, frame, ts, ctx=None):
            seen.update(ctx)
            return {"ok": True}

    path = EyePath(cam, face, [Peek()], src_shape=SRC)
    cam.advance()
    face.step()
    path.step()
    assert seen["eye_line"] == ((10.0, 12.0), (18.0, 14.0))      # YuNet eye points x2
