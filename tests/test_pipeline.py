"""Tests for tracker/pipeline.py with a fake camera (synthetic frames, no hardware)."""

import cv2
import numpy as np

import pytest

from tracker.pipeline import Pipeline, load_config, load_detectors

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
    cfg = load_config()["pipeline"]
    assert 5 <= cfg["fps"] <= 10      # CLAUDE.md budget
    assert (cfg["width"], cfg["height"]) == (320, 240)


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
