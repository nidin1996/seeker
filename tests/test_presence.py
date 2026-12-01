"""Tests for tracker/detectors/presence.py (OpenCV YuNet).

Only synthetic arrays: a test image of a real face would break the "no stored images"
rule, so detecting a real face is checked live through the /stream view.
"""

import numpy as np
import pytest

from tracker.detectors.presence import DEFAULT_MODEL, PROJECT_ROOT, PresenceDetector, summarize

needs_model = pytest.mark.skipif(not (PROJECT_ROOT / DEFAULT_MODEL).exists(),
                                 reason="model missing: run python -m models.download")


def fake_faces(*rows):
    """YuNet output rows: x, y, w, h, 10 landmark coords, score."""
    out = np.zeros((len(rows), 15), np.float32)
    for i, (x, y, w, h, score) in enumerate(rows):
        out[i, :4] = (x, y, w, h)
        out[i, 14] = score
    return out


def test_summarize_no_faces():
    for faces in (None, np.zeros((0, 15), np.float32)):
        assert summarize(faces, 320, 240, 5.0) == {
            "present": False, "confidence": 0.0, "faces": 0, "box": None, "points": None, "ms": 5.0}


def test_summarize_picks_largest_face():
    faces = fake_faces((10, 10, 20, 20, 0.95), (100, 50, 90, 110, 0.70))
    r = summarize(faces, 320, 240, 1.0)
    assert r["present"] and r["faces"] == 2
    assert r["box"] == (100, 50, 90, 110)
    assert r["confidence"] == pytest.approx(0.70)    # the large face's score, not the max
    assert len(r["points"]) == 5


def test_summarize_clips_box_to_frame():
    r = summarize(fake_faces((-15, 200, 60, 80, 0.9)), 320, 240, 1.0)
    x, y, w, h = r["box"]
    assert (x, y) == (0, 200) and x + w <= 320 and y + h <= 240
    assert (w, h) == (45, 40)


def test_missing_model_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="models.download"):
        PresenceDetector(model=str(tmp_path / "nope.onnx"))


@needs_model
def test_blank_frame_has_no_face():
    det = PresenceDetector()
    r = det.process(np.zeros((240, 320, 3), np.uint8), ts=12.5)
    assert r["present"] is False and r["box"] is None and r["ts"] == 12.5
    assert r["ms"] > 0


@needs_model
def test_noise_frame_gives_valid_result_and_handles_other_sizes():
    det = PresenceDetector()
    rng = np.random.default_rng(1)
    for h, w in ((240, 320), (120, 160)):            # second size: setInputSize path
        r = det.process(rng.integers(0, 256, (h, w, 3), dtype=np.uint8), ts=0.0)
        assert set(r) == {"present", "confidence", "faces", "box", "points", "ms", "ts"}
        assert 0.0 <= r["confidence"] <= 1.0
        if r["box"]:
            x, y, bw, bh = r["box"]
            assert 0 <= x and 0 <= y and x + bw <= w and y + bh <= h
    assert det.size == (160, 120)
