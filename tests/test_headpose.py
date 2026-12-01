"""Tests for tracker/detectors/headpose.py: synthetic 5-point faces with known rotations."""

import math

import numpy as np
import pytest

from tracker.detectors.headpose import HeadPoseDetector, angles_from_points


def face(yaw=0.0, pitch=0.0, roll=0.0, scale=60.0, off=(160.0, 120.0), k=0.5, kp=0.45, p0=0.5):
    """5 YuNet-style points of a model face (eye distance 1) rotated and projected.

    The model matches the detector's assumptions: nose depth k (eye-distance units),
    eye-to-mouth height k/kp, nose at p0 of that height. Rotation = roll·yaw·pitch.
    """
    h, d = k / kp, k
    pts = np.array([[-0.5, 0, 0], [0.5, 0, 0], [0, p0 * h, d], [-0.4, h, 0], [0.4, h, 0]], float)
    a, b, c = map(math.radians, (yaw, pitch, roll))
    ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    rx = np.array([[1, 0, 0], [0, math.cos(b), math.sin(b)], [0, -math.sin(b), math.cos(b)]])
    rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    q = pts @ (rz @ ry @ rx).T
    return [(off[0] + scale * x, off[1] + scale * y) for x, y, _ in q]


@pytest.mark.parametrize("axis, angle", [("yaw", 30), ("yaw", -45), ("pitch", 20), ("pitch", -25),
                                         ("roll", 15), ("roll", -10)])
def test_single_axis_is_recovered_exactly(axis, angle):
    got = dict(zip(("yaw", "pitch", "roll"), angles_from_points(face(**{axis: angle}))))
    for name, value in got.items():
        assert value == pytest.approx(angle if name == axis else 0.0, abs=0.01), name


def test_roll_is_removed_before_yaw():
    yaw, pitch, roll = angles_from_points(face(yaw=25, roll=10))
    assert (yaw, pitch, roll) == (pytest.approx(25, abs=0.01), pytest.approx(0, abs=0.01),
                                  pytest.approx(10, abs=0.01))


def test_distance_and_position_do_not_matter():
    near = angles_from_points(face(yaw=20, pitch=-10, scale=90, off=(100, 80)))
    far = angles_from_points(face(yaw=20, pitch=-10, scale=30, off=(250, 170)))
    assert near == pytest.approx(far, abs=1e-6)


def test_combined_yaw_and_pitch_is_only_approximate():
    """Known baseline limit: nodding changes the nose's depth, which the yaw formula ignores.
    Measured: (20, 15) reads as yaw 13.9; (40, -20) as 47.9. Signs and pitch stay right."""
    for yaw, pitch in ((20, 15), (40, -20), (-30, 10)):
        y, p, _ = angles_from_points(face(yaw=yaw, pitch=pitch))
        assert math.copysign(1, y) == math.copysign(1, yaw)
        assert abs(y - yaw) < 10 and p == pytest.approx(pitch, abs=0.01)


def test_unusable_points_give_none():
    same = [(10.0, 10.0)] * 5
    assert angles_from_points(same) is None                       # eye distance 0
    upside = face()
    upside[3] = (upside[3][0], 0.0)
    upside[4] = (upside[4][0], 0.0)                               # mouth above the eyes
    assert angles_from_points(upside) is None


def test_detector_reads_presence_points_from_ctx_and_smooths():
    det = HeadPoseDetector()
    assert det.process(None, 0.0, {})["ok"] is False                       # no presence
    assert det.process(None, 0.0, {"presence": {"present": False}})["ok"] is False
    r = det.process(None, 0.0, {"presence": {"present": True, "points": face(yaw=30)}})
    assert r["ok"] and r["yaw_raw"] == pytest.approx(30, abs=0.01)
    assert r["yaw"] == pytest.approx(30, abs=0.01)                          # first sample passes
    rng = np.random.default_rng(1)
    raw, smooth = [], []
    for i in range(1, 100):                                                  # 10 s of jitter
        pts = [(x + rng.normal(0, 0.8), y + rng.normal(0, 0.8)) for x, y in face(yaw=30)]
        r = det.process(None, i / 10, {"presence": {"present": True, "points": pts}})
        raw.append(r["yaw_raw"])
        smooth.append(r["yaw"])
    assert np.std(smooth[20:]) < np.std(raw[20:])


def test_pipeline_gives_headpose_the_presence_result():
    from tracker.pipeline import load_detectors
    with pytest.raises(ValueError, match="needs presence"):
        load_detectors({"headpose": {"enabled": True}}, (320, 240))
    dets = load_detectors({"headpose": {"enabled": True}, "presence": {"enabled": True}}, (320, 240))
    assert [d.name for d in dets] == ["presence", "headpose"]               # order fixed
