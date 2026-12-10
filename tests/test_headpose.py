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


# --- screen range + calibration (1b) ------------------------------------------------------
from tracker.detectors.headpose import (calibrate, latest_screen, outside_screen, read_angles,  # noqa: E402
                                        save_screen, screen_range)

SCREEN = {"yaw": [-20.0, 20.0], "pitch": [-10.0, 15.0]}


def test_outside_screen():
    assert not outside_screen(0, 0, SCREEN) and not outside_screen(20, 15, SCREEN)   # edges are inside
    assert outside_screen(25, 0, SCREEN) and outside_screen(0, 30, SCREEN) and outside_screen(-21, 0, SCREEN)


def test_screen_range_uses_corner_medians_plus_margin():
    corners = {"top-left": [(-15, -8)] * 10 + [(80, 80)],      # one stray frame: median ignores it
               "top-right": [(14, -7)] * 10, "bottom-right": [(13, 9)] * 10, "bottom-left": [(-16, 10)] * 10}
    r = screen_range(corners, margin=5)
    assert r["yaw"] == [-21.0, 19.0] and r["pitch"] == [-13.0, 15.0]
    assert r["corners"]["top-left"] == [-15.0, -8.0]


def test_screen_range_needs_samples_per_corner():
    with pytest.raises(ValueError, match="bottom-left"):
        screen_range({"top-left": [(0, 0)] * 9, "bottom-left": [(0, 0)] * 2})


CONFIG = """detectors:
  presence:
    enabled: true   # keep me
  headpose:
    enabled: true         # baseline
    k_yaw: 0.5            # comment stays

events:
  presence:
    present_after_s: 3
"""


def test_save_and_latest_screen_per_method(tmp_path):
    db = tmp_path / "s.db"
    assert latest_screen(db, "baseline") is None                       # no table yet: fall back to config
    save_screen(db, {"yaw": [-21.0, 19.0], "pitch": [-13.0, 15.0]}, "baseline", ts=100.0, session_id=4)
    save_screen(db, {"yaw": [-30.0, 25.0], "pitch": [-9.0, 9.0]}, "full", ts=150.0)
    save_screen(db, {"yaw": [-5.0, 5.0], "pitch": [-1.0, 1.0]}, "baseline", ts=200.0)
    assert latest_screen(db, "baseline") == {"yaw": [-5.0, 5.0], "pitch": [-1.0, 1.0], "ts": 200.0}
    assert latest_screen(db, "full")["yaw"] == [-30.0, 25.0]           # each method its own range
    import sqlite3
    with sqlite3.connect(db) as c:                                      # history is kept, with session
        assert c.execute("SELECT count(*), max(session_id) FROM screen_calibrations").fetchone() == (3, 4)


def _signals_db(path, samples):
    import sqlite3
    db = sqlite3.connect(path)
    with db:
        db.execute("CREATE TABLE signals (ts REAL, session_id INTEGER, detector TEXT, name TEXT, "
                   "value REAL, latency_ms REAL)")
        for ts, yaw, pitch in samples:
            db.execute("INSERT INTO signals VALUES (?, NULL, 'headpose', 'yaw', ?, 1)", (ts, yaw))
            db.execute("INSERT INTO signals VALUES (?, NULL, 'headpose', 'pitch', ?, 1)", (ts, pitch))
            db.execute("INSERT INTO signals VALUES (?, NULL, 'headpose', 'yaw_raw', 99, 1)", (ts,))


def test_read_angles_pairs_yaw_and_pitch(tmp_path):
    _signals_db(tmp_path / "s.db", [(1.0, 5.0, -2.0), (1.1, 6.0, -1.0)])
    assert read_angles(tmp_path / "s.db", 0, 10) == [(1.0, 5.0, -2.0), (1.1, 6.0, -1.0)]
    assert read_angles(tmp_path / "s.db", 1.05, 10) == [(1.1, 6.0, -1.0)]


def test_calibrate_end_to_end_with_fake_tracker_signals(tmp_path):
    """The tracker 'logged' 10 fps angles: a head turning to each corner in turn."""
    clock = {"t": 1000.0}
    # fake head: 2.5 s per corner after a 3 s countdown, starting at t=1000
    targets = [(-15, -8), (14, -7), (13, 9), (-16, 10)]
    samples = [(990 + i / 10, 0.0, 0.0) for i in range(100)]          # before: looking at the centre
    for k, (y, p) in enumerate(targets):
        start = 1003 + 2.5 * k
        samples += [(start + i / 10, y if i >= 4 else 0.0, p if i >= 4 else 0.0) for i in range(25)]
    _signals_db(tmp_path / "s.db", samples)
    cfg = tmp_path / "config.yaml"
    cfg.write_text(CONFIG)
    lines, beeps = [], []

    def sleep(s):
        clock["t"] += s

    screen = calibrate(tmp_path / "s.db", out=lines.append, wall=lambda: clock["t"], sleep=sleep,
                       beep=lambda: beeps.append(clock["t"]), session_id=7)["baseline"]
    assert screen["corners"]["top-left"] == [-15.0, -8.0]               # head travel (0.4 s) skipped
    assert screen["yaw"] == [-21.0, 19.0] and screen["pitch"] == [-13.0, 15.0]
    assert len(beeps) == 5 and "TOP-LEFT" in lines[4]
    assert latest_screen(tmp_path / "s.db", "baseline")["yaw"] == [-21.0, 19.0]   # saved to the database
    assert cfg.read_text() == CONFIG                                   # config.yaml untouched


def test_calibrate_refuses_without_running_tracker(tmp_path):
    _signals_db(tmp_path / "s.db", [(1.0, 0.0, 0.0)])                  # last angle long ago
    with pytest.raises(RuntimeError, match="tracker running"):
        calibrate(tmp_path / "s.db", out=lambda *_: None,
                  wall=lambda: 5000.0, sleep=lambda s: None, beep=lambda: None)


def test_detector_marks_away_only_when_calibrated():
    ctx = {"presence": {"present": True, "points": face(yaw=40)}}
    assert HeadPoseDetector().process(None, 0.0, ctx)["away"] is None
    assert HeadPoseDetector(screen=SCREEN).process(None, 0.0, ctx)["away"] is True
    ctx0 = {"presence": {"present": True, "points": face(yaw=0)}}
    assert HeadPoseDetector(screen=SCREEN).process(None, 0.0, ctx0)["away"] is False


def test_calibration_refuses_when_the_head_hardly_moved():
    """Regression: a first real run saved a 3.5° x 1.3° 'screen' because nobody followed the
    prompts; look_away would then fire almost constantly."""
    still = {"top-left": [(-3.3, 9.7)] * 10, "top-right": [(-2.9, 9.3)] * 10,
             "bottom-right": [(0.2, 8.9)] * 10, "bottom-left": [(-0.9, 8.4)] * 10}
    with pytest.raises(ValueError, match="hardly moved"):
        screen_range(still)
    # enough movement in one direction is fine (e.g. a wide but short screen)
    wide = {"a": [(-12, 0)] * 10, "b": [(12, 0)] * 10, "c": [(12, 1)] * 10, "d": [(-12, 1)] * 10}
    assert screen_range(wide)["yaw"] == [-17.0, 17.0]


# --- full method: LBF + solvePnP (2a) ---------------------------------------------------------
import cv2  # noqa: E402

from tracker.detectors.headpose import FACE_3D, LBF_INDEX, camera_matrix, pose_from_landmarks  # noqa: E402


def project(yaw=0.0, pitch=0.0, roll=0.0, w=640, h=480, dist=2000.0, shift=(0.0, 0.0)):
    """Image points of FACE_3D for a head pose given in OUR convention (yaw > 0 = nose right)."""
    a, b, c = math.radians(-yaw), math.radians(pitch), math.radians(roll)   # solvePnP frame: yaw mirrored
    ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    rx = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    rvec, _ = cv2.Rodrigues(rz @ ry @ rx)
    tvec = np.array([[shift[0]], [shift[1]], [dist]], dtype=float)
    pts, _ = cv2.projectPoints(FACE_3D, rvec, tvec, camera_matrix(w, h), None)
    return pts.reshape(-1, 2)


@pytest.mark.parametrize("yaw, pitch, roll", [(30, 0, 0), (-45, 0, 0), (0, 20, 0), (0, -25, 0), (0, 0, 15),
                                              (20, 15, 0), (40, -20, 8), (-30, 10, -5)])
def test_solvepnp_recovers_known_poses_including_combined(yaw, pitch, roll):
    (y, p, r), _ = pose_from_landmarks(project(yaw, pitch, roll), 640, 480)
    assert (y, p, r) == (pytest.approx(yaw, abs=0.1), pytest.approx(pitch, abs=0.1), pytest.approx(roll, abs=0.1))


def test_full_and_baseline_agree_on_signs():
    # nose to the image right = positive yaw in both methods
    (y, _, _), _ = pose_from_landmarks(project(yaw=30), 640, 480)
    nose, eyes_mid = project(yaw=30)[0], (project(yaw=30)[2] + project(yaw=30)[3]) / 2
    assert y > 0 and nose[0] > eyes_mid[0]


def test_distance_and_position_do_not_change_the_angles():
    near, _ = pose_from_landmarks(project(25, -10, 5, dist=1500), 640, 480)
    far, _ = pose_from_landmarks(project(25, -10, 5, dist=3000, shift=(300, -100)), 640, 480)
    assert near == pytest.approx(far, abs=0.5)        # off-centre faces see a little perspective


def test_previous_pose_as_starting_point_gives_same_answer():
    pts = project(15, 5, 3)
    first, guess = pose_from_landmarks(pts, 640, 480)
    again, _ = pose_from_landmarks(pts, 640, 480, guess)
    assert again == pytest.approx(first, abs=0.01)


class FakeLBF:
    """Stands in for cv2.face FacemarkLBF: returns 68 points with the 6 used ones set."""
    def __init__(self, yaw=20.0, ok=True):
        self.calls, self.yaw, self.ok = [], yaw, ok

    def fit(self, gray, boxes):
        self.calls.append((gray.shape, boxes.tolist()))
        pts = np.zeros((68, 2), np.float32)
        pts[LBF_INDEX] = project(self.yaw)
        return self.ok, [pts.reshape(1, 68, 2)]


def presence_ctx(full=None, yaw=0.0):
    return {"presence": {"present": True, "points": face(yaw=yaw), "box": (100, 60, 80, 95)},
            "_frame": full if full is not None else np.zeros((480, 640, 3), np.uint8)}


SMALL = np.zeros((240, 320, 3), np.uint8)


def test_full_method_runs_lbf_on_the_640x480_frame_every_n_face_frames():
    fake = FakeLBF(yaw=20)
    det = HeadPoseDetector(method="full", landmarks_every_n=2, facemark=fake)
    outs = [det.process(SMALL, i / 10, presence_ctx()) for i in range(6)]
    assert len(fake.calls) == 3                                    # frames 0, 2, 4
    assert fake.calls[0] == ((480, 640), [[200, 120, 160, 190]])   # box scaled x2 to 640x480
    assert all(o["ok"] and o["method"] == "full" for o in outs)
    assert outs[0]["yaw_raw"] == pytest.approx(20, abs=0.1)
    assert outs[1]["yaw"] == outs[0]["yaw"]                        # reused between LBF frames


def test_full_method_without_face_or_failed_fit():
    fake = FakeLBF()
    det = HeadPoseDetector(method="full", facemark=fake)
    assert det.process(SMALL, 0.0, {"presence": {"present": False}})["ok"] is False
    assert fake.calls == []                                        # no face: no LBF call
    det_fail = HeadPoseDetector(method="full", facemark=FakeLBF(ok=False))
    assert det_fail.process(SMALL, 0.0, presence_ctx())["ok"] is False


def test_both_method_returns_both_sets_and_events_follow_events_from():
    det = HeadPoseDetector(method="both", events_from="full", facemark=FakeLBF(yaw=35))
    out = det.process(SMALL, 0.0, presence_ctx(yaw=10))
    assert out["method"] == "full" and out["yaw_raw"] == pytest.approx(35, abs=0.1)
    assert out["yaw_raw_full"] == pytest.approx(35, abs=0.1)
    assert out["yaw_raw_baseline"] == pytest.approx(10, abs=0.01)
    assert out["landmarks_ms"] >= 0


def test_bad_method_and_missing_lbf_model():
    with pytest.raises(ValueError, match="method"):
        HeadPoseDetector(method="magic")
    with pytest.raises(FileNotFoundError, match="get_models.sh"):
        HeadPoseDetector(method="full", lbf_model="/nonexistent/lbf.yaml")


def test_calibrate_both_methods_from_the_same_head_movements(tmp_path):
    """Method 'both': each method's own logged angles give its own range (screen, screen_full).
    Here 'full' measures 1.5x larger angles than baseline for the same head turns."""
    import sqlite3
    db = sqlite3.connect(tmp_path / "b.db")
    with db:
        db.execute("CREATE TABLE signals (ts REAL, session_id INTEGER, detector TEXT, name TEXT, "
                   "value REAL, latency_ms REAL)")
        targets = [(-15, -8), (14, -7), (13, 9), (-16, 10)]
        rows = [(990 + i / 10, 0.0, 0.0) for i in range(100)]
        for k, (y, p) in enumerate(targets):
            rows += [(1003 + 2.5 * k + i / 10, y, p) for i in range(25)]
        for ts, y, p in rows:
            for m, f in (("baseline", 1.0), ("full", 1.5)):
                db.execute("INSERT INTO signals VALUES (?, NULL, 'headpose', ?, ?, 1)", (ts, f"yaw_{m}", y * f))
                db.execute("INSERT INTO signals VALUES (?, NULL, 'headpose', ?, ?, 1)", (ts, f"pitch_{m}", p * f))
    clock = {"t": 1000.0}
    screens = calibrate(tmp_path / "b.db", out=lambda *_: None, wall=lambda: clock["t"],
                        sleep=lambda s: clock.__setitem__("t", clock["t"] + s), beep=lambda: None,
                        methods=("baseline", "full"))
    assert screens["baseline"]["yaw"] == [-21.0, 19.0]
    assert screens["full"]["yaw"] == [-29.0, 26.0]                 # -16*1.5-5, 14*1.5+5
    assert latest_screen(tmp_path / "b.db", "baseline")["yaw"] == [-21.0, 19.0]
    assert latest_screen(tmp_path / "b.db", "full")["yaw"] == [-29.0, 26.0]


def test_screen_for_and_calibrated_methods():
    from tracker.detectors.headpose import calibrated_methods, screen_for
    hp = {"screen": {"yaw": [-1, 1]}, "screen_full": {"yaw": [-2, 2]}}
    assert screen_for(hp, "baseline") == {"yaw": [-1, 1]} and screen_for(hp, "full") == {"yaw": [-2, 2]}
    assert calibrated_methods("both") == ["baseline", "full"] and calibrated_methods("full") == ["full"]


def test_detector_away_uses_its_own_methods_range():
    ctx = {"presence": {"present": True, "points": face(yaw=25), "box": (100, 60, 80, 95)},
           "_frame": np.zeros((480, 640, 3), np.uint8)}
    det = HeadPoseDetector(method="both", events_from="full", facemark=FakeLBF(yaw=25),
                           screen={"yaw": [-30, 30], "pitch": [-30, 30]},           # baseline: 25 inside
                           screen_full={"yaw": [-20, 20], "pitch": [-30, 30]})      # full: 25 outside
    assert det.process(SMALL, 0.0, ctx)["away"] is True


def test_calibration_speaks_each_corner(tmp_path):
    clock = {"t": 1000.0}
    targets = [(-15, -8), (14, -7), (13, 9), (-16, 10)]
    samples = [(990 + i / 10, 0.0, 0.0) for i in range(100)]
    for k, (y, p) in enumerate(targets):
        samples += [(1003 + 2.5 * k + i / 10, y, p) for i in range(25)]
    _signals_db(tmp_path / "s.db", samples)
    said = []
    calibrate(tmp_path / "s.db", out=lambda *_: None, wall=lambda: clock["t"],
              sleep=lambda s: clock.__setitem__("t", clock["t"] + s), beep=lambda: None, speak=said.append)
    assert said[1:] == ["top left", "top right", "bottom right", "bottom left", "Done"]
