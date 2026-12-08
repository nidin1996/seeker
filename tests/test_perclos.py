"""Tests for tracker/detectors/perclos.py: synthetic smoothed EAR at 15 fps, no camera."""

import pytest

from tracker.detectors.perclos import PerclosDetector

FPS = 15
OPEN, SHUT = 0.25, 0.17          # ref 0.25, blink depth 0.32 -> closed line 0.25 x (1 - 0.8 x 0.32) = 0.186
DEPTH = 0.32


def frames(seconds, closed=lambda t: False, start=0.0):
    """(ts, ear) at 15 fps; closed(t) says when the eyes are shut."""
    return [(start + i / FPS, SHUT if closed(start + i / FPS) else OPEN) for i in range(int(seconds * FPS))]


def run(det, samples, ref=OPEN, depth=DEPTH):
    return [det.update(t, e, ref, depth) for t, e in samples]


def blinking(t, every=5.0, frames_closed=3):
    """A normal blink (3 frames = 200 ms) every `every` s."""
    return (t % every) < frames_closed / FPS


def test_normal_blinking_gives_low_perclos_and_no_closure():
    out = run(PerclosDetector(), frames(90, blinking))
    assert out[-1]["perclos"] == pytest.approx(0.04, abs=0.01)       # 200 ms of every 5 s
    assert not any(o["closure"] for o in out)


def test_perclos_needs_30_s_of_face_time_and_skips_gaps():
    det = PerclosDetector()
    out = run(det, frames(29))
    assert out[-1]["perclos"] is None
    out = run(det, frames(5, start=40.0))                           # 11 s gap: not face time
    assert out[-1]["perclos"] == 0.0
    assert det._face_s == pytest.approx(34, abs=0.2)                # 29 + 5, the gap not counted


def test_long_closure_is_reported_with_its_length_and_raises_perclos():
    out = run(PerclosDetector(), frames(50, lambda t: 30.0 <= t < 42.0))   # 12 s shut
    assert [round(o["closure"]["duration_ms"], -3) for o in out if o["closure"]] == [12000]
    assert max(o["closed_ms"] for o in out) == pytest.approx(11933, abs=70)
    assert max(o["perclos"] or 0 for o in out) > 0.15
    assert "drowsy" not in out[-1]                                   # data only: no event


def test_short_closure_is_logged_but_a_blink_is_not():
    out = run(PerclosDetector(), frames(45, lambda t: 40.0 <= t < 40.7))
    assert [round(o["closure"]["duration_ms"], -2) for o in out if o["closure"]] == [700]
    out = run(PerclosDetector(), frames(45, lambda t: 40.0 <= t < 40.3))   # a blink: nothing
    assert not any(o["closure"] for o in out)


def test_closed_line_follows_my_blink_depth_or_k():
    det = PerclosDetector()
    assert det.closed_line(0.25, 0.32, 0.85) == pytest.approx(0.25 * (1 - 0.8 * 0.32))
    assert det.closed_line(0.25, None, 0.85) == pytest.approx(0.25 * 0.85)   # not learned yet
    # 0.9 x open is a narrowed eye, not a closed one
    assert run(PerclosDetector(), [(0.0, OPEN), (0.07, 0.9 * OPEN)])[-1]["closed"] is False


def test_reference_is_held_through_a_long_closure_then_expires():
    det = PerclosDetector()
    run(det, frames(2))
    shut = [det.update(2 + i / FPS, SHUT, None, DEPTH) for i in range(45)]   # blink.py lost its ref
    assert all(o["ok"] and o["closed"] for o in shut)
    later = [det.update(15 + i / FPS, SHUT, None, DEPTH) for i in range(3)]
    assert later[-1]["ok"] is False                                  # > 10 s without a reference


def test_process_reads_blink_results_and_logs_perclos_once_a_second():
    det = PerclosDetector(min_face_s=1)
    outs = [det.process(None, t, {"blink": {"ok": True, "ear_smooth": e, "ref": OPEN,
                                            "blink_depth": DEPTH, "k": 0.85}})
            for t, e in frames(5)]
    assert outs[-1]["ok"] and outs[-1]["ms"] >= 0
    assert 3 <= sum(o["perclos_log"] for o in outs) <= 5
    off = det.process(None, 6.0, {"blink": {"ok": False}})
    assert off["ok"] is False and off["closure"] is None
    away = det.process(None, 6.1, {"away": True, "blink": {"ok": True, "ear_smooth": SHUT, "ref": OPEN,
                                                             "blink_depth": DEPTH, "k": 0.85}})
    assert away["ok"] is False and away["closed"] is None          # head off screen: not judged


def test_old_event_settings_in_config_are_ignored_and_bad_fraction_rejected():
    PerclosDetector(perclos_threshold=0.15, cooldown_s=10, events=False)   # no error
    with pytest.raises(ValueError):
        PerclosDetector(closed_fraction=0)
