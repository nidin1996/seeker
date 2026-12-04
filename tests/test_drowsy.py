"""Tests for tracker/detectors/drowsy.py: synthetic smoothed EAR at 15 fps, no camera."""

import pytest

from tracker.detectors.drowsy import DrowsyDetector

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


def test_normal_blinking_gives_low_perclos_and_no_event():
    out = run(DrowsyDetector(events=True), frames(90, blinking))
    assert out[-1]["perclos"] == pytest.approx(0.04, abs=0.01)       # 200 ms of every 5 s
    assert not any(o["drowsy"] for o in out) and not any(o["closure"] for o in out)


def test_perclos_needs_30_s_of_face_time_and_skips_gaps():
    det = DrowsyDetector(events=True)
    out = run(det, frames(29))
    assert out[-1]["perclos"] is None
    out = run(det, frames(5, start=40.0))                           # 11 s gap: not face time
    assert out[-1]["perclos"] == 0.0
    assert det._face_s == pytest.approx(34, abs=0.2)                # 29 + 5, the gap not counted


def test_two_second_closure_fires_drowsy_while_closed_and_reports_its_length():
    det = DrowsyDetector(events=True)
    out = run(det, frames(50, lambda t: 40.0 <= t < 42.0))
    events = [(o["drowsy"], i / FPS) for i, o in enumerate(out) if o["drowsy"]]
    assert len(events) == 1
    ev, fired_at = events[0]
    assert ev["reason"] == "closure" and ev["ts"] == pytest.approx(40.0, abs=0.07)
    assert 41.0 < fired_at < 41.2                                   # right after 1 s, eyes still closed
    closures = [o["closure"] for o in out if o["closure"]]
    assert len(closures) == 1 and closures[0]["duration_ms"] == pytest.approx(2000, abs=70)
    assert max(o["closed_ms"] for o in out) == pytest.approx(1933, abs=70)


def test_short_closure_is_logged_but_not_drowsy():
    out = run(DrowsyDetector(events=True), frames(45, lambda t: 40.0 <= t < 40.7))
    assert [round(o["closure"]["duration_ms"], -2) for o in out if o["closure"]] == [700]
    assert not any(o["drowsy"] for o in out)
    out = run(DrowsyDetector(events=True), frames(45, lambda t: 40.0 <= t < 40.3))   # a blink: nothing
    assert not any(o["closure"] for o in out)


def test_heavy_blinking_fires_once_then_rearms_after_recovery():
    """Normal 60 s, slow heavy blinks (0.8 s closed every 2 s) 30 s, normal 120 s, heavy again."""
    def eyes(t):
        heavy = 60 <= t < 90 or 210 <= t < 240
        return (t % 2.0) < 0.8 if heavy else blinking(t)
    out = run(DrowsyDetector(events=True), frames(240, eyes))
    events = [(i / FPS, o["drowsy"]) for i, o in enumerate(out) if o["drowsy"]]
    assert [e["reason"] for _, e in events] == ["perclos", "perclos"]
    assert 60 < events[0][0] < 90 and 210 < events[1][0] < 240
    assert all(e["perclos"] >= 0.15 for _, e in events)


def test_closure_and_perclos_within_cooldown_give_one_event():
    det = DrowsyDetector(perclos_threshold=0.05, min_face_s=5, events=True)
    out = run(det, frames(40, lambda t: 35.0 <= t < 38.0))          # 3 s closure pushes PERCLOS up too
    assert sum(1 for o in out if o["drowsy"]) == 1 and det.count == 1


def test_closed_line_follows_my_blink_depth_or_k():
    det = DrowsyDetector(events=True)
    assert det.closed_line(0.25, 0.32, 0.85) == pytest.approx(0.25 * (1 - 0.8 * 0.32))
    assert det.closed_line(0.25, None, 0.85) == pytest.approx(0.25 * 0.85)   # not learned yet
    # 0.9 x open is a narrowed eye, not a closed one
    assert run(DrowsyDetector(events=True), [(0.0, OPEN), (0.07, 0.9 * OPEN)])[-1]["closed"] is False


def test_reference_is_held_through_a_long_closure_then_expires():
    det = DrowsyDetector(events=True)
    run(det, frames(2))
    shut = [det.update(2 + i / FPS, SHUT, None, DEPTH) for i in range(45)]   # blink.py lost its ref
    assert all(o["ok"] and o["closed"] for o in shut)
    assert any(o["drowsy"] for o in shut)
    later = [det.update(15 + i / FPS, SHUT, None, DEPTH) for i in range(3)]
    assert later[-1]["ok"] is False                                  # > 10 s without a reference


def test_process_reads_blink_results_and_logs_perclos_once_a_second():
    det = DrowsyDetector(min_face_s=1, events=True)
    outs = [det.process(None, t, {"blink": {"ok": True, "ear_smooth": e, "ref": OPEN,
                                            "blink_depth": DEPTH, "k": 0.85}})
            for t, e in frames(5)]
    assert outs[-1]["ok"] and outs[-1]["ms"] >= 0
    assert 3 <= sum(o["perclos_log"] for o in outs) <= 5
    off = det.process(None, 6.0, {"blink": {"ok": False}})
    assert off["ok"] is False and off["drowsy"] is None
    away = det.process(None, 6.1, {"away": True, "blink": {"ok": True, "ear_smooth": SHUT, "ref": OPEN,
                                                             "blink_depth": DEPTH, "k": 0.85}})
    assert away["ok"] is False and away["closed"] is None          # head off screen: not judged


def test_by_default_closures_and_perclos_are_logged_but_no_event_fires():
    """Data only (2026-12-04): EAR can't tell a closure from a glance down."""
    det = DrowsyDetector()
    out = run(det, frames(50, lambda t: 30.0 <= t < 42.0))          # 12 s shut: PERCLOS 0.2+
    assert not any(o["drowsy"] for o in out) and det.count == 0
    assert [round(o["closure"]["duration_ms"], -3) for o in out if o["closure"]] == [12000]
    assert max(o["perclos"] or 0 for o in out) > 0.15
    assert sum(o["perclos_log"] for o in out) >= 15


def test_invalid_closed_fraction_is_rejected():
    with pytest.raises(ValueError):
        DrowsyDetector(closed_fraction=0)
