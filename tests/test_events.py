"""Tests for tracker/events.py: fake timestamps and booleans only, no images, no camera."""

import random

import pytest

from tracker.events import BinaryDebouncer, Event, presence_debouncer
from tracker.pipeline import load_config


def feed(deb, start, end, value, fps=10, events=None):
    """Send readings from start (inclusive) to end (exclusive) at fps. Returns emitted events."""
    events = [] if events is None else events
    n = round((end - start) * fps)
    for i in range(n):
        e = deb.update(start + i / fps, value)
        if e:
            events.append(e)
    return events


def names(events):
    return [(e.event, round(e.ts, 2)) for e in events]


def test_present_after_3_s_not_before():
    deb = presence_debouncer()
    assert feed(deb, 0.0, 3.0, True) == []           # readings 0.0 .. 2.9: only 2.9 s
    e = deb.update(3.0, True)                         # 3.0 s of face
    assert e == Event(ts=0.0, source="camera", event="present", value=None, confidence=1.0)


def test_no_repeated_events_while_state_holds():
    deb = presence_debouncer()
    events = feed(deb, 0.0, 120.0, True)
    assert names(events) == [("present", 0.0)]


def test_absent_after_10_s_but_not_after_9_9_s():
    deb = presence_debouncer()
    ev = feed(deb, 0.0, 5.0, True)
    feed(deb, 5.0, 14.9, False, events=ev)            # gone 9.9 s
    feed(deb, 14.9, 20.0, True, events=ev)            # back again
    assert names(ev) == [("present", 0.0)]            # no absent

    deb = presence_debouncer()
    ev = feed(deb, 0.0, 5.0, True)
    feed(deb, 5.0, 15.1, False, events=ev)            # gone 10.1 s
    assert names(ev) == [("present", 0.0), ("absent", 5.0)]


def test_single_missed_frame_does_not_reset_present_count():
    deb = presence_debouncer()
    ev = feed(deb, 0.0, 1.5, True)
    feed(deb, 1.5, 1.6, False, events=ev)             # one missed frame
    feed(deb, 1.6, 4.0, True, events=ev)
    assert names(ev) == [("present", 0.0)]            # still counted from 0.0
    assert ev[0].confidence == pytest.approx(30 / 31)  # 1 of 31 readings disagreed


def test_miss_of_half_a_second_does_reset_present_count():
    deb = presence_debouncer()
    ev = feed(deb, 0.0, 2.0, True)
    feed(deb, 2.0, 2.6, False, events=ev)             # 6 missed frames = 0.5 s span
    feed(deb, 2.6, 6.0, True, events=ev)
    assert names(ev) == [("present", 2.6)]            # count restarted at the face's return


def test_single_false_face_frame_does_not_reset_absent_count():
    deb = presence_debouncer()
    ev = feed(deb, 0.0, 5.0, True)
    feed(deb, 5.0, 10.0, False, events=ev)
    feed(deb, 10.0, 10.1, True, events=ev)            # one false detection while away
    feed(deb, 10.1, 16.0, False, events=ev)
    assert names(ev) == [("present", 0.0), ("absent", 5.0)]


def test_gap_restarts_the_count_and_does_not_duplicate_events():
    deb = presence_debouncer()
    ev = feed(deb, 0.0, 2.0, True)                    # 1.9 s of face...
    feed(deb, 5.0, 7.0, True, events=ev)              # ...3 s gap, then 1.9 s more
    assert ev == []                                   # never 3 s of continuous data
    feed(deb, 7.0, 9.0, True, events=ev)
    assert names(ev) == [("present", 5.0)]            # counted from after the gap

    feed(deb, 20.0, 30.0, True, events=ev)            # long gap, still at the desk
    assert names(ev) == [("present", 5.0)]            # same state: no duplicate


def test_gap_is_not_counted_as_absence():
    deb = presence_debouncer()
    ev = feed(deb, 0.0, 5.0, True)
    feed(deb, 5.0, 6.0, False, events=ev)             # 1 s of no face, then the camera stalls
    feed(deb, 30.0, 35.0, False, events=ev)           # 5 s of no face after the gap
    assert names(ev) == [("present", 0.0)]            # 6 s seen in total, but never 10 s in a row


def test_protocol_timeline_sit_leave_return():
    """protocol.py's script: sit 60 s, leave 30 s, return."""
    deb = presence_debouncer()
    ev = feed(deb, 0.0, 60.0, True)
    feed(deb, 60.0, 90.0, False, events=ev)
    feed(deb, 90.0, 120.0, True, events=ev)
    assert names(ev) == [("present", 0.0), ("absent", 60.0), ("present", 90.0)]
    assert all(e.confidence == 1.0 and e.source == "camera" for e in ev)


def test_irregular_frame_rate_gives_same_events():
    rng = random.Random(42)
    deb = presence_debouncer()
    ev, t = [], 0.0
    while t < 120.0:                                  # ~5 fps with jitter
        value = t < 60.0 or t >= 90.0
        e = deb.update(t, value)
        if e:
            ev.append(e)
        t += rng.uniform(0.12, 0.28)
    got = [(e.event, e.ts) for e in ev]
    assert [g[0] for g in got] == ["present", "absent", "present"]
    assert got[0][1] == 0.0
    assert 60.0 <= got[1][1] < 60.3 and 90.0 <= got[2][1] < 90.3


def test_first_event_can_be_absent():
    deb = presence_debouncer()
    ev = feed(deb, 0.0, 11.0, False)                  # nobody there when the tracker starts
    assert names(ev) == [("absent", 0.0)]


def test_timestamps_must_not_go_backwards():
    deb = presence_debouncer()
    deb.update(5.0, True)
    deb.update(5.0, True)                             # same ts is fine
    with pytest.raises(ValueError):
        deb.update(4.9, True)


def test_invalid_thresholds_are_rejected():
    with pytest.raises(ValueError):
        BinaryDebouncer("on", "off", on_after=0, off_after=1)


def test_config_matches_claude_md_thresholds():
    c = load_config()["events"]["presence"]
    assert c["present_after_s"] == 3 and c["absent_after_s"] == 10
    deb = presence_debouncer(c)
    assert (deb.on_after, deb.off_after) == (3, 10)
    assert 0 < deb.flicker_tolerance < deb.on_after
    assert deb.max_gap > 0


def test_returning_during_threshold_window_never_fires_late_event():
    """Regression: the face came back just before 10 s; the contrary readings that
    were still inside the flicker window must not stretch the absence to 10 s."""
    for gone in (9.5, 9.7, 9.9):
        deb = presence_debouncer()
        ev = feed(deb, 0.0, 5.0, True)
        feed(deb, 5.0, 5.0 + gone, False, events=ev)
        feed(deb, 5.0 + gone, 25.0, True, events=ev)
        assert names(ev) == [("present", 0.0)], gone


def test_look_away_debouncer_thresholds_from_config():
    from tracker.events import look_away_debouncer
    c = load_config()["events"]["look_away"]
    deb = look_away_debouncer(c)
    assert (deb.on_event, deb.off_event, deb.on_after, deb.off_after) == ("look_away", "look_back", 5, 1)
    ev = feed(deb, 0.0, 10.0, False)                  # on screen
    feed(deb, 10.0, 15.1, True, events=ev)            # away 5 s
    feed(deb, 15.1, 17.0, False, events=ev)           # back
    assert names(ev) == [("look_back", 0.0), ("look_away", 10.0), ("look_back", 15.1)]
