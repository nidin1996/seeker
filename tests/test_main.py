"""Tests for tracker/main.py: fake camera, fake detector, fake clocks, temporary store."""

import threading
import time

import numpy as np
import pytest

from tracker.main import Tracker
from tracker.store import Store

CFG = {"pipeline": {"width": 32, "height": 24, "fps": 200},
       "events": {"presence": {"present_after_s": 3, "absent_after_s": 10,
                               "flicker_tolerance_s": 0.5, "max_gap_s": 2}}}


class FakeClock:
    """wall = 1_000_000 + mono, so conversions are easy to check."""
    def __init__(self):
        self.mono_now = 0.0

    def mono(self):
        return self.mono_now

    def wall(self):
        return 1_000_000.0 + self.mono_now


def make(tmp_path):
    clock = FakeClock()
    store = Store(tmp_path / "t.db")
    logs = []
    tr = Tracker(CFG, store=store, detectors=[], wall=clock.wall, mono=clock.mono, log=logs.append)
    return tr, store, clock, logs


def feed(tr, clock, start, end, present, fps=10):
    for i in range(round((end - start) * fps)):
        ts = start + i / fps
        clock.mono_now = ts
        tr.handle_result({"ts": ts, "results": {"presence": {"present": present}}})


def test_present_event_stored_with_wall_clock_time(tmp_path):
    tr, store, clock, logs = make(tmp_path)
    feed(tr, clock, 0.0, 4.0, True)
    ev = store.events(None)
    assert [(e["event"], e["ts"], e["source"]) for e in ev] == [("present", 1_000_000.0, "camera")]
    assert tr.stats()["events"] == 1 and tr.stats()["state"] == "present"
    assert tr.frames == 40
    assert "present" in logs[0] and "no session" in logs[0]


def test_backdated_event_converted_with_current_offset(tmp_path):
    tr, store, clock, _ = make(tmp_path)
    feed(tr, clock, 100.0, 104.0, True)          # present from mono 100, confirmed at 103
    assert store.events(None)[0]["ts"] == 1_000_100.0


def camera_events(store, sid):
    return [e["event"] for e in store.events(sid) if e["source"] == "camera"]


def test_events_get_the_open_manual_session(tmp_path):
    tr, store, clock, logs = make(tmp_path)
    sid = store.start_session("algebra", ts=999_999.0)["id"]
    feed(tr, clock, 0.0, 4.0, True)
    feed(tr, clock, 4.0, 15.0, False)
    # state was still unknown when the session was noticed: no snapshot
    assert camera_events(store, sid) == ["present", "absent"]
    assert f"session {sid}" in logs[-1]


def test_session_change_from_cli_noticed_within_2_s(tmp_path):
    tr, store, clock, _ = make(tmp_path)
    feed(tr, clock, 0.0, 4.0, True)               # present, no session
    sid = store.start_session("later", ts=1_000_004.0)["id"]   # CLI in another process
    feed(tr, clock, 4.0, 6.1, True)               # > 2 s later: refreshed
    feed(tr, clock, 6.1, 17.0, False)             # absent -> should carry the session
    assert [e["event"] for e in store.events(None)] == ["present"]
    # snapshot of the camera state at session start, then the real absent event
    assert camera_events(store, sid) == ["present", "absent"]


def test_snapshot_records_camera_state_at_session_start(tmp_path):
    tr, store, clock, logs = make(tmp_path)
    feed(tr, clock, 0.0, 4.0, True)               # confirmed present, no session
    started = store.start_session("reading", ts=1_000_003.5)
    feed(tr, clock, 4.0, 6.5, True)               # tracker notices within 2 s
    ev = store.events(started["id"])
    assert [(e["source"], e["event"], e["ts"]) for e in ev] == [
        ("session", "session_start", 1_000_003.5),
        ("camera", "present", 1_000_003.5)]       # timed at the session start
    assert "state at start of session" in logs[-1]
    feed(tr, clock, 6.5, 10.0, True)              # no second snapshot for the same session
    assert camera_events(store, started["id"]) == ["present"]


def test_frames_without_presence_are_counted_but_ignored(tmp_path):
    tr, store, clock, _ = make(tmp_path)
    tr.handle_result({"ts": 0.0, "results": {}})
    assert tr.frames == 1 and store.events(None) == []


class FakeCamera:
    def __init__(self):
        self.started = self.stopped = False
        self.seq = 0

    def start(self):
        self.started = True
        return self

    def stop(self):
        self.stopped = True

    def stats(self):
        return {"captured": self.seq, "dropped": 0, "read_errors": 0}

    def get_latest(self, out=None):
        self.seq += 1
        if out is None:
            out = np.zeros((480, 640, 3), np.uint8)
        return out, time.monotonic(), self.seq


class AlwaysFace:
    name = "presence"

    def process(self, frame, ts, ctx=None):
        return {"present": True, "confidence": 0.9, "faces": 1, "box": (1, 1, 5, 5), "ms": 0.1}


def test_start_runs_pipeline_thread_and_stop_releases_camera(tmp_path):
    cams = []

    def factory():
        cams.append(FakeCamera())
        return cams[-1]

    tr = Tracker(CFG, camera_factory=factory, detectors=[AlwaysFace()],
                 store=Store(tmp_path / "t.db"), log=lambda *_: None).start()
    deadline = time.monotonic() + 2
    while tr.frames < 20 and time.monotonic() < deadline:
        time.sleep(0.01)
    tr.stop()
    assert tr.frames >= 20
    assert cams[0].started and cams[0].stopped
    assert tr.pipeline._thread is None
