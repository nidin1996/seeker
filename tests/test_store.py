"""Tests for tracker/store.py: a temporary SQLite file per test, no camera, no images."""

import sqlite3
import threading

import pytest

from tracker.store import SessionError, Store


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "test.db")


def test_creates_schema_with_wal_and_version(tmp_path):
    s = Store(tmp_path / "sub" / "x.db")                  # creates missing folders
    db = sqlite3.connect(s.path)
    assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    assert db.execute("PRAGMA user_version").fetchone()[0] == 1
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"sessions", "events"} <= tables
    Store(s.path)                                         # opening again is harmless


def test_start_and_stop_session(store):
    s = store.start_session("backprop", ts=1000.0)
    assert (s["id"], s["topic"], s["started"], s["ended"], s["started_by"]) == \
           (1, "backprop", 1000.0, None, "manual")
    assert store.open_session()["id"] == 1
    done = store.stop_session(ts=1600.0)
    assert (done["ended"], done["ended_by"], done["duration_s"]) == (1600.0, "manual", 600.0)
    assert store.open_session() is None


def test_only_one_open_session(store):
    store.start_session("first", ts=1.0)
    with pytest.raises(SessionError, match='session 1 \\("first"\\) is still open'):
        store.start_session("second", ts=2.0)
    store.stop_session(ts=3.0)
    assert store.start_session("second", ts=4.0)["id"] == 2


def test_two_processes_starting_at_once_only_one_wins(tmp_path):
    """Two Store objects (= two processes/threads) race to start a session."""
    path = tmp_path / "race.db"
    Store(path)
    results = []

    def start(i):
        try:
            Store(path).start_session(f"t{i}")
            results.append("ok")
        except SessionError:
            results.append("refused")

    threads = [threading.Thread(target=start, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(results) == ["ok"] + ["refused"] * 7


def test_stop_without_open_session(store):
    with pytest.raises(SessionError, match="no session is open"):
        store.stop_session()


def test_stop_never_ends_before_start(store):
    store.start_session("x", ts=100.0)
    assert store.stop_session(ts=90.0)["ended"] == 100.0  # clock went back: clamped


def test_auto_session_without_topic_and_trigger_names(store):
    s = store.start_session(None, started_by="camera", ts=5.0)
    assert s["topic"] is None and s["started_by"] == "camera"
    with pytest.raises(SessionError, match="auto, started by camera"):
        store.start_session("manual one")
    assert store.stop_session(ended_by="mac", ts=6.0)["ended_by"] == "mac"
    with pytest.raises(ValueError):
        store.start_session("x", started_by="telepathy")


def test_events_stored_in_time_order_per_session(store):
    sid = store.start_session("s", ts=0.0)["id"]
    store.add_event(30.0, "camera", "absent", session_id=sid)
    store.add_event(0.0, "camera", "present", confidence=0.97, session_id=sid)
    store.add_event(50.0, "activity", "category", value="study", session_id=sid)
    store.add_event(10.0, "camera", "present")             # outside any session
    ev = [e for e in store.events(sid) if e["source"] != "session"]
    assert [(e["ts"], e["event"]) for e in ev] == [(0.0, "present"), (30.0, "absent"),
                                                   (50.0, "category")]
    assert ev[0]["confidence"] == 0.97 and ev[2]["value"] == "study"
    assert [e["ts"] for e in store.events(None)] == [10.0]
    assert store.get_session(sid)["event_count"] == 4     # incl. session_start


def test_start_and_stop_write_session_events(store):
    sid = store.start_session("x", ts=100.0)["id"]
    store.add_event(130.0, "camera", "absent", session_id=sid)
    store.stop_session(ts=400.0)
    ev = [(e["source"], e["event"], e["ts"], e["value"]) for e in store.events(sid)]
    assert ev == [("session", "session_start", 100.0, None),
                  ("camera", "absent", 130.0, None),
                  ("session", "session_end", 400.0, 300.0)]    # value = duration s


def test_refused_start_writes_no_event(store):
    store.start_session("a", ts=1.0)
    with pytest.raises(SessionError):
        store.start_session("b", ts=2.0)
    assert [e["event"] for e in store.events(1)] == ["session_start"]
    assert store.events(2) == []


def test_value_keeps_numbers_and_text(store):
    store.add_event(1.0, "camera", "look_away", value=7.5)
    store.add_event(2.0, "activity", "category", value="distraction")
    vals = [e["value"] for e in store.events(None)]
    assert vals == [7.5, "distraction"] and isinstance(vals[0], float)


def test_event_for_unknown_session_is_rejected(store):
    with pytest.raises(sqlite3.IntegrityError):
        store.add_event(1.0, "camera", "present", session_id=99)


def test_list_sessions_newest_first(store):
    for i in range(3):
        store.start_session(f"t{i}", ts=100.0 * i)
        store.stop_session(ts=100.0 * i + 50)
    assert [s["topic"] for s in store.list_sessions()] == ["t2", "t1", "t0"]
    assert store.get_session(42) is None


def test_set_event_value_fills_in_later(store):
    eid = store.add_event(10.0, "camera", "look_away")
    assert store.events(None)[0]["value"] is None
    store.set_event_value(eid, 12.5)
    assert store.events(None)[0]["value"] == 12.5
