"""Tests for analytics/summaries.py: minute rows from synthetic signals and events, temp DB."""

import io
import sqlite3
from contextlib import closing

import pytest

from analytics import signals as signals_mod
from analytics.summaries import Summarizer, backfill, ensure_schema, summarize_range
from tracker.store import Store

T0 = 1_800_000_000          # a whole minute (divisible by 60)


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "s.db"
    Store(path)                                          # sessions + events
    with closing(sqlite3.connect(path)) as c, c:
        c.executescript(signals_mod.SCHEMA)
        ensure_schema(c)
    return path


def add_face(c, t0, seconds, fps=10, yaw=lambda t: 0.0, pitch=lambda t: 10.0, sid=None, eye_fps=15):
    """Presence + head pose at `fps`, EAR at `eye_fps`, for `seconds` from t0."""
    rows = []
    for i in range(int(seconds * fps)):
        t = t0 + i / fps
        rows += [(t, sid, "presence", "confidence", 0.9, 1.0),
                 (t, sid, "headpose", "yaw", yaw(t - t0), 1.0),
                 (t, sid, "headpose", "pitch", pitch(t - t0), 1.0),
                 (t, sid, "headpose", "roll", 2.0, 1.0)]
    rows += [(t0 + i / eye_fps, sid, "eyes", "ear_right", 0.25, 1.0) for i in range(int(seconds * eye_fps))]
    c.executemany("INSERT INTO signals VALUES (?, ?, ?, ?, ?, ?)", rows)


def event(c, ts, name, value=None, sid=None):
    c.execute("INSERT INTO events (ts, session_id, source, event, value) VALUES (?, ?, 'camera', ?, ?)",
              (ts, sid, name, value))


def rows(path):
    with closing(sqlite3.connect(path)) as c:
        c.row_factory = sqlite3.Row
        return [dict(r) for r in c.execute("SELECT * FROM minute_summaries ORDER BY minute")]


def test_one_minute_of_head_pose_blinks_and_perclos(db):
    with closing(sqlite3.connect(db)) as c, c:
        add_face(c, T0, 60, yaw=lambda t: t / 6, sid=3)                  # yaw 0 -> 10 deg over the minute
        for t in (5, 20, 40):
            event(c, T0 + t, "blink", 200 + t, sid=3)
        c.executemany("INSERT INTO signals VALUES (?, 3, 'perclos', 'perclos', ?, 1)",
                      [(T0 + s, 0.02 + s / 1000) for s in range(30, 60)])
        c.execute("INSERT INTO signals VALUES (?, 3, 'perclos', 'closure_ms', 800, 1)", (T0 + 50,))
        assert summarize_range(c, T0, T0 + 60) == 1
    r = rows(db)[0]
    assert r["minute"] == T0 and r["session_id"] == 3 and r["face_s"] == 60 and r["eye_s"] == 60
    assert r["yaw_med"] == pytest.approx(5.0, abs=0.1) and r["yaw_p10"] < r["yaw_med"] < r["yaw_p90"]
    assert r["pitch_med"] == 10.0 and r["roll_med"] == 2.0
    assert r["head_speed_dps"] == pytest.approx(1 / 6, rel=0.01)       # 10 deg / 60 s
    assert r["blinks"] == 3 and r["blink_ms_med"] == 220
    assert r["perclos_mean"] == pytest.approx(0.0645, abs=1e-4) and r["perclos_max"] == pytest.approx(0.079)
    assert r["closures"] == 1 and r["look_away_n"] == 0 and r["look_away_s"] == 0


def test_minutes_without_a_face_get_no_row_and_old_perclos_name_is_read(db):
    with closing(sqlite3.connect(db)) as c, c:
        add_face(c, T0, 20)                                               # minute 1: 20 s of face
        add_face(c, T0 + 120, 60)                                         # minute 2: none, minute 3: full
        c.execute("INSERT INTO signals VALUES (?, NULL, 'drowsy', 'perclos', 0.1, 1)", (T0 + 130,))
        assert summarize_range(c, T0, T0 + 180) == 2
    got = rows(db)
    assert [(r["minute"] - T0, r["face_s"], r["session_id"]) for r in got] == [(0, 20, None), (120, 60, None)]
    assert got[1]["perclos_mean"] == 0.1                                  # logged as "drowsy" before 2026-12-08


def test_look_away_seconds_are_split_across_minutes_and_an_open_one_runs_until_now(db):
    with closing(sqlite3.connect(db)) as c, c:
        add_face(c, T0, 180)
        event(c, T0 + 50, "look_away", 20.0)                              # 50-70 s: 10 s + 10 s
        event(c, T0 + 150, "look_away", None)                             # still open
        summarize_range(c, T0, T0 + 180, now=T0 + 170)
    got = rows(db)
    assert [(r["look_away_n"], r["look_away_s"]) for r in got] == [(1, 10.0), (0, 10.0), (1, 20.0)]
    with closing(sqlite3.connect(db)) as c, c:                            # closed later at 25 s:
        c.execute("UPDATE events SET value = 25.0 WHERE value IS NULL")   # recomputing replaces the row
        summarize_range(c, T0, T0 + 180, now=T0 + 400)
    assert [r["look_away_s"] for r in rows(db)] == [10.0, 10.0, 25.0]


def test_a_look_away_never_closed_ends_where_the_face_frames_stop(db):
    """Tracker stopped mid-look-away: it must not run until now and fill every later minute."""
    with closing(sqlite3.connect(db)) as c, c:
        add_face(c, T0, 60)
        event(c, T0 + 40, "look_away", None)                              # never closed; tracker stopped
        add_face(c, T0 + 300, 60)                                         # next run, 4 min later
        event(c, T0 + 303, "present")
        summarize_range(c, T0, T0 + 360, now=T0 + 10_000)
    assert [(r["minute"] - T0, r["look_away_s"]) for r in rows(db)] == [(0, 19.9), (300, 0.0)]    # last face frame 59.9 s
    with closing(sqlite3.connect(db)) as c, c:                            # no later event either
        c.execute("DELETE FROM events WHERE event = 'present'")
        c.execute("DELETE FROM signals WHERE ts >= ?", (T0 + 300,))
        summarize_range(c, T0, T0 + 360, now=T0 + 10_000)
    assert [r["look_away_s"] for r in rows(db)] == [19.9]


def test_head_speed_skips_gaps_and_ignores_frame_jitter(db):
    with closing(sqlite3.connect(db)) as c, c:
        add_face(c, T0, 10, yaw=lambda t: 0.0)
        add_face(c, T0 + 20, 10, yaw=lambda t: 30.0)                      # 30 deg jump over a 10 s gap
        add_face(c, T0 + 60, 30, yaw=lambda t: 2.0 * (-1) ** round(t * 10))   # +-2 deg every frame, still
        summarize_range(c, T0, T0 + 120)
    first, second = rows(db)
    assert first["head_speed_dps"] == 0.0
    assert second["head_speed_dps"] < 0.5                                 # jitter averages out per second


def test_summarizer_writes_finished_minutes_once_a_minute(db):
    now = [T0 + 125.0]
    s = Summarizer(db, wall=lambda: now[0])
    with closing(sqlite3.connect(db)) as c, c:
        add_face(c, T0, 125)
    assert s.update() == 2                                                # minutes 0 and 1; 2 isn't finished
    now[0] += 30
    assert s.update() == 0                                                # < 60 s since the last pass
    assert {r["minute"] - T0 for r in rows(db)} == {0, 60}
    now[0] += 40                                                          # T0 + 195: minute 2 is finished
    assert s.update() == 3
    assert [(r["minute"] - T0, r["face_s"]) for r in rows(db)] == [(0, 60), (60, 60), (120, 5)]
    with closing(sqlite3.connect(db)) as c, c:
        add_face(c, T0 + 180, 15)                                         # T0 + 195, tracker stops:
    assert s.update(force=True) == 4                                      # the unfinished minute 3 too
    assert rows(db)[-1]["face_s"] == 15


def test_backfill_covers_every_day_still_in_signals(db):
    with closing(sqlite3.connect(db)) as c, c:
        add_face(c, T0, 60, sid=1)
        add_face(c, T0 + 2 * 86400, 120, sid=2)
    out = io.StringIO()
    per = backfill(db, now=T0 + 3 * 86400, out=out)
    assert per == {1: 1, 2: 2}
    assert "session 2" in out.getvalue() and "total" in out.getvalue()


def test_signal_logger_runs_the_summarizer_on_stop(db):
    class Fake:
        calls = []
        def update(self, force=False):
            self.calls.append(force)
    log = signals_mod.SignalLogger(db, summarizer=Fake())
    log.stop()
    assert Fake.calls == [True]


def test_from_config_adds_the_summarizer_only_when_enabled(db):
    cfg = {"analytics": {"signals": {"enabled": True}, "summaries": {"enabled": True}}}
    assert signals_mod.from_config(cfg, db, lambda: None, None).summarizer is not None
    cfg["analytics"]["summaries"]["enabled"] = False
    assert signals_mod.from_config(cfg, db, lambda: None, None).summarizer is None
