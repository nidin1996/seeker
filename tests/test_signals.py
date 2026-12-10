"""Tests for analytics/signals.py: temporary database, fake clocks, fake results. No images."""

import sqlite3
import time

import pytest

from analytics.signals import SignalLogger, config_hash, from_config


class Clock:
    """wall = 1,000,000 + mono."""
    def __init__(self):
        self.t = 100.0

    def mono(self):
        return self.t

    def wall(self):
        return 1_000_000.0 + self.t


def result(ts, present=True, conf=0.9, box=(10, 20, 60, 80)):
    return {"ts": ts, "seq": 1, "ms": 30.0,
            "results": {"presence": {"present": present, "confidence": conf if present else 0.0,
                                     "faces": int(present), "box": box if present else None, "ms": 25.0}}}


def make(tmp_path, **kw):
    clock = Clock()
    state = {"sid": None, "dropped": 0}
    log = SignalLogger(tmp_path / "s.db", session_id=lambda: state["sid"],
                       camera_stats=lambda: {"dropped": state["dropped"]},
                       wall=clock.wall, mono=clock.mono, **kw)
    return log, clock, state


def rows(log, table="signals"):
    db = sqlite3.connect(log.path)
    db.row_factory = sqlite3.Row
    return [dict(r) for r in db.execute(f"SELECT * FROM {table} ORDER BY rowid")]


def test_two_rows_per_frame_with_wall_time_and_latency(tmp_path):
    log, clock, state = make(tmp_path)
    state["sid"] = 7
    clock.t = 100.05                                 # result handled 50 ms after capture
    log.log_result(result(100.0))
    assert rows(log) == []                           # nothing on disk before a flush
    assert log.flush() == 2
    r = rows(log)
    assert [(x["detector"], x["name"], x["value"]) for x in r] == [
        ("presence", "confidence", 0.9), ("presence", "face_h_px", 80.0)]
    assert r[0]["ts"] == pytest.approx(1_000_100.0)  # capture time, in wall clock
    assert r[0]["latency_ms"] == pytest.approx(50.0)
    assert r[0]["session_id"] == 7


def test_no_face_logs_nothing_but_counts_the_frame(tmp_path):
    """Decided 2026-12-01: signals only while a face is present."""
    log, clock, _ = make(tmp_path)
    log.log_result(result(100.0, present=False))
    assert log.flush() == 0 and log.frames == 1


def test_headpose_angles_logged_raw_and_smoothed(tmp_path):
    log, clock, _ = make(tmp_path)
    r = result(100.0)
    r["results"]["headpose"] = {"ok": True, "yaw_raw": 12.0, "pitch_raw": -3.0, "roll_raw": 1.5,
                                "yaw": 10.0, "pitch": -2.5, "roll": 1.0, "ms": 0.02}
    log.log_result(r)
    log.flush()
    got = {(x["detector"], x["name"]): x["value"] for x in rows(log)}
    assert got[("headpose", "yaw_raw")] == 12.0 and got[("headpose", "yaw")] == 10.0
    assert len(got) == 2 + 6
    r2 = result(100.1)
    r2["results"]["headpose"] = {"ok": False, "ms": 0.01}      # no usable points: no angle rows
    log.log_result(r2)
    assert log.flush() == 2


def test_unknown_detectors_are_ignored(tmp_path):
    log, clock, _ = make(tmp_path)
    log.log_result({"ts": 100.0, "results": {"fake": {"x": 1}}})
    assert log.flush() == 0 and log.frames == 1


def test_batch_is_one_transaction(tmp_path, monkeypatch):
    log, clock, _ = make(tmp_path)
    for i in range(50):                              # 5 s at 10 fps
        log.log_result(result(100.0 + i / 10))
    calls = []
    real = sqlite3.Connection.executemany
    orig_connect = log._connect

    def counting_connect():
        db = orig_connect()

        class Wrapped:
            def __getattr__(self, n):
                return getattr(db, n)

            def __enter__(self):
                db.__enter__()
                return self

            def __exit__(self, *a):
                return db.__exit__(*a)

            def executemany(self, sql, data):
                data = list(data)
                calls.append(len(data))
                return real(db, sql, data)

            def close(self):
                db.close()
        return Wrapped()

    monkeypatch.setattr(log, "_connect", counting_connect)
    assert log.flush() == 100
    assert calls == [100]                            # one executemany, one commit
    assert len(rows(log)) == 100


def test_buffer_cap_drops_oldest_and_counts(tmp_path):
    log, clock, _ = make(tmp_path, max_buffer=10)
    for i in range(8):                               # 16 rows into a 10-row buffer
        log.log_result(result(100.0 + i))
    assert log.rows_dropped == 6
    log.flush()
    r = rows(log)
    assert len(r) == 10
    assert r[0]["ts"] == pytest.approx(1_000_103.0)  # frames 0-2 (and half of 3) gone
    assert r[-1]["ts"] == pytest.approx(1_000_107.0)


def test_health_row(tmp_path):
    log, clock, state = make(tmp_path)
    state["sid"] = 3
    for i in range(100):                             # 100 frames ...
        log.log_result(result(100.0 + i / 10))
    state["dropped"] = 66
    clock.t = 110.0                                  # ... in 10 s
    h = log.write_health()
    assert h["fps_face"] == pytest.approx(10.0)
    assert h["dropped"] == 66 and h["session_id"] == 3 and h["fps_eye"] is None
    assert h["rss_mb"] > 10 and h["cpu_pct"] >= 0
    stored = rows(log, "health")
    assert len(stored) == 1 and stored[0]["fps_face"] == pytest.approx(10.0)
    clock.t = 120.0                                  # next interval: no new frames
    assert log.write_health()["fps_face"] == 0 and log.write_health()["dropped"] == 0


def test_rows_older_than_14_days_are_deleted(tmp_path):
    log, clock, _ = make(tmp_path)
    now = clock.wall()
    db = sqlite3.connect(log.path)
    with db:
        for age_days in (20, 15, 13, 1):
            db.execute("INSERT INTO signals VALUES (?, NULL, 'presence', 'confidence', 1, 1)",
                       (now - age_days * 86400,))
            db.execute("INSERT INTO health (ts) VALUES (?)", (now - age_days * 86400,))
    assert log.purge() == 4                          # 2 old signals + 2 old health rows
    left = [round((now - r[0]) / 86400) for r in db.execute("SELECT ts FROM signals ORDER BY ts")]
    assert left == [13, 1]


def test_background_thread_flushes_and_stop_writes_the_rest(tmp_path):
    log = SignalLogger(tmp_path / "t.db", flush_every=0.05, health_every=0.1)
    log.start()
    log.log_result(result(time.monotonic()))
    deadline = time.monotonic() + 2
    while log.rows_written < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert log.rows_written == 2                     # written by the thread
    while not rows(log, "health") and time.monotonic() < deadline:
        time.sleep(0.01)
    assert len(rows(log, "health")) >= 1             # health row written by the thread
    log.flush_every = 3600                           # no more periodic flushes ...
    time.sleep(0.06)
    log.log_result(result(time.monotonic()))
    log.stop()                                       # ... so this row comes from the final flush
    assert log.rows_written == 4


def test_from_config_disabled_and_enabled(tmp_path):
    off = {"analytics": {"signals": {"enabled": False}}}
    assert from_config(off, tmp_path / "a.db", lambda: None, None) is None
    assert from_config({}, tmp_path / "a.db", lambda: None, None) is None
    on = {"analytics": {"signals": {"enabled": True, "flush_every_s": 5, "retention_days": 14,
                                    "max_buffer_rows": 123}}}
    log = from_config(on, tmp_path / "a.db", lambda: None, None)
    assert log.flush_every == 5 and log._buf.maxlen == 123 and log.retention_s == 14 * 86400


def test_config_matches_claude_md(tmp_path):
    from tracker.pipeline import load_config
    c = load_config()["analytics"]["signals"]
    assert c["enabled"] is True
    assert (c["flush_every_s"], c["health_every_s"], c["retention_days"]) == (5, 10, 14)


def test_tracker_feeds_the_logger(tmp_path):
    """Tracker wiring: frames through the real Pipeline end up as signal rows."""
    import numpy as np
    from tracker.main import Tracker
    from tracker.store import Store

    class Cam:
        seq = 0

        def start(self):
            return self

        def stop(self):
            pass

        def stats(self):
            return {"dropped": 0}

        def get_latest(self, out=None):
            self.seq += 1
            out = np.zeros((480, 640, 3), np.uint8) if out is None else out
            return out, time.monotonic(), self.seq

    class Face:
        name = "presence"

        def process(self, frame, ts, ctx=None):
            return {"present": True, "confidence": 0.8, "faces": 1, "box": (1, 2, 3, 40), "ms": 1.0}

    cfg = {"pipeline": {"width": 32, "height": 24, "fps": 200},
           "analytics": {"signals": {"enabled": True, "flush_every_s": 0.05}}}
    tr = Tracker(cfg, camera_factory=Cam, detectors=[Face()],
                 store=Store(tmp_path / "w.db"), log=lambda *_: None).start()
    deadline = time.monotonic() + 2
    while tr.signals.rows_written < 20 and time.monotonic() < deadline:
        time.sleep(0.01)
    tr.stop()
    r = rows(tr.signals)
    assert len(r) >= 20 and {x["name"] for x in r} == {"confidence", "face_h_px"}
    assert {x["value"] for x in r if x["name"] == "face_h_px"} == {40.0}


def test_both_method_logs_each_methods_angles(tmp_path):
    log, clock, _ = make(tmp_path)
    r = result(100.0)
    hp = {"ok": True, "yaw_raw": 1.0, "pitch_raw": 2.0, "roll_raw": 3.0, "yaw": 1.0, "pitch": 2.0, "roll": 3.0}
    for m in ("baseline", "full"):
        hp.update({f"{k}_{m}": v for k, v in list(hp.items()) if k in ("yaw_raw", "pitch_raw", "roll_raw",
                                                                      "yaw", "pitch", "roll")})
    r["results"]["headpose"] = hp
    log.log_result(r)
    log.flush()
    names = {x["name"] for x in rows(log) if x["detector"] == "headpose"}
    assert {"yaw", "yaw_full", "yaw_raw_full", "yaw_baseline", "roll_raw_baseline"} <= names
    assert len(names) == 18


def eye_result(ts, ok=True, baseline_new=False):
    eyes = {"ok": ok, "ms": 11.0}
    if ok:
        eyes.update(ear_right=0.31, ear_left=0.29, ear=0.30, baseline=0.30 if baseline_new else None,
                    baseline_new=baseline_new, points=[[0, 0]] * 12)
    return {"ts": ts, "seq": 1, "ms": 12.0, "path": "eye", "results": {"eyes": eyes}}


def test_eye_path_logs_ear_per_eye_and_baseline_once(tmp_path):
    log, clock, _ = make(tmp_path)
    log.log_result(eye_result(100.0))
    log.log_result(eye_result(100.07, baseline_new=True))
    log.log_result(eye_result(100.13, ok=False))               # failed fit: no rows
    log.log_result({"ts": 100.2, "seq": 2, "ms": 1.0, "path": "eye", "results": {}})  # no face
    log.flush()
    got = [(x["detector"], x["name"], x["value"]) for x in rows(log)]
    assert got == [("eyes", "ear_right", 0.31), ("eyes", "ear_left", 0.29),
                   ("eyes", "ear_right", 0.31), ("eyes", "ear_left", 0.29),
                   ("eyes", "ear_baseline", 0.30)]              # points are never stored
    assert log.eye_frames == 4 and log.frames == 0              # eye frames don't count as face fps


def test_health_has_fps_eye_when_the_eye_path_runs(tmp_path):
    log, clock, _ = make(tmp_path)
    for i in range(150):                             # 15 fps eye path ...
        log.log_result(eye_result(100.0 + i / 15))
    for i in range(100):                             # ... next to the 10 fps face path
        log.log_result(result(100.0 + i / 10))
    clock.t = 110.0
    h = log.write_health()
    assert h["fps_eye"] == pytest.approx(15.0) and h["fps_face"] == pytest.approx(10.0)
    clock.t = 120.0
    assert log.write_health()["fps_eye"] == 0        # eyes on, but no frames this interval


def test_blink_logs_its_duration_once(tmp_path):
    log, clock, _ = make(tmp_path)
    r = eye_result(100.0)
    r["results"]["blink"] = {"ok": True, "blink": None, "count": 0}
    log.log_result(r)
    r2 = eye_result(100.07)
    r2["results"]["blink"] = {"ok": True, "blink": {"ts": 99.9, "duration_ms": 180.0}, "count": 1}
    log.log_result(r2)
    log.flush()
    got = [(x["detector"], x["name"], x["value"]) for x in rows(log) if x["detector"] == "blink"]
    assert got == [("blink", "blink_ms", 180.0)]


def test_eye_path_logs_lid_gap_when_present(tmp_path):
    log, clock, _ = make(tmp_path)
    r = eye_result(100.0)
    r["results"]["eyes"].update(lid_gap_right=0.31, lid_gap_left=None,      # not measurable: no row
                                lower_lid_right=0.12)             # removed measure: not logged
    log.log_result(r)
    log.flush()
    got = {x["name"]: x["value"] for x in rows(log)}
    assert got == {"ear_right": 0.31, "ear_left": 0.29, "lid_gap_right": 0.31}


def test_perclos_logs_perclos_once_a_second_and_each_long_closure(tmp_path):
    log, clock, _ = make(tmp_path)
    for i, (tick, closure) in enumerate([(True, None), (False, None),
                                         (False, {"ts": 99.0, "duration_ms": 1400.0}), (True, None)]):
        r = eye_result(100.0 + i / 15)
        r["results"]["perclos"] = {"ok": True, "perclos": 0.05 + i / 100, "perclos_log": tick, "closure": closure}
        log.log_result(r)
    log.log_result({**eye_result(101.0), "results": {"perclos": {"ok": True, "perclos": None, "perclos_log": True}}})
    log.flush()
    got = [(x["name"], x["value"]) for x in rows(log) if x["detector"] == "perclos"]
    assert got == [("perclos", 0.05), ("closure_ms", 1400.0), ("perclos", 0.08)]


def test_health_rows_carry_the_config_hash(tmp_path):
    log, clock, _ = make(tmp_path)
    log.config_hash = config_hash({"pipeline": {"eye_fps": 28}})
    clock.t = 110.0
    log.write_health()
    assert rows(log, "health")[0]["config_hash"] == log.config_hash


def test_config_hash_ignores_key_order_and_sees_changes():
    a = {"pipeline": {"fps": 10, "eye_fps": 15}, "camera": {"width": 1920}}
    b = {"camera": {"width": 1920}, "pipeline": {"eye_fps": 15, "fps": 10}}
    assert config_hash(a) == config_hash(b) and len(config_hash(a)) == 10
    assert config_hash(a) != config_hash({**a, "pipeline": {"fps": 10, "eye_fps": 28}})


def test_old_health_table_gets_the_config_hash_column(tmp_path):
    path = tmp_path / "old.db"
    with sqlite3.connect(path) as db:                # health table from before step 18
        db.execute("CREATE TABLE health (ts REAL NOT NULL, session_id INTEGER, fps_face REAL, "
                   "fps_eye REAL, dropped INTEGER, rss_mb REAL, cpu_pct REAL, temp_c REAL)")
    SignalLogger(path)
    with sqlite3.connect(path) as db:
        cols = [r[1] for r in db.execute("PRAGMA table_info(health)")]
    assert cols[-1] == "config_hash"
