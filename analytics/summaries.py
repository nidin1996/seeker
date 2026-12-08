"""Minute summaries: one row per minute with a face, kept forever, for long-term analysis.

Why: the raw `signals` rows (head pose and PERCLOS for every frame) are deleted after 14
days (analytics/signals.py), which is too short for patterns across weeks. Keeping them
all would be ~100 rows a second. One row per minute keeps what later analysis needs
(head pose, look_away, blinks, PERCLOS) in ~500 rows per 8-hour day, a few MB a year.

    minute_summaries   one row per minute in which a face was seen, never deleted

Each row is computed from what is already in the database: the `signals` rows (head pose,
EAR, PERCLOS) and the `events` (`blink`, `look_away`). The live tracker and the backfill
therefore share one code path. The live tracker (signals writer thread) summarises every
60 s and recomputes the last 15 minutes each time, so a look_away that was still open
the first time gets its final length (rows are replaced, not added).

Run:
  python -m analytics.summaries backfill   # every minute still in `signals` (last 14 days)

Numbers only, never images (CLAUDE.md).
"""

import argparse
import sqlite3
import sys
import time
from collections import Counter
from contextlib import closing
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SCHEMA = """
CREATE TABLE IF NOT EXISTS minute_summaries (
    minute        INTEGER PRIMARY KEY,  -- Unix time (s) of the minute's start, local clock not applied
    session_id    INTEGER,              -- the session most of the minute's frames belong to; NULL = none
    face_s        INTEGER NOT NULL,     -- seconds of the minute with a face (any face-path frame)
    eye_s         INTEGER,              -- seconds with an eye-path measurement (blinks are counted here)
    yaw_med REAL, yaw_p10 REAL, yaw_p90 REAL,         -- smoothed head pose, degrees
    pitch_med REAL, pitch_p10 REAL, pitch_p90 REAL,
    roll_med REAL, roll_p10 REAL, roll_p90 REAL,
    head_speed_dps REAL,                -- mean head movement, deg/s (yaw + pitch, per-second means)
    look_away_n   INTEGER NOT NULL,     -- look_away events that started in this minute
    look_away_s   REAL NOT NULL,        -- seconds of this minute spent looking away
    blinks        INTEGER NOT NULL,     -- blink events in this minute
    blink_ms_med  REAL,                 -- median blink duration
    perclos_mean  REAL, perclos_max REAL,             -- PERCLOS samples (1/s) in this minute
    closures      INTEGER NOT NULL      -- eye closures > 500 ms that ended in this minute
);
"""

# PERCLOS was logged as detector "drowsy" up to 2026-12-08 (sessions <= 14), "perclos" after.
PERCLOS_DETECTORS = ("perclos", "drowsy")
RECENT_MIN = 15           # live: recompute this many recent minutes each pass


def ensure_schema(db: sqlite3.Connection) -> None:
    db.executescript(SCHEMA)


def _q(v, p):
    return float(np.percentile(v, p)) if len(v) else None


def _signals(db, t0, t1, detectors, names):
    """(ts, session_id, detector, name, value) for these detectors/names in [t0, t1)."""
    d = ",".join("?" * len(detectors))
    n = ",".join("?" * len(names))
    return db.execute(f"SELECT ts, session_id, detector, name, value FROM signals "
                      f"WHERE ts >= ? AND ts < ? AND detector IN ({d}) AND name IN ({n}) ORDER BY ts",
                      (t0, t1, *detectors, *names)).fetchall()


def _open_end(db, ts: float, now: float, gap_s: float = 10.0) -> float:
    """Where a look_away without a duration ends. Usually it is still going (end = now). But
    if the tracker was stopped mid-look-away it was never closed: it ends at the next
    present/absent/look_away event, or where the face frames stop (the first gap > gap_s:
    the face is gone or the tracker stopped), whichever comes first."""
    nxt, = db.execute("SELECT MIN(ts) FROM events WHERE ts > ? AND event IN "
                      "('present', 'absent', 'look_away')", (ts,)).fetchone()
    end = min(now, nxt) if nxt is not None else now
    last = ts
    for (t,) in db.execute("SELECT ts FROM signals WHERE detector = 'presence' AND ts > ? AND ts <= ? "
                           "ORDER BY ts", (ts, end)):
        if t - last > gap_s:
            break
        last = t
    else:
        if end - last <= gap_s:                 # face frames reach the end: still going
            return max(ts, end)
    return last


def _head_speeds(yaw: list, pitch: list) -> list[float]:
    """Degrees per second between consecutive whole seconds, on per-second mean yaw and
    pitch. Averaging ~10 frames first keeps frame-to-frame jitter (~1.7 deg) from reading
    as movement; seconds without frames break the chain."""
    def per_second(series):
        acc: dict[int, list] = {}
        for t, v in series:
            if v is not None:
                acc.setdefault(int(t), []).append(v)
        return {s: float(np.mean(v)) for s, v in acc.items()}
    y, p = per_second(yaw), per_second(pitch)
    secs = sorted(set(y) & set(p))
    return [float(np.hypot(y[b] - y[a], p[b] - p[a])) for a, b in zip(secs, secs[1:]) if b == a + 1]


def summarize_range(db: sqlite3.Connection, t0: float, t1: float, now: float | None = None) -> int:
    """(Re)write minute rows for the whole minutes in [t0, t1). Minutes without any face
    rows get no row (and an old row for them is removed). Returns rows written."""
    now = time.time() if now is None else now
    m0, m1 = int(t0 // 60) * 60, int(t1 // 60) * 60
    if m1 <= m0:
        return 0
    rows = _signals(db, m0, m1, ("presence", "headpose", "eyes") + PERCLOS_DETECTORS,
                    ("confidence", "yaw", "pitch", "roll", "ear_right", "perclos", "closure_ms"))
    blinks = db.execute("SELECT ts, value FROM events WHERE event='blink' AND ts >= ? AND ts < ?",
                        (m0, m1)).fetchall()
    aways = [(ts, ts + (dur if dur is not None else _open_end(db, ts, now) - ts))
             for ts, dur in db.execute("SELECT ts, value FROM events WHERE event='look_away' "
                                       "AND ts < ? AND (value IS NULL OR ts + value > ?)", (m1, m0))]
    by_min: dict[int, dict] = {}
    for ts, sid, det, name, val in rows:
        m = by_min.setdefault(int(ts // 60) * 60, {"sid": Counter(), "face": set(), "eye": set(),
                                                    "pose": {"yaw": [], "pitch": [], "roll": []},
                                                    "pose_ts": [], "perclos": [], "closures": 0})
        if det == "presence":
            m["face"].add(int(ts))
            m["sid"][sid] += 1
        elif det == "headpose":
            m["pose"][name].append((ts, val))
        elif det == "eyes":
            m["eye"].add(int(ts))
        elif name == "perclos" and val is not None:
            m["perclos"].append(val)
        elif name == "closure_ms":
            m["closures"] += 1
    out = []
    for minute in range(m0, m1, 60):
        m = by_min.get(minute)
        if m is None or not m["face"]:
            db.execute("DELETE FROM minute_summaries WHERE minute = ?", (minute,))
            continue
        pose = {k: np.array([v for _, v in m["pose"][k] if v is not None]) for k in m["pose"]}
        speeds = _head_speeds(m["pose"]["yaw"], m["pose"]["pitch"])
        end = minute + 60
        b = [v for ts, v in blinks if minute <= ts < end]
        out.append({
            "minute": minute, "session_id": m["sid"].most_common(1)[0][0] if m["sid"] else None,
            "face_s": len(m["face"]), "eye_s": len(m["eye"]),
            **{f"{k}_{s}": _q(pose[k], p) for k in ("yaw", "pitch", "roll")
               for s, p in (("med", 50), ("p10", 10), ("p90", 90))},
            "head_speed_dps": float(np.mean(speeds)) if speeds else None,
            "look_away_n": sum(1 for a, _ in aways if minute <= a < end),
            "look_away_s": round(sum(max(0.0, min(e, end) - max(a, minute)) for a, e in aways), 1),
            "blinks": len(b), "blink_ms_med": float(np.median(b)) if b else None,
            "perclos_mean": float(np.mean(m["perclos"])) if m["perclos"] else None,
            "perclos_max": float(np.max(m["perclos"])) if m["perclos"] else None,
            "closures": m["closures"],
        })
    if out:
        cols = list(out[0])
        db.executemany(f"INSERT OR REPLACE INTO minute_summaries ({','.join(cols)}) "
                       f"VALUES ({','.join(':' + c for c in cols)})", out)
    return len(out)


class Summarizer:
    """Live use: `update()` from the signals writer thread, right after a flush, once a
    minute. Summarises up to the last whole minute and recomputes the RECENT_MIN before it."""

    def __init__(self, db_path, wall=time.time, every_s: float = 60.0, recent_min: int = RECENT_MIN):
        p = Path(db_path)
        self.path = p if p.is_absolute() else PROJECT_ROOT / p
        self.wall, self.every_s, self.recent_min = wall, every_s, recent_min
        self._last: float | None = None
        with closing(sqlite3.connect(self.path, timeout=5.0)) as db, db:
            ensure_schema(db)

    def update(self, force: bool = False) -> int:
        """force (at shutdown): run now and include the current, unfinished minute, so the
        last minute before a stop isn't lost (its face_s shows how much of it was seen)."""
        now = self.wall()
        if not force and self._last is not None and now - self._last < self.every_s:
            return 0
        self._last = now
        end = int(now // 60) * 60 + (60 if force else 0)   # live: the current minute isn't finished
        with closing(sqlite3.connect(self.path, timeout=5.0)) as db, db:
            return summarize_range(db, end - 60 * self.recent_min, end, now=now)


def backfill(db_path, now: float | None = None, out=sys.stdout) -> dict:
    """Summarise every minute still in `signals`, one day at a time. Returns minutes per session."""
    now = time.time() if now is None else now
    with closing(sqlite3.connect(db_path, timeout=5.0)) as db, db:
        ensure_schema(db)
        first, = db.execute("SELECT MIN(ts) FROM signals").fetchone()
        if first is None:
            print("no signals to summarise", file=out)
            return {}
        end = int(now // 60) * 60
        t = int(first // 86400) * 86400
        while t < end:
            summarize_range(db, t, min(t + 86400, end), now=now)
            t += 86400
        per = dict(db.execute("SELECT COALESCE(session_id, 0), COUNT(*) FROM minute_summaries "
                              "GROUP BY 1 ORDER BY 1").fetchall())
    for sid, n in per.items():
        print(f"  {'no session' if sid == 0 else f'session {sid}':<12} {n:5d} minutes", file=out)
    print(f"  total        {sum(per.values()):5d} minutes", file=out)
    return per


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m analytics.summaries",
                                     description="Minute summaries (kept forever) from signals and events.")
    parser.add_argument("command", choices=["backfill"], help="summarise every minute still in signals")
    parser.add_argument("--db", default=None, help="SQLite file (default: store.path in config.yaml)")
    a = parser.parse_args(argv)
    if a.db is None:
        from tracker.pipeline import load_config
        a.db = load_config().get("store", {}).get("path", "data/seeker.db")
    path = Path(a.db) if Path(a.db).is_absolute() else PROJECT_ROOT / a.db
    print(f"backfill from {path}")
    backfill(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
