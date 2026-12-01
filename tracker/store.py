"""SQLite store for sessions and events. Numbers and text only: never images.

The tracker, the API and the `tracker.sessions` CLI all use this file at the same time,
from different threads and processes. That's why:
- WAL mode: readers never block the writer and vice versa.
- Every call opens its own short-lived connection (cheap in SQLite, and safe across
  threads/processes). Events are rare (a few per hour), so the cost doesn't matter.
- "At most one open session" is enforced by the database itself (a partial unique
  index), so two `start` commands at the same moment can't both succeed.

Session data is private to the Pi: the file lives in data/ (gitignored) and is only
served over localhost.
"""

import sqlite3
import time
from contextlib import closing
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATH = "data/seeker.db"
SCHEMA_VERSION = 1
TRIGGERS = ("manual", "camera", "mac")  # what started / ended a session

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id          INTEGER PRIMARY KEY,
    topic       TEXT,                         -- NULL for automatic sessions until named
    started     REAL NOT NULL,                -- Unix time (s)
    ended       REAL,                         -- NULL while the session is open
    started_by  TEXT NOT NULL CHECK (started_by IN ('manual', 'camera', 'mac')),
    ended_by    TEXT CHECK (ended_by IN ('manual', 'camera', 'mac'))
);
-- At most one open session: every open row has (ended IS NULL) = 1, so a second one
-- would be a duplicate in this index.
CREATE UNIQUE INDEX IF NOT EXISTS one_open_session ON sessions((ended IS NULL))
    WHERE ended IS NULL;

CREATE TABLE IF NOT EXISTS events (
    id          INTEGER PRIMARY KEY,
    ts          REAL NOT NULL,                -- Unix time (s) when the state really started
    session_id  INTEGER REFERENCES sessions(id),  -- NULL = outside any session
    source      TEXT NOT NULL,                -- camera | activity | fusion
    event       TEXT NOT NULL,                -- e.g. present, absent
    value,                                    -- untyped: a number, a category name, or NULL
    confidence  REAL NOT NULL DEFAULT 1.0
);
CREATE INDEX IF NOT EXISTS events_by_session ON events(session_id, ts);
CREATE INDEX IF NOT EXISTS events_by_ts ON events(ts);
"""


class SessionError(Exception):
    """A session command that can't be done right now (e.g. stop with nothing open)."""


class Store:
    def __init__(self, path: str | Path = DEFAULT_PATH):
        p = Path(path)
        self.path = p if p.is_absolute() else PROJECT_ROOT / p
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db:
            db.execute("PRAGMA journal_mode=WAL")  # persistent: set once per database file
            with db:
                db.executescript(SCHEMA)
                db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")  # for future migrations

    def _connect(self) -> sqlite3.Connection:
        # timeout: wait up to 5 s if another process is writing, instead of failing.
        db = sqlite3.connect(self.path, timeout=5.0)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def _query(self, sql: str, args=()) -> list[dict]:
        with closing(self._connect()) as db:
            return [dict(r) for r in db.execute(sql, args)]

    # --- sessions ------------------------------------------------------------
    def start_session(self, topic: str | None, started_by: str = "manual",
                      ts: float | None = None) -> dict:
        if started_by not in TRIGGERS:
            raise ValueError(f"started_by must be one of {TRIGGERS}")
        ts = time.time() if ts is None else ts
        try:
            with closing(self._connect()) as db, db:
                cur = db.execute(
                    "INSERT INTO sessions (topic, started, started_by) VALUES (?, ?, ?)",
                    (topic, ts, started_by))
                sid = cur.lastrowid
                # Same transaction: a session and its session_start event exist together.
                db.execute("INSERT INTO events (ts, session_id, source, event) "
                           "VALUES (?, ?, 'session', 'session_start')", (ts, sid))
        except sqlite3.IntegrityError:
            open_ = self.open_session()
            raise SessionError(
                f"session {open_['id']} ({_label(open_)}) is still open. "
                "Stop it first: python -m tracker.sessions stop") from None
        return self.get_session(sid)

    def stop_session(self, ended_by: str = "manual", ts: float | None = None) -> dict:
        if ended_by not in TRIGGERS:
            raise ValueError(f"ended_by must be one of {TRIGGERS}")
        ts = time.time() if ts is None else ts
        with closing(self._connect()) as db, db:
            row = db.execute("SELECT id, started FROM sessions WHERE ended IS NULL").fetchone()
            if row is None:
                raise SessionError("no session is open")
            # A stop can't end before the start (e.g. clock jumped back): clamp.
            end = max(ts, row["started"])
            db.execute("UPDATE sessions SET ended = ?, ended_by = ? WHERE id = ?",
                       (end, ended_by, row["id"]))
            db.execute("INSERT INTO events (ts, session_id, source, event, value) "
                       "VALUES (?, ?, 'session', 'session_end', ?)",
                       (end, row["id"], round(end - row["started"], 1)))
        return self.get_session(row["id"])

    def open_session(self) -> dict | None:
        rows = self._query("SELECT * FROM sessions WHERE ended IS NULL")
        return _with_duration(rows[0]) if rows else None

    def get_session(self, session_id: int) -> dict | None:
        rows = self._query(
            "SELECT s.*, (SELECT COUNT(*) FROM events e WHERE e.session_id = s.id) AS event_count "
            "FROM sessions s WHERE s.id = ?", (session_id,))
        return _with_duration(rows[0]) if rows else None

    def list_sessions(self, limit: int = 100) -> list[dict]:
        rows = self._query(
            "SELECT s.*, (SELECT COUNT(*) FROM events e WHERE e.session_id = s.id) AS event_count "
            "FROM sessions s ORDER BY s.started DESC LIMIT ?", (limit,))
        return [_with_duration(r) for r in rows]

    # --- events --------------------------------------------------------------
    def add_event(self, ts: float, source: str, event: str, value=None,
                  confidence: float = 1.0, session_id: int | None = None) -> int:
        with closing(self._connect()) as db, db:
            cur = db.execute(
                "INSERT INTO events (ts, session_id, source, event, value, confidence) "
                "VALUES (?, ?, ?, ?, ?, ?)", (ts, session_id, source, event, value, confidence))
            return cur.lastrowid

    def set_event_value(self, event_id: int, value) -> None:
        """Fill in an event's value later, e.g. a look_away's duration once I look back."""
        with closing(self._connect()) as db, db:
            db.execute("UPDATE events SET value = ? WHERE id = ?", (value, event_id))

    def events(self, session_id: int | None) -> list[dict]:
        """Events of one session in time order (session_id None = events outside sessions)."""
        if session_id is None:
            return self._query("SELECT * FROM events WHERE session_id IS NULL ORDER BY ts, id")
        return self._query("SELECT * FROM events WHERE session_id = ? ORDER BY ts, id", (session_id,))


def _with_duration(s: dict) -> dict:
    end = s["ended"] if s["ended"] is not None else time.time()
    s["duration_s"] = round(end - s["started"], 1)
    return s


def _label(s: dict) -> str:
    return f'"{s["topic"]}"' if s["topic"] else f"auto, started by {s['started_by']}"
