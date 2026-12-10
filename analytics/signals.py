"""Signals: the raw numbers behind every detector, logged per processed frame, plus
health stats every 10 s. Numbers only: never frames, crops or images.

Why log raw values and not just events: events are thresholded and debounced. With the
raw signal (e.g. face confidence 0.62, 0.58, 0.31 ...) analytics/tune.py can later replay
other thresholds without re-recording, and metrics.py can see *why* a detector failed.

Tables (in the same SQLite file as sessions/events):
  signals(ts, session_id, detector, name, value, latency_ms)   one row per value per frame
  health(ts, session_id, fps_face, fps_eye, dropped, rss_mb, cpu_pct, temp_c, config_hash)   every 10 s

Rows are written only while a face is present (no face = nothing to measure).

Memory and disk rules (CLAUDE.md):
- Rows are buffered in RAM and written in ONE transaction every 5 s, by a background
  thread, so the pipeline thread never waits for the disk.
- The buffer is capped (default 20,000 rows, ~2 MB); if the database is stuck, the oldest
  rows are dropped and counted instead of letting memory grow.
- Rows older than 14 days are deleted at start-up and then once an hour. Before that,
  analytics/summaries.py keeps one row per minute (head pose, look_away, blinks, PERCLOS)
  forever; it runs in this writer thread, once a minute after a flush.

Run:
  python -m analytics.signals --benchmark --duration 600
      signals off vs on, each in a fresh process with a temporary database:
      extra RSS / CPU, rows and bytes per hour, size after 14 days.
"""

import argparse
import hashlib
import json
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from contextlib import closing
from pathlib import Path

import psutil

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SCHEMA = """
CREATE TABLE IF NOT EXISTS signals (
    ts          REAL NOT NULL,        -- Unix time (s) of the frame
    session_id  INTEGER,              -- NULL = outside any session
    detector    TEXT NOT NULL,        -- e.g. presence
    name        TEXT NOT NULL,        -- e.g. confidence, face_h_px
    value       REAL,                 -- NULL when not measurable (e.g. no face -> no height)
    latency_ms  REAL                  -- frame capture -> detector result
);
CREATE INDEX IF NOT EXISTS signals_by_ts ON signals(ts);

CREATE TABLE IF NOT EXISTS health (
    ts          REAL NOT NULL,
    session_id  INTEGER,
    fps_face    REAL,                 -- frames processed per second (face path)
    fps_eye     REAL,                 -- eye path frames per second; NULL if eyes are off
    dropped     INTEGER,              -- camera frames overwritten unread since last row
    rss_mb      REAL,
    cpu_pct     REAL,                 -- % of one core, since last row
    temp_c      REAL,                 -- NULL where the machine has no thermal sensor
    config_hash TEXT                  -- effective config (incl. --set overrides) of this run
);
CREATE INDEX IF NOT EXISTS health_by_ts ON health(ts);
"""


# Which numbers each detector contributes. Add a line here when a detector is added.
def _presence(r: dict) -> list[tuple[str, float | None]]:
    box = r.get("box")
    return [("confidence", float(r.get("confidence", 0.0))),
            ("face_h_px", float(box[3]) if box else None)]


HEADPOSE_NAMES = ("yaw_raw", "pitch_raw", "roll_raw", "yaw", "pitch", "roll")


def _headpose(r: dict) -> list[tuple[str, float | None]]:
    """The angles events use (plain names), plus, in method 'both', each method's own set
    (e.g. yaw_full, yaw_raw_baseline) so the two can be compared from one recording."""
    if not r.get("ok"):
        return []
    rows = [(n, float(r[n])) for n in HEADPOSE_NAMES]
    for m in ("baseline", "full"):
        rows += [(f"{n}_{m}", float(r[f"{n}_{m}"])) for n in HEADPOSE_NAMES if f"{n}_{m}" in r]
    if "landmarks_ms_full" in r:                 # cost of LBF + solvePnP this frame (0 when reused)
        rows.append(("landmarks_ms_full", float(r["landmarks_ms_full"])))
    return rows


EYE_MEASURES = ("lid_gap_right", "lid_gap_left")


def _eyes(r: dict) -> list[tuple[str, float | None]]:
    """EAR per eye on every eye-path frame (blink.py / tune.py replay these), and the
    open-eye baseline once, on the frame it is set."""
    if not r.get("ok"):
        return []
    rows = [("ear_right", float(r["ear_right"])), ("ear_left", float(r["ear_left"]))]
    # lid_gap, kept for comparison with EAR; None = not measurable.
    rows += [(n, float(r[n])) for n in EYE_MEASURES if r.get(n) is not None]
    if r.get("baseline_new"):
        rows.append(("ear_baseline", float(r["baseline"])))
    return rows


def _blink(r: dict) -> list[tuple[str, float | None]]:
    """One row per blink: its duration (the blink event has it too; here it sits next to
    the EAR rows for analysis)."""
    b = r.get("blink")
    return [("blink_ms", float(b["duration_ms"]))] if b else []


def _perclos(r: dict) -> list[tuple[str, float | None]]:
    """PERCLOS once a second (it changes slowly) and the length of each closure > 500 ms."""
    rows = []
    if r.get("perclos_log") and r.get("perclos") is not None:
        rows.append(("perclos", float(r["perclos"])))
    if r.get("closure"):
        rows.append(("closure_ms", float(r["closure"]["duration_ms"])))
    return rows


EXTRACTORS = {"presence": _presence, "headpose": _headpose, "eyes": _eyes, "blink": _blink,
              "perclos": _perclos}


def _temp_c() -> float | None:
    try:
        return int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000
    except (OSError, ValueError):
        return None


def config_hash(cfg: dict) -> str:
    """Short hash of the effective config, so health rows (and Taguchi runs) can be
    matched to the settings they ran with. Key order doesn't matter."""
    blob = json.dumps(cfg, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:10]


class SignalLogger:
    def __init__(self, db_path: str | Path, session_id=lambda: None, camera_stats=None,
                 flush_every: float = 5.0, health_every: float = 10.0,
                 retention_days: float = 14.0, max_buffer: int = 20_000,
                 wall=time.time, mono=time.monotonic, summarizer=None, config_hash=None):
        p = Path(db_path)
        self.path = p if p.is_absolute() else PROJECT_ROOT / p
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.session_id = session_id            # callable -> current session id or None
        self.camera_stats = camera_stats        # callable -> {"dropped": n, ...} or None
        self.flush_every, self.health_every = flush_every, health_every
        self.retention_s = retention_days * 86400
        self.wall, self.mono = wall, mono
        self.summarizer = summarizer            # analytics.summaries.Summarizer or None
        self.config_hash = config_hash          # written on every health row

        self._buf: deque = deque(maxlen=max_buffer)  # full deque drops the oldest row
        self._lock = threading.Lock()
        self.frames = 0                 # processed frames seen (for fps_face)
        self.eye_frames = 0             # eye-path frames seen (for fps_eye)
        self.rows_written = 0
        self.rows_dropped = 0           # dropped because the buffer was full
        self._proc = psutil.Process()
        self._proc.cpu_percent(None)
        self._last_health = (self.mono(), 0, 0, self._dropped_now())
        self._stop = threading.Event()
        self._thread = None

        with closing(self._connect()) as db, db:
            db.executescript(SCHEMA)
            cols = {r[1] for r in db.execute("PRAGMA table_info(health)")}
            if "config_hash" not in cols:       # databases from before step 18
                db.execute("ALTER TABLE health ADD COLUMN config_hash TEXT")
        self.purge()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=5.0)

    def _dropped_now(self) -> int:
        return self.camera_stats()["dropped"] if self.camera_stats else 0

    # --- pipeline thread: cheap, no disk ---------------------------------------
    def log_result(self, result: dict) -> None:
        """Pipeline on_result hook. Turns one frame's results into a few rows in RAM."""
        ts_mono = result["ts"]
        now_mono = self.mono()
        wall_ts = self.wall() - (now_mono - ts_mono)       # monotonic -> wall clock
        latency = round((now_mono - ts_mono) * 1000, 2)
        sid = self.session_id()
        rows = []
        presence = result["results"].get("presence")
        # Log only while a face is present (decided 2026-12-01): no face = nothing to
        # measure, and it keeps the database small when nobody is at the desk.
        # Frames are still counted, so health fps stays correct.
        face = presence is None or presence.get("present", False)
        for det, r in (result["results"].items() if face else ()):
            extract = EXTRACTORS.get(det)
            if extract:
                rows += [(wall_ts, sid, det, name, val, latency) for name, val in extract(r)]
        with self._lock:
            if result.get("path") == "eye":     # EyePath result (tracker/pipeline.py)
                self.eye_frames += 1
            else:
                self.frames += 1
            overflow = len(self._buf) + len(rows) - self._buf.maxlen
            if overflow > 0:
                self.rows_dropped += overflow
            self._buf.extend(rows)

    # --- writer thread -----------------------------------------------------------
    def flush(self) -> int:
        """Write all buffered rows in one transaction. Returns how many were written."""
        with self._lock:
            rows = list(self._buf)
            self._buf.clear()
        if not rows:
            return 0
        try:
            with closing(self._connect()) as db, db:
                db.executemany("INSERT INTO signals VALUES (?, ?, ?, ?, ?, ?)", rows)
        except sqlite3.Error as e:
            print(f"signals: write failed ({e}); keeping {len(rows)} rows for the next try",
                  file=sys.stderr)
            with self._lock:                    # put them back in front, still capped
                keep = rows[-(self._buf.maxlen - len(self._buf)):] if len(self._buf) < self._buf.maxlen else []
                self.rows_dropped += len(rows) - len(keep)
                self._buf.extendleft(reversed(keep))
            return 0
        self.rows_written += len(rows)
        return len(rows)

    def write_health(self) -> dict:
        now = self.mono()
        last_t, last_frames, last_eye, last_dropped = self._last_health
        with self._lock:
            frames, eye_frames = self.frames, self.eye_frames
        dropped = self._dropped_now()
        dt = max(now - last_t, 1e-6)
        row = {"ts": self.wall(), "session_id": self.session_id(),
               "fps_face": round((frames - last_frames) / dt, 2),
               "fps_eye": round((eye_frames - last_eye) / dt, 2) if eye_frames else None,
               "dropped": dropped - last_dropped,
               "rss_mb": round(self._proc.memory_info().rss / 1e6, 1),
               "cpu_pct": round(self._proc.cpu_percent(None), 1), "temp_c": _temp_c(),
               "config_hash": self.config_hash}
        with closing(self._connect()) as db, db:
            db.execute("INSERT INTO health (ts, session_id, fps_face, fps_eye, dropped, rss_mb, "
                       "cpu_pct, temp_c, config_hash) VALUES (:ts, :session_id, :fps_face, "
                       ":fps_eye, :dropped, :rss_mb, :cpu_pct, :temp_c, :config_hash)", row)
        self._last_health = (now, frames, eye_frames, dropped)
        return row

    def purge(self) -> int:
        cutoff = self.wall() - self.retention_s
        with closing(self._connect()) as db, db:
            n = db.execute("DELETE FROM signals WHERE ts < ?", (cutoff,)).rowcount
            n += db.execute("DELETE FROM health WHERE ts < ?", (cutoff,)).rowcount
        return n

    def start(self) -> "SignalLogger":
        if self._thread is None:
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="signals", daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None
        self.flush()  # don't lose the last < 5 s
        if self.summarizer is not None:
            try:
                self.summarizer.update(force=True)
            except Exception as e:
                print(f"summaries: {e!r}", file=sys.stderr)

    def _run(self) -> None:
        next_flush = next_health = self.mono()
        next_flush += self.flush_every
        next_health += self.health_every
        next_purge = self.mono() + 3600
        while not self._stop.wait(max(0.0, min(next_flush, next_health) - self.mono())):
            now = self.mono()
            try:
                if now >= next_flush:
                    self.flush()
                    next_flush += self.flush_every
                    if self.summarizer is not None:
                        self.summarizer.update()    # once a minute, right after a flush
                if now >= next_health:
                    self.write_health()
                    next_health += self.health_every
                if now >= next_purge:
                    self.purge()
                    next_purge += 3600
            except Exception as e:  # never let the logger thread die silently
                print(f"signals: {e!r}", file=sys.stderr)


def from_config(cfg: dict, db_path, session_id, camera_stats) -> SignalLogger | None:
    """SignalLogger if analytics.signals.enabled, else None."""
    c = cfg.get("analytics", {}).get("signals", {})
    if not c.get("enabled", False):
        return None
    summarizer = None
    if cfg.get("analytics", {}).get("summaries", {}).get("enabled", False):
        from analytics.summaries import Summarizer     # minute rows, kept forever
        summarizer = Summarizer(db_path)
    return SignalLogger(db_path, session_id=session_id, camera_stats=camera_stats,
                        flush_every=c.get("flush_every_s", 5), health_every=c.get("health_every_s", 10),
                        retention_days=c.get("retention_days", 14),
                        max_buffer=c.get("max_buffer_rows", 20_000), summarizer=summarizer,
                        config_hash=config_hash(cfg))


# --- benchmark ----------------------------------------------------------------------
def _db_bytes(path: Path) -> int:
    with closing(sqlite3.connect(path)) as db:
        db.execute("PRAGMA wal_checkpoint(TRUNCATE)")  # fold the WAL into the main file
    return sum(f.stat().st_size for f in path.parent.glob(path.name + "*"))


def _child(signals_on: bool, duration: float, db: Path) -> dict:
    """One benchmark run: the real Tracker (camera + presence), no API, temporary DB."""
    from tracker.main import Tracker
    from tracker.pipeline import load_config
    cfg = load_config()
    cfg.setdefault("store", {})["path"] = str(db)
    cfg.setdefault("analytics", {}).setdefault("signals", {})["enabled"] = signals_on
    proc = psutil.Process()
    t_start = time.monotonic()                            # rows are written from here on
    tracker = Tracker(cfg, log=lambda *_: None).start()
    time.sleep(60 if duration > 120 else duration / 4)   # warm-up: model + DNN memory settle
    proc.cpu_percent(None)
    rss_start = rss_max = proc.memory_info().rss / 1e6
    t0 = time.monotonic()
    while time.monotonic() - t0 < duration:
        time.sleep(5)
        rss_max = max(rss_max, proc.memory_info().rss / 1e6)
    cpu = proc.cpu_percent(None)
    rss_end = proc.memory_info().rss / 1e6
    frames = tracker.frames
    run_s = time.monotonic() - t_start                    # warm-up + measurement
    tracker.stop()
    with closing(sqlite3.connect(db)) as c:
        tables = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        n_sig = c.execute("SELECT COUNT(*) FROM signals").fetchone()[0] if "signals" in tables else 0
        n_health = c.execute("SELECT COUNT(*) FROM health").fetchone()[0] if "health" in tables else 0
    return {"signals": signals_on, "duration_s": duration, "run_s": run_s, "frames": frames,
            "rss_start": rss_start, "rss_end": rss_end, "rss_max": rss_max, "cpu_pct": cpu,
            "signal_rows": n_sig, "health_rows": n_health, "db_bytes": _db_bytes(db),
            "dropped_rows": tracker.signals.rows_dropped if tracker.signals else 0}


def benchmark(duration: float) -> None:
    results = []
    with tempfile.TemporaryDirectory(dir=PROJECT_ROOT / "data") as tmp:
        for state in ("off", "on"):
            print(f"running signals={state} for {duration:g} s (+ warm-up) ...", flush=True)
            db = Path(tmp) / f"bench_{state}.db"
            out = subprocess.run([sys.executable, "-m", "analytics.signals", "--child", state,
                                  "--duration", str(duration), "--db", str(db)],
                                 capture_output=True, text=True, check=True, cwd=PROJECT_ROOT).stdout
            results.append(json.loads(out.strip().splitlines()[-1]))
    off, on = results
    # Rows and bytes accumulate over the WHOLE run (warm-up included), so scale by run_s,
    # not by the measurement duration.
    per_h = 3600 / on["run_s"]
    extra_bytes_h = (on["db_bytes"] - off["db_bytes"]) * per_h
    print(f"\n{'':26}{'signals off':>14}{'signals on':>14}")
    for label, key, fmt in [("frames", "frames", "{:.0f}"), ("CPU % of one core", "cpu_pct", "{:.1f}"),
                            ("RSS after warm-up MB", "rss_start", "{:.1f}"), ("RSS end MB", "rss_end", "{:.1f}"),
                            ("RSS max MB", "rss_max", "{:.1f}"), ("signal rows", "signal_rows", "{:.0f}"),
                            ("health rows", "health_rows", "{:.0f}"), ("DB bytes", "db_bytes", "{:.0f}"),
                            ("rows dropped", "dropped_rows", "{:.0f}")]:
        print(f"{label:26}" + "".join(f"{fmt.format(r[key]):>14}" for r in results))
    print(f"\ncost of signals: +{on['cpu_pct'] - off['cpu_pct']:.1f}% CPU, "
          f"+{on['rss_max'] - off['rss_max']:.1f} MB RSS (max), "
          f"RSS growth during run {on['rss_end'] - on['rss_start']:+.1f} MB")
    print(f"per hour: {on['signal_rows'] * per_h:,.0f} signal rows, "
          f"{on['health_rows'] * per_h:,.0f} health rows, {extra_bytes_h / 1e6:.1f} MB on disk")
    print(f"14 days at 8 h/day: about {extra_bytes_h * 8 * 14 / 1e6:.0f} MB "
          f"(older rows are deleted, so this is the steady-state size)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Per-frame signal logging (numbers only).")
    parser.add_argument("--benchmark", action="store_true", help="signals off vs on")
    parser.add_argument("--duration", type=float, default=600)
    parser.add_argument("--child", choices=("on", "off"), help=argparse.SUPPRESS)
    parser.add_argument("--db", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        print(json.dumps(_child(args.child == "on", args.duration, Path(args.db))))
    elif args.benchmark:
        benchmark(args.duration)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
