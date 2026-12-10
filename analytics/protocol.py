"""Scripted test protocols: ground truth for scoring the detectors.

A protocol (analytics/protocols/<name>.yaml) is a list of timed actions ("leave the desk
for 30 s"). The runner announces each action in the terminal with a beep, and writes the
TRUE timeline to the `labels` table. Because the script decides what happens when, the
labels are exact without anyone clicking anything.

    python -m tracker.main                       # terminal 1: the tracker must be running
    python -m analytics.protocol presence        # terminal 2: follow the instructions

The runner starts its own session ("protocol: presence"), so events, signals and labels
of the run share one session id. Ctrl+C saves what was done so far and marks the run
"aborted". Numbers and text only.

Labels are the true PHYSICAL state ("absent" for a 6 s lean-out), not the expected event:
metrics.py applies the event rules (absent needs >= 10 s) when it scores the detector.

Beep steps (e.g. the blink protocol): `beeps: 30, gap_s: [2, 5], beep_label: blink` beeps
30 times at random 2-5 s gaps and writes an INSTANT label (ts_end NULL) at each beep.
The gaps are drawn when the protocol is loaded, so the run's length is known up front.

Cue steps (e.g. the perclos protocol): `cues: [{label, say, hold_s: [1, 2, 3]}, ...]` with
`gap_s: [6, 9]` and `warn_s: 2`. Every hold of every cue becomes one action, in random order.
`warn_s` before each action the terminal shows what comes next ("CLOSE your eyes for 2 s"),
while the eyes are still open and on the screen; one beep = start, two beeps = stop. Each
action writes an INTERVAL label from its start beep to its stop beep. Beeps, because the
eyes may be shut or on the keyboard.
"""

import argparse
import math
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

PROTOCOLS_DIR = Path(__file__).resolve().parent / "protocols"
# still = on screen, holding still (jitter); eyes_closed / look_down / heavy_blinks /
# normal_blinks = the perclos protocol's cues and segments
ALLOWED_LABELS = {"present", "absent", "look_away", "still", "blink", "drowsy",
                  "eyes_closed", "look_down", "heavy_blinks", "normal_blinks"}
DOUBLE_BEEP_S = 0.3     # gap between the two beeps that mean "stop"
TRACKER_MAX_AGE_S = 20  # newest health row must be younger than this (written every 10 s)

SCHEMA = """
CREATE TABLE IF NOT EXISTS protocol_runs (
    id          INTEGER PRIMARY KEY,
    protocol    TEXT NOT NULL,
    session_id  INTEGER,
    started     REAL NOT NULL,                -- Unix time (s)
    ended       REAL,
    status      TEXT NOT NULL CHECK (status IN ('running', 'completed', 'aborted')),
    grace_s     REAL NOT NULL DEFAULT 0       -- metrics ignore the first grace_s of each label
);
CREATE TABLE IF NOT EXISTS labels (
    id          INTEGER PRIMARY KEY,
    run_id      INTEGER REFERENCES protocol_runs(id),   -- NULL for hotkey labels
    session_id  INTEGER,
    source      TEXT NOT NULL CHECK (source IN ('protocol', 'hotkey')),
    label       TEXT NOT NULL,
    ts_start    REAL NOT NULL,
    ts_end      REAL                          -- NULL = instant (e.g. one blink)
);
CREATE INDEX IF NOT EXISTS labels_by_session ON labels(session_id, ts_start);
"""


class ProtocolError(Exception):
    """A protocol file that can't be used, or a run that can't start."""


# --- protocol files ----------------------------------------------------------------
@dataclass
class Cue:
    label: str
    say: str
    start: float                                        # s after the step's start
    end: float


@dataclass
class Step:
    say: str
    label: str
    duration_s: float
    beep_label: str | None = None                       # beep steps: instant label per beep
    beep_offsets: list[float] = field(default_factory=list)   # s after the step's start
    cues: list[Cue] = field(default_factory=list)       # cue steps: interval label per action
    warn_s: float = 2.0
    speak: str | None = None                            # short spoken cue (default: say)


@dataclass
class Protocol:
    name: str
    description: str
    steps: list[Step]
    prepare_s: float = 10.0
    grace_s: float = 3.0
    total_s: float = field(init=False)

    def __post_init__(self):
        self.total_s = sum(s.duration_s for s in self.steps)


def load_protocol(name_or_path: str) -> Protocol:
    p = Path(name_or_path)
    if not p.suffix:
        p = PROTOCOLS_DIR / f"{name_or_path}.yaml"
    if not p.exists():
        known = ", ".join(sorted(f.stem for f in PROTOCOLS_DIR.glob("*.yaml"))) or "none"
        raise ProtocolError(f"no protocol {p.name} (available: {known})")
    data = yaml.safe_load(p.read_text()) or {}
    steps_raw = data.get("steps")
    if not isinstance(steps_raw, list) or not steps_raw:
        raise ProtocolError(f"{p.name}: 'steps' must be a non-empty list")
    steps = []
    rng = np.random.default_rng(data.get("seed"))         # no seed: new random gaps each run
    for i, s in enumerate(steps_raw, 1):
        if "beeps" in (s or {}):
            steps.append(_beep_step(p.name, i, s, rng))
            continue
        if "cues" in (s or {}):
            steps.append(_cue_step(p.name, i, s, rng))
            continue
        missing = {"say", "label", "duration_s"} - set(s or {})
        if missing:
            raise ProtocolError(f"{p.name} step {i}: missing {', '.join(sorted(missing))}")
        if s["label"] not in ALLOWED_LABELS:
            raise ProtocolError(f"{p.name} step {i}: unknown label {s['label']!r} "
                                f"(allowed: {', '.join(sorted(ALLOWED_LABELS))})")
        if not isinstance(s["duration_s"], (int, float)) or s["duration_s"] <= 0:
            raise ProtocolError(f"{p.name} step {i}: duration_s must be a number > 0")
        steps.append(Step(str(s["say"]), s["label"], float(s["duration_s"])))
    for step, s in zip(steps, steps_raw):
        if s.get("speak") is not None:
            step.speak = str(s["speak"])
    for key in ("prepare_s", "grace_s"):
        if float(data.get(key, 0)) < 0:
            raise ProtocolError(f"{p.name}: {key} must be >= 0")
    return Protocol(name=data.get("name", p.stem), description=data.get("description", ""),
                    steps=steps, prepare_s=float(data.get("prepare_s", 10)),
                    grace_s=float(data.get("grace_s", 3)))


def _beep_step(fname: str, i: int, s: dict, rng) -> Step:
    """A step that beeps `beeps` times at random gaps of gap_s[0]..gap_s[1] seconds.
    There is one gap before each beep and one after the last, so the last response has
    time too; the step lasts the sum of the gaps."""
    missing = {"say", "label", "beeps", "gap_s", "beep_label"} - set(s)
    if missing:
        raise ProtocolError(f"{fname} step {i}: missing {', '.join(sorted(missing))}")
    for key in ("label", "beep_label"):
        if s[key] not in ALLOWED_LABELS:
            raise ProtocolError(f"{fname} step {i}: unknown {key} {s[key]!r}")
    n, gap = s["beeps"], s["gap_s"]
    if not isinstance(n, int) or n <= 0:
        raise ProtocolError(f"{fname} step {i}: beeps must be a whole number > 0")
    if (not isinstance(gap, list) or len(gap) != 2 or not all(isinstance(g, (int, float)) for g in gap)
            or not 0 < gap[0] <= gap[1]):
        raise ProtocolError(f"{fname} step {i}: gap_s must be [min, max] with 0 < min <= max")
    gaps = rng.uniform(gap[0], gap[1], n + 1)
    offsets = np.cumsum(gaps[:-1]).tolist()
    return Step(str(s["say"]), s["label"], float(gaps.sum()), s["beep_label"], offsets)


def _cue_step(fname: str, i: int, s: dict, rng) -> Step:
    """Every hold of every cue is one action; the actions come in random order with a
    random gap of gap_s before each one and after the last. The gap must leave room for
    the warning (gap_s[0] > warn_s)."""
    missing = {"say", "label", "cues", "gap_s"} - set(s)
    if missing:
        raise ProtocolError(f"{fname} step {i}: missing {', '.join(sorted(missing))}")
    if s["label"] not in ALLOWED_LABELS:
        raise ProtocolError(f"{fname} step {i}: unknown label {s['label']!r}")
    warn, gap = s.get("warn_s", 2.0), s["gap_s"]
    if not isinstance(warn, (int, float)) or warn < 0:
        raise ProtocolError(f"{fname} step {i}: warn_s must be a number >= 0")
    if (not isinstance(gap, list) or len(gap) != 2 or not all(isinstance(g, (int, float)) for g in gap)
            or not warn < gap[0] <= gap[1]):
        raise ProtocolError(f"{fname} step {i}: gap_s must be [min, max] with warn_s < min <= max")
    actions = []
    for c in s["cues"] if isinstance(s["cues"], list) else []:
        if not isinstance(c, dict) or {"label", "say", "hold_s"} - set(c):
            raise ProtocolError(f"{fname} step {i}: each cue needs label, say and hold_s")
        if c["label"] not in ALLOWED_LABELS:
            raise ProtocolError(f"{fname} step {i}: unknown cue label {c['label']!r}")
        holds = c["hold_s"] if isinstance(c["hold_s"], list) else [c["hold_s"]]
        if not holds or not all(isinstance(h, (int, float)) and h > 0 for h in holds):
            raise ProtocolError(f"{fname} step {i}: hold_s must be numbers > 0")
        actions += [(c["label"], str(c["say"]), float(h)) for h in holds]
    if not actions:
        raise ProtocolError(f"{fname} step {i}: cues must be a non-empty list")
    order = rng.permutation(len(actions))
    gaps = rng.uniform(gap[0], gap[1], len(actions) + 1)
    t, cues = 0.0, []
    for k, j in enumerate(order):
        label, say, hold = actions[j]
        t += float(gaps[k])
        cues.append(Cue(label, say, t, t + hold))
        t += hold
    return Step(str(s["say"]), s["label"], t + float(gaps[-1]), cues=cues, warn_s=float(warn))


# --- labels table ---------------------------------------------------------------------
def connect(db_path) -> sqlite3.Connection:
    db = sqlite3.connect(db_path, timeout=5.0)
    db.row_factory = sqlite3.Row
    db.executescript(SCHEMA)
    return db


def add_label(db_path, label: str, ts_start: float, ts_end: float | None,
              session_id: int | None, source: str, run_id: int | None = None) -> int:
    with closing(connect(db_path)) as db, db:
        return db.execute("INSERT INTO labels (run_id, session_id, source, label, ts_start, ts_end) "
                          "VALUES (?, ?, ?, ?, ?, ?)",
                          (run_id, session_id, source, label, ts_start, ts_end)).lastrowid


def tracker_running(db_path, now: float) -> bool:
    """True if the tracker wrote a health row (analytics/signals.py) in the last 20 s."""
    with closing(sqlite3.connect(db_path, timeout=5.0)) as db:
        has = db.execute("SELECT 1 FROM sqlite_master WHERE name='health'").fetchone()
        last = db.execute("SELECT MAX(ts) FROM health").fetchone()[0] if has else None
    return last is not None and now - last < TRACKER_MAX_AGE_S


# --- beep -------------------------------------------------------------------------------
def _tone(freq=880, seconds=0.15, rate=22050) -> bytes:
    t = np.arange(int(rate * seconds)) / rate
    fade = np.minimum(1, np.minimum(t, seconds - t) / 0.01)        # no clicks
    return (np.sin(2 * math.pi * freq * t) * fade * 0.4 * 32767).astype("<i2").tobytes()


def beep(out=sys.stdout) -> None:
    """Terminal bell always (VS Code can play it on the Mac); plus a tone via aplay if the
    Pi has it. The tone is generated in memory and piped to aplay: no file is written."""
    out.write("\a")
    out.flush()
    if shutil.which("aplay"):
        def play():
            try:
                subprocess.run(["aplay", "-q", "-t", "raw", "-f", "S16_LE", "-r", "22050", "-c", "1"],
                               input=_tone(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               timeout=2)
            except (OSError, subprocess.SubprocessError):
                pass  # no sound device: the bell has to do
        threading.Thread(target=play, daemon=True).start()


# --- speech -------------------------------------------------------------------------------
SPEECH_DELAY_S = 0.25   # start after the beep's tone: both share the Pi's headphone output


class Speaker:
    """Speak a short cue aloud with espeak-ng (or espeak) on the Pi's audio output, for
    following a protocol without reading the screen (e.g. glasses off). Runs in the
    background, so the protocol's fixed schedule isn't delayed; a new cue cuts off one still
    being spoken. Text only goes to espeak's argument list: nothing is written to disk.
    Without espeak installed it does nothing."""

    def __init__(self, exe: str | None = "auto", popen=subprocess.Popen, delay: float = SPEECH_DELAY_S,
                 rate_wpm: int = 160):
        self.exe = (shutil.which("espeak-ng") or shutil.which("espeak")) if exe == "auto" else exe
        self.popen, self.delay, self.rate = popen, delay, rate_wpm
        self._proc = None
        self._lock = threading.Lock()

    def __call__(self, text: str, wait: bool = False) -> None:
        if not self.exe or not text:
            return

        def run():
            if self.delay:
                time.sleep(self.delay)
            with self._lock:
                if self._proc is not None and self._proc.poll() is None:
                    self._proc.terminate()                    # the newest cue matters
                try:
                    self._proc = self.popen([self.exe, "-s", str(self.rate), text],
                                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                except OSError:
                    self._proc = None
            if wait and self._proc is not None:
                self._proc.wait()
        if wait:
            run()
        else:
            threading.Thread(target=run, daemon=True).start()


speak = Speaker()


# --- runner -------------------------------------------------------------------------------
class Runner:
    def __init__(self, protocol: Protocol, store, out=sys.stdout, beep_fn=beep,
                 mono=time.monotonic, wall=time.time, sleep=time.sleep, speak_fn=None):
        self.p, self.store, self.out = protocol, store, out
        self.beep = beep_fn
        self.speak = speak_fn or (lambda text: None)      # the CLI passes `speak`; tests don't
        self.mono, self.wall, self.sleep = mono, wall, sleep
        self.db = store.path
        with closing(connect(self.db)):    # create the tables up front
            pass

    def _say(self, text: str = "", end: str = "\n") -> None:
        self.out.write(text + end)
        self.out.flush()

    def _wait_until(self, target_mono: float, prefix: str) -> None:
        """Sleep until target, redrawing a one-line countdown every second."""
        while (left := target_mono - self.mono()) > 0:
            self._say(f"\r{prefix}{math.ceil(left):4d} s left ", end="")
            self.sleep(min(1.0, left))
        self._say("\r" + " " * (len(prefix) + 12) + "\r", end="")

    def run(self) -> dict:
        p = self.p
        mono0, wall0 = self.mono(), self.wall()
        session = self.store.start_session(f"protocol: {p.name}", ts=wall0)  # SessionError if one is open
        sid = session["id"]
        to_wall = lambda m: wall0 + (m - mono0)                       # one fixed offset: no drift
        with closing(connect(self.db)) as db, db:
            run_id = db.execute("INSERT INTO protocol_runs (protocol, session_id, started, status, grace_s) "
                                "VALUES (?, ?, ?, 'running', ?)", (p.name, sid, wall0, p.grace_s)).lastrowid
        labels, status, step_start, step = [], "aborted", None, None
        try:
            self._say(f"\nProtocol '{p.name}': {len(p.steps)} steps, {p.total_s / 60:.1f} min. "
                      f"Session {sid}.\n{p.description}\n")
            self.speak("Get ready")
            self._wait_until(mono0 + p.prepare_s, "Get ready... ")
            # Fixed schedule from t0: a slow print or beep can't push later steps back.
            starts = np.cumsum([0.0] + [s.duration_s for s in p.steps]) + mono0 + p.prepare_s
            for i, step in enumerate(p.steps):
                step_start = starts[i]
                if not step.beep_offsets and not step.cues:   # there every beep means "act now"
                    self.beep()
                self._say(f"[{i + 1}/{len(p.steps)}]  {step.say}   ({step.duration_s:.0f} s, "
                          f"label: {step.label})")
                self.speak(step.speak or step.say)
                for k, off in enumerate(step.beep_offsets, 1):
                    self._wait_until(starts[i] + off, f"      beep {k}/{len(step.beep_offsets)} in")
                    self.beep()                          # the instant label is the beep's time
                    labels.append((step.beep_label, to_wall(starts[i] + off), None))
                    add_label(self.db, step.beep_label, labels[-1][1], None, sid, "protocol", run_id)
                for k, cue in enumerate(step.cues, 1):
                    self._wait_until(starts[i] + cue.start - step.warn_s, "      next action in")
                    self._say(f"      ({k}/{len(step.cues)}) next: {cue.say} for {cue.end - cue.start:.0f} s"
                              f"  (start at the beep, stop at the double beep)")
                    self.speak(f"Next: {cue.say}")
                    self._wait_until(starts[i] + cue.start, "      ")
                    self.beep()
                    self._wait_until(starts[i] + cue.end, "      ")
                    self.beep()
                    self.sleep(DOUBLE_BEEP_S)
                    self.beep()
                    labels.append((cue.label, to_wall(starts[i] + cue.start), to_wall(starts[i] + cue.end)))
                    add_label(self.db, cue.label, labels[-1][1], labels[-1][2], sid, "protocol", run_id)
                self._wait_until(starts[i + 1], "      ")
                labels.append((step.label, to_wall(starts[i]), to_wall(starts[i + 1])))
                add_label(self.db, step.label, labels[-1][1], labels[-1][2], sid, "protocol", run_id)
                step_start = None
            status = "completed"
            self.beep()
            self._say("Done. Thank you!")
            self.speak("Done")
        except KeyboardInterrupt:
            now = self.mono()
            if step_start is not None and now > step_start:              # keep the partial step
                labels.append((step.label, to_wall(step_start), to_wall(now)))
                add_label(self.db, step.label, labels[-1][1], labels[-1][2], sid, "protocol", run_id)
            self._say("\nStopped: the steps done so far are saved, the run is marked 'aborted'.")
        finally:
            end_wall = self.wall()
            with closing(connect(self.db)) as db, db:
                db.execute("UPDATE protocol_runs SET ended = ?, status = ? WHERE id = ?",
                           (end_wall, status, run_id))
            self.store.stop_session(ts=end_wall)
        return {"run_id": run_id, "session_id": sid, "status": status, "labels": labels}


def main(argv: list[str] | None = None) -> int:
    from tracker.pipeline import load_config
    from tracker.store import SessionError, Store

    parser = argparse.ArgumentParser(prog="python -m analytics.protocol",
                                     description="Run a scripted test protocol (ground truth).")
    parser.add_argument("name", help="protocol name in analytics/protocols/, e.g. presence")
    parser.add_argument("--force", action="store_true", help="run even if the tracker seems stopped")
    args = parser.parse_args(argv)
    try:
        proto = load_protocol(args.name)
    except ProtocolError as e:
        print(f"Can't load protocol: {e}", file=sys.stderr)
        return 1
    store = Store(load_config().get("store", {}).get("path", "data/seeker.db"))
    if not args.force and not tracker_running(store.path, time.time()):
        print("The tracker doesn't seem to be running (no health stats in the last 20 s).\n"
              "Start it first in another terminal: python -m tracker.main\n"
              "(or add --force to run anyway)", file=sys.stderr)
        return 1
    try:
        result = Runner(proto, store, speak_fn=speak).run()
    except SessionError as e:
        print(f"Can't start: {e}", file=sys.stderr)
        return 1
    print(f"Run {result['run_id']} {result['status']}: {len(result['labels'])} labels in session "
          f"{result['session_id']}.")
    return 0 if result["status"] == "completed" else 130


if __name__ == "__main__":
    sys.exit(main())
