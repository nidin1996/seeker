"""Taguchi pipeline study, runner (Part C, step 20a).

One sitting = one noise condition of the outer array (N1-N4: light x glasses),
in which all 9 runs of the inner L9 array are done in a random order. Each run:

  0. after Enter (seated, facing the screen): measure the room's light (analytics.image_quality,
     ~3 s, while the camera is still free); a mismatch is measured again, then asked about
  1. start the tracker with the run's settings (`python -m tracker.main --set ...`)
  2. wait until its health rows carry the run's config hash (it's up, with these settings)
  3. run the `pipeline` protocol (~3.1 min: natural blinks, still, look left/right, 25 cued blinks)
  4. stop the tracker; append one row to results.csv

The order is drawn once per sitting and saved, so an interrupted sitting resumes where it
stopped (runs already completed are skipped). `--redo RUN` does one completed run again
(e.g. after a wrong light reading); the old row stays in results.csv as 'replaced'. The head-pose screen range is calibrated
once per sitting, with the first run's tracker. V4L2 controls outlive the tracker process,
so every run sets all exposure controls, and the camera is put back to auto at the end
(also after Ctrl+C or an error).

Numbers only: no frames are saved. The scoring of each run (recall, CPU, ...) is step 20b.

Run:
  python -m analytics.studies.pipeline.taguchi run --sitting N1
  python -m analytics.studies.pipeline.taguchi run --sitting N1 --redo 5
  python -m analytics.studies.pipeline.taguchi status
"""

import argparse
import csv
import json
import signal
import sqlite3
import statistics
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[2]
DESIGN = HERE / "l9.yaml"
RESULTS = HERE / "results.csv"
ORDERS = HERE / "orders.json"
TRACKER_LOG = PROJECT_ROOT / "data" / "taguchi_tracker.log"
COLUMNS = ["sitting", "position", "run", "A", "B", "C", "D", "status", "session_id",
           "protocol_run_id", "config_hash", "started", "ended", "face_px_full", "light_level"]
RELIGHT_WAIT_S = 2.0       # before the second light reading after a mismatch
READY_TIMEOUT_S = 90       # camera open + models + first health row (every 10 s)


class DesignError(ValueError):
    pass


# --- design ------------------------------------------------------------------------------
def load_design(path: Path = DESIGN) -> dict:
    d = yaml.safe_load(Path(path).read_text())
    factors, array = d["factors"], d["array"]
    if len(array) != 9 or any(len(row) != len(factors) for row in array):
        raise DesignError("array must have 9 rows with one level per factor")
    for col, f in enumerate(factors.values()):
        counts = [sum(row[col] == lvl for row in array) for lvl in (1, 2, 3)]
        if counts != [3, 3, 3] or len(f["levels"]) != 3:
            raise DesignError(f"factor {f['name']}: each of 3 levels must appear 3 times")
    return d


def run_settings(design: dict, run: int) -> dict:
    """{factor letter: level value} for run 1..9."""
    row = design["array"][run - 1]
    return {k: f["levels"][lvl - 1] for (k, f), lvl in zip(design["factors"].items(), row)}


def set_args(design: dict, run: int) -> list[str]:
    """The `--set key=value` strings for one run: the fixed capture settings, then each
    factor's level. A mapping (camera.controls) is passed whole, in its order."""
    out = [f"{k}={v}" for k, v in design["fixed"].items()]
    for k, value in run_settings(design, run).items():
        key = design["factors"][k]["key"]
        if isinstance(value, dict):
            value = yaml.safe_dump(value, default_flow_style=True, sort_keys=False).strip()
        out.append(f"{key}={value}")
    return out


def level_labels(design: dict, run: int) -> dict:
    """Readable level per factor (exposure by its label, the rest by value)."""
    row = design["array"][run - 1]
    out = {}
    for (k, f), lvl in zip(design["factors"].items(), row):
        out[k] = f["labels"][lvl - 1] if "labels" in f else f["levels"][lvl - 1]
    return out


# --- order + results ---------------------------------------------------------------------
def sitting_order(sitting: str, path: Path = ORDERS, rng=None) -> list[int]:
    """The sitting's random run order, drawn once and saved (a resumed sitting keeps it)."""
    orders = json.loads(path.read_text()) if path.exists() else {}
    if sitting not in orders:
        rng = rng or np.random.default_rng()
        orders[sitting] = [int(r) for r in rng.permutation(np.arange(1, 10))]
        path.write_text(json.dumps(orders, indent=1) + "\n")
    return orders[sitting]


def read_results(path: Path = RESULTS) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


REPLACED = "replaced"   # a completed run that was redone (e.g. a wrong light reading)


def append_result(row: dict, path: Path = RESULTS) -> None:
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in COLUMNS})


def done_runs(sitting: str, path: Path = RESULTS) -> set[int]:
    return {int(r["run"]) for r in read_results(path)
            if r["sitting"] == sitting and r["status"] == "completed"}


def redone_runs(sitting: str, path: Path = RESULTS) -> set[int]:
    return {int(r["run"]) for r in read_results(path)
            if r["sitting"] == sitting and r["status"] == REPLACED}


def mark_replaced(sitting: str, run: int, keep_session, path: Path = RESULTS) -> int:
    """After a redo completed: the run's older completed rows get status 'replaced' (kept in
    the file, left out of the analysis). Returns how many rows were marked."""
    rows, n = read_results(path), 0
    for r in rows:
        if (r["sitting"] == sitting and int(r["run"]) == run and r["status"] == "completed"
                and str(r["session_id"]) != str(keep_session)):
            r["status"], n = REPLACED, n + 1
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows({k: r.get(k, "") for k in COLUMNS} for r in rows)
    return n


# --- the real tracker, protocol and camera (replaced by fakes in the tests) --------------
def expected_hash(sets: list[str]) -> str:
    from analytics.signals import config_hash
    from tracker.main import apply_overrides
    from tracker.pipeline import load_config
    return config_hash(apply_overrides(load_config(), sets))


def start_tracker(sets: list[str]) -> subprocess.Popen:
    cmd = [sys.executable, "-m", "tracker.main"] + [a for s in sets for a in ("--set", s)]
    TRACKER_LOG.parent.mkdir(parents=True, exist_ok=True)
    log = open(TRACKER_LOG, "a")                     # text only (fps, events), never frames
    log.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')}  {' '.join(cmd[3:])}\n")
    log.flush()
    return subprocess.Popen(cmd, cwd=PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT)


def wait_ready(db_path, proc, chash: str, since: float, timeout: float = READY_TIMEOUT_S,
               sleep=time.sleep, wall=time.time) -> bool:
    """True once a health row with this config hash is written after `since`."""
    deadline = wall() + timeout
    while wall() < deadline:
        if proc is not None and proc.poll() is not None:
            return False                             # the tracker exited (see the log)
        try:
            with closing(sqlite3.connect(db_path, timeout=5.0)) as db:
                row = db.execute("SELECT 1 FROM health WHERE config_hash = ? AND ts >= ? LIMIT 1",
                                 (chash, since)).fetchone()
        except sqlite3.OperationalError:
            row = None
        if row:
            return True
        sleep(1.0)
    return False


def stop_tracker(proc: subprocess.Popen, timeout: float = 20.0) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.send_signal(signal.SIGINT)                  # clean stop: flushes signals, releases camera
    try:
        proc.wait(timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def face_px_full(db_path, session_id: int, downsample: float) -> float | None:
    """Median face height of the session in full-frame pixels (face_h_px is logged on the
    face path, so x downsample)."""
    with closing(sqlite3.connect(db_path, timeout=5.0)) as db:
        vals = [v for (v,) in db.execute("SELECT value FROM signals WHERE session_id = ? AND "
                                         "detector = 'presence' AND name = 'face_h_px'", (session_id,))]
    return round(statistics.median(vals) * downsample, 1) if vals else None


# --- one sitting -------------------------------------------------------------------------
class Sitting:
    def __init__(self, sitting: str, design: dict, db_path, *, results=RESULTS, orders=ORDERS,
                 start=start_tracker, ready=None, protocol=None, stop=stop_tracker,
                 calibrate=None, restore=None, light=None, chash=expected_hash, ask=input,
                 out=print, wall=time.time, rng=None, speak=lambda text: None,
                 sleep=time.sleep):
        if sitting not in design["noise"]:
            raise DesignError(f"unknown sitting {sitting!r}: one of {', '.join(design['noise'])}")
        self.sitting, self.d, self.db = sitting, design, db_path
        self.results, self.orders = results, orders
        self.start, self.stop, self.chash = start, stop, chash
        self.ready = ready or (lambda proc, h, since: wait_ready(db_path, proc, h, since))
        self.protocol, self.calibrate, self.restore = protocol, calibrate, restore
        self.light = light              # () -> {"level", "clipped"}: the room's light, or None
        self.ask, self.out, self.wall, self.rng = ask, out, wall, rng
        self.speak = speak              # spoken cues (espeak) for a sitting without glasses
        self.sleep = sleep

    def _check_light(self, expected: str):
        """Measure the room's light after Enter, while I sit facing the screen (the meter reads
        the middle of the picture, which is then my face, as in every other run). A mismatch
        is measured once more; if it persists, ask before running. Returns the level saved."""
        if self.light is None:
            return None
        from analytics.image_quality import classify
        boundary = self.d.get("light_boundary")

        def read():
            m = self.light()
            cls = classify(m["level"], m["clipped"], boundary)
            note = f" = {cls}" if cls else " (no bright/dim boundary set yet)"
            self.out(f"Light level {m['level']:.0f}{note}.")
            return m["level"], cls

        level, cls = read()
        if cls is not None and cls != expected:
            self.out(f"Light reads {cls}. Sit still facing the screen; measuring again...")
            self.speak(f"Light reads {cls}. Sit still facing the screen.")
            self.sleep(RELIGHT_WAIT_S)
            level, cls = read()
        if cls is not None and cls != expected:
            self.out(f"WARNING: this sitting expects {expected} light, but the room measures {cls}. "
                     "Change the light, or Ctrl+C and run the matching sitting.")
            self.speak(f"Warning. The room is {cls}. This sitting needs {expected} light.")
            self.ask("Press Enter to run anyway (or Ctrl+C to stop)... ")
        else:
            self.speak(f"Light {cls}" if cls else "Light measured")
        return level

    def run(self, redo: int | None = None) -> list[dict]:
        """All runs not done yet, in the sitting's order; or with `redo`, only that L9 run
        again (it must have been done in this sitting; the old row is marked replaced once
        the new run completes)."""
        order = sitting_order(self.sitting, self.orders, self.rng)
        done = done_runs(self.sitting, self.results)
        if redo is not None:
            if redo not in done:
                raise ValueError(f"run {redo} hasn't been done in sitting {self.sitting}: "
                                 f"nothing to redo (done: {sorted(done)})")
            todo = [redo]
        else:
            todo = [r for r in order if r not in done]
        cond = self.d["noise"][self.sitting]
        self.out(f"Sitting {self.sitting}: light {cond['light']}, glasses {cond['glasses']}, at your "
                 f"usual distance. Keep these for the whole sitting.")
        self.out(f"Run order: {order}. Done: {len(done)}/9."
                 + (f" Redoing L9 run {redo}." if redo is not None else ""))
        rows, proc, calibrated = [], None, self.calibrate is None
        try:
            for run in todo:
                pos = order.index(run) + 1
                labels = level_labels(self.d, run)
                self.out(f"\n--- run {pos}/9 of the sitting = L9 run {run}: eye {labels['A']} fps, "
                         f"face {labels['B']} fps, downsample /{labels['C']}, exposure {labels['D']}")
                self.speak(f"Run {pos} of 9. Press Enter when ready.")
                self.ask("Press Enter when you're ready (or Ctrl+C to stop)... ")
                level = self._check_light(cond["light"])    # seated now; the camera is still free
                sets = set_args(self.d, run)
                h, since = self.chash(sets), self.wall()
                proc = self.start(sets)
                self.out("Starting the tracker with these settings...")
                if not self.ready(proc, h, since):
                    self.stop(proc)
                    proc = None
                    raise RuntimeError(f"the tracker didn't come up for run {run} "
                                       f"(see {TRACKER_LOG.relative_to(PROJECT_ROOT)})")
                if not calibrated:
                    self.out("Head-pose screen range, once per sitting: look at each corner when asked.")
                    self.calibrate()
                    calibrated = True
                started = self.wall()
                res = self.protocol()
                self.stop(proc)
                proc = None
                row = {"sitting": self.sitting, "position": pos, "run": run, **labels,
                       "status": res["status"], "session_id": res["session_id"],
                       "protocol_run_id": res["run_id"], "config_hash": h,
                       "started": round(started, 1), "ended": round(self.wall(), 1),
                       "face_px_full": face_px_full(self.db, res["session_id"],
                                                    run_settings(self.d, run)["C"]),
                       "light_level": level}
                append_result(row, self.results)
                rows.append(row)
                if redo is not None and res["status"] == "completed":
                    mark_replaced(self.sitting, run, res["session_id"], self.results)
                    self.out(f"The earlier L9 run {run} is kept in the results as '{REPLACED}'.")
                self.out(f"Run {run}: {res['status']}, session {res['session_id']}, "
                         f"median face height {row['face_px_full']} px (full frame).")
                self.speak(f"Run {pos} done.")
                if res["status"] != "completed":         # Ctrl+C inside the protocol
                    self.out("Sitting stopped. Run the same command again to continue.")
                    break
            else:
                if redo is not None:
                    self.out(f"\nRedo of L9 run {redo} done.")
                    self.speak("Redo done. Thank you.")
                else:
                    self.out(f"\nSitting {self.sitting} complete.")
                    self.speak("Sitting complete. Thank you.")
        except KeyboardInterrupt:
            self.out("\nSitting stopped. Run the same command again to continue.")
        finally:
            self.stop(proc)
            if self.restore:
                self.restore()                           # camera back to auto exposure
        return rows


def status(design: dict, results=RESULTS) -> str:
    lines = []
    for s in design["noise"]:
        done, redone = done_runs(s, results), redone_runs(s, results)
        line = f"{s}: {len(done)}/9 runs done {sorted(done) if done else ''}".rstrip()
        lines.append(line + (f", redone {sorted(redone)}" if redone else ""))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    from analytics.image_quality import measure
    from analytics.protocol import Runner, load_protocol, speak, tracker_running
    from tracker.capture import camera_settings, set_controls
    from tracker.detectors.headpose import calibrate, calibrated_methods
    from tracker.pipeline import load_config
    from tracker.store import Store

    parser = argparse.ArgumentParser(prog="python -m analytics.studies.pipeline.taguchi")
    sub = parser.add_subparsers(dest="command", required=True)
    p_run = sub.add_parser("run", help="do one sitting (all 9 runs, random order, resumable)")
    p_run.add_argument("--sitting", required=True, help="noise condition: N1, N2, N3 or N4")
    p_run.add_argument("--no-calibrate", action="store_true",
                       help="skip the head-pose calibration (only if this setup is already calibrated)")
    p_run.add_argument("--redo", type=int, metavar="RUN",
                       help="run this L9 run (1-9) of the sitting again; the old result is kept "
                            "as 'replaced'")
    sub.add_parser("status", help="runs done per sitting")
    args = parser.parse_args(argv)
    design = load_design()
    if args.command == "status":
        print(status(design))
        return 0

    cfg = load_config()
    store = Store(cfg.get("store", {}).get("path", "data/seeker.db"))
    if tracker_running(store.path, time.time()):
        print("A tracker is already running (it holds the camera). Stop it first: each run "
              "starts its own tracker.", file=sys.stderr)
        return 1
    open_s = store.open_session()
    if open_s:                                       # the protocol starts its own session per run
        print(f"Session {open_s['id']} ({open_s['topic']}) is still open. Stop it first: "
              "python -m tracker.sessions stop", file=sys.stderr)
        return 1
    cam = camera_settings(cfg)
    device = cam["device"]
    proto = load_protocol("pipeline")
    sitting = Sitting(
        args.sitting, design, store.path,
        protocol=lambda: Runner(proto, store, speak_fn=speak).run(),
        calibrate=None if args.no_calibrate else lambda: calibrate(
            store.path, methods=tuple(calibrated_methods(
                cfg.get("detectors", {}).get("headpose", {}).get("method", "baseline"))), speak=speak),
        restore=lambda: set_controls(device, design["restore_controls"]),
        light=lambda: measure(device, cam["controls"]), speak=speak)
    try:
        rows = sitting.run(redo=args.redo)
    except (ValueError, RuntimeError) as e:          # incl. a calibration that failed
        print(f"Stopped: {e}", file=sys.stderr)
        return 1
    print(status(design))
    return 0 if all(r["status"] == "completed" for r in rows) else 130


if __name__ == "__main__":
    sys.exit(main())
