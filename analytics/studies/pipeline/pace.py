"""Pace exercise (Part C): evenly spaced beeps at 10 or 15 per minute, at several eye fps.

Question: how many of the beeps I answer with a blink does the tracker see, at a slower and a
faster pace, and at 28, 15 and 10 eye fps?

How it is scored:
  - Even beeps can be anticipated, so my blinks may start before the beep. The answer window
    (WIDTH_S wide) is therefore found from the data: the position that holds the most blinks
    above chance over ALL exercises together, one window for all of them, so none gets its own.
  - recall = chance-corrected (responses.reaction_recall): random blinks score about 0.
  - "random up to" = the same steps, window search included, on randomly placed blinks (the
    95th percentile of RANDOM_ROUNDS): a recall has to be above it to mean anything.
  - thinned: the exercises at a high eye fps replayed with every 2nd and 3rd eye frame: lower
    eye fps on exactly the same blinks. "every frame" is the same replay without thinning.

It only prints; numbers only.

Run (the last 4 completed pace runs, or the sessions you name):
  python -m analytics.studies.pipeline.pace
  python -m analytics.studies.pipeline.pace 70 71 72 73
"""

import argparse
import sqlite3
import sys
from contextlib import closing
from dataclasses import dataclass

import numpy as np

from analytics.metrics import SessionData, blink_window, load_session
from analytics.studies.pipeline.responses import reaction_recall
from analytics.tune import replay_blinks

WIDTH_S = 0.4                  # as REACTION_S in responses.py
SEARCH_S = (-0.8, 1.0)         # the window may start this early / end this late around a beep
STEP_S = 0.05
THIN = (2, 3)                  # keep every 2nd / 3rd eye frame
THIN_MIN_FPS = 25.0            # thin only the exercises recorded at about 28 eye fps
RANDOM_ROUNDS = 200
LAST_RUNS = 4


@dataclass
class Exercise:
    session_id: int
    name: str                  # protocol name, e.g. pace15
    fps_eye: float | None      # achieved
    blinks: list[float]
    cues: list[float]
    window: tuple[float, float]
    ear: list[tuple[float, float]]


def exercise(data: SessionData) -> Exercise:
    cues = [t for label, t in data.instants if label == "blink"]
    window = blink_window(data)
    if window is None:
        raise ValueError(f"session {data.session['id']} has no beeps")
    fps = [h["fps_eye"] for h in data.health if h.get("fps_eye")]
    return Exercise(data.session["id"], (data.run or {}).get("protocol", "?"),
                    float(np.mean(fps)) if fps else None,
                    [t for t, e in data.detected if e == "blink"], cues, window, data.ear)


def last_sessions(db_path, n: int = LAST_RUNS) -> list[int]:
    with closing(sqlite3.connect(db_path)) as db:
        rows = db.execute("SELECT session_id FROM protocol_runs WHERE protocol LIKE 'pace%' AND "
                          "status = 'completed' ORDER BY id DESC LIMIT ?", (n,)).fetchall()
    return [r[0] for r in reversed(rows)]


def find_window(runs: list[tuple[list, list, tuple]]) -> tuple[float, float]:
    """The WIDTH_S window (relative to a beep) with the highest share - chance, mean over the
    runs. runs: (blinks, cues, scored part) per exercise."""
    best = None
    for k in range(round((SEARCH_S[1] - WIDTH_S - SEARCH_S[0]) / STEP_S) + 1):
        lo = round(SEARCH_S[0] + k * STEP_S, 3)
        w = (lo, round(lo + WIDTH_S, 3))
        got = [reaction_recall(*r, reaction=w) for r in runs]
        gain = float(np.mean([g["share"] - g["chance"] for g in got if g]))
        if best is None or gain > best[0] + 1e-9:
            best = (gain, w)
    return best[1]


def random_level(runs: list[tuple[list, list, tuple]], rounds: int = RANDOM_ROUNDS) -> list[float]:
    """Per exercise: the 95th percentile of the recall of as many, but randomly placed, blinks."""
    rng = np.random.default_rng(0)
    out = []
    for _ in range(rounds):
        fake = [(rng.uniform(w[0], w[1], sum(w[0] <= t <= w[1] for t in b)).tolist(), c, w)
                for b, c, w in runs]
        win = find_window(fake)
        out.append([reaction_recall(*r, reaction=win)["recall"] for r in fake])
    return np.percentile(np.array(out), 95, axis=0).tolist()


def thin(ear: list, n: int) -> list:
    return ear[::n]


def report(exercises: list[Exercise], params: dict, rounds: int = RANDOM_ROUNDS) -> str:
    runs = [(e.blinks, e.cues, e.window) for e in exercises]
    win = find_window(runs)
    rnd = random_level(runs, rounds)
    L = [f"Answer window (same for all): {win[0]:+.2f} to {win[1]:+.2f} s around the beep", "",
         "session  exercise  eye fps  beeps  answered  chance  recall  random up to  all blinks/min"]
    for e, r, top in zip(exercises, runs, rnd):
        s = reaction_recall(*r, reaction=win)
        rate = sum(e.window[0] <= t <= e.window[1] for t in e.blinks) / ((e.window[1] - e.window[0]) / 60)
        fps = "-" if e.fps_eye is None else f"{e.fps_eye:.1f}"
        L.append(f"{e.session_id:>7}  {e.name:<8}  {fps:>7}  {len(e.cues):>5}  {s['share']:>8.2f}  "
                 f"{s['chance']:>6.2f}  {s['recall']:>6.2f}  {top:>12.2f}  {rate:>14.0f}")
    fast = [e for e in exercises if (e.fps_eye or 0) >= THIN_MIN_FPS]
    if fast:
        L += ["", "Same blinks, fewer eye frames (replayed with the current blink config)",
              "session  exercise  " + "  ".join(f"{t:>18}" for t in ("every frame", *(f"every {n}." for n in THIN)))]
        for e in fast:
            cells = []
            for n in (1, *THIN):
                found = [t for t, _ in replay_blinks(thin(e.ear, n), params)[0]]
                s = reaction_recall(found, e.cues, e.window, reaction=win)
                cells.append(f"{s['recall']:.2f} at {e.fps_eye / n:.1f} fps")
            L.append(f"{e.session_id:>7}  {e.name:<8}  " + "  ".join(f"{c:>18}" for c in cells))
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    from tracker.pipeline import load_config
    parser = argparse.ArgumentParser(prog="python -m analytics.studies.pipeline.pace")
    parser.add_argument("sessions", nargs="*", type=int, help="session ids (default: the last 4 pace runs)")
    args = parser.parse_args(argv)
    cfg = load_config()
    db = cfg.get("store", {}).get("path", "data/seeker.db")
    ids = args.sessions or last_sessions(db)
    if not ids:
        print("No completed pace runs yet: python -m analytics.protocol pace15", file=sys.stderr)
        return 1
    params = {k: v for k, v in cfg["detectors"]["blink"].items() if k != "enabled"}
    try:
        found = [exercise(load_session(db, i)) for i in ids]
    except (LookupError, ValueError) as e:
        print(e, file=sys.stderr)
        return 1
    print(report(found, params))
    return 0


if __name__ == "__main__":
    sys.exit(main())
