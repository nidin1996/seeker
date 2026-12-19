"""Taguchi pipeline study, responses (Part C, step 20b): one row of scores per run.

Reads results.csv (written by taguchi.py; 'replaced' rows are skipped), scores every
completed run from the database and writes responses.csv. Everything is recomputed on
each call, so a change in the scoring never leaves old numbers behind. Numbers only.

Columns (see the study README, "Responses"):
  blinks  recall, precision          cued blinks, as analytics.metrics.score_blink
                                     (wide window, -0.3 .. +1.1 s: inflated by chance hits)
          reaction_share             share of beeps with a blink REACTION_S after them
          reaction_chance            the share that unrelated blinks would give
          recall_corr                (share - chance) / (1 - chance): the score to compare
          recall_1st, recall_2nd     wide recall for the first and second half of the cues
          extra_cued                 detections in the cued part that match no cue
          natural_rate               blinks/min in the "blink normally" part, without its
                                     first NATURAL_SKIP_S (the threshold is still settling)
          cue_dip                    median EAR low point at a cue / the open level before it
          dip_sep_db                 dip separation (CLAUDE.md): blink.py replayed on the
                                     logged EAR, every trough split by Otsu into wobble and
                                     blinks, 20*log10((median blink - median wobble) / std wobble)
  face    detection_rate             face rows / face frames processed, during the protocol
  head    jitter_yaw/pitch/roll      std while still (score_look_away), look_away_f1
  cost    fps_face/eye + targets, reaches_fps (both >= REACH_SHARE of target),
          eye_gap_p95_ms, cpu_mean, cpu_p95, rss_max, rss_growth, temp_max, dropped

The analysis (S/N, main effects, ANOVA, decision) is step 21.

Run:
  python -m analytics.studies.pipeline.responses
  python -m analytics.studies.pipeline.responses --sitting N4
  python -m analytics.studies.pipeline.responses --confirm N3:2:64,65,66 --confirm N1:2:67,68,69
      (confirmation runs, not in results.csv: sitting : L9 row : sessions -> responses_confirm.csv)
"""

import argparse
import csv
import math
import sqlite3
import statistics
import sys
from contextlib import closing
from pathlib import Path

import numpy as np

from analytics.metrics import blink_window, cost, load_session, percentile, score_blink, score_look_away
from analytics.studies.pipeline.taguchi import HERE, RESULTS, load_design, read_results, run_settings
from tracker.detectors.blink import BlinkDetector, otsu_cut

RESPONSES = HERE / "responses.csv"
CONFIRM = HERE / "responses_confirm.csv"
NATURAL_SKIP_S = 10.0     # the start of the natural part: k is still the fixed fallback
REACH_SHARE = 0.9         # a path "reaches" its fps at >= 90% of the target
CUE_BEFORE_S = (3.0, 0.3)  # open level: median EAR from 3 s to 0.3 s before a cue
CUE_AFTER_S = (0.3, 1.2)   # low point: min EAR from 0.3 s before to 1.2 s after (reaction)
REACTION_S = (0.35, 0.75)  # blinks that answer a beep start here: 0.40-0.70 s after it in the 36
                           # study runs, the same at 10, 15 and 28 eye fps (README, "Responses")

ID_COLUMNS = ["sitting", "run", "A", "B", "C", "D", "session_id", "light_level", "face_px_full"]
COLUMNS = ID_COLUMNS + [
    "recall", "precision", "reaction_share", "reaction_chance", "recall_corr", "recall_1st", "recall_2nd", "extra_cued", "natural_rate", "cue_dip",
    "dip_sep_db", "detection_rate", "jitter_yaw", "jitter_pitch", "jitter_roll", "look_away_f1",
    "fps_face", "fps_face_target", "fps_eye", "fps_eye_target", "reaches_fps", "eye_gap_p95_ms",
    "cpu_mean", "cpu_p95", "rss_max", "rss_growth", "temp_max", "dropped"]


def _r(v, nd=3):
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else round(float(v), nd)


# --- blinks ------------------------------------------------------------------------------
class _TroughRecorder(BlinkDetector):
    """blink.py unchanged, but keeps every trough it finds (not only the last 3 min)."""

    def reset(self) -> None:
        super().reset()
        self.all_troughs: list[float] = []

    def _track_trough(self, ts: float, depth: float) -> None:
        trough = self._trough
        if trough is not None and depth <= self.min_depth and depth < self.min_depth / 2:
            self.all_troughs.append(trough)          # the same condition that ends a trough
        super()._track_trough(ts, depth)


def trough_depths(ear: list[tuple[float, float]], params: dict | None = None) -> list[float]:
    """Depths (1 - low / open level) of every EAR trough, found by blink.py's own code."""
    det = _TroughRecorder(**(params or {}))
    for ts, v in ear:
        det.update(ts, v)
    return det.all_troughs


def dip_separation_db(depths: list[float], min_n: int = 20, min_separation: float = 0.08):
    """CLAUDE.md: 20*log10((median blink depth - median wobble depth) / std of wobble depth),
    split by Otsu as in blink.py. None without a clear split."""
    cut = otsu_cut(depths, min_n, min_separation)
    if cut is None:
        return None
    blinks = [d for d in depths if d > cut]
    wobble = [d for d in depths if d <= cut]
    if len(wobble) < 2 or not blinks:
        return None
    sd = statistics.pstdev(wobble)
    gap = statistics.median(blinks) - statistics.median(wobble)
    if sd <= 0 or gap <= 0:
        return None
    return 20 * math.log10(gap / sd)


def cue_dip(ear: list[tuple[float, float]], cues: list[float]) -> float | None:
    """Median over the cues of: lowest EAR around the cue / open EAR just before it."""
    if not ear or not cues:
        return None
    ts = np.array([t for t, _ in ear])
    v = np.array([x for _, x in ear])
    out = []
    for c in cues:
        before = v[(ts > c - CUE_BEFORE_S[0]) & (ts < c - CUE_BEFORE_S[1])]
        around = v[(ts > c - CUE_AFTER_S[0]) & (ts < c + CUE_AFTER_S[1])]
        if len(before) and len(around) and np.median(before) > 0:
            out.append(float(around.min() / np.median(before)))
    return float(np.median(out)) if out else None


def recall_halves(cues: list[float], hits: set) -> tuple[float | None, float | None]:
    """Recall of the first and the second half of the cues (25 cues: 12 and 13)."""
    cues = sorted(cues)
    half = len(cues) // 2
    rec = lambda part: sum(c in hits for c in part) / len(part) if part else None
    return rec(cues[:half]), rec(cues[half:])


def reaction_recall(blinks: list[float], cues: list[float], window: tuple[float, float] | None,
                    reaction: tuple[float, float] = REACTION_S) -> dict | None:
    """Cued recall without the lucky hits.

    share  = cues with a blink in their reaction window
    chance = the share unrelated blinks would give: 1 - exp(-rate * width), with the rate of
             the blinks outside every reaction window (cues are >= 2 s apart: no overlaps)
    recall = (share - chance) / (1 - chance). Not cut off at 0: around 0 means "no better
             than chance", and cutting it would bias the mean over runs upwards."""
    if window is None or not cues:
        return None
    lo, hi = reaction
    answers = lambda t, c: lo <= t - c <= hi
    share = sum(any(answers(t, c) for t in blinks) for c in cues) / len(cues)
    other = sum(window[0] <= t <= window[1] and not any(answers(t, c) for c in cues) for t in blinks)
    free_s = (window[1] - window[0]) - len(cues) * (hi - lo)
    if free_s <= 0:
        return None
    chance = 1 - math.exp(-other / free_s * (hi - lo))
    return {"share": share, "chance": chance, "recall": (share - chance) / (1 - chance)}


def natural_rate(blinks: list[float], window: tuple[float, float] | None,
                 skip_s: float = NATURAL_SKIP_S) -> float | None:
    """Blinks per minute in the natural part, after its first skip_s."""
    if window is None:
        return None
    a, b = window[0] + skip_s, window[1]
    if b <= a:
        return None
    return sum(a <= t <= b for t in blinks) / ((b - a) / 60)


# --- face and cost -----------------------------------------------------------------------
def detection_rate(face_ts: list[float], health: list[dict], start: float, end: float):
    """Frames with a face / face frames processed, between start and end. The frames
    processed come from the health rows' achieved face fps (10 s each)."""
    fps = [h["fps_face"] for h in health if start < h["ts"] <= end + 10 and h.get("fps_face")]
    if not fps or end <= start:
        return None
    processed = float(np.mean(fps)) * (end - start)
    found = sum(start <= t <= end for t in face_ts)
    return min(found / processed, 1.0)


def gap_p95_ms(ts: list[float]) -> float | None:
    if len(ts) < 3:
        return None
    return float(np.percentile(np.diff(sorted(ts)), 95) * 1000)


# --- one run -----------------------------------------------------------------------------
def score_run(db_path, row: dict, design: dict, blink_params: dict | None = None) -> dict:
    sid = int(row["session_id"])
    data = load_session(db_path, sid)
    run = int(row["run"])
    target = run_settings(design, run)               # A = eye fps, B = face fps
    out = {k: row.get(k) for k in ID_COLUMNS}

    b = score_blink(data)
    o = b["overall"]
    cues = [t for label, t in (data.instants or []) if label == "blink"]
    hits = {m["expected"] for m in b.get("matched", [])}
    first, second = recall_halves(cues, hits)
    natural = next(((a, z) for name, a, z in data.labels if name == "normal_blinks"), None)
    blinks = [t for t, e in data.detected if e == "blink"]
    bp = dict(blink_params or {})
    depths = trough_depths(data.ear, bp)
    rr = reaction_recall(blinks, cues, blink_window(data)) or {}
    out.update(reaction_share=rr.get("share"), reaction_chance=rr.get("chance"),
               recall_corr=rr.get("recall"))
    out.update(recall=o.get("recall"), precision=o.get("precision"), recall_1st=first,
               recall_2nd=second, extra_cued=o.get("fp"), natural_rate=natural_rate(blinks, natural),
               cue_dip=cue_dip(data.ear, cues),
               dip_sep_db=dip_separation_db(depths, bp.get("min_dips", 20),
                                            bp.get("min_separation", 0.08)))

    start = data.run["started"] if data.run else data.session["started"]
    end = (data.run or {}).get("ended") or data.session.get("ended") or start
    out["detection_rate"] = detection_rate([t for t, _ in data.signal], data.health, start, end)
    la = score_look_away(data)
    jit = la.get("jitter_deg") or {}
    out.update(jitter_yaw=jit.get("yaw"), jitter_pitch=jit.get("pitch"), jitter_roll=jit.get("roll"),
               look_away_f1=la["overall"].get("f1"))

    c = cost(data.health)
    eye = [h["fps_eye"] for h in data.health if h.get("fps_eye") is not None]
    fps_eye = float(np.mean(eye)) if eye else None
    fps_face = c.get("fps_mean")
    reaches = (fps_face is not None and fps_eye is not None
               and fps_face >= REACH_SHARE * float(target["B"])
               and fps_eye >= REACH_SHARE * float(target["A"]))
    out.update(fps_face=fps_face, fps_face_target=target["B"], fps_eye=fps_eye,
               fps_eye_target=target["A"], reaches_fps=int(reaches),
               eye_gap_p95_ms=gap_p95_ms([t for t, _ in data.ear if start <= t <= end]),
               cpu_mean=c.get("cpu_mean"), cpu_p95=c.get("cpu_p95"), rss_max=c.get("rss_max_mb"),
               rss_growth=c.get("rss_growth_mb"), temp_max=c.get("temp_max_c"), dropped=c.get("dropped"))
    return {k: (_r(v) if isinstance(v, float) else v) for k, v in out.items()}


def score_all(db_path, design: dict, results=RESULTS, sitting: str | None = None,
              blink_params: dict | None = None) -> list[dict]:
    rows = [r for r in read_results(results)
            if r["status"] == "completed" and (sitting is None or r["sitting"] == sitting)]
    rows.sort(key=lambda r: (r["sitting"], int(r["run"])))
    return [score_run(db_path, r, design, blink_params) for r in rows]


def parse_confirm(text: str) -> list[dict]:
    """"N3:2:64,65,66" -> one results-like row per session (L9 row 2, condition N3)."""
    try:
        sitting, run, sids = text.split(":")
        return [{"sitting": sitting, "run": str(int(run)), "session_id": int(s)} for s in sids.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r}: expected SITTING:ROW:SESSION,SESSION,...")


def write_responses(rows: list[dict], path: Path = RESPONSES) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: "" if r.get(k) is None else r.get(k) for k in COLUMNS})


def summary(rows: list[dict]) -> str:
    f = lambda v, nd=2: "-" if v is None else f"{v:.{nd}f}"
    lines = []
    for s in sorted({r["sitting"] for r in rows}):
        lines.append(f"\n{s}  row  eye face  ÷  exposure       recall chance  corr extra nat/min dipSep  det  laF1  CPU  fps ok")
        for r in (x for x in rows if x["sitting"] == s):
            lines.append(f"     {r['run']:>3} {r['A']:>4} {r['B']:>4} {r['C']:>2}  {r['D']:<14} "
                         f"{f(r['recall']):>6} {f(r['reaction_chance']):>6} {f(r['recall_corr']):>5} "
                         f"{r['extra_cued'] if r['extra_cued'] is not None else '-':>5} "
                         f"{f(r['natural_rate'], 0):>7} {f(r['dip_sep_db'], 1):>6} {f(r['detection_rate']):>4} "
                         f"{f(r['look_away_f1']):>5} {f(r['cpu_mean'], 0):>4}  {'yes' if r['reaches_fps'] else 'no'}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    from tracker.pipeline import load_config
    parser = argparse.ArgumentParser(prog="python -m analytics.studies.pipeline.responses")
    parser.add_argument("--sitting", help="print only this sitting (N1-N4); the file has all")
    parser.add_argument("--confirm", action="append", type=parse_confirm, metavar="SITTING:ROW:SESSIONS",
                        help="score these confirmation runs instead, into responses_confirm.csv")
    args = parser.parse_args(argv)
    cfg = load_config()
    db = cfg.get("store", {}).get("path", "data/seeker.db")
    blink_params = (cfg.get("detectors", {}) or {}).get("blink", {}) or {}
    blink_params = {k: v for k, v in blink_params.items() if k != "enabled"}
    design = load_design()
    if args.confirm:
        levels = {r["run"]: r for r in read_results()}
        rows = [score_run(db, {**{k: levels.get(c["run"], {}).get(k) for k in "ABCD"}, **c}, design,
                          blink_params) for group in args.confirm for c in group]
        write_responses(rows, CONFIRM)
        print(summary(rows))
        print(f"\n{len(rows)} confirmation runs -> {CONFIRM.relative_to(HERE.parents[2])}")
        return 0
    rows = score_all(db, design, blink_params=blink_params)   # always all: one file
    if not rows:
        print("No completed runs in results.csv.", file=sys.stderr)
        return 1
    write_responses(rows)
    shown = [r for r in rows if args.sitting is None or r["sitting"] == args.sitting]
    print(summary(shown))
    print(f"\n{len(rows)} runs -> {RESPONSES.relative_to(HERE.parents[2])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
