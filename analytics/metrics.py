"""Score a detector against ground truth: event precision / recall / F1, latency, false
alarms per hour, and cost (fps, CPU, RSS, temperature). Numbers only.

    python -m analytics.metrics <session_id>          # table
    python -m analytics.metrics <session_id> --json

How presence is scored (the same scheme works for later detectors):
1. Truth: the labels of a protocol run are the PHYSICAL state ("absent" 15:01:37-15:02:07).
   An event is EXPECTED where the debounced truth state changes: the new state must last
   at least the event rule's minimum (present >= 3 s, absent >= 10 s, from config.yaml).
   A 6 s absence therefore expects no event, and the return from it expects none either.
2. Detected: the camera events of the session. The session-start snapshot (a state
   report written at the session's start time, not a detection) is left out.
3. Matching: a detected event matches an expected one of the same type if
   expected - tol <= detected <= expected + grace + tol. Each is used once, pairs keep
   their time order, and we take the most matches with the smallest total offset.
   grace (from the protocol run) covers the time it takes to walk away or sit down.
4. Unmatched detected = false positive, unmatched expected = miss.
"""

import argparse
import json
import sqlite3
import sys
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def presence_rules(cfg: dict | None = None) -> list[dict]:
    """Event rules for presence; minimum durations come from config.yaml events.presence."""
    c = (cfg or {}).get("events", {}).get("presence", {})
    return [{"event": "present", "label": "present", "min_s": float(c.get("present_after_s", 3)), "tol_s": 3.0},
            {"event": "absent", "label": "absent", "min_s": float(c.get("absent_after_s", 10)), "tol_s": 3.0}]


def look_away_rules(cfg: dict | None = None) -> list[dict]:
    """look_away: >= 5 s off screen (config events.look_away). "*" = every other label
    (present, still, ...) counts as on screen; returning there needs back_after_s and
    emits nothing (event None)."""
    c = (cfg or {}).get("events", {}).get("look_away", {})
    return [{"event": "look_away", "label": "look_away", "min_s": float(c.get("away_after_s", 5)), "tol_s": 3.0},
            {"event": None, "label": "*", "min_s": float(c.get("back_after_s", 1)), "tol_s": 0.0}]


# --- pure functions (tested with hand-made lists) ------------------------------------
def percentile(values, q: float) -> float | None:
    return float(np.percentile(values, q)) if len(values) else None


def prf(tp: int, fp: int, fn: int) -> dict:
    """Precision, recall, F1. None where undefined (nothing detected / nothing expected)."""
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f1 = 2 * p * r / (p + r) if p is not None and r is not None and p + r > 0 else (
        0.0 if p is not None and r is not None else None)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f1}


def expected_events(labels: list[tuple[str, float, float]], rules: list[dict]) -> list[tuple[float, str]]:
    """(ts, event) the detector SHOULD produce, from interval labels (label, start, end).

    Consecutive labels with the same state are merged first. The first state needs no event
    (nothing changed into it); a later state only counts if it lasts >= its rule's min_s.
    """
    by_label = {r["label"]: r for r in rules}
    merged: list[list] = []
    for label, a, b in sorted(labels, key=lambda x: x[1]):
        if label not in by_label:
            if "*" not in by_label:
                continue
            label = "*"                      # a rule for "every other label"
        if merged and merged[-1][0] == label and abs(merged[-1][2] - a) < 1e-6:
            merged[-1][2] = b
        else:
            merged.append([label, a, b])
    out, state = [], None
    for label, a, b in merged:
        if state is None:
            state = label
        elif label != state and b - a >= by_label[label]["min_s"] - 1e-9:
            if by_label[label]["event"]:     # event None: a state change that emits nothing
                out.append((a, by_label[label]["event"]))
            state = label
    return out


def match(expected: list[tuple[float, str]], detected: list[tuple[float, str]],
          tol: dict[str, float], grace: float = 0.0) -> dict:
    """Match detected to expected events of the same type, each used at most once.

    A pair is allowed if  -tol <= detected - expected <= grace + tol.
    Per event type, pairs keep their time order (they never cross): that's how real
    events relate to their causes. Among such matchings we take the one with the MOST
    matches, and of those the smallest total |offset| (dynamic programming; event lists
    are short). Returns matched pairs (offset = detected - expected), misses and false
    positives.
    """
    matched, used_e, used_d = [], set(), set()
    for ev in sorted({e for _, e in expected} | {d for _, d in detected}):
        E = sorted((t, i) for i, (t, e) in enumerate(expected) if e == ev)
        D = sorted((t, j) for j, (t, d) in enumerate(detected) if d == ev)
        lo, hi = -tol.get(ev, 0.0) - 1e-9, grace + tol.get(ev, 0.0) + 1e-9
        # best[i][j] = (matches, -total_offset) using the first i expected and j detected
        best = [[(0, 0.0)] * (len(D) + 1) for _ in range(len(E) + 1)]
        for i in range(1, len(E) + 1):
            for j in range(1, len(D) + 1):
                cand = max(best[i - 1][j], best[i][j - 1])
                off = D[j - 1][0] - E[i - 1][0]
                if lo <= off <= hi:
                    m, c = best[i - 1][j - 1]
                    cand = max(cand, (m + 1, c - abs(off)))
                best[i][j] = cand
        i, j = len(E), len(D)                        # walk back to recover the pairs
        while i > 0 and j > 0:
            if best[i][j] == best[i - 1][j]:
                i -= 1
            elif best[i][j] == best[i][j - 1]:
                j -= 1
            else:
                (te, ie), (td, jd) = E[i - 1], D[j - 1]
                matched.append({"event": ev, "expected": te, "detected": td, "offset_s": td - te})
                used_e.add(ie)
                used_d.add(jd)
                i, j = i - 1, j - 1
    matched.sort(key=lambda m: m["expected"])
    return {"matched": matched,
            "missed": [{"event": e, "expected": t} for k, (t, e) in enumerate(expected) if k not in used_e],
            "false_positives": [{"event": e, "detected": t} for k, (t, e) in enumerate(detected) if k not in used_d]}


def score(expected, detected, rules: list[dict], grace: float, labelled_s: float) -> dict:
    """Full event score: overall and per event type, offsets, latency, false alarms per hour."""
    rules = [r for r in rules if r["event"]]
    tol = {r["event"]: r["tol_s"] for r in rules}
    wait = {r["event"]: r["min_s"] for r in rules}
    m = match(expected, detected, tol, grace)

    def stats(event=None):
        sel = (lambda x: x["event"] == event) if event else (lambda x: True)
        mt = [x for x in m["matched"] if sel(x)]
        offsets = [x["offset_s"] for x in mt]
        # detection latency: the event exists once the rule's wait is over
        latency = [x["offset_s"] + wait[x["event"]] for x in mt]
        fp = sum(1 for x in m["false_positives"] if sel(x))
        out = prf(len(mt), fp, sum(1 for x in m["missed"] if sel(x)))
        out.update(offset_median_s=percentile(offsets, 50), offset_p95_s=percentile(offsets, 95),
                   latency_median_s=percentile(latency, 50), latency_p95_s=percentile(latency, 95),
                   false_alarms_per_h=fp / (labelled_s / 3600) if labelled_s > 0 else None)
        return out

    return {"overall": stats(), "per_event": {r["event"]: stats(r["event"]) for r in rules},
            "expected": len(expected), "detected": len(detected), "grace_s": grace,
            "labelled_s": labelled_s, **m}


def cost(health: list[dict]) -> dict:
    """Cost of the run from health rows (fps, CPU, RSS, temperature, dropped frames)."""
    if not health:
        return {"rows": 0}
    col = lambda k: [h[k] for h in health if h.get(k) is not None]
    fps, cpu, rss, temp = col("fps_face"), col("cpu_pct"), col("rss_mb"), col("temp_c")
    return {"rows": len(health),
            "fps_mean": float(np.mean(fps)) if fps else None, "fps_min": min(fps) if fps else None,
            "cpu_mean": float(np.mean(cpu)) if cpu else None, "cpu_p95": percentile(cpu, 95),
            "rss_start_mb": rss[0] if rss else None, "rss_max_mb": max(rss) if rss else None,
            "rss_growth_mb": rss[-1] - rss[0] if rss else None,
            "temp_max_c": max(temp) if temp else None, "dropped": int(sum(col("dropped")))}


# --- loading a session from the database -------------------------------------------------
@dataclass
class SessionData:
    session: dict
    run: dict | None
    labels: list[tuple[str, float, float]]
    detected: list[tuple[float, str]]
    snapshot: list[tuple[float, str]]
    signal: list[tuple[float, float]]          # (ts, presence confidence)
    health: list[dict]
    event_values: dict = None                 # (ts, event) -> value, e.g. look_away duration
    angles: dict = None                       # headpose name -> [(ts, degrees)]
    instants: list = None                     # [(label, ts)]: labels with ts_end NULL (e.g. blink)
    ear: list = None                          # [(ts, mean EAR of both eyes)] from the eye path


def load_session(db_path, session_id: int) -> SessionData:
    with closing(sqlite3.connect(db_path)) as db:
        db.row_factory = sqlite3.Row
        q = lambda sql, *a: [dict(r) for r in db.execute(sql, a)]
        tables = {r["name"] for r in q("SELECT name FROM sqlite_master WHERE type='table'")}
        s = q("SELECT * FROM sessions WHERE id = ?", session_id)
        if not s:
            raise LookupError(f"session {session_id} not found")
        session = s[0]
        run = (q("SELECT * FROM protocol_runs WHERE session_id = ? ORDER BY id DESC LIMIT 1", session_id)
               or [None])[0] if "protocol_runs" in tables else None
        labels = [(r["label"], r["ts_start"], r["ts_end"]) for r in q(
            "SELECT label, ts_start, ts_end FROM labels WHERE session_id = ? AND ts_end IS NOT NULL "
            "ORDER BY ts_start", session_id)] if "labels" in tables else []
        events = q("SELECT ts, event, value FROM events WHERE session_id = ? AND source = 'camera' "
                   "ORDER BY ts, id", session_id)
        # The snapshot is written at exactly the session's start time (tracker/main.py).
        snap = [(e["ts"], e["event"]) for e in events if abs(e["ts"] - session["started"]) < 1e-6]
        detected = [(e["ts"], e["event"]) for e in events if abs(e["ts"] - session["started"]) >= 1e-6]
        signal = [(r["ts"], r["value"]) for r in q(
            "SELECT ts, value FROM signals WHERE session_id = ? AND detector = 'presence' "
            "AND name = 'confidence' ORDER BY ts", session_id)] if "signals" in tables else []
        health = q("SELECT * FROM health WHERE session_id = ? ORDER BY ts", session_id) \
            if "health" in tables else []
        instants = [(r["label"], r["ts_start"]) for r in q(
            "SELECT label, ts_start FROM labels WHERE session_id = ? AND ts_end IS NULL "
            "ORDER BY ts_start", session_id)] if "labels" in tables else []
        ear: list = []
        if "signals" in tables:                  # mean of both eyes, per eye frame
            per_ts: dict = {}
            for r in q("SELECT ts, name, value FROM signals WHERE session_id = ? AND detector = 'eyes' "
                       "AND name IN ('ear_right', 'ear_left') ORDER BY ts", session_id):
                per_ts.setdefault(r["ts"], []).append(r["value"])
            ear = [(t, sum(v) / 2) for t, v in per_ts.items() if len(v) == 2]
        angles: dict = {}
        if "signals" in tables:
            for r in q("SELECT ts, name, value FROM signals WHERE session_id = ? AND detector = 'headpose' "
                       "ORDER BY ts", session_id):
                angles.setdefault(r["name"], []).append((r["ts"], r["value"]))
    values = {(e["ts"], e["event"]): e["value"] for e in events}
    return SessionData(session, run, labels, detected, snap, signal, health, values, angles,
                       instants, ear)


def _score_detector(data: SessionData, rules: list[dict], name: str) -> dict:
    grace = float(data.run["grace_s"]) if data.run else 0.0
    exp = expected_events(data.labels, rules)
    events = {r["event"] for r in rules if r["event"]}
    tol = max(r["tol_s"] for r in rules)
    if data.labels:   # only this detector's events, inside the labelled time (+ matching window)
        lo, hi = data.labels[0][1] - tol, data.labels[-1][2] + grace + tol
        det = [d for d in data.detected if d[1] in events and lo <= d[0] <= hi]
    else:
        det = []
    labelled = sum(b - a for _, a, b in data.labels)
    out = score(exp, det, rules, grace, labelled)
    out.update(detector=name, rules=[r for r in rules if r["event"]], cost=cost(data.health))
    return out


def score_presence(data: SessionData, cfg: dict | None = None) -> dict:
    return _score_detector(data, presence_rules(cfg), "presence")


def label_durations(labels, label: str) -> dict[float, float]:
    """start -> duration of each (merged) run of `label`."""
    out, cur = {}, None
    for name, a, b in sorted(labels, key=lambda x: x[1]):
        if name == label and cur is not None and abs(out[cur] + cur - a) < 1e-6:
            out[cur] = b - cur
        elif name == label:
            cur, out[a] = a, b - a
        else:
            cur = None
    return out


def jitter(angles: dict, windows: list[tuple[float, float]], skip_s: float = 0.0) -> dict:
    """Head-pose jitter while still: standard deviation (degrees) of each angle inside the
    windows, around each window's own mean (so different still poses don't add up).
    The first skip_s of every window is ignored (the head is still settling)."""
    import numpy as np
    out = {}
    for name, samples in (angles or {}).items():
        dev = []
        for a, b in windows:
            vals = [v for t, v in samples if a + skip_s <= t <= b]
            if len(vals) >= 2:
                m = float(np.mean(vals))
                dev += [v - m for v in vals]
        out[name] = float(np.sqrt(np.mean(np.square(dev)))) if len(dev) >= 2 else None
    return out



def score_look_away(data: SessionData, cfg: dict | None = None) -> dict:
    out = _score_detector(data, look_away_rules(cfg), "look_away")
    # Duration check: the stored look_away duration vs the label's duration.
    durations = label_durations(data.labels, "look_away")
    errors = []
    for m in out["matched"]:
        value = (data.event_values or {}).get((m["detected"], "look_away"))
        truth = durations.get(m["expected"])
        m["duration_s"], m["label_duration_s"] = value, truth
        if value is not None and truth is not None:
            errors.append(value - truth)
    out["duration_error_median_s"] = percentile([abs(e) for e in errors], 50)
    out["duration_errors_s"] = errors
    still = [(a, b) for name, a, b in data.labels if name == "still"]
    grace = float(data.run["grace_s"]) if data.run else 0.0
    out["jitter_deg"] = jitter(data.angles, still, skip_s=grace + 1.0)
    out["still_s"] = sum(b - a for a, b in still)
    return out


BLINK_TOL_S = 0.3  # CLAUDE.md: +-0.3 s for blinks (the protocol's grace adds reaction time)


def blink_window(data: SessionData) -> tuple[float, float] | None:
    """The interval label that holds the blink beeps (the protocol's beep step). Blinks
    are only scored there: in the warm-up you blink freely, which isn't ground truth."""
    beeps = [t for label, t in (data.instants or []) if label == "blink"]
    if not beeps:
        return None
    for _, a, b in data.labels:
        if a <= beeps[0] <= b:
            return a, max(b, beeps[-1])
    return beeps[0] - 1.0, beeps[-1] + 2.0      # no interval label (e.g. aborted run)


def score_blink(data: SessionData, cfg: dict | None = None) -> dict:
    """Blinks vs the protocol's beeps: precision / recall / F1 with -0.3 .. grace + 0.3 s
    around each beep, blink-rate error (|detected - true| per minute) and durations."""
    rules = [{"event": "blink", "label": "blink", "min_s": 0.0, "tol_s": BLINK_TOL_S}]
    grace = float(data.run["grace_s"]) if data.run else 0.0
    window = blink_window(data)
    if window is None:
        expected, det, minutes = [], [], 0.0
    else:
        lo, hi = window
        expected = [(t, "blink") for label, t in data.instants if label == "blink"]
        det = [d for d in data.detected if d[1] == "blink" and lo <= d[0] <= hi]
        minutes = (hi - lo) / 60
    out = score(expected, det, rules, grace, minutes * 60)
    durations = [v for (t, e), v in (data.event_values or {}).items()
                 if e == "blink" and any(abs(t - d[0]) < 1e-9 for d in det) and v is not None]
    rate = lambda n: n / minutes if minutes else None
    out.update(detector="blink", rules=rules, cost=cost(data.health), window=window,
               true_rate_per_min=rate(len(expected)), detected_rate_per_min=rate(len(det)),
               rate_error_per_min=abs(len(det) - len(expected)) / minutes if minutes else None,
               duration_ms_median=percentile(durations, 50), duration_ms_p95=percentile(durations, 95))
    return out


HEADPOSE_ANGLES = ("yaw_raw", "pitch_raw", "roll_raw", "yaw", "pitch", "roll")


def replay_look_away(yaw: list, pitch: list, screen: dict, cfg: dict | None = None):
    """Run the look_away rule offline on logged smoothed angles (like the tracker does live).

    Returns (detected [(ts, "look_away")], values {(ts, "look_away"): duration}). A gap in
    the samples longer than max_gap means the face was lost: an open look_away ends at the
    last sample before the gap (live, presence's `absent` closes it)."""
    from tracker.detectors.headpose import outside_screen
    from tracker.events import look_away_debouncer
    deb = look_away_debouncer((cfg or {}).get("events", {}).get("look_away"))
    pitch_at = dict(pitch)
    detected, values, open_, last = [], {}, None, None

    def close(end):
        values[(open_, "look_away")] = round(max(0.0, end - open_), 1)

    for t, y in yaw:
        if t not in pitch_at:
            continue
        if open_ is not None and last is not None and t - last > deb.max_gap:
            close(last)
            open_ = None
        ev = deb.update(t, outside_screen(y, pitch_at[t], screen))
        if ev is not None and ev.event == "look_away":
            detected.append((ev.ts, "look_away"))
            values[(ev.ts, "look_away")] = None
            open_ = ev.ts
        elif ev is not None and ev.event == "look_back" and open_ is not None:
            close(ev.ts)
            open_ = None
        last = t
    if open_ is not None and last is not None:
        close(last)
    return detected, values


def compare_headpose(data: SessionData, cfg: dict | None = None) -> list[dict]:
    """Baseline vs full from ONE recording (headpose method 'both'): each method's own
    logged angles, replayed through the look_away rule with that method's own calibrated
    screen range, scored against the same labels; plus jitter and the LBF time."""
    import dataclasses
    from tracker.detectors.headpose import screen_for
    hp = (cfg or {}).get("detectors", {}).get("headpose", {})
    out = []
    for m in ("baseline", "full"):
        yaw, pitch, screen = (data.angles or {}).get(f"yaw_{m}"), (data.angles or {}).get(f"pitch_{m}"), screen_for(hp, m)
        if not yaw or not pitch or not screen:
            continue
        det, vals = replay_look_away(yaw, pitch, screen, cfg)
        own = {n: data.angles[f"{n}_{m}"] for n in HEADPOSE_ANGLES if f"{n}_{m}" in data.angles}
        s = score_look_away(dataclasses.replace(data, detected=det, event_values=vals, angles=own), cfg)
        s.update(detector=f"look_away[{m}]", method=m, replayed=True, screen=screen)
        if m == "full":
            lm = [v for _, v in data.angles.get("landmarks_ms_full", [])]
            calls = [v for v in lm if v > 0.5]           # frames where LBF actually ran
            s["lbf_ms_median"] = percentile(calls, 50)
            s["lbf_ms_per_face_frame"] = float(np.mean(lm)) if lm else None
        out.append(s)
    return out


def score_all(data: SessionData, cfg: dict | None = None) -> list[dict]:
    """Score every detector the session has labels for. A look_away run recorded with
    headpose method 'both' also gets the baseline-vs-full comparison (replayed)."""
    names = {label for label, _, _ in data.labels}
    scores = []
    if "absent" in names:
        scores.append(score_presence(data, cfg))
    if "look_away" in names:
        scores.append(score_look_away(data, cfg))
        scores += compare_headpose(data, cfg)
    if any(label == "blink" for label, _ in (data.instants or [])):
        scores.append(score_blink(data, cfg))
    return scores


# --- CLI ----------------------------------------------------------------------------------
def _fmt(v, nd=2, unit=""):
    return "-" if v is None else f"{v:.{nd}f}{unit}"


def print_score(s: dict, session: dict, run: dict | None) -> None:
    o = s["overall"]
    print(f"\n== {s['detector']} ==  session {session['id']} ({session['topic']}), "
          f"{'protocol ' + run['protocol'] + ' (' + run['status'] + ')' if run else 'no protocol run'}, "
          f"labelled {s['labelled_s'] / 60:.1f} min, grace {s['grace_s']:g} s")
    print(f"{'':12}{'TP':>4}{'FP':>4}{'FN':>4}{'precision':>11}{'recall':>8}{'F1':>7}"
          f"{'offset med':>12}{'latency med':>13}{'p95':>7}{'FA/h':>7}")
    for name, r in [("all", o)] + list(s["per_event"].items()):
        print(f"{name:12}{r['tp']:4d}{r['fp']:4d}{r['fn']:4d}{_fmt(r['precision']):>11}"
              f"{_fmt(r['recall']):>8}{_fmt(r['f1']):>7}{_fmt(r['offset_median_s'], 1, ' s'):>12}"
              f"{_fmt(r['latency_median_s'], 1, ' s'):>13}{_fmt(r['latency_p95_s'], 1, ' s'):>7}"
              f"{_fmt(r['false_alarms_per_h'], 1):>7}")
    for m in s["missed"]:
        print(f"  missed        {m['event']:<8} expected at +{m['expected'] - session['started']:.1f} s")
    for f in s["false_positives"]:
        print(f"  false alarm   {f['event']:<8} at +{f['detected'] - session['started']:.1f} s")
    if "jitter_deg" in s:
        for m in s["matched"]:
            if m.get("duration_s") is not None:
                print(f"  look_away at +{m['expected'] - session['started']:.0f} s: stored {m['duration_s']:.1f} s, "
                      f"label {m['label_duration_s']:.1f} s")
        j = s["jitter_deg"]
        print(f"jitter while still ({s['still_s']:.0f} s labelled), std in degrees:")
        for a in ("yaw", "pitch", "roll"):
            print(f"  {a:<6} raw {_fmt(j.get(a + '_raw'), 2)}   smoothed {_fmt(j.get(a), 2)}")
    if s["detector"] == "blink" and s.get("window"):
        print(f"blink rate: true {_fmt(s['true_rate_per_min'], 1)}/min, detected "
              f"{_fmt(s['detected_rate_per_min'], 1)}/min, error {_fmt(s['rate_error_per_min'], 1)}/min; "
              f"duration median {_fmt(s['duration_ms_median'], 0, ' ms')}, p95 {_fmt(s['duration_ms_p95'], 0, ' ms')}")
    c = s["cost"]
    if c.get("rows"):
        print(f"\ncost: fps {_fmt(c['fps_mean'], 1)} (min {_fmt(c['fps_min'], 1)}), CPU {_fmt(c['cpu_mean'], 1)}% "
              f"(p95 {_fmt(c['cpu_p95'], 1)}%), RSS {_fmt(c['rss_start_mb'], 1)} -> max {_fmt(c['rss_max_mb'], 1)} MB "
              f"(growth {_fmt(c['rss_growth_mb'], 1)}), temp max {_fmt(c['temp_max_c'], 1)} C, "
              f"dropped {c['dropped']}")


def main(argv=None) -> int:
    from tracker.pipeline import load_config
    parser = argparse.ArgumentParser(prog="python -m analytics.metrics",
                                     description="Score each detector of one session against its labels.")
    parser.add_argument("session_id", type=int)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    cfg = load_config()
    db = PROJECT_ROOT / cfg.get("store", {}).get("path", "data/seeker.db")
    try:
        data = load_session(db, args.session_id)
    except LookupError as e:
        print(e, file=sys.stderr)
        return 1
    scores = score_all(data, cfg) if data.labels or data.instants else []
    if not scores:
        print(f"session {args.session_id} has no labels to score: run a protocol "
              "(python -m analytics.protocol presence | look_away | blink) or use analytics.labels", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(scores, indent=2))
    else:
        for s in scores:
            print_score(s, data.session, data.run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
