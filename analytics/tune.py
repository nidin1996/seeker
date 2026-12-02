"""Tuning: replay logged signals through a detector with other settings, score each one
against the protocol's ground truth, and SUGGEST the best settings.

    python -m analytics.tune blink              # latest blink protocol run
    python -m analytics.tune blink <session_id>
    python -m analytics.tune measures [<id>]    # which eye measure shows blinks best?
    python -m analytics.tune rate [<id>]        # blinks/min of any session (default: latest)

Why replay: the tracker logs the raw EAR of every eye frame (analytics/signals.py). The
blink detector's `update()` is pure arithmetic, so feeding the logged EAR through it gives
exactly what the live tracker would have detected with those settings; no need to repeat
the protocol for every candidate value. The first row ("current config") checks that.

It never writes config.yaml (CLAUDE.md): it prints the suggestion; I change the config
after an OK.
"""

import argparse
import dataclasses
import itertools
import sqlite3
import sys
from contextlib import closing

import numpy as np

from analytics.metrics import PROJECT_ROOT, SessionData, blink_window, load_session, score_blink
from tracker.detectors.blink import BlinkDetector

# Candidate values. k: where the dip threshold sits (the eyes Check's closures were at
# 0.72-0.83 x the open level). min_cutoff: One-Euro smoothing (lower = smoother, but a
# 2-5 frame blink gets flattened).
BLINK_GRID = {"k": [0.70, 0.725, 0.75, 0.775, 0.80, 0.825, 0.85, 0.875, 0.90],
              "min_cutoff": [1.5, 3.0, 6.0]}


def replay_blinks(ear: list[tuple[float, float]], params: dict):
    """(detected [(ts, "blink")], values {(ts, "blink"): duration ms}) for these settings."""
    det = BlinkDetector(**params)
    detected, values = [], {}
    for ts, e in ear:
        b = det.update(ts, e)["blink"]
        if b:
            detected.append((b["ts"], "blink"))
            values[(b["ts"], "blink")] = b["duration_ms"]
    return detected, values


def _row(name: str, params: dict, s: dict) -> dict:
    o = s["overall"]
    return {"name": name, "params": params, "tp": o["tp"], "fp": o["fp"], "fn": o["fn"],
            "precision": o["precision"], "recall": o["recall"], "f1": o["f1"],
            "rate_error_per_min": s["rate_error_per_min"], "duration_ms_median": s["duration_ms_median"]}


def tune_blink(data: SessionData, base: dict, grid: dict = BLINK_GRID) -> list[dict]:
    """Rows: [live events, current config replayed, then every grid combination], the grid
    sorted best first (F1, then smaller blink-rate error, then closer to the current k)."""
    base = {k: v for k, v in base.items() if k != "enabled"}
    rows = [_row("live (logged events)", base, score_blink(data))]
    det, vals = replay_blinks(data.ear or [], base)
    rows.append(_row("current config", base,
                     score_blink(dataclasses.replace(data, detected=det, event_values=vals))))
    cands = []
    keys = list(grid)
    for combo in itertools.product(*(grid[k] for k in keys)):
        params = {**base, **dict(zip(keys, combo))}
        det, vals = replay_blinks(data.ear or [], params)
        cands.append(_row("grid", params, score_blink(dataclasses.replace(data, detected=det, event_values=vals))))
    cur_k = base.get("k", 0.8)
    cands.sort(key=lambda r: (-(r["f1"] or 0), r["rate_error_per_min"] if r["rate_error_per_min"] is not None else 99,
                              abs(r["params"]["k"] - cur_k)))
    return rows + cands


def _f(v, nd=2):
    return "-" if v is None else f"{v:.{nd}f}"


def print_table(rows: list[dict], keys=("k", "min_cutoff"), top: int = 12) -> None:
    print(f"{'':22}" + "".join(f"{k:>11}" for k in keys) +
          f"{'TP':>5}{'FP':>5}{'FN':>5}{'precision':>11}{'recall':>8}{'F1':>7}{'rate err/min':>14}{'dur med':>9}")
    shown = [r for r in rows if r["name"] != "grid"] + [r for r in rows if r["name"] == "grid"][:top]
    for r in shown:
        print(f"{r['name']:22}" + "".join(f"{r['params'].get(k, '-'):>11}" for k in keys) +
              f"{r['tp']:5d}{r['fp']:5d}{r['fn']:5d}{_f(r['precision']):>11}{_f(r['recall']):>8}"
              f"{_f(r['f1']):>7}{_f(r['rate_error_per_min'], 1):>14}{_f(r['duration_ms_median'], 0):>9}")


# --- eye measures: which one shows blinks best? -----------------------------------------
# Each candidate is logged per eye (analytics/signals.py); the two eyes are averaged.
# (eye_dark was compared too and removed after session 9: AUC 0.43.)
MEASURES = {"ear": ("ear_right", "ear_left"), "lid_gap": ("lid_gap_right", "lid_gap_left")}
REF_S = (2.5, 0.3)    # open level = median from 2.5 s to 0.3 s before the moment
DIP_S = (-0.3, 1.1)   # where a blink answering a beep can be (as in metrics: -0.3 .. grace + 0.3)


def load_measures(db, session_id: int) -> dict[str, list[tuple[float, float]]]:
    """measure -> [(ts, mean of both eyes)] for the session, from the signals table."""
    names = [n for pair in MEASURES.values() for n in pair]
    with closing(sqlite3.connect(db)) as c:
        rows = c.execute(f"SELECT ts, name, value FROM signals WHERE session_id = ? AND detector = 'eyes' "
                         f"AND name IN ({','.join('?' * len(names))}) ORDER BY ts", (session_id, *names)).fetchall()
    per: dict = {}
    for ts, name, v in rows:
        per.setdefault(name, {})[ts] = v
    out = {}
    for m, (r, l) in MEASURES.items():
        a, b = per.get(r, {}), per.get(l, {})
        out[m] = [(t, (a[t] + b[t]) / 2) for t in sorted(a) if t in b]
    return out


def dip_depth(ts: np.ndarray, v: np.ndarray, at: float) -> float | None:
    """1 - (lowest value in the blink window) / (open level just before). 0 = no dip,
    0.3 = dropped to 70% of the open level."""
    ref = v[(ts >= at - REF_S[0]) & (ts < at - REF_S[1])]
    win = v[(ts >= at + DIP_S[0]) & (ts <= at + DIP_S[1])]
    if len(ref) < 5 or not len(win):
        return None
    level = float(np.median(ref))
    return 1.0 - float(win.min()) / level if level > 1e-6 else None


def separability(series, beeps, window, n_control: int = 300, min_dist_s: float = 1.5, seed: int = 0) -> dict:
    """How well dips at the beeps stand out from dips at random moments without a beep
    (at least min_dist_s from any beep, inside the beep step). AUC = chance that a beep's
    dip is deeper than a no-beep dip: 1.0 = always, 0.5 = no better than chance."""
    if not series:
        return {"n": 0}
    ts = np.array([t for t, _ in series])
    v = np.array([x for _, x in series])
    beep_d = [d for b in beeps if (d := dip_depth(ts, v, b)) is not None]
    rng = np.random.default_rng(seed)
    ctrl = []
    for c in rng.uniform(window[0], window[1], n_control):
        if min(abs(c - b) for b in beeps) >= min_dist_s and (d := dip_depth(ts, v, c)) is not None:
            ctrl.append(d)
    if not beep_d or not ctrl:
        return {"n": len(beep_d), "n_control": len(ctrl)}
    b, c = np.array(beep_d), np.array(ctrl)
    auc = float((b[:, None] > c[None, :]).mean() + 0.5 * (b[:, None] == c[None, :]).mean())
    return {"n": len(b), "n_control": len(c), "auc": auc,
            "beep_dip_median": float(np.median(b)), "control_dip_median": float(np.median(c)),
            "control_dip_p90": float(np.percentile(c, 90)),
            "beeps_above_control_p90": float((b > np.percentile(c, 90)).mean())}


def compare_measures(data: SessionData, measures: dict) -> list[dict]:
    beeps = [t for label, t in (data.instants or []) if label == "blink"]
    window = blink_window(data)
    rows = [{"measure": m, **separability(series, beeps, window)} for m, series in measures.items()]
    return sorted(rows, key=lambda r: -(r.get("auc") or 0))


def print_measures(rows: list[dict]) -> None:
    print(f"{'measure':10}{'AUC':>7}{'beep dip':>10}{'no-beep dip':>13}{'no-beep p90':>13}"
          f"{'beeps > p90':>13}{'beeps':>7}{'no-beep':>9}")
    for r in rows:
        if "auc" not in r:
            print(f"{r['measure']:10}  not logged in this session")
            continue
        print(f"{r['measure']:10}{r['auc']:7.2f}{r['beep_dip_median']:10.2f}{r['control_dip_median']:13.2f}"
              f"{r['control_dip_p90']:13.2f}{r['beeps_above_control_p90']:13.2f}{r['n']:7d}{r['n_control']:9d}")


# --- blink rate of any session (normal work, other protocols) -------------------------------
# Why: a protocol that cues blinks makes blinking unnatural, so the natural rate is read from
# ordinary sessions. Replays the logged EAR with the current config (adaptive k included).
MAX_STEP_S = 0.5      # gaps between eye frames longer than this are time without a face


def blink_rate(ear: list[tuple[float, float]], params: dict, block_s: float = 300.0) -> dict:
    """Blinks per minute of face time, overall and per block of block_s (session time), with
    the k the detector used (median per block, and how much of the time it was learned)."""
    det = BlinkDetector(**{k: v for k, v in params.items() if k != "enabled"})
    t0 = ear[0][0] if ear else 0.0
    blocks: dict = {}
    last = None
    for ts, e in ear:
        r = det.update(ts, e)
        b = blocks.setdefault(int((ts - t0) // block_s), {"face_s": 0.0, "blinks": 0, "k": [], "learned": 0})
        if last is not None and 0 < ts - last <= MAX_STEP_S:
            b["face_s"] += ts - last
        last = ts
        b["blinks"] += r["blink"] is not None
        b["k"].append(r["k"])
        b["learned"] += r["k_adapted"]
    rows = []
    for i in sorted(blocks):
        b = blocks[i]
        rows.append({"start_min": i * block_s / 60, "face_min": b["face_s"] / 60, "blinks": b["blinks"],
                     "per_min": b["blinks"] / (b["face_s"] / 60) if b["face_s"] >= 30 else None,
                     "k_median": float(np.median(b["k"])), "learned": b["learned"] / len(b["k"])})
    face = sum(r["face_min"] for r in rows)
    total = sum(r["blinks"] for r in rows)
    return {"face_min": face, "blinks": total, "per_min": total / face if face >= 0.5 else None, "blocks": rows}


def print_rate(sid: int, res: dict, live: int) -> None:
    print(f"blink rate on session {sid}: {res['face_min']:.1f} min with a face, {res['blinks']} blinks "
          f"(replayed with the current config; live events: {live})\n")
    print(f"{'from min':>9}{'face min':>10}{'blinks':>8}{'per min':>9}{'k':>7}{'learned':>9}")
    for r in res["blocks"]:
        print(f"{r['start_min']:9.0f}{r['face_min']:10.1f}{r['blinks']:8d}{_f(r['per_min'], 1):>9}"
              f"{r['k_median']:7.3f}{r['learned']:9.0%}")
    print(f"\noverall: {_f(res['per_min'], 1)} blinks/min")


def latest_ear_session(db) -> int | None:
    with closing(sqlite3.connect(db)) as c:
        if not c.execute("SELECT 1 FROM sqlite_master WHERE name='signals'").fetchone():
            return None                      # the tracker never logged signals here
        row = c.execute("SELECT session_id FROM signals WHERE detector = 'eyes' AND name = 'ear_right' "
                        "AND session_id IS NOT NULL ORDER BY ts DESC LIMIT 1").fetchone()
    return row[0] if row else None


def latest_run(db, protocol: str) -> int | None:
    with closing(sqlite3.connect(db)) as c:
        has = c.execute("SELECT 1 FROM sqlite_master WHERE name='protocol_runs'").fetchone()
        row = c.execute("SELECT session_id FROM protocol_runs WHERE protocol = ? ORDER BY id DESC LIMIT 1",
                        (protocol,)).fetchone() if has else None
    return row[0] if row else None


def main(argv=None) -> int:
    from tracker.pipeline import load_config
    parser = argparse.ArgumentParser(prog="python -m analytics.tune",
                                     description="Replay logged signals with other settings; suggest values.")
    parser.add_argument("detector", choices=["blink", "measures", "rate"],
                        help="blink: tune blink.py settings; measures: compare the eye measures; "
                             "rate: blinks/min of a session")
    parser.add_argument("session_id", type=int, nargs="?",
                        help="default: the latest blink protocol run (rate: the latest session with EAR)")
    args = parser.parse_args(argv)
    cfg = load_config()
    db = PROJECT_ROOT / cfg.get("store", {}).get("path", "data/seeker.db")
    if args.detector == "rate":
        sid = args.session_id or latest_ear_session(db)
        ear = load_measures(db, sid)["ear"] if sid is not None else []
        if not ear:
            print("No session with logged EAR yet: run the tracker during a session", file=sys.stderr)
            return 1
        with closing(sqlite3.connect(db)) as c:
            live = c.execute("SELECT count(*) FROM events WHERE session_id = ? AND event = 'blink'",
                             (sid,)).fetchone()[0]
        print_rate(sid, blink_rate(ear, cfg.get("detectors", {}).get("blink", {})), live)
        return 0
    sid = args.session_id or latest_run(db, "blink")
    if sid is None:
        print("No blink protocol run yet: python -m analytics.protocol blink", file=sys.stderr)
        return 1
    try:
        data = load_session(db, sid)
    except LookupError as e:
        print(e, file=sys.stderr)
        return 1
    if not data.ear or not any(label == "blink" for label, _ in data.instants or []):
        print(f"session {sid} has no logged EAR or no blink beeps to tune on", file=sys.stderr)
        return 1
    if args.detector == "measures":
        rows = compare_measures(data, load_measures(db, sid))
        print(f"eye measures on session {sid}: dip = 1 - lowest / open level, at each beep "
              f"vs at random moments without a beep\n")
        print_measures(rows)
        print("\nAUC 1.0 = every beep's dip is deeper than every no-beep dip; 0.5 = no better than chance.")
        return 0
    base = cfg.get("detectors", {}).get("blink", {})
    rows = tune_blink(data, base)
    print(f"blink tuning on session {sid}: {len(data.ear)} EAR samples, "
          f"{sum(1 for l, _ in data.instants if l == 'blink')} beeps, {len(rows) - 2} settings replayed\n")
    print_table(rows)
    best = next(r for r in rows if r["name"] == "grid")
    changes = {k: best["params"][k] for k in BLINK_GRID if best["params"][k] != base.get(k)}
    print("\nSuggestion (config.yaml is NOT changed):")
    if changes:
        print("  detectors.blink: " + ", ".join(f"{k}: {v}" for k, v in changes.items()) +
              f"   (F1 {_f(best['f1'])}, blink-rate error {_f(best['rate_error_per_min'], 1)}/min)")
    else:
        print("  keep the current values: no other setting scored better")
    return 0


if __name__ == "__main__":
    sys.exit(main())
