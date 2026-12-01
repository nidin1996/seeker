"""Tuning: replay logged signals through a detector with other settings, score each one
against the protocol's ground truth, and SUGGEST the best settings.

    python -m analytics.tune blink              # latest blink protocol run
    python -m analytics.tune blink <session_id>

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

from analytics.metrics import PROJECT_ROOT, SessionData, load_session, score_blink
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
    parser.add_argument("detector", choices=["blink"])
    parser.add_argument("session_id", type=int, nargs="?", help="default: the latest run of its protocol")
    args = parser.parse_args(argv)
    cfg = load_config()
    db = PROJECT_ROOT / cfg.get("store", {}).get("path", "data/seeker.db")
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
