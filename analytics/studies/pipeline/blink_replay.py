"""Taguchi pipeline study, blink-detector replay (Part C, step 21b).

Question: with the eye signal already recorded in the study, which blink.py settings would
have found the most cued blinks in all four conditions without counting noise as blinks?

How: each run's logged EAR is fed through BlinkDetector from the start of the run (the 50 s
natural part first), exactly as live (analytics.tune.replay_blinks), and scored on the cued
blinks with the chance-corrected recall (responses.reaction_recall): a setting gains nothing by
firing more often. The old wide-window recall is shown next to it. Only parameters blink.py already has are varied, so
a winner is a config change. The first rows are the live events and the config the study ran
with (STUDY_BLINK) replayed: they must agree, which shows the replay is faithful.

Runs: the L9 rows without sharp exposure (its EAR has no dips in dim light: no rule can
help). Against fitting to these runs, settings are ranked on TRAIN_ROWS and checked on
TEST_ROWS; the confirmation runs (step 21c) are the real test.

Over-counting guard (both must hold, on all runs):
  - the natural rate (blinks/min in the natural part, after its first 10 s) varies by at
    most MAX_SPREAD between the four conditions (CLAUDE.md: stable across the conditions)
  - extras per minute in the cued part (detections that match no beep; I blink as I like
    between the beeps) are at most MAX_EXTRA_RATIO x the natural rate

It never writes config.yaml (CLAUDE.md): it prints a suggestion.

Run:
  python -m analytics.studies.pipeline.blink_replay
"""

import argparse
import csv
import dataclasses
import itertools
import sys
from dataclasses import dataclass

from analytics.metrics import SessionData, blink_window, load_session, score_blink
from analytics.studies.pipeline.analysis import sn_larger
from analytics.studies.pipeline.responses import natural_rate, reaction_recall
from analytics.studies.pipeline.taguchi import HERE, RESULTS, level_labels, load_design, read_results
from analytics.tune import replay_blinks

OUT = HERE / "blink_replay.csv"
EXCLUDE_EXPOSURE = "sharp 10 ms"
TRAIN_ROWS = (2, 4, 7)     # rank on these ...
TEST_ROWS = (3, 6, 8)      # ... check on these (each set has auto and blurred exposure)
MAX_SPREAD = 1.5           # natural rate: max / min over the conditions
MAX_EXTRA_RATIO = 1.5      # extras/min in the cued part / natural rate
SITTINGS = ("N1", "N2", "N3", "N4")

# The settings tried: only parameters blink.py already has.
FIXED_K = (0.75, 0.80, 0.85, 0.88, 0.90)       # learning off: this k throughout
K_FLOOR = (0.60, 0.70, 0.75, 0.80, 0.85)       # learning on: the deepest k allowed (k_range low)
RELEASE = (0.03, 0.05)
MIN_CUTOFF = (1.5, 3.0, 6.0)               # One-Euro min_cutoff: higher = LESS smoothing

# config.yaml's blink settings during the 36 runs (2026-12-11 to 2026-12-13, before step 21b).
STUDY_BLINK = {"adaptive": True, "k": 0.8, "release_margin": 0.05, "min_cutoff": 3.0}


@dataclass
class Run:
    sitting: str
    row: int
    data: SessionData


# --- runs --------------------------------------------------------------------------------
def study_rows(design: dict) -> list[int]:
    """L9 rows whose exposure isn't the excluded one."""
    return [r for r in range(1, 10) if level_labels(design, r)["D"] != EXCLUDE_EXPOSURE]


def load_runs(db_path, design: dict, results=RESULTS) -> list[Run]:
    rows = set(study_rows(design))
    runs = []
    for r in read_results(results):
        if r["status"] == "completed" and int(r["run"]) in rows:
            d = load_session(db_path, int(r["session_id"]))
            d = dataclasses.replace(d, signal=[], health=[], angles={})   # only EAR, labels, cues
            runs.append(Run(r["sitting"], int(r["run"]), d))
    return sorted(runs, key=lambda x: (x.sitting, x.row))


def split(runs: list[Run], rows) -> list[Run]:
    return [r for r in runs if r.row in rows]


# --- settings ----------------------------------------------------------------------------
def variants(base: dict) -> list[tuple[str, dict]]:
    """(name, params): the study's config and the current one first, then the grid."""
    base = {k: v for k, v in base.items() if k != "enabled"}
    out = [("study config", {**base, **STUDY_BLINK}), ("current config", dict(base))]
    for rel, cut in itertools.product(RELEASE, MIN_CUTOFF):
        for k in FIXED_K:
            out.append((f"fixed k {k:.2f}, release {rel:.2f}, min_cutoff {cut:g}",
                        {**base, "adaptive": False, "k": k, "release_margin": rel, "min_cutoff": cut}))
        for lo in K_FLOOR:
            hi = max(base.get("k_range", (0.6, 0.92))[1], lo)
            out.append((f"learned k >= {lo:.2f}, release {rel:.2f}, min_cutoff {cut:g}",
                        {**base, "adaptive": True, "k_range": (lo, hi), "release_margin": rel,
                         "min_cutoff": cut}))
    return out


# --- scoring -----------------------------------------------------------------------------
def score_run(run: Run, params: dict | None) -> dict:
    """Corrected recall, wide-window tp / fn / fp, cued minutes and natural blinks of one run.
    params None = live events."""
    d = run.data
    if params is not None:
        det, vals = replay_blinks(d.ear or [], params)
        d = dataclasses.replace(d, detected=det, event_values=vals)
    s = score_blink(d)
    o = s["overall"]
    window = next(((a, b) for name, a, b in d.labels if name == "normal_blinks"), None)
    blinks = [t for t, e in d.detected if e == "blink"]
    nat = natural_rate(blinks, window)
    nat_min = ((window[1] - window[0] - 10.0) / 60) if window else 0.0
    cues = [t for label, t in (d.instants or []) if label == "blink"]
    rr = reaction_recall(blinks, cues, blink_window(d))
    return {"corr": rr["recall"] if rr else None, "tp": o["tp"], "fn": o["fn"], "fp": o["fp"], "cued_min": s["labelled_s"] / 60,
            "natural_n": (nat or 0.0) * nat_min, "natural_min": nat_min}


def aggregate(scores: list[tuple[str, dict]]) -> dict:
    """Per condition: corrected recall (mean over its runs, like analysis.py), wide recall
    (pooled), extras/min, natural rate; plus worst recall, S/N, guard."""
    by, corr = {}, {}
    for sit, s in scores:
        a = by.setdefault(sit, {"tp": 0, "fn": 0, "fp": 0, "cued_min": 0.0, "natural_n": 0.0, "natural_min": 0.0})
        for k in a:
            a[k] += s[k]
        if s["corr"] is not None:
            corr.setdefault(sit, []).append(s["corr"])
    out = {"recall": {}, "wide": {}, "natural": {}, "extras": {}}
    for sit in sorted(by):
        a = by[sit]
        out["recall"][sit] = sum(corr[sit]) / len(corr[sit]) if sit in corr else None
        out["wide"][sit] = a["tp"] / (a["tp"] + a["fn"]) if a["tp"] + a["fn"] else None
        out["natural"][sit] = a["natural_n"] / a["natural_min"] if a["natural_min"] else None
        out["extras"][sit] = a["fp"] / a["cued_min"] if a["cued_min"] else None
    rec = [v for v in out["recall"].values() if v is not None]
    nat = [v for v in out["natural"].values() if v is not None]
    tot = {k: sum(a[k] for a in by.values()) for k in ("fp", "cued_min", "natural_n", "natural_min")}
    nat_all = tot["natural_n"] / tot["natural_min"] if tot["natural_min"] else None
    extras_all = tot["fp"] / tot["cued_min"] if tot["cued_min"] else None
    out.update(worst=min(rec) if rec else None, mean=sum(rec) / len(rec) if rec else None,
               sn=sn_larger(rec), natural_all=nat_all, extras_all=extras_all,
               spread=(max(nat) / min(nat)) if nat and min(nat) > 0 else float("inf"),
               extra_ratio=(extras_all / nat_all) if nat_all else float("inf"))
    out["guard"] = guard(out)
    return out


def guard(agg: dict) -> bool:
    return agg["spread"] <= MAX_SPREAD and agg["extra_ratio"] <= MAX_EXTRA_RATIO


def evaluate(runs: list[Run], base: dict) -> list[dict]:
    """One entry per setting (live events first), scored on train, test and all runs."""
    train, test = set(TRAIN_ROWS), set(TEST_ROWS)
    out = []
    for name, params in [("live (logged events)", None)] + variants(base):
        scores = [(r, score_run(r, params)) for r in runs]
        res = {"name": name, "params": params}
        for part, rows in (("train", train), ("test", test), ("all", train | test)):
            res[part] = aggregate([(r.sitting, s) for r, s in scores if r.row in rows])
        res["row2"] = aggregate([(r.sitting, s) for r, s in scores if r.row == 2])
        out.append(res)
    return out


def choose(results: list[dict]) -> dict | None:
    """Best train S/N among the grid settings that pass the guard on all runs."""
    grid = [r for r in results if r["params"] is not None and r["name"] not in ("study config", "current config")
            and r["all"]["guard"] and r["train"]["sn"] is not None]
    return max(grid, key=lambda r: (r["train"]["sn"], r["train"]["mean"])) if grid else None


DETECTOR_DEFAULTS = {"adaptive": True, "k": 0.8, "k_range": (0.6, 0.92), "release_margin": 0.05,
                     "min_cutoff": 3.0}   # BlinkDetector's defaults, for keys config.yaml leaves out


def config_diff(current: dict, params: dict) -> dict:
    """The config.yaml values that would change (adaptive off makes k_range irrelevant, and
    adaptive on makes k only the fallback)."""
    cur = {**DETECTOR_DEFAULTS, **current}
    same = lambda k: (tuple(cur[k]) == tuple(params[k])) if k == "k_range" else cur[k] == params[k]
    keys = ["adaptive", "release_margin", "min_cutoff"] + (["k_range"] if params.get("adaptive", True) else ["k"])
    return {k: params[k] for k in keys if k in params and not same(k)}


# --- output ------------------------------------------------------------------------------
def _n(v, nd=2):
    return "-" if v is None else ("inf" if v == float("inf") else f"{v:.{nd}f}")


def line(r: dict, part: str) -> str:
    a = r[part]
    rec = " ".join(f"{_n(a['recall'].get(s)):>4}" for s in SITTINGS)
    nat = " ".join(f"{_n(a['natural'].get(s), 0):>3}" for s in SITTINGS)
    wide = [v for v in a["wide"].values() if v is not None]
    return (f"{rec}  mean {_n(a['mean'])}  worst {_n(a['worst'])}  wide {_n(sum(wide) / len(wide) if wide else None)}  S/N {_n(a['sn'], 1):>6}  extras/min {_n(a['extras_all'], 0):>3}"
            f"  natural/min {nat}  spread {_n(a['spread'], 1)}  {'ok' if a['guard'] else 'FAILS GUARD'}")


def report(results: list[dict], current: dict, top: int = 10) -> str:
    L = [f"Chance-corrected recall per condition ({' '.join(SITTINGS)}), worst, S/N; over-counting guard: natural rate "
         f"spread <= {MAX_SPREAD}, extras/min <= {MAX_EXTRA_RATIO} x natural rate.", ""]
    for r in results[:3]:
        L += [f"{r['name']}  (all runs)", "  " + line(r, "all")]
    live, study = results[0]["all"]["recall"], results[1]["all"]["recall"]
    diff = max((abs((live[s] or 0) - (study[s] or 0)) for s in live), default=0.0)
    L.append(f"study config replayed vs live: largest recall difference {diff:.2f}"
             + ("" if diff <= 0.05 else "  (more than 0.05: the replay doesn't match the tracker)"))
    grid = [r for r in results[3:] if r["all"]["guard"]]
    grid.sort(key=lambda r: (-(r["train"]["sn"] or -99), -(r["train"]["mean"] or 0)))
    failed = sum(1 for r in results[3:] if not r["all"]["guard"])
    L += ["", f"Top {min(top, len(grid))} settings by train S/N (rows {TRAIN_ROWS}), passing the guard "
              f"({failed} of {len(results) - 3} fail it):"]
    for i, r in enumerate(grid[:top], 1):
        L += [f"{i:>2}. {r['name']}", "    train " + line(r, "train"), "    test  " + line(r, "test")]
    best = choose(results)
    L.append("")
    if best is None:
        L.append("No setting passes the guard: nothing to suggest.")
        return "\n".join(L)
    L += [f"Suggested (not written): {best['name']}",
          "  config.yaml detectors.blink: " + ", ".join(f"{k}: {v}" for k, v in config_diff(current, best["params"]).items()),
          "  all runs  " + line(best, "all"), "  row 2     " + line(best, "row2"),
          "  current, row 2 " + line(results[2], "row2")]
    if (best["all"]["worst"] or 0) < 0.9:
        L.append("  Still below 0.9 in the worst condition: the next question is a new rule in blink.py "
                 "(a code change), not a config value.")
    return "\n".join(L)


def write_csv(results: list[dict], path=OUT) -> None:
    cols = ["name", "part", *[f"recall_{s}" for s in SITTINGS], "worst", "mean", "sn",
            *[f"wide_{s}" for s in SITTINGS], *[f"natural_{s}" for s in SITTINGS], "spread", "extras_per_min", "extra_ratio", "guard"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in results:
            for part in ("train", "test", "all", "row2"):
                a = r[part]
                w.writerow([r["name"], part, *[_n(a["recall"].get(s), 3) for s in SITTINGS],
                            _n(a["worst"], 3), _n(a["mean"], 3), _n(a["sn"], 2),
                            *[_n(a["wide"].get(s), 3) for s in SITTINGS],
                            *[_n(a["natural"].get(s), 1) for s in SITTINGS], _n(a["spread"], 2),
                            _n(a["extras_all"], 1), _n(a["extra_ratio"], 2), int(a["guard"])])


def main(argv: list[str] | None = None, runs: list[Run] | None = None, cfg: dict | None = None,
         out_path=OUT) -> int:
    parser = argparse.ArgumentParser(prog="python -m analytics.studies.pipeline.blink_replay")
    parser.add_argument("--top", type=int, default=10, help="settings to list (default 10)")
    args = parser.parse_args(argv)
    if cfg is None:
        from tracker.pipeline import load_config
        cfg = load_config()
    current = {k: v for k, v in ((cfg.get("detectors") or {}).get("blink") or {}).items() if k != "enabled"}
    if runs is None:
        print("Loading the runs (about 1.5 min)...", flush=True)
        runs = load_runs(cfg.get("store", {}).get("path", "data/seeker.db"), load_design())
    if not runs:
        print("No completed runs to replay.", file=sys.stderr)
        return 1
    print(f"Replaying {len(runs)} runs x {len(variants(current)) + 1} settings...", flush=True)
    results = evaluate(runs, current)
    write_csv(results, out_path)
    print(report(results, current, args.top))
    return 0


if __name__ == "__main__":
    sys.exit(main())
