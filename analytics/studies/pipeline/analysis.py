"""Taguchi pipeline study, analysis (Part C, step 21a). Reads responses.csv only (no database).

The recall analysed is recall_corr (chance-corrected, see responses.py); --score recall gives
the old wide-window recall, which chance hits inflate.

  1. per L9 row: cued recall in N1-N4, mean, worst, S/N larger-is-better
     = -10*log10(mean(1/recall^2)) with recall floored at RECALL_FLOOR (one cue of 25, so a
     run with no hit doesn't make S/N infinite); natural-rate stability as S/N nominal-is-best
     = 10*log10(mean^2 / variance) (the over-counting guard as one number)
  2. main effects: mean S/N and mean recall per level of each factor, range, rank
  3. ANOVA on S/N: an L9 with 4 factors uses all 8 degrees of freedom, so the weakest factor
     is pooled into the error (standard Taguchi practice) to get F values
  4. noise: mean recall by light, glasses and their interaction (all runs)
  5. the decision rule (CLAUDE.md), step by step
  6. predicted settings, with S/N and CPU from the additive model (levels that mostly missed
     their fps are not allowed):
       best S/N      the best level of every factor
       cheapest      the best level of the significant factors (F >= F_CRIT), the cheapest
                     level (CPU) of the others: "within noise, the lower CPU" (decision rule)
  7. the other responses per factor level: face detection, yaw jitter, look_away F1, natural rate

Run:
  python -m analytics.studies.pipeline.analysis
"""

import argparse
import csv
import math
import statistics
import sys
from pathlib import Path

from analytics.studies.pipeline.responses import RESPONSES
from analytics.studies.pipeline.taguchi import load_design

SCORES = ("recall_corr", "recall")   # chance-corrected (default), old wide window
OTHER = (("detection_rate", "detection", 3), ("jitter_yaw", "yaw jitter deg", 2),
         ("look_away_f1", "look_away F1", 2), ("natural_rate", "natural blinks/min", 1))
RECALL_FLOOR = 0.04        # one cue of 25
REQUIRED_RECALL = 0.9      # in every noise condition
REQUIRED_DETECTION = 0.98
RSS_CAP_MB = 1024          # hard cap (CLAUDE.md)
TEMP_CAP_C = 75.0
CPU_SOFT_BUDGET = 200.0    # % of one core
NEAR_DB = 1.0              # S/N within this of the best = "within noise": lower CPU wins
CPU_TIE = 5.0              # CPU within this (% of one core) = tied: dip separation decides
FACTORS = "ABCD"
F_CRIT = 19.0              # F(2, 2) at alpha 0.05: each factor has 2 df, the pooled error 2 df


def _f(v):
    try:
        return None if v in (None, "") else float(v)
    except ValueError:
        return None


def read_responses(path: Path = RESPONSES) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# --- S/N ---------------------------------------------------------------------------------
def sn_larger(values, floor: float = RECALL_FLOOR) -> float | None:
    v = [max(x, floor) for x in values if x is not None]
    if not v:
        return None
    return -10 * math.log10(sum(1 / x ** 2 for x in v) / len(v))


def sn_nominal(values) -> float | None:
    v = [x for x in values if x is not None]
    if len(v) < 2:
        return None
    var = statistics.variance(v)
    m = statistics.mean(v)
    if var <= 0 or m <= 0:
        return None
    return 10 * math.log10(m ** 2 / var)


# --- 1. per row --------------------------------------------------------------------------
def row_table(rows: list[dict], score: str = SCORES[0]) -> list[dict]:
    """One entry per L9 row, over all its noise conditions."""
    out = {}
    for r in rows:
        e = out.setdefault(int(r["run"]), {"run": int(r["run"]), **{k: r[k] for k in FACTORS},
                                            "recall": {}, "natural": {}, "cpu": [], "dip_sep": [],
                                            "detection": [], "reaches": [], "rss": [], "temp": []})
        e["recall"][r["sitting"]] = _f(r[score])
        e["natural"][r["sitting"]] = _f(r["natural_rate"])
        for key, col in (("cpu", "cpu_mean"), ("dip_sep", "dip_sep_db"), ("detection", "detection_rate"),
                         ("reaches", "reaches_fps"), ("rss", "rss_max"), ("temp", "temp_max")):
            if _f(r[col]) is not None:
                e[key].append(_f(r[col]))
    table = []
    for run in sorted(out):
        e = out[run]
        rec = [v for v in e["recall"].values() if v is not None]
        e.update(mean=statistics.mean(rec) if rec else None, worst=min(rec) if rec else None,
                 sn=sn_larger(rec), natural_sn=sn_nominal(list(e["natural"].values())),
                 cpu_mean=statistics.mean(e["cpu"]) if e["cpu"] else None,
                 dip_sep_mean=statistics.mean(e["dip_sep"]) if e["dip_sep"] else None,
                 detection_min=min(e["detection"]) if e["detection"] else None,
                 reaches_all=bool(e["reaches"]) and all(x == 1 for x in e["reaches"]),
                 reaches_share=statistics.mean(e["reaches"]) if e["reaches"] else 0.0,
                 rss_max=max(e["rss"]) if e["rss"] else None, temp_max=max(e["temp"]) if e["temp"] else None)
        table.append(e)
    return table


# --- 2. main effects ---------------------------------------------------------------------
def level_order(design: dict, f: str) -> list[str]:
    fac = design["factors"][f]
    return [str(x) for x in (fac.get("labels") or fac["levels"])]


def main_effects(table: list[dict], design: dict, key: str = "sn") -> dict:
    """{factor: {"levels": {level: mean of key}, "range": max - min}}, plus "rank"."""
    out = {}
    for f in FACTORS:
        levels = {}
        for lv in level_order(design, f):
            vals = [e[key] for e in table if str(e[f]) == lv and e[key] is not None]
            levels[lv] = statistics.mean(vals) if vals else None
        known = [v for v in levels.values() if v is not None]
        out[f] = {"levels": levels, "range": (max(known) - min(known)) if known else 0.0}
    ranked = sorted(FACTORS, key=lambda f: -out[f]["range"])
    for i, f in enumerate(ranked, 1):
        out[f]["rank"] = i
    return out


# --- 3. ANOVA ----------------------------------------------------------------------------
def anova(table: list[dict], design: dict) -> dict:
    """Sums of squares of S/N per factor (each level mean vs the grand mean), the weakest
    factor pooled as error, F = (SS/df) / (SS_error/df_error), % contribution = SS / SS_total."""
    sn = [e["sn"] for e in table]
    m = statistics.mean(sn)
    total = sum((x - m) ** 2 for x in sn)
    ss = {}
    for f in FACTORS:
        s = 0.0
        for lv in level_order(design, f):
            vals = [e["sn"] for e in table if str(e[f]) == lv]
            if vals:
                s += len(vals) * (statistics.mean(vals) - m) ** 2
        ss[f] = s
    pooled = min(FACTORS, key=lambda f: ss[f])
    df = {f: len(level_order(design, f)) - 1 for f in FACTORS}
    ms_e = ss[pooled] / df[pooled] if df[pooled] else 0.0
    rows = {}
    for f in FACTORS:
        ms = ss[f] / df[f]
        rows[f] = {"ss": ss[f], "df": df[f], "ms": ms, "pct": 100 * ss[f] / total if total else 0.0,
                   "F": None if f == pooled or ms_e <= 0 else ms / ms_e, "pooled": f == pooled}
        rows[f]["significant"] = rows[f]["F"] is not None and rows[f]["F"] >= F_CRIT
    return {"factors": rows, "total": total, "pooled": pooled, "grand_mean": m}


# --- 4. noise ----------------------------------------------------------------------------
def noise_effects(rows: list[dict], design: dict, score: str = SCORES[0]) -> dict:
    cells = {}
    for r in rows:
        cond = design["noise"][r["sitting"]]
        if _f(r[score]) is not None:
            cells.setdefault((cond["light"], str(cond["glasses"])), []).append(_f(r[score]))
    mean = {k: statistics.mean(v) for k, v in cells.items()}
    by = lambda i, val: statistics.mean([x for k, v in cells.items() if k[i] == val for x in v])
    lights = sorted({k[0] for k in cells})
    glasses = sorted({k[1] for k in cells})
    out = {"cells": mean, "light": {lv: by(0, lv) for lv in lights},
           "glasses": {g: by(1, g) for g in glasses}}
    if all((lv, g) in mean for lv in ("bright", "dim") for g in ("on", "off")):
        out["interaction"] = ((mean[("bright", "on")] - mean[("bright", "off")])
                              - (mean[("dim", "on")] - mean[("dim", "off")]))
    return out


# --- 5. decision -------------------------------------------------------------------------
def hard_limit_failures(e: dict) -> list[str]:
    why = []
    if not e["reaches_all"]:
        why.append(f"fps not reached in {round((1 - e['reaches_share']) * 4)} of 4 conditions")
    if e["rss_max"] is not None and e["rss_max"] > RSS_CAP_MB:
        why.append(f"RSS {e['rss_max']:.0f} MB > {RSS_CAP_MB}")
    if e["temp_max"] is not None and e["temp_max"] > TEMP_CAP_C:
        why.append(f"{e['temp_max']:.0f} °C > {TEMP_CAP_C:.0f}")
    return why


def pick(candidates: list[dict]) -> dict | None:
    """Highest S/N; within NEAR_DB of it the lowest CPU; CPU within CPU_TIE: dip separation."""
    if not candidates:
        return None
    best = max(e["sn"] for e in candidates)
    near = [e for e in candidates if e["sn"] >= best - NEAR_DB]
    low = min(e["cpu_mean"] for e in near)
    tied = [e for e in near if e["cpu_mean"] <= low + CPU_TIE]
    return max(tied, key=lambda e: (e["dip_sep_mean"] if e["dip_sep_mean"] is not None else -1e9, e["sn"]))


def decide(table: list[dict]) -> dict:
    failed = {e["run"]: hard_limit_failures(e) for e in table if hard_limit_failures(e)}
    ok = [e for e in table if e["run"] not in failed]
    passing = [e for e in ok if e["worst"] is not None and e["worst"] >= REQUIRED_RECALL
               and e["detection_min"] is not None and e["detection_min"] >= REQUIRED_DETECTION]
    chosen = pick(passing)
    fallback = None if chosen else pick(ok)        # nothing passes: the most robust setting
    best = chosen or fallback
    return {"hard_failed": failed, "passing": [e["run"] for e in passing], "chosen": chosen,
            "fallback": fallback,
            "over_soft_budget": best is not None and best["cpu_mean"] > CPU_SOFT_BUDGET}


# --- 6. prediction -----------------------------------------------------------------------
def allowed_levels(table: list[dict], design: dict) -> dict:
    """A level is not allowed when most of the runs with it missed their fps (e.g. /3: the
    face path can't keep up), so the prediction doesn't suggest a setting that can't run."""
    out = {}
    for f in FACTORS:
        out[f] = []
        for lv in level_order(design, f):
            shares = [e["reaches_share"] for e in table if str(e[f]) == lv]
            if shares and statistics.mean(shares) > 0.5:
                out[f].append(lv)
    return out


def predict(table: list[dict], design: dict, cheap: bool = False) -> dict:
    """Best allowed level per factor (by mean S/N); with cheap=True, factors that aren't
    significant in the ANOVA take their cheapest allowed level (lowest mean CPU) instead.
    S/N and CPU by the additive model: grand mean + sum of (level mean - grand mean)."""
    sig = {f: x["significant"] for f, x in anova(table, design)["factors"].items()}
    sn_eff = main_effects(table, design, "sn")
    cpu_eff = main_effects(table, design, "cpu_mean")
    allowed = allowed_levels(table, design)
    m_sn = statistics.mean(e["sn"] for e in table)
    m_cpu = statistics.mean(e["cpu_mean"] for e in table)
    setting, sn, cpu = {}, m_sn, m_cpu
    for f in FACTORS:
        options = [lv for lv in allowed[f] if sn_eff[f]["levels"][lv] is not None]
        if not options:
            return {"setting": None, "reason": f"no allowed level for {f}"}
        if cheap and not sig[f]:
            lv = min(options, key=lambda x: cpu_eff[f]["levels"][x])
        else:
            lv = max(options, key=lambda x: sn_eff[f]["levels"][x])
        setting[f] = lv
        sn += sn_eff[f]["levels"][lv] - m_sn
        cpu += cpu_eff[f]["levels"][lv] - m_cpu
    match = next((e["run"] for e in table if all(str(e[f]) == setting[f] for f in FACTORS)), None)
    return {"setting": setting, "sn": sn, "cpu": cpu, "l9_run": match, "allowed": allowed,
            "significant": [f for f in FACTORS if sig[f]]}


# --- 7. other responses ------------------------------------------------------------------
def level_means(rows: list[dict], design: dict, column: str) -> dict:
    """{factor: {level: mean of a responses.csv column over every run with that level}}"""
    out = {}
    for f in FACTORS:
        out[f] = {}
        for lv in level_order(design, f):
            vals = [_f(r[column]) for r in rows if str(r[f]) == lv and _f(r[column]) is not None]
            out[f][lv] = statistics.mean(vals) if vals else None
    return out


# --- report ------------------------------------------------------------------------------
def report(rows: list[dict], design: dict, score: str = SCORES[0]) -> str:
    sits = sorted({r["sitting"] for r in rows})
    names = {f: design["factors"][f]["name"] for f in FACTORS}
    t = row_table(rows, score)
    n = lambda v, nd=2: "-" if v is None else f"{v:.{nd}f}"
    L = [f"Recall used: {score}" + (" (chance-corrected)" if score == SCORES[0] else " (wide window)"), "",
         "1. Recall per L9 row (S/N larger-is-better, recall floored at "
         f"{RECALL_FLOOR}; natural S/N = stability of the natural rate)",
         f"row  {'  '.join(f'{names[f]:>13}' for f in FACTORS)}  " + " ".join(f"{s:>5}" for s in sits)
         + "   mean worst  S/N dB  natS/N  CPU  fps"]
    for e in t:
        L.append(f"{e['run']:>3}  " + "  ".join(f"{str(e[f]):>13}" for f in FACTORS) + "  "
                 + " ".join(f"{n(e['recall'].get(s)):>5}" for s in sits)
                 + f"  {n(e['mean']):>5} {n(e['worst']):>5} {n(e['sn'], 1):>7} {n(e['natural_sn'], 1):>7}"
                 f" {n(e['cpu_mean'], 0):>4}  {'yes' if e['reaches_all'] else 'no'}")
    eff, rec = main_effects(t, design, "sn"), main_effects(t, design, "mean")
    L += ["", "2. Main effects (mean S/N dB / mean recall per level; rank by S/N range)"]
    for f in sorted(FACTORS, key=lambda f: eff[f]["rank"]):
        parts = [f"{lv}: {n(eff[f]['levels'][lv], 1)} / {n(rec[f]['levels'][lv])}" for lv in level_order(design, f)]
        L.append(f"  {eff[f]['rank']}. {names[f]:<10} range {eff[f]['range']:5.1f} dB   " + "   ".join(parts))
    a = anova(t, design)
    L += ["", f"3. ANOVA on S/N (total SS {a['total']:.1f}; {names[a['pooled']]} pooled as error; "
          f"significant at 5%: F >= {F_CRIT:g})",
          "  factor        SS   df      MS      F   % contribution"]
    for f in sorted(FACTORS, key=lambda f: -a["factors"][f]["ss"]):
        x = a["factors"][f]
        L.append(f"  {names[f]:<10} {x['ss']:6.1f} {x['df']:>4} {x['ms']:7.1f} "
                 f"{'(pooled)' if x['pooled'] else n(x['F'], 1):>7}   {x['pct']:5.1f}%"
                 + ("   significant" if x["significant"] else ""))
    ne = noise_effects(rows, design, score)
    L += ["", "4. Noise (mean cued recall over all runs)",
          "  light:   " + "   ".join(f"{k} {v:.2f}" for k, v in ne["light"].items()),
          "  glasses: " + "   ".join(f"{k} {v:.2f}" for k, v in ne["glasses"].items()),
          "  cells:   " + "   ".join(f"{k[0]}/{k[1]} {v:.2f}" for k, v in sorted(ne["cells"].items()))]
    if "interaction" in ne:
        L.append(f"  interaction (glasses effect in bright - in dim): {ne['interaction']:+.2f}")
    d = decide(t)
    L += ["", "5. Decision rule"]
    L.append("  1. hard limits: " + ("all rows pass" if not d["hard_failed"] else "; ".join(
        f"row {r} out ({', '.join(w)})" for r, w in sorted(d["hard_failed"].items()))))
    L.append(f"  2. recall >= {REQUIRED_RECALL} in every condition and detection >= {REQUIRED_DETECTION}: "
             + (", ".join(f"row {r}" for r in d["passing"]) if d["passing"] else "no row passes"))
    best = d["chosen"] or d["fallback"]
    if best:
        kind = "chosen" if d["chosen"] else "no row meets step 2; most robust row within the hard limits"
        L.append(f"  3. {kind}: row {best['run']} (" + ", ".join(f"{names[f]} {best[f]}" for f in FACTORS)
                 + f"), S/N {best['sn']:.1f} dB, worst recall {best['worst']:.2f}, CPU {best['cpu_mean']:.0f}%")
        if d["over_soft_budget"]:
            L.append(f"  4. CPU over the soft budget ({CPU_SOFT_BUDGET:.0f}%): justify in the README")
        else:
            L.append(f"  4. CPU within the soft budget ({CPU_SOFT_BUDGET:.0f}%)")
    L += ["", "6. Predicted settings (additive model; levels that mostly missed their fps excluded)"]
    for title, cheap in (("best S/N", False), ("cheapest within noise", True)):
        p = predict(t, design, cheap=cheap)
        if not p["setting"]:
            L.append(f"  {title}: none ({p['reason']})")
            continue
        L.append(f"  {title + ':':<23}" + ", ".join(f"{names[f]} {p['setting'][f]}" for f in FACTORS)
                 + f": S/N {p['sn']:.1f} dB, CPU ~{p['cpu']:.0f}%"
                 + (f" (= L9 row {p['l9_run']})" if p["l9_run"] else " (not one of the 9 rows)"))
    excluded = [f"{names[f]} {lv}" for f in FACTORS for lv in level_order(design, f) if lv not in p["allowed"][f]]
    if excluded:
        L.append("  excluded: " + ", ".join(excluded))
    L.append("  significant factors (best level kept in 'cheapest'): "
             + (", ".join(names[f] for f in p.get("significant", [])) or "none"))
    L += ["", "7. Other responses (mean over all runs with that level)",
          f"  {'':<26}" + "  ".join(f"{title:>18}" for _, title, _ in OTHER)]
    means = {col: level_means(rows, design, col) for col, _, _ in OTHER}
    for f in FACTORS:
        for lv in level_order(design, f):
            L.append(f"  {names[f]:<11}{lv:<15}"
                     + "  ".join(f"{n(means[col][f][lv], nd):>18}" for col, _, nd in OTHER))
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m analytics.studies.pipeline.analysis")
    parser.add_argument("--responses", type=Path, default=RESPONSES,
                        help="responses.csv (python -m analytics.studies.pipeline.responses)")
    parser.add_argument("--score", choices=SCORES, default=SCORES[0],
                        help="recall column to analyse (default: the chance-corrected one)")
    args = parser.parse_args(argv)
    if not args.responses.exists():
        print(f"{args.responses} not found: run python -m analytics.studies.pipeline.responses first",
              file=sys.stderr)
        return 1
    print(report(read_responses(args.responses), load_design(), args.score))
    return 0


if __name__ == "__main__":
    sys.exit(main())
