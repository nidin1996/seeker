"""HTML report for one session: metrics + an SVG timeline (signals, labels, events).

    python -m analytics.report              # latest protocol run
    python -m analytics.report <session_id>

Scores every detector the session has labels for (presence, look_away, blink). Writes
analytics/reports/<date>_<session>_<protocol>.html (gitignored) and appends one row per
scored detector to analytics/reports/history.csv (committed), so runs can be compared.

The SVG is built as a string in memory and embedded in the HTML: no image files, no
camera images, no external scripts. The page works offline.
"""

import argparse
import csv
import hashlib
import html
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from analytics.metrics import PROJECT_ROOT, SessionData, load_session, score_all

REPORTS_DIR = PROJECT_ROOT / "analytics" / "reports"
HISTORY_FIELDS = ["date", "git_commit", "profile", "config_hash", "session_id", "protocol", "detector",
                  "precision", "recall", "f1", "offset_median_s", "latency_median_s", "latency_p95_s",
                  "false_alarms_per_h", "fps_mean", "cpu_mean", "rss_max_mb", "temp_max_c",
                  "jitter_yaw_deg", "jitter_pitch_deg", "jitter_roll_deg", "duration_error_median_s",
                  "rate_error_per_min"]
MAX_POINTS = 2000
LABEL_CLASS = {"present": "lab-present", "absent": "lab-absent", "look_away": "lab-away", "still": "lab-still"}


# --- SVG timeline ------------------------------------------------------------------------
def thin(points: list[tuple[float, float]], max_points: int = MAX_POINTS, pick=None) -> list[tuple[float, float]]:
    """At most max_points: keep one sample per bucket. Default: the MIN (short drops in face
    confidence stay visible); for angles pass pick=max-|value| so peaks stay visible."""
    if len(points) <= max_points:
        return points
    pick = pick or (lambda b: min(b, key=lambda p: p[1]))
    size = len(points) / max_points
    return [pick(points[int(k * size):int((k + 1) * size)] or points[-1:]) for k in range(max_points)]


def split_at_gaps(points: list[tuple[float, float]], gap_s: float = 1.0) -> list[list]:
    """Split a time series where consecutive samples are more than gap_s apart."""
    segs, cur, last = [], [], None
    for t, v in points:
        if last is not None and t - last > gap_s:
            segs.append(cur)
            cur = []
        cur.append((t, v))
        last = t
    return segs + [cur] if cur else segs


def _lines(series, x, y_of, cls, total, pick=None) -> list[str]:
    out = []
    for seg in split_at_gaps(series):
        pts = thin(seg, max(2, int(MAX_POINTS * len(seg) / max(total, 1))), pick)
        out.append(f'<polyline class="{cls}" points="' +
                   " ".join(f"{x(t):.1f},{y_of(v):.1f}" for t, v in pts) + '"/>')
    return out


def timeline_svg(data: SessionData, scores, width: int = 1000, screen: dict | None = None) -> str:
    scores = [scores] if isinstance(scores, dict) else scores
    angles = data.angles or {}
    has_angles = bool(angles.get("yaw"))
    has_ear = bool(data.ear)
    t0 = data.session["started"]
    t1 = data.session["ended"] or max([t0 + 1] + [b for _, _, b in data.labels] + [p[0] for p in data.signal])
    left, right = 70, 15
    span = max(t1 - t0, 1e-6)
    x = lambda ts: left + (ts - t0) / span * (width - left - right)
    y_exp, y_lab, y_sig, sig_h = 28, 44, 92, 80
    y_ang, ang_h = (y_sig + sig_h + 22, 110) if has_angles else (None, 0)
    y_ear, ear_h = ((y_ang + ang_h if has_angles else y_sig + sig_h) + 22, 90) if has_ear else (None, 0)
    y_det = y_sig + sig_h + 14 + (ang_h + 22 if has_angles else 0) + (ear_h + 22 if has_ear else 0)
    y_axis = y_det + 28
    out = [f'<svg viewBox="0 0 {width} {y_axis + 20}" width="100%" role="img" '
           f'aria-label="Timeline: truth labels, signals and events" class="timeline">']
    rows = [(y_exp + 4, "expected"), (y_lab + 12, "truth"), (y_sig + sig_h / 2, "face conf."), (y_det + 4, "detected")]
    if has_angles:
        rows.append((y_ang + ang_h / 2, "head °"))
    if has_ear:
        rows.append((y_ear + ear_h / 2, "EAR"))
    for yy, text in rows:
        out.append(f'<text x="{left - 8}" y="{yy:.0f}" class="row" text-anchor="end">{text}</text>')
    # truth labels
    for label, a, b in data.labels:
        out.append(f'<rect class="{LABEL_CLASS.get(label, "lab-other")}" x="{x(a):.1f}" y="{y_lab}" '
                   f'width="{max(x(b) - x(a), 0.5):.1f}" height="22"><title>{html.escape(label)} '
                   f'{_hms(a)}-{_hms(b)} ({b - a:.0f} s)</title></rect>')
    # instant labels (blink protocol beeps): thin ticks on the truth row
    for label, ts in data.instants or []:
        out.append(f'<line class="beep" x1="{x(ts):.1f}" x2="{x(ts):.1f}" y1="{y_lab - 2}" y2="{y_lab + 24}">'
                   f'<title>{html.escape(label)} beep {_hms(ts)}</title></line>')
    # face confidence 0..1 (gaps = no face)
    out.append(f'<rect class="sig-bg" x="{left}" y="{y_sig}" width="{width - left - right}" height="{sig_h}"/>')
    out += _lines(data.signal, x, lambda v: y_sig + sig_h - v * sig_h, "sig", len(data.signal))
    for v in (0, 0.5, 1):
        out.append(f'<text x="{left - 8}" y="{y_sig + sig_h - v * sig_h + 3:.0f}" class="tick" '
                   f'text-anchor="end">{v:g}</text>')
    # head angles: smoothed yaw and pitch, -90..+90 degrees, screen range shaded
    if has_angles:
        y_of = lambda deg: y_ang + ang_h / 2 - max(-90, min(90, deg)) / 90 * ang_h / 2
        out.append(f'<rect class="sig-bg" x="{left}" y="{y_ang}" width="{width - left - right}" height="{ang_h}"/>')
        if screen:
            for name, cls in (("yaw", "scr-yaw"), ("pitch", "scr-pitch")):
                lo, hi = screen[name]
                out.append(f'<rect class="{cls}" x="{left}" y="{y_of(hi):.1f}" width="{width - left - right}" '
                           f'height="{y_of(lo) - y_of(hi):.1f}"><title>screen {name} range {lo}..{hi}°</title></rect>')
        peak = lambda b: max(b, key=lambda p: abs(p[1]))
        n = len(angles.get("yaw", []))
        out += _lines(angles.get("yaw", []), x, y_of, "ang-yaw", n, peak)
        out += _lines(angles.get("pitch", []), x, y_of, "ang-pitch", n, peak)
        if angles.get("yaw_full") and angles.get("yaw_baseline"):     # method 'both': full's yaw dashed
            out += _lines(angles["yaw_full"], x, y_of, "ang-yaw-full", len(angles["yaw_full"]), peak)
        for v in (-90, 0, 90):
            out.append(f'<text x="{left - 8}" y="{y_of(v) + 3:.0f}" class="tick" text-anchor="end">{v:+d}</text>')
    # EAR (mean of both eyes) 0..0.4; thinning keeps each bucket's minimum so blinks stay visible
    if has_ear:
        y_of = lambda v: y_ear + ear_h - max(0.0, min(0.4, v)) / 0.4 * ear_h
        out.append(f'<rect class="sig-bg" x="{left}" y="{y_ear}" width="{width - left - right}" height="{ear_h}"/>')
        out += _lines(data.ear, x, y_of, "ear", len(data.ear), lambda b: min(b, key=lambda p: p[1]))
        for v in (0, 0.2, 0.4):
            out.append(f'<text x="{left - 8}" y="{y_of(v) + 3:.0f}" class="tick" text-anchor="end">{v:g}</text>')
    # expected events: matched / missed; detected: matched / false alarms / snapshot
    for s in [s for s in scores if not s.get("replayed")]:   # replayed comparisons: table only
        for m in s["matched"]:
            out.append(_marker(x(m["expected"]), y_exp, "ok", f"expected {m['event']} {_hms(m['expected'])}: "
                               f"detected {m['offset_s']:+.1f} s"))
            dur = f", {m['duration_s']:.1f} s" if m.get("duration_s") is not None else ""
            out.append(_dot(x(m["detected"]), y_det, "ok", f"{m['event']} {_hms(m['detected'])} (matched{dur})"))
        for m in s["missed"]:
            out.append(_marker(x(m["expected"]), y_exp, "bad", f"MISSED {m['event']} expected {_hms(m['expected'])}"))
        for f in s["false_positives"]:
            out.append(_dot(x(f["detected"]), y_det, "bad", f"FALSE ALARM {f['event']} {_hms(f['detected'])}"))
    for ts, ev in data.snapshot:
        out.append(_dot(x(ts), y_det, "snap", f"{ev} {_hms(ts)} (session-start snapshot, not scored)"))
    # time axis: about 8 ticks on round seconds
    step = next((st for st in (5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600) if span / st <= 8), 7200)
    tick = t0 - (t0 % step) + step
    while tick < t1:
        out.append(f'<line class="grid" x1="{x(tick):.1f}" x2="{x(tick):.1f}" y1="{y_exp - 10}" y2="{y_axis - 8}"/>'
                   f'<text x="{x(tick):.1f}" y="{y_axis + 6}" class="tick" text-anchor="middle">{_hms(tick)}</text>')
        tick += step
    out.append("</svg>")
    return "\n".join(out)


def _hms(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%H:%M:%S")


def _marker(x: float, y: float, cls: str, title: str) -> str:
    return (f'<path class="mk-{cls}" d="M{x - 6:.1f},{y - 8} L{x + 6:.1f},{y - 8} L{x:.1f},{y + 2} Z">'
            f'<title>{html.escape(title)}</title></path>')


def _dot(x: float, y: float, cls: str, title: str) -> str:
    return f'<circle class="mk-{cls}" cx="{x:.1f}" cy="{y}" r="6"><title>{html.escape(title)}</title></circle>'


# --- HTML --------------------------------------------------------------------------------
CSS = """
:root { --bg:#fff; --fg:#1d1d1f; --muted:#6e6e73; --line:#d2d2d7; --card:#f5f5f7;
        --present:#9bd3ae; --absent:#c7c7cc; --away:#f2b6a0; --still:#a9c8f5; --other:#f6d58e;
        --sig:#2f6fdf; --yaw:#c2410c; --pitch:#7c3aed; --ok:#2e9e5b; --bad:#d93a3a; --ear:#0e7490; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#161618; --fg:#f2f2f4; --muted:#a1a1a6; --line:#3a3a3e; --card:#222226;
          --present:#2f6b45; --absent:#55555a; --away:#8a4a35; --still:#34507a; --other:#7a6532;
          --sig:#6ea1ff; --yaw:#fb923c; --pitch:#b794f6; --ok:#4cc27e; --bad:#ff6b6b; --ear:#22d3ee; } }
body { margin:0; padding:24px 16px; background:var(--bg); color:var(--fg);
       font:14px/1.5 -apple-system, system-ui, sans-serif; }
main { max-width:1040px; margin:0 auto; }
h1 { font-size:20px; margin:0 0 4px; } .sub { color:var(--muted); margin:0 0 20px; }
.cards { display:flex; flex-wrap:wrap; gap:10px; margin-bottom:20px; }
.card { background:var(--card); border-radius:10px; padding:10px 14px; min-width:110px; }
.card b { display:block; font-size:20px; } .card span { color:var(--muted); font-size:12px; }
table { border-collapse:collapse; width:100%; margin:8px 0 12px; font-variant-numeric:tabular-nums; }
th, td { text-align:right; padding:5px 8px; border-bottom:1px solid var(--line); }
th:first-child, td:first-child { text-align:left; } th { color:var(--muted); font-weight:500; }
.wrap { overflow-x:auto; } h2 { font-size:15px; margin:24px 0 6px; }
.timeline text { fill:var(--muted); font-size:11px; } .timeline .row { font-size:11px; }
.lab-present { fill:var(--present); } .lab-absent { fill:var(--absent); } .lab-away { fill:var(--away); }
.lab-still { fill:var(--still); } .lab-other { fill:var(--other); }
.sig-bg { fill:var(--card); } .sig { fill:none; stroke:var(--sig); stroke-width:1.2; }
.ang-yaw { fill:none; stroke:var(--yaw); stroke-width:1.2; } .ang-pitch { fill:none; stroke:var(--pitch); stroke-width:1.2; }
.ear { fill:none; stroke:var(--ear); stroke-width:1; } .beep { stroke:var(--fg, #444); stroke-width:1; opacity:.6; }
.ang-yaw-full { fill:none; stroke:var(--yaw); stroke-width:1.2; stroke-dasharray:4 3; }
.scr-yaw { fill:var(--yaw); opacity:.12; } .scr-pitch { fill:var(--pitch); opacity:.12; }
.grid { stroke:var(--line); stroke-dasharray:2 3; }
.mk-ok { fill:var(--ok); } .mk-bad { fill:var(--bad); } .mk-snap { fill:none; stroke:var(--muted); stroke-width:2; }
.legend { color:var(--muted); font-size:12px; } .legend i { display:inline-block; width:10px; height:10px;
          border-radius:2px; margin:0 4px 0 12px; vertical-align:-1px; }
ul { margin:4px 0 0; padding-left:20px; }
"""


def _f(v, nd=2, u=""):
    return "–" if v is None else f"{v:.{nd}f}{u}"


def _detector_section(s: dict) -> str:
    o = s["overall"]
    rows = "".join(
        f"<tr><td>{name}</td><td>{r['tp']}</td><td>{r['fp']}</td><td>{r['fn']}</td><td>{_f(r['precision'])}</td>"
        f"<td>{_f(r['recall'])}</td><td>{_f(r['f1'])}</td><td>{_f(r['offset_median_s'], 1, ' s')}</td>"
        f"<td>{_f(r['latency_median_s'], 1, ' s')}</td><td>{_f(r['latency_p95_s'], 1, ' s')}</td>"
        f"<td>{_f(r['false_alarms_per_h'], 1)}</td></tr>"
        for name, r in ([("all", o)] if len(s["per_event"]) > 1 else []) + list(s["per_event"].items()))
    issues = [f"missed <b>{m['event']}</b> expected at {_hms(m['expected'])}" for m in s["missed"]] + \
             [f"false alarm <b>{x['event']}</b> at {_hms(x['detected'])}" for x in s["false_positives"]]
    part = (f"<h2>{s['detector']} events</h2>"
            f"<div class='wrap'><table><tr><th></th><th>TP</th><th>FP</th><th>FN</th><th>precision</th>"
            f"<th>recall</th><th>F1</th><th>offset med</th><th>latency med</th><th>latency p95</th>"
            f"<th>false alarms / h</th></tr>{rows}</table></div>"
            + ("<ul>" + "".join(f"<li>{i}</li>" for i in issues) + "</ul>" if issues
               else "<p>No misses, no false alarms.</p>"))
    if s["detector"] == "blink" and s.get("window"):
        part += (f"<p>Blink rate in the beep step: true {_f(s['true_rate_per_min'], 1)}/min, detected "
                 f"{_f(s['detected_rate_per_min'], 1)}/min, <b>error {_f(s['rate_error_per_min'], 1)}/min</b> "
                 f"(target ≤ 2). Blink duration median {_f(s['duration_ms_median'], 0, ' ms')}, "
                 f"p95 {_f(s['duration_ms_p95'], 0, ' ms')}. A blink matches its beep from −0.3 s to "
                 f"+{s['grace_s'] + 0.3:g} s (reaction time); blinks between beeps count as false alarms.</p>")
    if "jitter_deg" in s:
        durs = "".join(f"<tr><td>{_hms(m['expected'])}</td><td>{_f(m.get('label_duration_s'), 1, ' s')}</td>"
                       f"<td>{_f(m.get('duration_s'), 1, ' s')}</td></tr>" for m in s["matched"])
        if durs:
            part += ("<p>Stored durations (median error "
                     f"{_f(s['duration_error_median_s'], 1, ' s')}):</p><div class='wrap'><table>"
                     f"<tr><th>look_away at</th><th>label</th><th>stored</th></tr>{durs}</table></div>")
        j = s["jitter_deg"]
        part += (f"<h2>Head-pose jitter while still</h2><p class='legend'>Standard deviation in degrees over the "
                 f"{s['still_s']:.0f} s labelled <i>still</i> (first {s['grace_s'] + 1:g} s skipped). "
                 f"Target ≤ 2° (smoothed).</p><div class='wrap'><table><tr><th></th><th>raw</th><th>smoothed</th></tr>"
                 + "".join(f"<tr><td>{a}</td><td>{_f(j.get(a + '_raw'))}°</td><td>{_f(j.get(a))}°</td></tr>"
                           for a in ("yaw", "pitch", "roll")) + "</table></div>")
    return part


def _comparison_section(scores: list[dict]) -> str:
    cmp = [s for s in scores if s.get("replayed")]
    if not cmp:
        return ""
    rows = ""
    for s in cmp:
        o, j = s["overall"], s["jitter_deg"]
        lbf = (f"{_f(s.get('lbf_ms_median'), 1, ' ms')} per call, {_f(s.get('lbf_ms_per_face_frame'), 1, ' ms')} per face frame"
               if s["method"] == "full" else "–")
        rows += (f"<tr><td>{s['method']}</td><td>{_f(o['f1'])}</td><td>{_f(o['precision'])}</td><td>{_f(o['recall'])}</td>"
                 f"<td>{_f(o['latency_median_s'], 1, ' s')}</td><td>{_f(s['duration_error_median_s'], 1, ' s')}</td>"
                 f"<td>{_f(j.get('yaw'))}° / {_f(j.get('pitch'))}° / {_f(j.get('roll'))}°</td>"
                 f"<td>{_f(j.get('yaw_raw'))}° / {_f(j.get('pitch_raw'))}° / {_f(j.get('roll_raw'))}°</td>"
                 f"<td>yaw {s['screen']['yaw']}, pitch {s['screen']['pitch']}</td><td>{lbf}</td></tr>")
    return ("<h2>Head pose: baseline vs full (same recording)</h2><p class='legend'>Each method's own angles, "
            "replayed through the look_away rule with its own calibrated screen range. Jitter = std while still "
            "(yaw / pitch / roll). Memory: full +74 MB, CPU +6.7% of one core (models/README.md).</p>"
            "<div class='wrap'><table><tr><th>method</th><th>F1</th><th>precision</th><th>recall</th>"
            "<th>latency med</th><th>duration error med</th><th>jitter smoothed</th><th>jitter raw</th>"
            f"<th>screen range</th><th>landmark time</th></tr>{rows}</table></div>")


def render_html(data: SessionData, scores, screen: dict | None = None) -> str:
    scores = [scores] if isinstance(scores, dict) else scores
    sess, run = data.session, data.run
    c = scores[0]["cost"] if scores else {}
    title = f"Seeker report · session {sess['id']}"
    sub = (f"{html.escape(sess['topic'] or '')} · {datetime.fromtimestamp(sess['started']):%Y-%m-%d %H:%M} · "
           f"{'protocol ' + html.escape(run['protocol']) + ' (' + run['status'] + ')' if run else 'no protocol'}"
           f" · {scores[0]['labelled_s'] / 60:.1f} min labelled · grace {scores[0]['grace_s']:g} s" if scores else "")
    cards = [(f"{s['detector']} F1", _f(s["overall"]["f1"])) for s in scores]
    cards += [(f"{s['detector']} latency", _f(s["overall"]["latency_median_s"], 1, " s"))
              for s in scores if not s.get("replayed")]
    for s in scores:
        if "jitter_deg" in s:
            name = f"jitter yaw {s['method']}" if s.get("replayed") else "jitter yaw (smoothed)"
            cards.append((name, _f(s["jitter_deg"].get("yaw"), 1, "°")))
    cards += [("fps", _f(c.get("fps_mean"), 1)), ("CPU", _f(c.get("cpu_mean"), 0, " %")),
              ("RSS max", _f(c.get("rss_max_mb"), 0, " MB"))]
    rules = "; ".join(f"{r['event']} ≥ {r['min_s']:g} s (±{r['tol_s']:g} s)" for s in scores for r in s["rules"])
    legend_ear = ('<i style="background:var(--ear)"></i>EAR (mean of both eyes) '
                  '<i style="background:var(--muted)"></i>beep') if data.ear else ""
    legend_ang = ('<i style="background:var(--yaw)"></i>yaw <i style="background:var(--pitch)"></i>pitch '
                  '(shaded = calibrated screen range; dashed = full method\'s yaw)') if (data.angles or {}).get("yaw") else ""
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{title}</title>
<style>{CSS}</style></head><body><main>
<h1>{title}</h1><p class="sub">{sub}</p>
<div class="cards">{"".join(f'<div class="card"><b>{v}</b><span>{k}</span></div>' for k, v in cards)}</div>
<h2>Timeline</h2>
<div class="wrap">{timeline_svg(data, scores, screen=screen)}</div>
<p class="legend"><i style="background:var(--present)"></i>present <i style="background:var(--absent)"></i>absent
<i style="background:var(--away)"></i>look_away <i style="background:var(--still)"></i>still
<i style="background:var(--ok)"></i>matched <i style="background:var(--bad)"></i>missed / false alarm
<i style="border:2px solid var(--muted);border-radius:50%"></i>snapshot (not scored) {legend_ang} {legend_ear} · hover for times</p>
{"".join(_detector_section(s) for s in scores if not s.get("replayed"))}
{_comparison_section(scores)}
<h2>Cost</h2>
<p>fps {_f(c.get('fps_mean'), 1)} (min {_f(c.get('fps_min'), 1)}) · CPU {_f(c.get('cpu_mean'), 1)} % of one core
(p95 {_f(c.get('cpu_p95'), 1)}) · RSS {_f(c.get('rss_start_mb'), 1)} → max {_f(c.get('rss_max_mb'), 1)} MB
(growth {_f(c.get('rss_growth_mb'), 1)}) · temperature max {_f(c.get('temp_max_c'), 1)} °C · dropped camera frames {c.get('dropped', '–')}</p>
<h2>How this is scored</h2>
<p class="legend">Rules: {rules}. An event is expected where the debounced truth changes. A detected event matches
if it lies between expected − tolerance and expected + grace + tolerance. Offset = detected − expected; latency =
offset + the rule's wait (when the event actually exists). The session-start snapshot is a state report and isn't
scored.</p>
</main></body></html>
"""


# --- history.csv -------------------------------------------------------------------------
def git_commit() -> str:
    try:
        c = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT,
                           capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "tracker", "analytics", "config.yaml"],
                               cwd=PROJECT_ROOT).returncode != 0
        return c + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "-"


def config_hash(path: Path = PROJECT_ROOT / "config.yaml") -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:8] if path.exists() else "-"


def history_row(data: SessionData, s: dict) -> dict:
    o, c = s["overall"], s["cost"]
    r = lambda v, nd=3: "" if v is None else round(v, nd)
    j = s.get("jitter_deg", {})
    return {"date": datetime.fromtimestamp(data.session["started"]).strftime("%Y-%m-%d %H:%M"),
            "git_commit": git_commit(), "profile": "-", "config_hash": config_hash(),
            "session_id": data.session["id"], "protocol": data.run["protocol"] if data.run else "-",
            "detector": s["detector"], "precision": r(o["precision"]), "recall": r(o["recall"]), "f1": r(o["f1"]),
            "offset_median_s": r(o["offset_median_s"], 2), "latency_median_s": r(o["latency_median_s"], 2),
            "latency_p95_s": r(o["latency_p95_s"], 2), "false_alarms_per_h": r(o["false_alarms_per_h"], 2),
            "fps_mean": r(c.get("fps_mean"), 1), "cpu_mean": r(c.get("cpu_mean"), 1),
            "rss_max_mb": r(c.get("rss_max_mb"), 1), "temp_max_c": r(c.get("temp_max_c"), 1),
            "jitter_yaw_deg": r(j.get("yaw"), 2), "jitter_pitch_deg": r(j.get("pitch"), 2),
            "jitter_roll_deg": r(j.get("roll"), 2),
            "duration_error_median_s": r(s.get("duration_error_median_s"), 2),
            "rate_error_per_min": r(s.get("rate_error_per_min"), 2)}


def append_history(row: dict, path: Path) -> None:
    """Append one row. If the file has an older header (fewer columns), rewrite it once with
    the current header; old rows get empty values in the new columns."""
    existing = []
    if path.exists() and path.stat().st_size > 0:
        with open(path, newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames != HISTORY_FIELDS:
                existing = list(reader)
    if existing or not path.exists() or path.stat().st_size == 0:
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=HISTORY_FIELDS, restval="", extrasaction="ignore")
            w.writeheader()
            w.writerows(existing)
    with open(path, "a", newline="") as fh:
        csv.DictWriter(fh, fieldnames=HISTORY_FIELDS, restval="").writerow(row)


def write_report(data: SessionData, scores, reports_dir: Path = REPORTS_DIR, screen: dict | None = None) -> Path:
    scores = [scores] if isinstance(scores, dict) else scores
    reports_dir.mkdir(parents=True, exist_ok=True)
    proto = data.run["protocol"] if data.run else "session"
    out = reports_dir / (f"{datetime.fromtimestamp(data.session['started']):%Y-%m-%d}_"
                         f"{data.session['id']}_{proto}.html")
    out.write_text(render_html(data, scores, screen))
    for s in scores:
        append_history(history_row(data, s), reports_dir / "history.csv")
    return out


def latest_protocol_session(db) -> int | None:
    import sqlite3
    from contextlib import closing
    with closing(sqlite3.connect(db)) as c:
        has = c.execute("SELECT 1 FROM sqlite_master WHERE name='protocol_runs'").fetchone()
        row = c.execute("SELECT session_id FROM protocol_runs ORDER BY id DESC LIMIT 1").fetchone() if has else None
    return row[0] if row else None


def main(argv=None) -> int:
    from tracker.pipeline import load_config
    parser = argparse.ArgumentParser(prog="python -m analytics.report",
                                     description="HTML report + history.csv rows for one session.")
    parser.add_argument("session_id", type=int, nargs="?", help="default: the latest protocol run")
    args = parser.parse_args(argv)
    cfg = load_config()
    db = PROJECT_ROOT / cfg.get("store", {}).get("path", "data/seeker.db")
    sid = args.session_id or latest_protocol_session(db)
    if sid is None:
        print("No protocol runs yet: python -m analytics.protocol presence", file=sys.stderr)
        return 1
    try:
        data = load_session(db, sid)
    except LookupError as e:
        print(e, file=sys.stderr)
        return 1
    scores = score_all(data, cfg) if data.labels or data.instants else []
    if not scores:
        print(f"session {sid} has no labels to score against", file=sys.stderr)
        return 1
    screen = cfg.get("detectors", {}).get("headpose", {}).get("screen")
    path = write_report(data, scores, screen=screen)
    print(f"Report: {path.relative_to(PROJECT_ROOT)}")
    for s in scores:
        o = s["overall"]
        line = (f"{s['detector']}: F1 {_f(o['f1'])} (precision {_f(o['precision'])}, recall {_f(o['recall'])})")
        if "jitter_deg" in s:
            line += f"; jitter while still (smoothed) yaw {_f(s['jitter_deg'].get('yaw'))}°"
        if s["detector"] == "blink":
            line += f"; blink-rate error {_f(s['rate_error_per_min'], 1)}/min"
        print(line)
    print(f"{len(scores)} row(s) appended to analytics/reports/history.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
