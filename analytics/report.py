"""HTML report for one session: metrics + an SVG timeline (signal, labels, events).

    python -m analytics.report              # latest protocol run
    python -m analytics.report <session_id>

Writes analytics/reports/<date>_<session>_<protocol>.html (gitignored) and appends one row
to analytics/reports/history.csv (committed), so runs can be compared over time.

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

from analytics.metrics import PROJECT_ROOT, SessionData, load_session, score_presence

REPORTS_DIR = PROJECT_ROOT / "analytics" / "reports"
HISTORY_FIELDS = ["date", "git_commit", "profile", "config_hash", "session_id", "protocol", "detector",
                  "precision", "recall", "f1", "offset_median_s", "latency_median_s", "latency_p95_s",
                  "false_alarms_per_h", "fps_mean", "cpu_mean", "rss_max_mb", "temp_max_c"]
MAX_POINTS = 2000
LABEL_CLASS = {"present": "lab-present", "absent": "lab-absent"}


# --- SVG timeline ------------------------------------------------------------------------
def thin(points: list[tuple[float, float]], max_points: int = MAX_POINTS) -> list[tuple[float, float]]:
    """At most max_points: keep the MIN of each bucket, so short drops in confidence
    (the interesting part: the face was lost) stay visible after thinning."""
    if len(points) <= max_points:
        return points
    size = len(points) / max_points
    out = []
    for k in range(max_points):
        bucket = points[int(k * size):int((k + 1) * size)] or points[-1:]
        out.append(min(bucket, key=lambda p: p[1]))
    return out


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


def timeline_svg(data: SessionData, s: dict, width: int = 1000) -> str:
    t0 = data.session["started"]
    t1 = data.session["ended"] or max([t0 + 1] + [b for _, _, b in data.labels] + [p[0] for p in data.signal])
    left, right = 70, 15
    span = max(t1 - t0, 1e-6)
    x = lambda ts: left + (ts - t0) / span * (width - left - right)
    y_exp, y_lab, y_sig, y_det, y_axis = 28, 44, 92, 186, 214
    sig_h = 80
    out = [f'<svg viewBox="0 0 {width} 234" width="100%" role="img" '
           f'aria-label="Timeline: truth labels, face confidence and events" class="timeline">']
    # row titles
    for yy, text in [(y_exp + 4, "expected"), (y_lab + 12, "truth"), (y_sig + sig_h / 2, "face conf."),
                     (y_det + 4, "detected")]:
        out.append(f'<text x="{left - 8}" y="{yy:.0f}" class="row" text-anchor="end">{text}</text>')
    # truth labels
    for label, a, b in data.labels:
        out.append(f'<rect class="{LABEL_CLASS.get(label, "lab-other")}" x="{x(a):.1f}" y="{y_lab}" '
                   f'width="{max(x(b) - x(a), 0.5):.1f}" height="22"><title>{html.escape(label)} '
                   f'{_hms(a)}-{_hms(b)} ({b - a:.0f} s)</title></rect>')
    # signal: face confidence 0..1
    out.append(f'<rect class="sig-bg" x="{left}" y="{y_sig}" width="{width - left - right}" height="{sig_h}"/>')
    # Signals are only logged while a face is present, so a gap = no face: break the line
    # there instead of drawing a straight line across the absence.
    for seg in split_at_gaps(data.signal):
        pts = thin(seg, max(2, int(MAX_POINTS * len(seg) / max(len(data.signal), 1))))
        poly = " ".join(f"{x(t):.1f},{y_sig + sig_h - v * sig_h:.1f}" for t, v in pts)
        out.append(f'<polyline class="sig" points="{poly}"/>')
    for v in (0, 0.5, 1):
        out.append(f'<text x="{left - 8}" y="{y_sig + sig_h - v * sig_h + 3:.0f}" class="tick" '
                   f'text-anchor="end">{v:g}</text>')
    # expected events: matched / missed
    for m in s["matched"]:
        out.append(_marker(x(m["expected"]), y_exp, "ok", f"expected {m['event']} {_hms(m['expected'])}: "
                           f"detected {m['offset_s']:+.1f} s"))
    for m in s["missed"]:
        out.append(_marker(x(m["expected"]), y_exp, "bad", f"MISSED {m['event']} expected {_hms(m['expected'])}"))
    # detected events: matched / false alarms / snapshot
    for m in s["matched"]:
        out.append(_dot(x(m["detected"]), y_det, "ok", f"{m['event']} {_hms(m['detected'])} (matched)"))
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
        --present:#9bd3ae; --absent:#c7c7cc; --other:#f6d58e; --sig:#2f6fdf; --ok:#2e9e5b; --bad:#d93a3a; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#161618; --fg:#f2f2f4; --muted:#a1a1a6; --line:#3a3a3e; --card:#222226;
          --present:#2f6b45; --absent:#55555a; --other:#7a6532; --sig:#6ea1ff; --ok:#4cc27e; --bad:#ff6b6b; } }
body { margin:0; padding:24px 16px; background:var(--bg); color:var(--fg);
       font:14px/1.5 -apple-system, system-ui, sans-serif; }
main { max-width:1040px; margin:0 auto; }
h1 { font-size:20px; margin:0 0 4px; } .sub { color:var(--muted); margin:0 0 20px; }
.cards { display:flex; flex-wrap:wrap; gap:10px; margin-bottom:20px; }
.card { background:var(--card); border-radius:10px; padding:10px 14px; min-width:110px; }
.card b { display:block; font-size:20px; } .card span { color:var(--muted); font-size:12px; }
table { border-collapse:collapse; width:100%; margin:8px 0 20px; font-variant-numeric:tabular-nums; }
th, td { text-align:right; padding:5px 8px; border-bottom:1px solid var(--line); }
th:first-child, td:first-child { text-align:left; } th { color:var(--muted); font-weight:500; }
.wrap { overflow-x:auto; } h2 { font-size:15px; margin:24px 0 6px; }
.timeline text { fill:var(--muted); font-size:11px; } .timeline .row { font-size:11px; }
.lab-present { fill:var(--present); } .lab-absent { fill:var(--absent); } .lab-other { fill:var(--other); }
.sig-bg { fill:var(--card); } .sig { fill:none; stroke:var(--sig); stroke-width:1.2; }
.grid { stroke:var(--line); stroke-dasharray:2 3; }
.mk-ok { fill:var(--ok); } .mk-bad { fill:var(--bad); } .mk-snap { fill:none; stroke:var(--muted); stroke-width:2; }
.legend { color:var(--muted); font-size:12px; } .legend i { display:inline-block; width:10px; height:10px;
          border-radius:2px; margin:0 4px 0 12px; vertical-align:-1px; }
ul { margin:4px 0 0; padding-left:20px; }
"""


def render_html(data: SessionData, s: dict) -> str:
    sess, run, o, c = data.session, data.run, s["overall"], s["cost"]
    f = lambda v, nd=2, u="": "–" if v is None else f"{v:.{nd}f}{u}"
    title = f"Seeker report · session {sess['id']}"
    sub = (f"{html.escape(sess['topic'] or '')} · {datetime.fromtimestamp(sess['started']):%Y-%m-%d %H:%M} · "
           f"{'protocol ' + html.escape(run['protocol']) + ' (' + run['status'] + ')' if run else 'no protocol'}"
           f" · {s['labelled_s'] / 60:.1f} min labelled · grace {s['grace_s']:g} s")
    cards = "".join(f'<div class="card"><b>{v}</b><span>{k}</span></div>' for k, v in [
        ("F1", f(o["f1"])), ("precision", f(o["precision"])), ("recall", f(o["recall"])),
        ("latency median", f(o["latency_median_s"], 1, " s")), ("false alarms / h", f(o["false_alarms_per_h"], 1)),
        ("fps", f(c.get("fps_mean"), 1)), ("CPU", f(c.get("cpu_mean"), 0, " %")), ("RSS max", f(c.get("rss_max_mb"), 0, " MB"))])
    rows = "".join(
        f"<tr><td>{name}</td><td>{r['tp']}</td><td>{r['fp']}</td><td>{r['fn']}</td><td>{f(r['precision'])}</td>"
        f"<td>{f(r['recall'])}</td><td>{f(r['f1'])}</td><td>{f(r['offset_median_s'], 1, ' s')}</td>"
        f"<td>{f(r['latency_median_s'], 1, ' s')}</td><td>{f(r['latency_p95_s'], 1, ' s')}</td>"
        f"<td>{f(r['false_alarms_per_h'], 1)}</td></tr>"
        for name, r in [("all", o)] + list(s["per_event"].items()))
    issues = [f"missed <b>{m['event']}</b> expected at {_hms(m['expected'])}" for m in s["missed"]] + \
             [f"false alarm <b>{x['event']}</b> at {_hms(x['detected'])}" for x in s["false_positives"]]
    rules = ", ".join(f"{r['event']} ≥ {r['min_s']:g} s (±{r['tol_s']:g} s)" for r in s["rules"])
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{title}</title>
<style>{CSS}</style></head><body><main>
<h1>{title}</h1><p class="sub">{sub}</p>
<div class="cards">{cards}</div>
<h2>Timeline</h2>
<div class="wrap">{timeline_svg(data, s)}</div>
<p class="legend"><i style="background:var(--present)"></i>present <i style="background:var(--absent)"></i>absent
<i style="background:var(--ok)"></i>matched <i style="background:var(--bad)"></i>missed / false alarm
<i style="border:2px solid var(--muted);border-radius:50%"></i>session-start snapshot (not scored) · hover for times</p>
<h2>Presence events</h2>
<div class="wrap"><table><tr><th></th><th>TP</th><th>FP</th><th>FN</th><th>precision</th><th>recall</th><th>F1</th>
<th>offset med</th><th>latency med</th><th>latency p95</th><th>false alarms / h</th></tr>{rows}</table></div>
{"<ul>" + "".join(f"<li>{i}</li>" for i in issues) + "</ul>" if issues else "<p>No misses, no false alarms.</p>"}
<h2>Cost</h2>
<p>fps {f(c.get('fps_mean'), 1)} (min {f(c.get('fps_min'), 1)}) · CPU {f(c.get('cpu_mean'), 1)} % of one core
(p95 {f(c.get('cpu_p95'), 1)}) · RSS {f(c.get('rss_start_mb'), 1)} → max {f(c.get('rss_max_mb'), 1)} MB
(growth {f(c.get('rss_growth_mb'), 1)}) · temperature max {f(c.get('temp_max_c'), 1)} °C · dropped camera frames {c.get('dropped', '–')}</p>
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
    return {"date": datetime.fromtimestamp(data.session["started"]).strftime("%Y-%m-%d %H:%M"),
            "git_commit": git_commit(), "profile": "-", "config_hash": config_hash(),
            "session_id": data.session["id"], "protocol": data.run["protocol"] if data.run else "-",
            "detector": s["detector"], "precision": r(o["precision"]), "recall": r(o["recall"]), "f1": r(o["f1"]),
            "offset_median_s": r(o["offset_median_s"], 2), "latency_median_s": r(o["latency_median_s"], 2),
            "latency_p95_s": r(o["latency_p95_s"], 2), "false_alarms_per_h": r(o["false_alarms_per_h"], 2),
            "fps_mean": r(c.get("fps_mean"), 1), "cpu_mean": r(c.get("cpu_mean"), 1),
            "rss_max_mb": r(c.get("rss_max_mb"), 1), "temp_max_c": r(c.get("temp_max_c"), 1)}


def append_history(row: dict, path: Path) -> None:
    new = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=HISTORY_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def write_report(data: SessionData, s: dict, reports_dir: Path = REPORTS_DIR) -> Path:
    reports_dir.mkdir(parents=True, exist_ok=True)
    proto = data.run["protocol"] if data.run else "session"
    out = reports_dir / (f"{datetime.fromtimestamp(data.session['started']):%Y-%m-%d}_"
                         f"{data.session['id']}_{proto}.html")
    out.write_text(render_html(data, s))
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
                                     description="HTML report + history.csv row for one session.")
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
    if not data.labels:
        print(f"session {sid} has no labels to score against", file=sys.stderr)
        return 1
    s = score_presence(data, cfg)
    path = write_report(data, s)
    o = s["overall"]
    print(f"Report: {path.relative_to(PROJECT_ROOT)}")
    print(f"Presence: F1 {o['f1']:.2f} (precision {o['precision']:.2f}, recall {o['recall']:.2f}); "
          f"row appended to analytics/reports/history.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
