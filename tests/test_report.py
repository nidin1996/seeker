"""Tests for analytics/report.py: SVG timeline, HTML file and history.csv, in a temp folder."""

import csv
import re

from analytics.metrics import SessionData, score_presence
from analytics.report import HISTORY_FIELDS, render_html, thin, timeline_svg, write_report


def data(n_signal=300):
    labels = [("present", 1000, 1060), ("absent", 1060, 1090), ("present", 1090, 1120)]
    signal = [(1000 + i * 0.1, 0.9) for i in range(n_signal)]
    return SessionData(session={"id": 7, "started": 990.0, "ended": 1130.0, "topic": "protocol: presence"},
                       run={"grace_s": 3.0, "protocol": "presence", "status": "completed"},
                       labels=labels, detected=[(1064.0, "absent"), (1150.0, "absent")],
                       snapshot=[(990.0, "present")], signal=signal,
                       health=[{"fps_face": 10.0, "cpu_pct": 44.0, "rss_mb": 110.0, "temp_c": 46.0, "dropped": 66}])


def test_thin_keeps_minimum_of_each_bucket():
    pts = [(i, 1.0) for i in range(10_000)]
    pts[5_003] = (5_003, 0.0)                       # one short drop
    out = thin(pts, 100)
    assert len(out) == 100 and min(v for _, v in out) == 0.0
    assert thin(pts[:50], 100) == pts[:50]


def test_svg_has_labels_signal_and_markers():
    d = data()
    s = score_presence(d)
    svg = timeline_svg(d, s)
    assert svg.count('<rect class="lab-') == 3
    assert svg.count("<polyline") == 1          # no gaps in this signal
    # matched: absent (1 expected + 1 detected); missed: present (expected at 1090, never detected);
    # false alarms: none inside the labelled window (1150 is outside); snapshot: 1
    assert svg.count('class="mk-ok"') == 2
    assert svg.count('class="mk-bad"') == 1
    assert svg.count('class="mk-snap"') == 1
    assert "MISSED present" in svg


def test_svg_signal_is_thinned():
    svg = timeline_svg(data(n_signal=1200), score_presence(data(n_signal=1200)))
    pts = re.search(r'points="([^"]+)"', svg).group(1).split()
    assert len(pts) == 1200                          # under the cap: unchanged
    big = data(n_signal=5000)
    pts = re.search(r'points="([^"]+)"', timeline_svg(big, score_presence(big))).group(1).split()
    assert len(pts) == 2000


def test_html_is_self_contained():
    page = render_html(data(), score_presence(data()))
    assert page.startswith("<!doctype html>") and "<svg" in page
    assert "<script" not in page and "http" not in page.replace("http-equiv", "")
    assert "prefers-color-scheme: dark" in page


def test_write_report_and_history(tmp_path):
    d = data()
    p1 = write_report(d, score_presence(d), tmp_path)
    p2 = write_report(d, score_presence(d), tmp_path)
    assert p1.name == "1970-01-01_7_presence.html" and p1.exists() and p1 == p2
    rows = list(csv.DictReader(open(tmp_path / "history.csv")))
    assert len(rows) == 2                            # header written once, one row per report
    assert list(rows[0]) == HISTORY_FIELDS
    assert rows[0]["session_id"] == "7" and rows[0]["recall"] == "0.5"
    assert rows[0]["profile"] == "-" and len(rows[0]["config_hash"]) == 8


def test_signal_line_breaks_where_no_face_was_logged():
    from analytics.report import split_at_gaps
    pts = [(t / 10, 0.9) for t in range(0, 100)] + [(t / 10, 0.8) for t in range(300, 350)]
    segs = split_at_gaps(pts)
    assert [len(s) for s in segs] == [100, 50]          # 20 s without rows = one gap
    d = data()
    d.signal = pts
    assert timeline_svg(d, score_presence(d)).count("<polyline") == 2
    assert split_at_gaps([]) == []


def test_angle_lane_with_screen_range_and_look_away_section(tmp_path):
    from analytics.metrics import score_look_away
    d = data()
    d.labels = [("present", 1000, 1020), ("look_away", 1020, 1030), ("still", 1030, 1060)]
    d.angles = {"yaw": [(1000 + i / 10, 40.0 if 1020 <= 1000 + i / 10 < 1030 else 0.0) for i in range(600)],
                "pitch": [(1000 + i / 10, 5.0) for i in range(600)]}
    d.detected = [(1021.0, "look_away")]
    d.event_values = {(1021.0, "look_away"): 9.0}
    s = score_look_away(d)
    screen = {"yaw": [-20, 10], "pitch": [0, 20]}
    svg = timeline_svg(d, [s], screen=screen)
    assert svg.count('class="ang-yaw"') == 1 and svg.count('class="ang-pitch"') == 1
    assert svg.count('class="scr-yaw"') == 1 and svg.count('class="scr-pitch"') == 1
    page = render_html(d, [s], screen)
    assert "Head-pose jitter while still" in page and "look_away events" in page


def test_history_header_is_migrated_once(tmp_path):
    old = tmp_path / "history.csv"
    old_fields = HISTORY_FIELDS[:18]                                       # the header before 1c
    old.write_text(",".join(old_fields) + "\n" + ",".join(["x"] * 18) + "\n")
    d = data()
    write_report(d, score_presence(d), tmp_path)
    rows = list(csv.DictReader(open(old)))
    assert list(rows[0]) == HISTORY_FIELDS and len(rows) == 2
    assert rows[0]["date"] == "x" and rows[0]["jitter_yaw_deg"] == ""     # old row kept, new column empty
    write_report(d, score_presence(d), tmp_path)
    assert open(old).read().count("date,git_commit") == 1


def test_comparison_section_for_replayed_scores():
    from analytics.report import _comparison_section
    base = {"replayed": True, "method": "baseline", "screen": {"yaw": [-20, 10], "pitch": [0, 20]},
            "overall": {"f1": 1.0, "precision": 1.0, "recall": 1.0, "latency_median_s": 7.0},
            "duration_error_median_s": 1.0, "jitter_deg": {"yaw": 1.7, "pitch": 0.9, "roll": 0.6,
                                                           "yaw_raw": 2.5, "pitch_raw": 1.3, "roll_raw": 0.8}}
    full = {**base, "method": "full", "lbf_ms_median": 11.4, "lbf_ms_per_face_frame": 5.8}
    html_ = _comparison_section([base, full])
    assert "baseline vs full" in html_ and html_.count("<tr>") == 3
    assert "11.4 ms per call" in html_
    assert _comparison_section([{"detector": "presence"}]) == ""


def blink_session():
    beeps = [1020.0, 1023.0, 1027.0]
    ear = [(1015 + i / 15, 0.22) for i in range(300)]          # 20 s at 15 fps
    for b in (1020.4, 1023.5):                                  # two dips after their beeps
        ear = [(t, 0.12 if b <= t < b + 0.2 else v) for t, v in ear]
    return SessionData(session={"id": 8, "started": 1000.0, "ended": 1036.0, "topic": "protocol: blink"},
                       run={"grace_s": 0.8, "protocol": "blink", "status": "completed"},
                       labels=[("present", 1000.0, 1015.0), ("present", 1015.0, 1035.0)],
                       detected=[(1020.4, "blink"), (1023.5, "blink"), (1031.0, "blink")],
                       snapshot=[], signal=[], health=[],
                       event_values={(1020.4, "blink"): 200.0, (1023.5, "blink"): 180.0, (1031.0, "blink"): 150.0},
                       instants=[("blink", b) for b in beeps], ear=ear)


def test_blink_report_has_ear_lane_beeps_and_rate(tmp_path):
    from analytics.metrics import score_blink
    d = blink_session()
    s = score_blink(d)
    svg = timeline_svg(d, [s])
    assert svg.count('class="beep"') == 3 and 'class="ear"' in svg and ">EAR<" in svg
    assert svg.count('class="mk-ok"') == 4 and svg.count('class="mk-bad"') == 2   # 1 missed, 1 false alarm
    html_text = render_html(d, [s])
    assert "Blink rate in the beep step" in html_text and "error 0.0/min" in html_text
    write_report(d, [s], tmp_path)
    rows = list(csv.DictReader(open(tmp_path / "history.csv")))
    assert rows[0]["detector"] == "blink" and rows[0]["rate_error_per_min"] == "0.0"
    assert list(rows[0]) == HISTORY_FIELDS
