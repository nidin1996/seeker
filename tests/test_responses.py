"""Tests for analytics/studies/pipeline/responses.py: synthetic runs in a temporary database
(the real schemas), no camera, no images."""

import argparse
import csv
import math
import random
import sqlite3
from contextlib import closing

import pytest

from analytics import protocol, signals
from analytics.studies.pipeline import responses as R
from analytics.studies.pipeline.taguchi import COLUMNS as RESULT_COLUMNS, load_design
from tracker.store import Store

T0 = 1000.0
CUES = [T0 + 112 + 4 * i for i in range(10)]          # 10 cues, 4 s apart, in the cued part
HITS = CUES[:5] + [CUES[7]]                          # first half all hit, second half 1 of 5


def build_session(db_path, eye_fps=10.0, face_fps=8.0, face_gap=(1100.0, 1110.0)):
    """One protocol run like the pipeline protocol: natural 0-50 s, still 50-70 s, look-aways,
    then the cued part 110-200 s. Returns the session id."""
    store = Store(db_path)
    sid = store.start_session("pipeline", ts=T0)["id"]
    store.stop_session(ts=T0 + 200)
    with closing(sqlite3.connect(db_path)) as db, db:
        db.executescript(protocol.SCHEMA + signals.SCHEMA)
        run = db.execute("INSERT INTO protocol_runs (protocol, session_id, started, ended, status, grace_s) "
                         "VALUES ('pipeline', ?, ?, ?, 'completed', 0.8)", (sid, T0, T0 + 200)).lastrowid
        spans = [("normal_blinks", 0, 50), ("still", 50, 70), ("look_away", 70, 80), ("present", 80, 90),
                 ("look_away", 90, 100), ("present", 100, 110), ("present", 110, 200)]
        for label, a, b in spans:
            db.execute("INSERT INTO labels (run_id, session_id, source, label, ts_start, ts_end) "
                       "VALUES (?, ?, 'protocol', ?, ?, ?)", (run, sid, label, T0 + a, T0 + b))
        for c in CUES:
            db.execute("INSERT INTO labels (run_id, session_id, source, label, ts_start, ts_end) "
                       "VALUES (?, ?, 'protocol', 'blink', ?, NULL)", (run, sid, c))
        ev = lambda ts, e, v=None: db.execute(
            "INSERT INTO events (ts, session_id, source, event, value) VALUES (?, ?, 'camera', ?, ?)",
            (ts, sid, e, v))
        for t in [T0 + 5, T0 + 20, T0 + 30, T0 + 40]:          # natural part (the first is in warm-up)
            ev(t, "blink", 150)
        for c in HITS:
            ev(c + 0.2, "blink", 150)
        for t in [T0 + 152.5, T0 + 160.5]:                     # two extras, no cue near
            ev(t, "blink", 150)
        ev(T0 + 71, "look_away", 9.0)
        ev(T0 + 91, "look_away", 9.0)
        rows = []
        n = int(200 * face_fps)
        for i in range(n):                                     # presence at face fps, minus a gap
            t = T0 + i / face_fps
            if not (face_gap and face_gap[0] <= t < face_gap[1]):
                rows.append((t, sid, "presence", "confidence", 0.9, 1.0))
        for i in range(int(20 * face_fps)):                    # still: yaw alternates +-1 deg
            t = T0 + 50 + i / face_fps
            rows.append((t, sid, "headpose", "yaw", 1.0 if i % 2 else -1.0, 1.0))
        for i in range(int(200 * eye_fps)):                    # open eyes, a dip at every hit cue
            t = T0 + i / eye_fps
            dip = any(0.1 <= t - c <= 0.35 for c in HITS)
            v = 0.15 if dip else 0.25
            rows += [(t, sid, "eyes", "ear_left", v, 1.0), (t, sid, "eyes", "ear_right", v, 1.0)]
        db.executemany("INSERT INTO signals VALUES (?, ?, ?, ?, ?, ?)", rows)
        for k in range(1, 21):
            db.execute("INSERT INTO health (ts, session_id, fps_face, fps_eye, dropped, rss_mb, cpu_pct, "
                       "temp_c, config_hash) VALUES (?, ?, ?, ?, 0, ?, 150, 50, 'h')",
                       (T0 + 10 * k, sid, face_fps, eye_fps, 160 + k * 0.05))
    return sid


def results_row(sid, run=2, status="completed", sitting="N1"):
    return {"sitting": sitting, "position": 1, "run": run, "A": 10, "B": 8, "C": 6, "D": "auto",
            "status": status, "session_id": sid, "protocol_run_id": 1, "config_hash": "h",
            "started": T0, "ended": T0 + 200, "face_px_full": 380.0, "light_level": 90.0}


def write_results(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RESULT_COLUMNS)
        w.writeheader()
        w.writerows(rows)


@pytest.fixture
def design():
    return load_design()


def test_cued_recall_precision_halves_and_extras(tmp_path, design):
    db = tmp_path / "s.db"
    sid = build_session(db)
    r = R.score_run(db, results_row(sid), design)                 # L9 run 2: eye 10, face 8
    assert r["recall"] == 0.6 and r["recall_1st"] == 1.0 and r["recall_2nd"] == 0.2
    assert r["extra_cued"] == 2 and r["precision"] == 0.75
    assert r["cue_dip"] == pytest.approx(0.6, abs=0.01)            # median over all cues: hits dip to 0.6


def test_natural_rate_counts_only_the_natural_part_after_its_warm_up(tmp_path, design):
    db = tmp_path / "s.db"
    r = R.score_run(db, results_row(build_session(db)), design)
    assert r["natural_rate"] == pytest.approx(3 / (40 / 60), abs=1e-3)   # 3 blinks in 10-50 s
    assert R.natural_rate([5.0, 20.0], None) is None


def test_detection_rate_uses_the_achieved_face_fps(tmp_path, design):
    db = tmp_path / "s.db"
    r = R.score_run(db, results_row(build_session(db)), design)
    assert r["detection_rate"] == pytest.approx(190 / 200, abs=0.01)    # 10 s without a face
    assert R.detection_rate([], [], 0, 10) is None


def test_reaches_fps_is_false_when_the_eye_path_is_below_90_percent(tmp_path, design):
    db = tmp_path / "s.db"
    ok = R.score_run(db, results_row(build_session(db, eye_fps=10.0)), design)
    assert ok["reaches_fps"] == 1 and ok["fps_eye_target"] == 10 and ok["fps_face_target"] == 8
    db2 = tmp_path / "s2.db"
    slow = R.score_run(db2, results_row(build_session(db2, eye_fps=8.5)), design)
    assert slow["reaches_fps"] == 0 and slow["fps_eye"] == 8.5


def test_eye_gap_p95_and_cost_and_head(tmp_path, design):
    db = tmp_path / "s.db"
    r = R.score_run(db, results_row(build_session(db)), design)
    assert r["eye_gap_p95_ms"] == pytest.approx(100.0, abs=0.5)        # 10 eye fps
    assert R.gap_p95_ms([1.0, 1.1]) is None
    assert r["cpu_mean"] == 150 and r["temp_max"] == 50 and r["rss_growth"] == pytest.approx(0.95)
    assert r["jitter_yaw"] == pytest.approx(1.0, abs=0.01) and r["look_away_f1"] == 1.0


def test_dip_separation_clear_dips_vs_none():
    wobble = [0.04 + 0.005 * (i % 5) for i in range(30)]               # 0.04-0.06
    blinks = [0.30 + 0.01 * (i % 3) for i in range(15)]                # 0.30-0.32
    db_ = R.dip_separation_db(wobble + blinks)
    gap = 0.31 - 0.05
    sd = (sum((w - sum(wobble) / 30) ** 2 for w in wobble) / 30) ** 0.5
    assert db_ == pytest.approx(20 * math.log10(gap / sd), abs=0.01) and db_ > 15
    assert R.dip_separation_db(wobble) is None                         # no second group
    assert R.dip_separation_db([0.3] * 5) is None                      # too few troughs


def test_trough_depths_come_from_blink_py(tmp_path):
    ear = []
    for i in range(300):                                               # 20 s at 15 fps
        t = i / 15
        ear.append((t, 0.15 if any(0 <= t - c < 0.2 for c in (5, 10, 15)) else 0.25))
    depths = R.trough_depths(ear, {"min_cutoff": 3.0, "beta": 0.5})
    assert len(depths) == 3 and all(0.2 < d < 0.45 for d in depths)
    assert R.trough_depths([(i / 15, 0.25) for i in range(300)]) == []  # flat: no troughs


def test_replaced_rows_are_skipped_and_the_file_is_stable(tmp_path, design):
    db = tmp_path / "s.db"
    sid = build_session(db)
    results = tmp_path / "results.csv"
    write_results(results, [results_row(sid, status="replaced"), results_row(sid, run=5, sitting="N2")])
    rows = R.score_all(db, design, results)
    assert [(r["sitting"], r["run"]) for r in rows] == [("N2", "5")]
    out = tmp_path / "responses.csv"
    R.write_responses(rows, out)
    first = out.read_text()
    R.write_responses(R.score_all(db, design, results), out)
    assert out.read_text() == first
    header = first.splitlines()[0].split(",")
    assert header == R.COLUMNS and "recall" in header and "dip_sep_db" in header
    assert "N2" in R.summary(rows)


def test_reaction_recall_counts_only_blinks_in_the_reaction_window():
    cues = [10.0 * i for i in range(1, 11)]
    r = R.reaction_recall([c + 0.5 for c in cues[:6]], cues, (0.0, 110.0))
    assert r["share"] == 0.6 and r["chance"] == 0 and r["recall"] == pytest.approx(0.6)
    # inside the old wide window (-0.3 .. +1.1 s) but not a reaction to the beep
    for offset in (-0.2, 0.1, 1.0):
        early = R.reaction_recall([c + offset for c in cues], cues, (0.0, 110.0))
        assert early["share"] == 0 and early["recall"] < 0
    assert R.reaction_recall([1.0], [], (0.0, 110.0)) is None
    assert R.reaction_recall([1.0], cues, None) is None


def test_reaction_recall_is_zero_for_unrelated_blinks_and_true_for_mixed_ones():
    """Random blinks at any rate score ~0; with 70% real answers on top it finds the 70%."""
    rng = random.Random(1)
    cues, t = [], 5.0
    while len(cues) < 800:
        cues.append(t)
        t += rng.uniform(2, 4)
    for rate in (0.2, 0.8):                                            # 12 and 48 blinks/min
        noise = []
        u = rng.expovariate(rate)
        while u < t:
            noise.append(u)
            u += rng.expovariate(rate)
        r = R.reaction_recall(noise, cues, (0.0, t))
        assert r["share"] > 0.05 and r["recall"] == pytest.approx(0, abs=0.05)
        real = [c + 0.55 for c in cues if rng.random() < 0.7]
        assert R.reaction_recall(noise + real, cues, (0.0, t))["recall"] == pytest.approx(0.7, abs=0.05)


def test_run_row_has_the_corrected_recall(tmp_path, design):
    db = tmp_path / "s.db"
    r = R.score_run(db, results_row(build_session(db)), design)
    assert r["recall"] == 0.6                                          # wide window, unchanged
    assert r["reaction_share"] == 0 and r["recall_corr"] <= 0          # blinks at +0.2 s: too early


def test_parse_confirm():
    rows = R.parse_confirm("N3:2:64,65")
    assert rows == [{"sitting": "N3", "run": "2", "session_id": 64},
                    {"sitting": "N3", "run": "2", "session_id": 65}]
    with pytest.raises(argparse.ArgumentTypeError):
        R.parse_confirm("N3:64")
