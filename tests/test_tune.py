"""Tests for analytics/tune.py: synthetic EAR with known blinks, no camera."""

from pathlib import Path

import pytest

from analytics.metrics import SessionData
from analytics.tune import replay_blinks, tune_blink

BASE = {"enabled": True, "k": 0.8, "release_margin": 0.05, "min_ms": 100, "max_ms": 500,
        "ref_window_s": 3.0, "ref_min_s": 1.0, "min_cutoff": 3.0, "beta": 0.5, "d_cutoff": 1.0,
        "max_gap_s": 0.3}


def session(depths=(0.12, 0.12, 0.18, 0.18)):
    """Warm-up 0-15 s, beeps at 20/24/28/32 s, a 4-frame dip 0.4 s after each beep.
    Open EAR 0.22; depth 0.18 = 0.82 x open: only caught with k above 0.8."""
    beeps = [20.0, 24.0, 28.0, 32.0]
    ear = []
    for i in range(int(36 * 15)):
        t = i / 15
        v = 0.22
        for b, d in zip(beeps, depths):
            if b + 0.4 <= t < b + 0.4 + 4 / 15:
                v = d
        ear.append((t, v))
    return SessionData(session={"id": 3, "started": 0.0, "ended": 36.0, "topic": "protocol: blink"},
                       run={"grace_s": 0.8, "protocol": "blink", "status": "completed"},
                       labels=[("present", 0.0, 15.0), ("present", 15.0, 36.0)],
                       detected=[], snapshot=[], signal=[], health=[], event_values={},
                       instants=[("blink", b) for b in beeps], ear=ear)


def test_replay_finds_the_deep_blinks_with_their_times():
    det, vals = replay_blinks(session().ear, {k: v for k, v in BASE.items() if k != "enabled"})
    assert len(det) >= 2
    assert all(abs(t - (b + 0.4)) < 0.2 for (t, _), b in zip(det, (20.0, 24.0)))
    assert all(100 <= v <= 500 for v in vals.values())


def test_tune_ranks_a_k_that_also_catches_shallow_blinks_first():
    rows = tune_blink(session(), BASE)
    assert [r["name"] for r in rows[:2]] == ["live (logged events)", "current config"]
    assert rows[1]["recall"] < 1.0                       # k 0.8 misses the 0.77 x open dips
    best = rows[2]
    assert best["name"] == "grid" and best["f1"] == 1.0 and best["params"]["k"] > 0.8
    assert best["rate_error_per_min"] == 0.0
    grid = [r for r in rows if r["name"] == "grid"]
    assert len(grid) == 27
    assert [r["f1"] or 0 for r in grid] == sorted((r["f1"] or 0 for r in grid), reverse=True)


def test_live_row_scores_the_logged_events():
    import dataclasses
    d = dataclasses.replace(session(), detected=[(20.45, "blink")], event_values={(20.45, "blink"): 250.0})
    live = tune_blink(d, BASE)[0]
    assert (live["tp"], live["fn"]) == (1, 3)


def test_cli_suggests_but_never_writes_config(tmp_path, monkeypatch, capsys):
    """Runs main() on a temporary database; config.yaml must be byte-identical afterwards."""
    import analytics.tune as tune
    import tracker.pipeline as pipeline
    from analytics.protocol import add_label, connect
    from analytics.signals import SignalLogger
    from contextlib import closing
    from tracker.store import Store

    store = Store(tmp_path / "t.db")
    sid = store.start_session("protocol: blink", ts=0.0)["id"]
    with closing(connect(store.path)) as db, db:
        db.execute("INSERT INTO protocol_runs (protocol, session_id, started, status, grace_s) "
                   "VALUES ('blink', ?, 0, 'completed', 0.8)", (sid,))
    d = session()
    add_label(store.path, "present", 0.0, 15.0, sid, "protocol")
    add_label(store.path, "present", 15.0, 36.0, sid, "protocol")
    for _, b in d.instants:
        add_label(store.path, "blink", b, None, sid, "protocol")
    log = SignalLogger(store.path, session_id=lambda: sid, wall=lambda: 0.0, mono=lambda: 0.0)
    for t, e in d.ear:
        log.log_result({"ts": t, "seq": 1, "ms": 1, "path": "eye",
                        "results": {"eyes": {"ok": True, "ear_right": e, "ear_left": e, "ear": e}}})
    log.flush()

    cfg_path = Path(__file__).resolve().parents[1] / "config.yaml"
    before = cfg_path.read_bytes()
    real = pipeline.load_config()
    monkeypatch.setattr(pipeline, "load_config", lambda: {**real, "store": {"path": str(store.path)},
                                                          "detectors": {"blink": BASE}})
    assert tune.main(["blink"]) == 0
    out = capsys.readouterr().out
    assert "current config" in out and "Suggestion (config.yaml is NOT changed)" in out and "detectors.blink: k: 0.825" in out
    assert cfg_path.read_bytes() == before


def test_cli_without_a_blink_run(tmp_path, monkeypatch, capsys):
    import analytics.tune as tune
    import tracker.pipeline as pipeline
    from tracker.store import Store
    Store(tmp_path / "e.db")
    monkeypatch.setattr(pipeline, "load_config", lambda: {"store": {"path": str(tmp_path / "e.db")}})
    assert tune.main(["blink"]) == 1
    assert "python -m analytics.protocol blink" in capsys.readouterr().err


# --- eye measures comparison -----------------------------------------------------------------
def test_dip_depth_and_separability_rank_a_clear_measure_above_a_noisy_one():
    import numpy as np
    from analytics.tune import compare_measures
    d = session()                                    # beeps at 20/24/28/32, dips 0.4 s later
    rng = np.random.default_rng(3)
    clear = [(t, 0.5 if not any(b + 0.4 <= t < b + 0.7 for b in (20, 24, 28, 32)) else 0.1) for t, _ in d.ear]
    noisy = [(t, 0.22 + rng.normal(0, 0.03)) for t, _ in d.ear]
    rows = compare_measures(d, {"clear": clear, "noisy": noisy, "missing": []})
    assert [r["measure"] for r in rows] == ["clear", "noisy", "missing"]
    assert rows[0]["auc"] == 1.0 and rows[0]["beep_dip_median"] == pytest.approx(0.8)
    assert rows[0]["beeps_above_control_p90"] == 1.0
    assert rows[1]["auc"] < 1.0                       # noise only (with 4 beeps AUC itself is noisy)
    assert rows[2] == {"measure": "missing", "n": 0}


def test_load_measures_averages_both_eyes(tmp_path):
    from analytics.signals import SignalLogger
    from analytics.tune import load_measures
    from tracker.store import Store
    store = Store(tmp_path / "m.db")
    log = SignalLogger(store.path, session_id=lambda: 4, wall=lambda: 0.0, mono=lambda: 0.0)
    log.log_result({"ts": 1.0, "seq": 1, "ms": 1, "path": "eye", "results": {"eyes": {
        "ok": True, "ear_right": 0.2, "ear_left": 0.3, "ear": 0.25, "lid_gap_right": 0.4,
        "lid_gap_left": None}}})
    log.flush()
    m = load_measures(store.path, 4)
    assert m["ear"] == [(1.0, pytest.approx(0.25))]
    assert m["lid_gap"] == []                         # one eye missing: no average
    assert set(m) == {"ear", "lid_gap"}               # eye_dark removed (session 9: no signal)


# --- blink rate of any session ---------------------------------------------------------------
def test_blink_rate_per_minute_of_face_time_and_per_block():
    from analytics.tune import blink_rate
    ear = []
    for i in range(int(600 * 15)):                    # 10 min at 15 fps, a blink every 4 s
        t = i / 15
        if 300 <= t < 360:                            # 1 min without a face: no samples
            continue
        ear.append((t, 0.12 if (t % 4.0) >= 2.0 and (t % 4.0) < 2.0 + 4 / 15 else 0.22))
    res = blink_rate(ear, BASE)
    assert res["face_min"] == pytest.approx(9.0, abs=0.05)
    assert res["per_min"] == pytest.approx(15.0, abs=0.5)
    assert [r["start_min"] for r in res["blocks"]] == [0.0, 5.0]
    assert res["blocks"][1]["face_min"] == pytest.approx(4.0, abs=0.05)
    assert res["blocks"][0]["k_median"] == 0.8        # clean data: one group, fixed k


def test_cli_rate_on_the_latest_session_with_ear(tmp_path, monkeypatch, capsys):
    import analytics.tune as tune
    import tracker.pipeline as pipeline
    from analytics.signals import SignalLogger
    from tracker.store import Store
    store = Store(tmp_path / "r.db")
    sid = store.start_session("work", ts=0.0)["id"]
    log = SignalLogger(store.path, session_id=lambda: sid, wall=lambda: 0.0, mono=lambda: 0.0)
    for t, e in session().ear:
        log.log_result({"ts": t, "seq": 1, "ms": 1, "path": "eye",
                        "results": {"eyes": {"ok": True, "ear_right": e, "ear_left": e, "ear": e}}})
    log.flush()
    monkeypatch.setattr(pipeline, "load_config", lambda: {"store": {"path": str(store.path)},
                                                          "detectors": {"blink": BASE}})
    assert tune.main(["rate"]) == 0
    out = capsys.readouterr().out
    assert f"blink rate on session {sid}" in out and "blinks/min" in out


def test_cli_rate_without_ear(tmp_path, monkeypatch, capsys):
    import analytics.tune as tune
    import tracker.pipeline as pipeline
    from tracker.store import Store
    Store(tmp_path / "n.db")
    monkeypatch.setattr(pipeline, "load_config", lambda: {"store": {"path": str(tmp_path / "n.db")}})
    assert tune.main(["rate"]) == 1
    assert "No session with logged EAR" in capsys.readouterr().err
