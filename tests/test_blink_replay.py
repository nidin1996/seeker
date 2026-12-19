"""Tests for analytics/studies/pipeline/blink_replay.py: synthetic EAR sessions (open eyes
with a small wobble, deep natural blinks, shallow cued blinks), no database, no camera."""

import math

import pytest

from analytics.metrics import SessionData
from analytics.studies.pipeline import blink_replay as B
from analytics.studies.pipeline.taguchi import load_design
from analytics.tune import replay_blinks

FPS = 15.0
T0 = 1000.0
CUES = [T0 + 112 + 3 * i for i in range(25)]
NATURAL = [T0 + 2 + 2 * i for i in range(24)]          # deep blinks every 2 s in the natural part


def ear_series(cue_depth=0.18, natural_depth=0.40, wobble=0.01, extra_dips=()):
    """Open 0.25 with a slow wobble; 3-frame dips at natural blinks, cues (+0.5 s reaction) and
    any extra times."""
    out = []
    dips = [(t, natural_depth) for t in NATURAL] + [(c + 0.5, cue_depth) for c in CUES] \
        + [(t, cue_depth) for t in extra_dips]
    for i in range(int(200 * FPS)):
        t = T0 + i / FPS
        v = 0.25 * (1 + wobble * math.sin(2 * math.pi * t / 1.7))
        for d, depth in dips:
            if 0 <= t - d < 0.2:
                v = 0.25 * (1 - depth)
        out.append((t, v))
    return out


def session(ear, detected=None):
    labels = [("normal_blinks", T0, T0 + 50), ("still", T0 + 50, T0 + 70), ("present", T0 + 70, T0 + 110),
              ("present", T0 + 110, T0 + 200)]
    return SessionData(session={"id": 1, "started": T0, "ended": T0 + 200},
                       run={"grace_s": 0.8, "started": T0, "ended": T0 + 200}, labels=labels,
                       detected=detected or [], snapshot=[], signal=[], health=[], event_values={},
                       angles={}, instants=[("blink", c) for c in CUES], ear=ear)


BASE = {"k": 0.8, "release_margin": 0.05, "min_cutoff": 3.0, "beta": 0.5}


def test_study_rows_leave_out_sharp_exposure_and_the_split_is_disjoint():
    rows = B.study_rows(load_design())
    assert rows == [2, 3, 4, 6, 7, 8]
    assert set(B.TRAIN_ROWS) | set(B.TEST_ROWS) == set(rows) and not set(B.TRAIN_ROWS) & set(B.TEST_ROWS)
    runs = [B.Run("N1", r, None) for r in rows]
    assert [r.row for r in B.split(runs, B.TRAIN_ROWS)] == [2, 4, 7]


def test_replay_starts_fresh_per_run_and_current_config_reproduces_live():
    ear = ear_series()
    det, _ = replay_blinks(ear, BASE)                    # what the live tracker would have logged
    run = B.Run("N1", 2, session(ear, detected=det))
    live, replay = B.score_run(run, None), B.score_run(run, BASE)
    assert live == replay
    again = B.score_run(run, BASE)                       # a second replay: same result (no state kept)
    assert again == replay


def test_a_shallower_fixed_k_catches_shallow_blinks():
    run = B.Run("N3", 2, session(ear_series(cue_depth=0.16)))   # cued blinks dip to 0.84 of open
    deep_k = B.score_run(run, {**BASE, "adaptive": False, "k": 0.75})
    shallow_k = B.score_run(run, {**BASE, "adaptive": False, "k": 0.88, "release_margin": 0.03,
                                  "min_cutoff": 6.0})
    assert deep_k["tp"] < 5 and shallow_k["tp"] >= 23
    assert shallow_k["natural_n"] / shallow_k["natural_min"] == pytest.approx(19 / (40 / 60) * 1, rel=0.15)


def test_guard_rejects_unstable_natural_rate_and_too_many_extras():
    ok = {"spread": 1.2, "extra_ratio": 1.0}
    assert B.guard(ok)
    assert not B.guard({**ok, "spread": 2.0})            # natural rate twice as high in one condition
    assert not B.guard({**ok, "extra_ratio": 2.0})       # fires between the cues far above the natural rate
    assert B.guard({"spread": 1.5, "extra_ratio": 1.5})  # the limits themselves pass


def test_aggregate_per_condition_and_a_setting_that_counts_wobble_fails():
    calm = {"corr": 0.7, "tp": 20, "fn": 5, "fp": 10, "cued_min": 1.0, "natural_n": 20.0, "natural_min": 1.0}
    noisy = {**calm, "fp": 60}
    a = B.aggregate([("N1", calm), ("N2", calm)])
    assert a["wide"] == {"N1": 0.8, "N2": 0.8} and a["guard"]
    assert a["recall"] == pytest.approx({"N1": 0.7, "N2": 0.7}) and a["worst"] == pytest.approx(0.7)
    b = B.aggregate([("N1", calm), ("N2", noisy)])
    assert b["extra_ratio"] == pytest.approx(35 / 20) and not b["guard"]


def test_evaluate_ranks_and_suggests_without_writing_config(tmp_path, capsys, monkeypatch):
    runs = [B.Run(s, r, session(ear_series(cue_depth=0.16))) for s in ("N1", "N3") for r in (2, 3)]
    monkeypatch.setattr(B, "RELEASE", (0.03,))
    monkeypatch.setattr(B, "MIN_CUTOFF", (6.0,))
    monkeypatch.setattr(B, "FIXED_K", (0.75, 0.88))
    monkeypatch.setattr(B, "K_FLOOR", (0.6,))
    cfg = {"detectors": {"blink": {"enabled": True, **BASE}}}
    before = (tmp_path / "config.yaml")
    before.write_text("detectors: {}\n")
    out = tmp_path / "replay.csv"
    assert B.main([], runs=runs, cfg=cfg, out_path=out) == 0
    text = capsys.readouterr().out
    assert "study config replayed vs live" in text and "current config" in text and "Suggested (not written): fixed k 0.88" in text
    assert "k: 0.88" in text and before.read_text() == "detectors: {}\n"
    rows = out.read_text().splitlines()
    assert rows[0].startswith("name,part,recall_N1") and len(rows) == 1 + 4 * (3 + 3)  # live, study, current, 3 grid


def test_config_diff_names_only_what_changes():
    cur = {"k": 0.8, "release_margin": 0.05, "min_cutoff": 3.0}
    assert B.config_diff(cur, {**cur, "adaptive": False, "k": 0.88}) == {"adaptive": False, "k": 0.88}
    assert B.config_diff(cur, {**cur, "adaptive": True, "k_range": (0.8, 0.92)}) == {"k_range": (0.8, 0.92)}
    assert B.config_diff(cur, {**cur, "adaptive": True, "k_range": (0.6, 0.92)}) == {}


def test_blinks_away_from_the_reaction_window_give_wide_recall_but_no_corrected_recall():
    flat = [(t, 0.25) for t, _ in ear_series()]
    lucky = session(flat, detected=[(c + 0.05, "blink") for c in CUES])      # too early for a reaction
    real = session(flat, detected=[(c + 0.5, "blink") for c in CUES])
    a = B.aggregate([("N1", B.score_run(B.Run("N1", 2, lucky), None))])
    b = B.aggregate([("N1", B.score_run(B.Run("N1", 2, real), None))])
    assert a["wide"]["N1"] == b["wide"]["N1"] == 1.0
    assert a["recall"]["N1"] < 0 and b["recall"]["N1"] == 1.0
