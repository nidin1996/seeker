"""Tests for the pace exercise: protocols/pace10.yaml, pace15.yaml and
analytics/studies/pipeline/pace.py. Synthetic blinks, no database, no camera."""

import numpy as np
import pytest

from analytics.protocol import load_protocol
from analytics.studies.pipeline import pace as P

PARAMS = {"adaptive": False, "k": 0.88, "release_margin": 0.03, "min_cutoff": 6.0}


def make(lag, answered=1.0, n=20, gap=4.0, own=(), fps=28.0, sid=1, depth=0.4, long_s=0.2):
    """n even beeps; the first `answered` share of them gets a blink `lag` s after the beep."""
    cues = [10 + gap * (i + 1) for i in range(n)]
    blinks = sorted([c + lag for c in cues[:round(n * answered)]] + list(own))
    window = (10.0, 10 + gap * (n + 1))
    ear = [(t, 0.25 * (1 - depth) if any(0 <= t - b < long_s for b in blinks) else 0.25)
           for t in np.arange(0, window[1], 1 / fps).tolist()]
    return P.Exercise(sid, "pace15", fps, blinks, cues, window, ear)


def args(*ex):
    return [(e.blinks, e.cues, e.window) for e in ex]


@pytest.mark.parametrize("name, gap, n", [("pace10", 6.0, 15), ("pace15", 4.0, 20)])
def test_pace_protocols_beep_evenly(name, gap, n):
    step = load_protocol(name).steps[-1]
    assert len(step.beep_offsets) == n
    assert np.diff([0.0, *step.beep_offsets, step.duration_s]) == pytest.approx([gap] * (n + 1))


@pytest.mark.parametrize("lag", [-0.4, 0.0, 0.55])
def test_window_follows_the_blinks_even_before_the_beep(lag):
    lo, hi = P.find_window(args(make(lag), make(lag + 0.05)))
    assert lo <= lag and lag + 0.05 <= hi and hi - lo == pytest.approx(P.WIDTH_S)


def test_one_window_for_all_and_unanswered_beeps_are_misses():
    text = P.report([make(0.5, sid=1), make(0.5, answered=0.5, sid=2)], PARAMS, rounds=20)
    assert text.count("Answer window") == 1
    first = [l for l in text.splitlines() if l.strip().startswith("1 ")][0].split()
    second = [l for l in text.splitlines() if l.strip().startswith("2 ")][0].split()
    assert first[4] == "1.00" and second[4] == "0.50"


def test_random_blinks_stay_below_the_random_level_and_real_answers_above():
    rng = np.random.default_rng(5)
    noise = make(0.5, answered=0.0, own=rng.uniform(10, 94, 30).tolist())
    real = make(0.5, answered=0.9, own=rng.uniform(10, 94, 12).tolist())
    level = P.random_level(args(noise, real), rounds=100)
    win = P.find_window(args(real))
    assert all(0 < x < 0.6 for x in level)
    assert P.reaction_recall(*args(real)[0], reaction=win)["recall"] > level[1]


def test_thinning_loses_blinks_that_are_short_for_the_lower_fps():
    assert P.thin([1, 2, 3, 4, 5], 2) == [1, 3, 5]
    text = P.report([make(0.5, long_s=0.2)], PARAMS, rounds=5)
    assert "every frame" in text and "28.0 fps" in text and "14.0 fps" in text and "9.3 fps" in text
    assert "every frame" not in P.report([make(0.5, fps=10.0)], PARAMS, rounds=5)
