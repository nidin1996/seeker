"""Tests for tracker/filters.py (One-Euro filter): synthetic signals, fixed random seed."""

import numpy as np

from tracker.filters import OneEuroFilter

TS = np.arange(300) / 10          # 30 s at 10 fps


def run(f, values):
    return np.array([f(v, t) for v, t in zip(values, TS)])


def test_still_noise_is_reduced():
    raw = 10 + np.random.default_rng(0).normal(0, 2, len(TS))
    out = run(OneEuroFilter(min_cutoff=1.0, beta=0.05), raw)
    assert out[20:].std() < 0.7 * raw[20:].std()        # measured: 2.06 -> 1.25
    assert abs(out[20:].mean() - 10) < 0.5              # no bias


def test_follows_a_fast_turn_faster_than_a_fixed_low_pass():
    step = np.where(TS < 1, 0.0, 30.0)

    def time_to_90pct(f):
        out = run(f, step)
        return next(t for t, v in zip(TS, out) if t >= 1 and v >= 27) - 1

    assert time_to_90pct(OneEuroFilter(1.0, beta=0.05)) <= 0.15     # measured 0.1 s
    assert time_to_90pct(OneEuroFilter(1.0, beta=0.0)) >= 0.3       # plain low-pass: 0.4 s


def test_first_sample_passes_through_and_gap_restarts():
    f = OneEuroFilter(max_gap=1.0)
    assert f(5.0, 0.0) == 5.0
    f(5.0, 0.1)
    assert f(40.0, 3.0) == 40.0          # 2.9 s gap: start over instead of smoothing from 5


def test_same_or_older_timestamp_returns_last_value():
    f = OneEuroFilter()
    f(1.0, 0.0)
    v = f(2.0, 0.1)
    assert f(99.0, 0.1) == v and f(99.0, 0.05) == v
