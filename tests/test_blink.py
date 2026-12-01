"""Tests for tracker/detectors/blink.py: synthetic EAR series at 15 fps, no images, no camera."""

import numpy as np
import pytest

from tracker.detectors.blink import BlinkDetector

FPS = 15


def series(seconds, open_ear=0.22, dips=(), noise=0.0, drift_to=None, seed=0):
    """(ts, ear) samples. dips: [(start_s, frames, ear)] = closed frames from start_s."""
    rng = np.random.default_rng(seed)
    n = int(seconds * FPS)
    ts = np.arange(n) / FPS
    level = np.linspace(open_ear, drift_to, n) if drift_to is not None else np.full(n, open_ear)
    ear = level + rng.normal(0, noise, n) if noise else level.copy()
    for start, frames, closed in dips:
        i = int(round(start * FPS))
        ear[i:i + frames] = closed
    return list(zip(ts.tolist(), ear.tolist()))


def run(det, samples, fallback=None):
    return [r["blink"] for r in (det.update(t, e, fallback) for t, e in samples) if r["blink"]]


def test_one_blink_with_start_time_and_duration():
    blinks = run(BlinkDetector(), series(6, dips=[(3.0, 4, 0.12)]))   # 4 frames = 267 ms closed
    assert len(blinks) == 1
    assert 2.9 <= blinks[0]["ts"] <= 3.1                               # starts where the dip starts
    assert 130 <= blinks[0]["duration_ms"] <= 400


def test_single_noisy_frame_is_too_short_and_long_closure_is_not_a_blink():
    assert run(BlinkDetector(), series(6, dips=[(3.0, 1, 0.12)])) == []   # 67 ms: below 100 ms
    assert run(BlinkDetector(), series(8, dips=[(3.0, 30, 0.12)])) == []  # 2 s: eyes closed, not a blink


def test_every_blink_found_while_the_open_level_drifts():
    """Open level 0.27 -> 0.19 over 60 s (as in the eyes Check), a blink every 4 s."""
    starts = [4.0 * i for i in range(2, 15)]
    samples = series(60, open_ear=0.27, drift_to=0.19,
                     dips=[(s, 3, 0.12) for s in starts], noise=0.008)
    blinks = run(BlinkDetector(), samples)
    assert len(blinks) == len(starts)
    assert all(abs(b["ts"] - s) <= 0.15 for b, s in zip(blinks, starts))


def test_noise_alone_gives_no_blinks():
    """Open-eye noise like the real Face Mesh EAR (frame-to-frame p95 ~0.04)."""
    assert run(BlinkDetector(), series(120, noise=0.012, seed=1)) == []


def test_reference_ignores_dips_and_needs_one_second_of_history():
    det = BlinkDetector()
    out = [det.update(t, e) for t, e in series(0.9)]
    assert out[-1]["ref"] is None                                     # < 1 s: no reference yet
    det = BlinkDetector()
    for t, e in series(6, dips=[(3.0, 4, 0.12)]):
        r = det.update(t, e)
    assert r["ref"] == pytest.approx(0.22, abs=0.005)                 # the dip didn't pull it down


def test_session_baseline_is_the_fallback_before_history():
    blinks = run(BlinkDetector(ref_min_s=1.0), series(2, dips=[(0.3, 4, 0.12)]), fallback=0.22)
    assert len(blinks) == 1                                           # a blink 0.3 s after start


def test_face_gap_cancels_a_dip_in_progress():
    s = series(6, dips=[(3.0, 4, 0.12)])
    s = [x for x in s if not 3.1 < x[0] < 3.6]                         # face lost for 0.5 s mid-dip
    assert run(BlinkDetector(), s) == []


def test_hysteresis_one_dip_one_blink():
    """EAR wobbling around the threshold inside one dip must not split it into two blinks."""
    s = series(6)
    i = 3 * FPS
    for j, v in enumerate([0.12, 0.175, 0.12, 0.176, 0.12]):          # ref 0.22: k 0.176, release 0.187
        s[i + j] = (s[i + j][0], v)
    assert len(run(BlinkDetector(min_cutoff=100, beta=0), s)) == 1     # (filter off for exact values)


def test_count_and_process_with_eye_results():
    det = BlinkDetector()
    blink_out = None
    for t, e in series(6, dips=[(3.0, 4, 0.12)]):
        r = det.process(None, t, {"eyes": {"ok": True, "ear": e, "baseline": None}})
        blink_out = blink_out or r["blink"]
    assert blink_out and r["count"] == 1 and r["ms"] >= 0
    off = det.process(None, 7.0, {"eyes": {"ok": False}})
    assert off["ok"] is False and off["blink"] is None and off["count"] == 1


def test_invalid_k_is_rejected():
    with pytest.raises(ValueError):
        BlinkDetector(k=1.2)
