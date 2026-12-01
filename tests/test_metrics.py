"""Tests for analytics/metrics.py with hand-made lists whose answers are known."""

import pytest

from analytics.metrics import (SessionData, cost, expected_events, match, percentile, presence_rules,
                               prf, score, score_presence)

RULES = presence_rules()                      # present >= 3 s, absent >= 10 s, tol 3 s
TOL = {"present": 3.0, "absent": 3.0}


# --- precision / recall / F1 --------------------------------------------------------
def test_prf_known_values():
    assert prf(3, 0, 0) == {"tp": 3, "fp": 0, "fn": 0, "precision": 1.0, "recall": 1.0, "f1": 1.0}
    r = prf(1, 1, 2)                          # 3 expected, 2 detected, 1 matched
    assert (r["precision"], r["recall"]) == (0.5, pytest.approx(1 / 3))
    assert r["f1"] == pytest.approx(0.4)      # 2 * 1/2 * 1/3 / (1/2 + 1/3)
    assert prf(0, 2, 3)["f1"] == 0.0
    assert prf(0, 0, 0)["precision"] is None and prf(0, 0, 0)["f1"] is None


def test_percentile_known_values():
    assert percentile([1, 2, 3, 4, 5], 50) == 3
    assert percentile([0, 10], 95) == pytest.approx(9.5)
    assert percentile([], 50) is None


# --- matching -------------------------------------------------------------------------
def test_perfect_match():
    exp = [(100.0, "absent"), (200.0, "present")]
    m = match(exp, [(101.0, "absent"), (204.0, "present")], TOL, grace=3)
    assert [x["offset_s"] for x in m["matched"]] == [1.0, 4.0]
    assert m["missed"] == [] and m["false_positives"] == []


def test_window_edges_with_grace():
    exp = [(100.0, "absent")]
    assert match(exp, [(97.0, "absent")], TOL, 3)["matched"]          # -tol: in
    assert match(exp, [(106.0, "absent")], TOL, 3)["matched"]         # +grace+tol: in
    assert not match(exp, [(106.2, "absent")], TOL, 3)["matched"]     # just outside
    assert not match(exp, [(96.9, "absent")], TOL, 3)["matched"]
    assert not match(exp, [(104.0, "absent")], TOL, 0)["matched"]     # no grace: +3 max


def test_two_detections_near_one_expected_give_one_match_one_false_alarm():
    m = match([(100.0, "absent")], [(104.0, "absent"), (101.0, "absent")], TOL, 3)
    assert [x["detected"] for x in m["matched"]] == [101.0]           # smaller offset wins
    assert m["false_positives"] == [{"event": "absent", "detected": 104.0}]


def test_wrong_type_does_not_match():
    m = match([(100.0, "absent")], [(100.5, "present")], TOL, 3)
    assert m["matched"] == [] and len(m["missed"]) == 1 and len(m["false_positives"]) == 1


def test_pairs_keep_time_order_and_minimise_total_offset():
    # Greedy "closest pair first" would take 104<->103 (1 s) and leave 100<->105 (5 s).
    exp = [(100.0, "present"), (104.0, "present")]
    det = [(103.0, "present"), (105.0, "present")]
    m = match(exp, det, TOL, 3)
    pairs = sorted((x["expected"], x["detected"]) for x in m["matched"])
    assert pairs == [(100.0, 103.0), (104.0, 105.0)]


# --- expected events from labels ---------------------------------------------------------
def test_expected_events_from_the_presence_protocol():
    labels = [("present", 0, 60), ("absent", 60, 90), ("present", 90, 135), ("present", 135, 150),
              ("absent", 150, 156), ("present", 156, 186), ("absent", 186, 206), ("present", 206, 236)]
    assert expected_events(labels, RULES) == [(60, "absent"), (90, "present"), (186, "absent"),
                                              (206, "present")]     # 6 s absence: no event, no return


def test_first_label_and_short_states_expect_nothing():
    assert expected_events([("absent", 0, 50)], RULES) == []
    # 2 s back at the desk is shorter than present's 3 s: no present, no second absent
    assert expected_events([("present", 0, 10), ("absent", 10, 30), ("present", 30, 32),
                            ("absent", 32, 60)], RULES) == [(10, "absent")]


def test_adjacent_same_labels_merge_for_duration():
    # two 6 s absent labels back to back = 12 s absence -> expected
    assert expected_events([("present", 0, 10), ("absent", 10, 16), ("absent", 16, 22),
                            ("present", 22, 40)], RULES) == [(10, "absent"), (22, "present")]


# --- full score ----------------------------------------------------------------------------
def test_score_latency_and_false_alarms_per_hour():
    exp = [(100.0, "absent"), (200.0, "present")]
    det = [(102.0, "absent"), (201.0, "present"), (500.0, "absent")]
    s = score(exp, det, RULES, grace=3, labelled_s=1800)          # half an hour
    o = s["overall"]
    assert (o["tp"], o["fp"], o["fn"]) == (2, 1, 0)
    assert o["false_alarms_per_h"] == 2.0                          # 1 false alarm in 0.5 h
    assert s["per_event"]["absent"]["latency_median_s"] == 12.0   # offset 2 + wait 10
    assert s["per_event"]["present"]["latency_median_s"] == 4.0   # offset 1 + wait 3
    assert o["offset_median_s"] == 1.5


def test_cost_from_health_rows():
    h = [{"fps_face": 10.0, "cpu_pct": 40.0, "rss_mb": 100.0, "temp_c": 45.0, "dropped": 60},
         {"fps_face": 9.0, "cpu_pct": 50.0, "rss_mb": 104.0, "temp_c": 47.0, "dropped": 70},
         {"fps_face": 10.0, "cpu_pct": 45.0, "rss_mb": 103.0, "temp_c": None, "dropped": 65}]
    c = cost(h)
    assert (c["fps_mean"], c["fps_min"], c["cpu_mean"]) == (pytest.approx(29 / 3), 9.0, 45.0)
    assert (c["rss_start_mb"], c["rss_max_mb"], c["rss_growth_mb"]) == (100.0, 104.0, 3.0)
    assert (c["temp_max_c"], c["dropped"]) == (47.0, 195)
    assert cost([]) == {"rows": 0}


def test_score_presence_ignores_snapshot_and_events_outside_labels():
    labels = [("present", 1000, 1060), ("absent", 1060, 1090), ("present", 1090, 1120)]
    data = SessionData(session={"id": 1, "started": 990.0, "ended": 1130.0, "topic": "t"},
                       run={"grace_s": 3.0, "protocol": "presence", "status": "completed"},
                       labels=labels,
                       detected=[(1064.0, "absent"), (1094.0, "present"), (1500.0, "absent")],
                       snapshot=[(990.0, "present")], signal=[], health=[])
    s = score_presence(data)
    o = s["overall"]
    assert (o["tp"], o["fp"], o["fn"], o["f1"]) == (2, 0, 0, 1.0)  # 1500 is outside the labels
    assert s["grace_s"] == 3.0 and s["labelled_s"] == 120


def test_more_matches_beat_smaller_offsets():
    # Pairing 100<->100.5 would leave 103 without a partner; 100<->99 and 103<->100.5 match both.
    m = match([(100.0, "present"), (103.0, "present")], [(99.0, "present"), (100.5, "present")], TOL, 3)
    assert len(m["matched"]) == 2 and m["missed"] == [] and m["false_positives"] == []


# --- look_away + jitter (1c) ---------------------------------------------------------------
from analytics.metrics import jitter, label_durations, look_away_rules, score_all, score_look_away  # noqa: E402

LA_RULES = look_away_rules()                 # look_away >= 5 s, back >= 1 s, tol 3 s
LA_LABELS = [("present", 0, 20), ("look_away", 20, 30), ("present", 30, 45), ("look_away", 45, 55),
             ("present", 55, 70), ("look_away", 70, 80), ("present", 80, 95), ("still", 95, 115),
             ("look_away", 115, 118), ("present", 118, 133)]       # = look_away.yaml without prepare


def test_look_away_expected_events_from_the_protocol():
    # three 10 s look-aways expected; the 3 s glance (and the return from it) expects nothing
    assert expected_events(LA_LABELS, LA_RULES) == [(20, "look_away"), (45, "look_away"), (70, "look_away")]


def test_still_and_present_both_count_as_on_screen():
    labels = [("present", 0, 10), ("still", 10, 30), ("look_away", 30, 40), ("still", 40, 60)]
    assert expected_events(labels, LA_RULES) == [(30, "look_away")]


def test_label_durations_merge_adjacent_runs():
    assert label_durations(LA_LABELS, "look_away") == {20: 10, 45: 10, 70: 10, 115: 3}
    assert label_durations([("look_away", 0, 4), ("look_away", 4, 10), ("present", 10, 20)], "look_away") == {0: 10}


def test_jitter_known_values():
    # yaw alternates 9/11 around 10 -> std 1.0; a second window around 50 doesn't add its offset
    yaw = [(t / 10, 10 + (1 if i % 2 else -1)) for i, t in enumerate(range(0, 100))] + \
          [(20 + t / 10, 50 + (1 if i % 2 else -1)) for i, t in enumerate(range(0, 100))]
    j = jitter({"yaw": yaw, "pitch": [(t / 10, 5.0) for t in range(100)]}, [(0, 9.9), (20, 29.9)])
    assert j["yaw"] == pytest.approx(1.0) and j["pitch"] == 0.0
    # skip_s ignores the settling at the start of the window
    settle = [(t / 10, 30.0 if t < 10 else 0.0) for t in range(100)]
    assert jitter({"yaw": settle}, [(0, 9.9)], skip_s=1.0)["yaw"] == 0.0
    assert jitter({"yaw": [(0, 1.0)]}, [(0, 10)])["yaw"] is None          # too few samples


def la_data(detected, values, angles=None):
    return SessionData(session={"id": 2, "started": 0.0, "ended": 140.0, "topic": "t"},
                       run={"grace_s": 2.0, "protocol": "look_away", "status": "completed"},
                       labels=LA_LABELS, detected=detected, snapshot=[], signal=[], health=[],
                       event_values=values, angles=angles or {})


def test_score_look_away_with_durations_and_presence_events_ignored():
    det = [(21.5, "look_away"), (46.0, "look_away"), (71.0, "look_away"), (116.0, "look_away"),
           (60.0, "absent")]                                              # absent: not look_away's business
    vals = {(21.5, "look_away"): 9.5, (46.0, "look_away"): 10.0, (71.0, "look_away"): 11.0,
            (116.0, "look_away"): 3.0}
    s = score_look_away(la_data(det, vals))
    o = s["overall"]
    assert (o["tp"], o["fp"], o["fn"]) == (3, 1, 0)                     # the glance event is a false alarm
    assert s["false_positives"] == [{"event": "look_away", "detected": 116.0}]
    assert s["duration_errors_s"] == [-0.5, 0.0, 1.0]
    assert s["duration_error_median_s"] == 0.5
    assert s["per_event"]["look_away"]["latency_median_s"] == 6.0        # offset 1 + wait 5
    assert s["still_s"] == 20


def test_score_all_scores_only_labelled_detectors():
    d = la_data([], {})
    assert [s["detector"] for s in score_all(d)] == ["look_away"]        # no 'absent' labels
    d.labels = d.labels + [("absent", 140, 160)]
    assert [s["detector"] for s in score_all(d)] == ["presence", "look_away"]


# --- baseline vs full comparison (2b) ---------------------------------------------------------
from analytics.metrics import compare_headpose, replay_look_away  # noqa: E402

SCR = {"yaw": [-20.0, 10.0], "pitch": [0.0, 20.0]}


def series(spec, fps=10):
    """[(t, value)] from [(start, end, value)] pieces."""
    out = []
    for a, b, v in spec:
        out += [(a + i / fps, v) for i in range(round((b - a) * fps))]
    return out


def test_replay_finds_look_aways_with_durations():
    yaw = series([(0, 20, 0.0), (20, 30, 45.0), (30, 60, 0.0)])
    pitch = series([(0, 60, 10.0)])
    det, vals = replay_look_away(yaw, pitch, SCR)
    assert det == [(20.0, "look_away")]
    assert vals[(20.0, "look_away")] == 10.0                  # back at 30, confirmed after 1 s


def test_replay_short_glance_and_face_loss():
    yaw = series([(0, 10, 0.0), (10, 13, 45.0), (13, 30, 0.0)])
    assert replay_look_away(yaw, series([(0, 30, 10.0)]), SCR)[0] == []          # 3 s: nothing
    # away from 10 s, face lost at 17 s (no samples until 40 s): ends at the last sample
    yaw = series([(0, 10, 0.0), (10, 17, 45.0), (40, 50, 0.0)])
    det, vals = replay_look_away(yaw, series([(0, 17, 10.0), (40, 50, 10.0)]), SCR)
    assert det == [(10.0, "look_away")] and vals[(10.0, "look_away")] == pytest.approx(6.9)


def test_compare_uses_each_methods_own_angles_and_range():
    # truth: one 10 s look_away at 20 s, still 40-60 s
    labels = [("present", 0, 20), ("look_away", 20, 30), ("present", 30, 40), ("still", 40, 60)]
    pitch = series([(0, 60, 10.0)])
    angles = {
        # baseline: turn reaches only 15 deg -> inside its range [-20, 10]? no: 15 > 10 -> away
        "yaw_baseline": series([(0, 20, 0.0), (20, 30, 15.0), (30, 60, 0.0)]), "pitch_baseline": pitch,
        # full: measures the same turn as 25 deg; its own range is wider [-30, 20] -> still away
        "yaw_full": series([(0, 20, 0.0), (20, 30, 25.0), (30, 60, 0.0)]), "pitch_full": pitch,
        "landmarks_ms_full": [(t, 11.0 if i % 2 == 0 else 0.0) for i, (t, _) in enumerate(pitch)],
    }
    for m in ("baseline", "full"):
        for n in ("yaw_raw", "pitch_raw", "roll_raw", "pitch", "roll"):
            angles.setdefault(f"{n}_{m}", angles[f"pitch_{m}"] if n.startswith("pitch") else series([(0, 60, 0.0)]))
        angles.setdefault(f"yaw_raw_{m}", angles[f"yaw_{m}"])
    cfg = {"detectors": {"headpose": {"screen": SCR, "screen_full": {"yaw": [-30.0, 20.0], "pitch": [0.0, 20.0]}}}}
    d = SessionData(session={"id": 9, "started": 0.0, "ended": 60.0, "topic": "t"},
                    run={"grace_s": 2.0, "protocol": "look_away", "status": "completed"}, labels=labels,
                    detected=[], snapshot=[], signal=[], health=[], event_values={}, angles=angles)
    cmp = {s["method"]: s for s in compare_headpose(d, cfg)}
    assert set(cmp) == {"baseline", "full"}
    assert cmp["baseline"]["overall"]["f1"] == 1.0 and cmp["full"]["overall"]["f1"] == 1.0
    assert cmp["full"]["screen"]["yaw"] == [-30.0, 20.0]                 # its own range
    assert cmp["full"]["lbf_ms_median"] == 11.0 and cmp["full"]["lbf_ms_per_face_frame"] == pytest.approx(5.5)
    assert cmp["full"]["jitter_deg"]["yaw"] == 0.0
    assert cmp["baseline"]["detector"] == "look_away[baseline]"
    # without screen_full the full method can't be compared (no range = no look_away)
    assert [s["method"] for s in compare_headpose(d, {"detectors": {"headpose": {"screen": SCR}}})] == ["baseline"]


# --- blink ----------------------------------------------------------------------------------
def blink_data(detected, beeps=(1020.0, 1023.0, 1027.0, 1030.0), values=None):
    """Warm-up 1000-1015, beep step 1015-1035 with instant blink labels at the beeps."""
    from analytics.metrics import SessionData
    det = [(t, "blink") for t in detected]
    return SessionData(session={"id": 5, "started": 990.0, "ended": 1040.0, "topic": "protocol: blink"},
                       run={"grace_s": 0.8, "protocol": "blink", "status": "completed"},
                       labels=[("present", 1000.0, 1015.0), ("present", 1015.0, 1035.0)],
                       detected=det, snapshot=[], signal=[], health=[],
                       event_values=values or {(t, "blink"): 200.0 for t in detected},
                       instants=[("blink", t) for t in beeps])


def test_blink_window_is_the_beep_step():
    from analytics.metrics import blink_window
    assert blink_window(blink_data([])) == (1015.0, 1035.0)
    assert blink_window(blink_data([], beeps=())) is None


def test_blink_score_with_reaction_time_tolerance_and_rate_error():
    from analytics.metrics import score_blink
    # beeps 1020 / 1023 / 1027 / 1030: blinks +0.4 (ok), +1.0 (ok, inside 0.8 + 0.3),
    # none for 1027 (missed), +1.2 at 1031.2 (too late: false alarm), one extra at 1025.
    # 1005 is in the warm-up: not scored.
    s = score_blink(blink_data([1005.0, 1020.4, 1024.0, 1025.0, 1031.2]))
    o = s["overall"]
    assert (o["tp"], o["fp"], o["fn"]) == (2, 2, 2)
    assert o["precision"] == 0.5 and o["recall"] == 0.5
    assert s["true_rate_per_min"] == 12.0 and s["detected_rate_per_min"] == 12.0   # 4 in 20 s
    assert s["rate_error_per_min"] == 0.0                         # counts agree even though 2 are wrong
    assert s["duration_ms_median"] == 200.0
    assert o["offset_median_s"] == pytest.approx(0.7)


def test_blink_slightly_before_the_beep_counts():
    from analytics.metrics import score_blink
    s = score_blink(blink_data([1019.75, 1022.6, 1026.8, 1029.71]))
    assert s["overall"]["tp"] == 3 and s["overall"]["fp"] == 1    # -0.25, -0.4 (too early), -0.2, -0.29


def test_score_all_adds_blink_when_there_are_blink_beeps():
    from analytics.metrics import score_all
    assert [s["detector"] for s in score_all(blink_data([1020.4]))] == ["blink"]


def test_load_session_reads_instant_labels_and_ear(tmp_path):
    """A real temporary database: blink beeps (ts_end NULL) and EAR per eye come back."""
    from analytics.metrics import load_session
    from analytics.protocol import add_label
    from analytics.signals import SignalLogger
    from tracker.store import Store
    store = Store(tmp_path / "m.db")
    sid = store.start_session("protocol: blink", ts=1000.0)["id"]
    add_label(store.path, "present", 1000.0, 1010.0, sid, "protocol")
    add_label(store.path, "blink", 1004.0, None, sid, "protocol")
    store.add_event(1004.3, "camera", "blink", 180.0, 1.0, sid)
    log = SignalLogger(store.path, session_id=lambda: sid, wall=lambda: 1005.0, mono=lambda: 5.0)
    log.log_result({"ts": 4.0, "seq": 1, "ms": 1, "path": "eye",
                    "results": {"eyes": {"ok": True, "ear_right": 0.2, "ear_left": 0.3, "ear": 0.25}}})
    log.flush()
    d = load_session(store.path, sid)
    assert d.labels == [("present", 1000.0, 1010.0)] and d.instants == [("blink", 1004.0)]
    assert d.ear == [(1004.0, pytest.approx(0.25))]
    assert (1004.3, "blink") in d.detected and d.event_values[(1004.3, "blink")] == 180.0
