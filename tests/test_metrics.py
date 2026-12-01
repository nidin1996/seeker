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
