"""Tests for analytics/studies/pipeline/analysis.py: synthetic responses.csv rows over the
real L9 design, with effects put in on purpose. No database, no camera."""

import csv
import math

import pytest

from analytics.studies.pipeline import analysis as A
from analytics.studies.pipeline.responses import COLUMNS
from analytics.studies.pipeline.taguchi import load_design

SITTINGS = ["N1", "N2", "N3", "N4"]


@pytest.fixture
def design():
    return load_design()


def levels(design, run):
    row = design["array"][run - 1]
    return {f: A.level_order(design, f)[i - 1] for f, i in zip(A.FACTORS, row)}


def make_rows(design, recall, cpu=lambda lv: 150.0, reaches=lambda lv: 1, sittings=SITTINGS,
              natural=lambda lv, s: 20.0, dip=lambda lv: 10.0):
    rows = []
    for s in sittings:
        for run in range(1, 10):
            lv = levels(design, run)
            r = {k: "" for k in COLUMNS}
            r.update(sitting=s, run=run, **lv, recall=1.0, recall_corr=recall(lv, s), natural_rate=natural(lv, s),
                     cpu_mean=cpu(lv), reaches_fps=reaches(lv), detection_rate=1.0, rss_max=170,
                     temp_max=55, dip_sep_db=dip(lv))
            rows.append({k: str(v) for k, v in r.items()})
    return rows


def exposure_strong(lv, s):
    base = {"sharp 10 ms": 0.2, "auto": 0.7, "blurred 30 ms": 0.8}[lv["D"]]
    return base + (0.05 if lv["A"] == "15" else 0.0) - (0.1 if s == "N3" else 0.0)


def test_sn_formulas_and_the_floor():
    assert A.sn_larger([0.5, 1.0]) == pytest.approx(-10 * math.log10((4 + 1) / 2))
    assert A.sn_larger([0.0]) == A.sn_larger([0.04]) == pytest.approx(-10 * math.log10(625))
    assert A.sn_larger([]) is None
    assert A.sn_nominal([9.0, 11.0]) == pytest.approx(10 * math.log10(100 / 2))
    assert A.sn_nominal([10.0, 10.0]) is None and A.sn_nominal([10.0]) is None


def test_main_effects_find_the_strong_factor(design):
    t = A.row_table(make_rows(design, exposure_strong))
    eff = A.main_effects(t, design, "sn")
    assert eff["D"]["rank"] == 1 and eff["A"]["rank"] == 2
    d = eff["D"]["levels"]
    assert d["sharp 10 ms"] < d["auto"] < d["blurred 30 ms"]
    rec = A.main_effects(t, design, "mean")                            # recall: linear, so exactly 0
    assert rec["B"]["range"] == pytest.approx(0.0, abs=1e-9)          # no effect put in on B
    assert eff["B"]["range"] < eff["D"]["range"] / 10                 # S/N isn't linear: small, not 0


def test_anova_sums_add_up_and_the_weakest_is_pooled(design):
    t = A.row_table(make_rows(design, exposure_strong))
    a = A.anova(t, design)
    assert sum(x["ss"] for x in a["factors"].values()) == pytest.approx(a["total"])   # orthogonal L9
    assert a["pooled"] in ("B", "C") and a["factors"][a["pooled"]]["F"] is None
    assert sum(x["pct"] for x in a["factors"].values()) == pytest.approx(100.0)
    assert a["factors"]["D"]["pct"] > 90


def test_noise_effects_light_and_glasses(design):
    rows = make_rows(design, lambda lv, s: {"N1": 0.9, "N2": 0.7, "N3": 0.3, "N4": 0.5}[s])
    ne = A.noise_effects(rows, design)                 # N1 bright/off, N2 bright/on, N3 dim/on, N4 dim/off
    assert ne["light"]["bright"] == pytest.approx(0.8) and ne["light"]["dim"] == pytest.approx(0.4)
    assert ne["glasses"]["off"] == pytest.approx(0.7) and ne["glasses"]["on"] == pytest.approx(0.5)
    assert ne["interaction"] == pytest.approx(0.0)


def test_a_row_that_misses_its_fps_is_dropped_even_with_the_best_recall(design):
    best = lambda lv, s: 1.0 if lv["C"] == "3" else 0.95
    rows = make_rows(design, best, reaches=lambda lv: 0 if lv["C"] == "3" else 1)
    d = A.decide(A.row_table(rows))
    assert set(d["hard_failed"]) == {1, 6, 8}                          # the /3 rows
    assert d["chosen"] is not None and d["chosen"]["C"] != "3"
    assert "fps not reached in 4 of 4" in d["hard_failed"][1][0]


def test_within_1_db_the_lower_cpu_wins_and_none_passing_is_reported(design):
    recall = lambda lv, s: 0.95 if lv["D"] == "blurred 30 ms" else 0.93
    cpu = lambda lv: {"10": 120.0, "15": 160.0, "28": 230.0}[lv["A"]]
    d = A.decide(A.row_table(make_rows(design, recall, cpu=cpu)))
    assert d["chosen"]["A"] == "10" and not d["over_soft_budget"]      # 0.93 vs 0.95: < 1 dB apart
    low = A.decide(A.row_table(make_rows(design, exposure_strong)))
    assert low["passing"] == [] and low["chosen"] is None and low["fallback"] is not None
    assert low["fallback"]["D"] == "blurred 30 ms"


def test_cpu_tie_goes_to_dip_separation(design):
    recall = lambda lv, s: 0.95
    dip = lambda lv: 15.0 if lv["B"] == "12" else 5.0
    d = A.decide(A.row_table(make_rows(design, recall, dip=dip)))
    assert d["chosen"]["B"] == "12"


def test_prediction_combines_best_levels_and_skips_unreachable_ones(design):
    recall = lambda lv, s: exposure_strong(lv, s) + (0.1 if lv["C"] == "3" else 0.0)
    rows = make_rows(design, recall, reaches=lambda lv: 0 if lv["C"] == "3" else 1,
                     cpu=lambda lv: {"10": 120.0, "15": 160.0, "28": 230.0}[lv["A"]])
    t = A.row_table(rows)
    p = A.predict(t, design)
    assert p["setting"]["D"] == "blurred 30 ms" and p["setting"]["A"] == "15"
    assert p["setting"]["C"] != "3" and "3" not in p["allowed"]["C"]
    cheap = A.predict(t, design, cheap=True)                           # A not significant here
    assert cheap["setting"]["D"] == "blurred 30 ms" and cheap["setting"]["A"] == "10"
    assert cheap["cpu"] < p["cpu"]


def test_report_and_cli(tmp_path, design, capsys):
    rows = make_rows(design, exposure_strong)
    text = A.report(rows, design)
    for part in ("1. Recall per L9 row", "2. Main effects", "3. ANOVA", "4. Noise", "5. Decision rule",
                 "6. Predicted settings", "7. Other responses", "no row passes"):
        assert part in text
    path = tmp_path / "responses.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    assert A.main(["--responses", str(path)]) == 0 and "ANOVA" in capsys.readouterr().out
    assert A.main(["--responses", str(tmp_path / "missing.csv")]) == 1


def test_the_corrected_recall_is_the_default_and_the_old_one_is_optional(design):
    rows = make_rows(design, lambda lv, s: -0.05)                      # wide recall 1.0, corrected ~0
    assert A.row_table(rows)[0]["mean"] == pytest.approx(-0.05)
    assert A.row_table(rows)[0]["sn"] == pytest.approx(A.sn_larger([0.0]))   # below 0: the floor
    assert A.row_table(rows, "recall")[0]["mean"] == 1.0
    assert "wide window" in A.report(rows, design, "recall")


def test_level_means_of_another_response(design):
    rows = make_rows(design, exposure_strong, natural=lambda lv, s: 30.0 if lv["B"] == "12" else 20.0)
    m = A.level_means(rows, design, "natural_rate")
    assert m["B"] == {"5": 20.0, "8": 20.0, "12": 30.0}
    assert len({round(v, 6) for v in m["C"].values()}) == 1            # balanced: no effect on C
