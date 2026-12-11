"""Tests for analytics/studies/pipeline/taguchi.py: the real l9.yaml, temporary results and
order files, and fakes for the tracker, protocol, calibration and camera. No camera, no images."""

import itertools
import sqlite3

import numpy as np
import pytest
import yaml

from analytics.studies.pipeline.taguchi import (DesignError, Sitting, done_runs, load_design,
                                                read_results, run_settings, set_args,
                                                sitting_order, status)
from tracker.main import apply_overrides


@pytest.fixture
def design():
    return load_design()


def test_l9_is_orthogonal(design):
    array = design["array"]
    for col in range(4):
        assert sorted(row[col] for row in array) == [1, 1, 1, 2, 2, 2, 3, 3, 3]
    for a, b in itertools.combinations(range(4), 2):                   # every pair of levels once
        assert sorted((row[a], row[b]) for row in array) == sorted(itertools.product((1, 2, 3), repeat=2))


def test_design_levels_match_the_plan(design):
    assert design["fixed"] == {"camera.width": 1920, "camera.height": 1080,
                               "camera.fourcc": "MJPG", "camera.fps": 30}
    f = design["factors"]
    assert f["A"]["levels"] == [10, 15, 28] and f["B"]["levels"] == [5, 8, 12]
    assert f["C"]["levels"] == [3, 6, 9]
    assert f["D"]["labels"] == ["sharp 10 ms", "auto", "blurred 30 ms"]
    assert [lv.get("exposure_time_absolute") for lv in f["D"]["levels"]] == [100, None, 300]
    assert all(lv["exposure_dynamic_framerate"] == 0 for lv in f["D"]["levels"])   # full fps in all
    assert set(design["noise"]) == {"N1", "N2", "N3", "N4"}
    noise = design["noise"]                                             # light x glasses, all 4
    assert noise["N3"] == {"light": "dim", "glasses": "on"}
    assert sorted((c["light"], c["glasses"]) for c in noise.values()) == sorted(
        itertools.product(("bright", "dim"), ("off", "on")))
    assert run_settings(design, 8)["A"] == 28 and run_settings(design, 8)["C"] == 3


def test_unbalanced_array_is_refused(tmp_path, design):
    bad = dict(design, array=[[1, 1, 1, 1]] * 9)
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(bad))
    with pytest.raises(DesignError):
        load_design(p)


def test_set_args_reach_the_config_with_controls_in_order(design):
    base = {"camera": {"width": 640, "height": 480, "fourcc": "YUYV", "fps": 30,
                       "controls": {"auto_exposure": 3, "exposure_dynamic_framerate": 0, "gain": 0}},
            "pipeline": {"fps": 10, "eye_fps": 15, "downsample": 2}}
    cfg = apply_overrides(base, set_args(design, 8))                   # eye 28, face 8, /3, blurred
    assert (cfg["camera"]["width"], cfg["camera"]["height"], cfg["camera"]["fourcc"]) == (1920, 1080, "MJPG")
    assert cfg["pipeline"] == {"fps": 8, "eye_fps": 28, "downsample": 3}
    assert list(cfg["camera"]["controls"].items()) == [                # auto_exposure first: manual
        ("auto_exposure", 1), ("exposure_dynamic_framerate", 0),       # exposure_time is refused
        ("exposure_time_absolute", 300), ("gain", 0)]                  # while auto is still on
    cfg2 = apply_overrides(base, set_args(design, 2))                  # auto: no leftover exposure time
    assert cfg2["camera"]["controls"] == {"auto_exposure": 3, "exposure_dynamic_framerate": 0, "gain": 0}


def test_order_is_random_and_saved(tmp_path):
    orders = tmp_path / "orders.json"
    o1 = sitting_order("N1", orders, np.random.default_rng(1))
    assert sorted(o1) == list(range(1, 10)) and o1 != list(range(1, 10))
    assert sitting_order("N1", orders, np.random.default_rng(99)) == o1   # saved: same on resume
    assert sitting_order("N2", orders, np.random.default_rng(2)) != o1    # each sitting its own


class Fakes:
    """Fake tracker/protocol/camera. The protocol 'completes' a session per run."""
    def __init__(self, tmp_path, abort_at=None):
        self.log, self.session, self.abort_at = [], 100, abort_at
        self.db = tmp_path / "s.db"
        with sqlite3.connect(self.db) as db:
            db.execute("CREATE TABLE IF NOT EXISTS signals (ts REAL, session_id INTEGER, detector TEXT, name TEXT, "
                       "value REAL, latency_ms REAL)")

    def start(self, sets):
        self.log.append(("start", tuple(sets)))
        return object()

    def protocol(self):
        self.session += 1
        n = sum(1 for e in self.log if e[0] == "protocol") + 1
        self.log.append(("protocol", self.session))
        with sqlite3.connect(self.db) as db:
            db.executemany("INSERT INTO signals VALUES (0, ?, 'presence', 'face_h_px', ?, 1)",
                           [(self.session, v) for v in (80, 90, 100)])
        status = "aborted" if n == self.abort_at else "completed"
        return {"status": status, "session_id": self.session, "run_id": self.session}

    def sitting(self, tmp_path, design, ask=None, ready=lambda *_: True, light=None, out=None,
                speak=lambda text: None):
        ask = ask or (lambda prompt="": self.log.append(("ask", prompt)))
        return Sitting("N1", design, self.db, results=tmp_path / "r.csv", orders=tmp_path / "o.json",
                       start=self.start, ready=ready, protocol=self.protocol,
                       stop=lambda p: self.log.append(("stop", p is not None)),
                       calibrate=lambda: self.log.append(("calibrate",)),
                       restore=lambda: self.log.append(("restore",)),
                       light=light, chash=lambda sets: "h" + str(len(sets)), ask=ask,
                       out=out or (lambda *_: None), speak=speak,
                       sleep=lambda s: self.log.append(("sleep", s)),
                       rng=np.random.default_rng(5))


def test_full_sitting_runs_all_nine_in_order_with_one_calibration(tmp_path, design):
    f = Fakes(tmp_path)
    rows = f.sitting(tmp_path, design).run()
    order = sitting_order("N1", tmp_path / "o.json")
    assert [r["run"] for r in rows] == order
    assert [e[0] for e in f.log].count("calibrate") == 1                # once per sitting ...
    assert f.log.index(("calibrate",)) < [e[0] for e in f.log].index("protocol")   # ... before run 1
    assert f.log[-1] == ("restore",)                                     # camera back to auto
    starts = [e[1] for e in f.log if e[0] == "start"]
    assert starts[0] == tuple(set_args(design, order[0]))
    saved = read_results(tmp_path / "r.csv")
    assert len(saved) == 9 and done_runs("N1", tmp_path / "r.csv") == set(range(1, 10))
    assert saved[0]["face_px_full"] == str(90.0 * run_settings(design, order[0])["C"])  # median x downsample


def test_aborted_protocol_stops_the_sitting_and_resume_skips_done_runs(tmp_path, design):
    f = Fakes(tmp_path, abort_at=3)
    rows = f.sitting(tmp_path, design).run()
    assert [r["status"] for r in rows] == ["completed", "completed", "aborted"]
    assert f.log[-1] == ("restore",)
    assert len(done_runs("N1", tmp_path / "r.csv")) == 2
    f2 = Fakes(tmp_path)
    rows2 = f2.sitting(tmp_path, design).run()
    order = sitting_order("N1", tmp_path / "o.json")
    assert [r["run"] for r in rows2] == order[2:]                        # the aborted run is redone
    assert "N1: 9/9" in status(design, tmp_path / "r.csv")


def test_ctrl_c_at_the_prompt_stops_tracker_and_restores_camera(tmp_path, design):
    f = Fakes(tmp_path)
    calls = {"n": 0}

    def ask(*_):
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt
    rows = f.sitting(tmp_path, design, ask=ask).run()
    assert len(rows) == 1 and f.log[-1] == ("restore",)


def test_tracker_that_does_not_come_up_is_an_error_and_restores(tmp_path, design):
    f = Fakes(tmp_path)
    with pytest.raises(RuntimeError, match="didn't come up"):
        f.sitting(tmp_path, design, ready=lambda *_: False).run()
    assert ("stop", True) in f.log and f.log[-1] == ("restore",)
    assert read_results(tmp_path / "r.csv") == []


def test_unknown_sitting_is_refused(tmp_path, design):
    with pytest.raises(DesignError):
        Sitting("N5", design, tmp_path / "s.db")


def test_config_starts_the_camera_on_auto_exposure():
    from tracker.pipeline import load_config
    controls = load_config()["camera"]["controls"]
    assert list(controls)[0] == "auto_exposure" and controls["auto_exposure"] == 3
    assert controls["exposure_dynamic_framerate"] == 0 and controls["gain"] == 0


def test_cli_refuses_while_a_session_is_open(tmp_path, monkeypatch, capsys):
    from analytics.studies.pipeline import taguchi
    from tracker.store import Store
    store = Store(tmp_path / "s.db")
    store.start_session("work")
    monkeypatch.setattr("tracker.pipeline.load_config", lambda: {"store": {"path": str(store.path)}})
    assert taguchi.main(["run", "--sitting", "N1"]) == 1
    assert "still open" in capsys.readouterr().err


def test_light_is_measured_after_enter_and_before_the_tracker(tmp_path, design):
    f = Fakes(tmp_path)

    def light():
        f.log.append(("light",))
        return {"level": 140.0, "clipped": 0.0}
    f.sitting(tmp_path, dict(design, light_boundary=80), light=light).run()
    kinds = [e[0] for e in f.log]
    assert kinds.count("light") == 9 and "sleep" not in kinds           # all bright: one reading each
    assert kinds.index("ask") < kinds.index("light") < kinds.index("start")   # seated, camera free
    assert [r["light_level"] for r in read_results(tmp_path / "r.csv")] == ["140.0"] * 9


def test_light_mismatch_is_measured_again_and_the_second_reading_saved(tmp_path, design):
    f, lines = Fakes(tmp_path), []
    levels = iter([20.0, 140.0] + [140.0] * 8)                          # a dark first reading
    f.sitting(tmp_path, dict(design, light_boundary=80),
              light=lambda: {"level": next(levels), "clipped": 0.0}, out=lines.append).run()
    assert ("sleep", 2.0) in f.log and not any(x.startswith("WARNING") for x in lines)
    assert [e[0] for e in f.log].count("ask") == 9                      # no extra question
    assert read_results(tmp_path / "r.csv")[0]["light_level"] == "140.0"


def test_persistent_light_mismatch_warns_and_asks_before_running(tmp_path, design):
    f, lines, said = Fakes(tmp_path), [], []
    levels = iter([40.0, 40.0] + [140.0] * 8)
    f.sitting(tmp_path, dict(design, light_boundary=80), out=lines.append, speak=said.append,
              light=lambda: {"level": next(levels), "clipped": 0.0}).run()   # N1 expects bright
    warnings = [x for x in lines if x.startswith("WARNING")]
    assert len(warnings) == 1 and "expects bright" in warnings[0]
    asks = [e[1] for e in f.log if e[0] == "ask"]
    assert len(asks) == 10 and "run anyway" in asks[1]                 # asked before run 1 starts
    assert f.log.index(("ask", asks[1])) < [e[0] for e in f.log].index("start")
    assert "Light reads dim. Sit still facing the screen." in said
    assert any(x.startswith("Warning. The room is dim") for x in said)
    assert read_results(tmp_path / "r.csv")[0]["light_level"] == "40.0"


def test_ctrl_c_at_the_light_question_starts_no_tracker(tmp_path, design):
    f = Fakes(tmp_path)

    def ask(prompt=""):
        if "anyway" in prompt:
            raise KeyboardInterrupt
    rows = f.sitting(tmp_path, dict(design, light_boundary=80), ask=ask,
                     light=lambda: {"level": 10.0, "clipped": 0.0}).run()
    assert rows == [] and "start" not in [e[0] for e in f.log] and f.log[-1] == ("restore",)


def test_sitting_speaks_run_prompts(tmp_path, design):
    f, said = Fakes(tmp_path), []
    f.sitting(tmp_path, dict(design, light_boundary=50),
              light=lambda: {"level": 60.0, "clipped": 0.0}, speak=said.append).run()
    assert said[0] == "Run 1 of 9. Press Enter when ready." and said[1] == "Light bright"
    assert said[-1] == "Sitting complete. Thank you."


def test_redo_runs_only_that_run_and_replaces_the_old_row_after_it_completes(tmp_path, design):
    f = Fakes(tmp_path)
    f.sitting(tmp_path, design).run()                                   # the full sitting
    f2 = Fakes(tmp_path)
    f2.session = 200
    rows = f2.sitting(tmp_path, design).run(redo=5)
    assert [r["run"] for r in rows] == [5]
    assert [e[1] for e in f2.log if e[0] == "start"] == [tuple(set_args(design, 5))]
    saved = read_results(tmp_path / "r.csv")
    run5 = [(r["status"], r["session_id"]) for r in saved if r["run"] == "5"]
    assert run5 == [("replaced", run5[0][1]), ("completed", "201")]     # old kept, new counts
    assert done_runs("N1", tmp_path / "r.csv") == set(range(1, 10))
    assert "N1: 9/9 runs done" in status(design, tmp_path / "r.csv")
    assert "redone [5]" in status(design, tmp_path / "r.csv")


def test_aborted_redo_keeps_the_old_row(tmp_path, design):
    f = Fakes(tmp_path)
    f.sitting(tmp_path, design).run()
    rows = Fakes(tmp_path, abort_at=1).sitting(tmp_path, design).run(redo=5)
    assert rows[0]["status"] == "aborted"
    saved = [r["status"] for r in read_results(tmp_path / "r.csv") if r["run"] == "5"]
    assert saved == ["completed", "aborted"] and 5 in done_runs("N1", tmp_path / "r.csv")


def test_redo_of_a_run_not_done_is_refused(tmp_path, design):
    f = Fakes(tmp_path)
    with pytest.raises(ValueError, match="nothing to redo"):
        f.sitting(tmp_path, design).run(redo=5)
    assert "start" not in [e[0] for e in f.log]
