"""Tests for analytics/protocol.py: fake clocks, temporary store, no camera, no sound."""

import io
import sqlite3

import pytest

from analytics.protocol import (Protocol, ProtocolError, Runner, Step, add_label, beep,
                                load_protocol, tracker_running)
from tracker.store import SessionError, Store


class FakeClock:
    """sleep() advances time instead of waiting. wall = 1,000,000 + mono."""
    def __init__(self, slow_print=0.0):
        self.t = 0.0
        self.slept = 0.0

    def mono(self):
        return self.t

    def wall(self):
        return 1_000_000.0 + self.t

    def sleep(self, s):
        self.t += s
        self.slept += s


def proto(*steps, prepare=5.0, grace=3.0):
    return Protocol("test", "a test", [Step(f"do {l}", l, d) for l, d in steps],
                    prepare_s=prepare, grace_s=grace)


def run(tmp_path, p, clock=None, **kw):
    clock = clock or FakeClock()
    store = Store(tmp_path / "p.db")
    out = io.StringIO()
    beeps = []
    r = Runner(p, store, out=out, beep_fn=lambda: beeps.append(clock.t),
               mono=clock.mono, wall=clock.wall, sleep=clock.sleep, **kw)
    return r, store, out, beeps, clock


def db_rows(store, sql):
    db = sqlite3.connect(store.path)
    db.row_factory = sqlite3.Row
    return [dict(r) for r in db.execute(sql)]


# --- protocol files ---------------------------------------------------------------
def test_presence_yaml_loads():
    p = load_protocol("presence")
    assert p.name == "presence" and len(p.steps) == 8
    assert p.total_s == 236 and p.prepare_s == 10 and p.grace_s == 3
    assert {s.label for s in p.steps} == {"present", "absent"}
    short = [s for s in p.steps if s.label == "absent" and s.duration_s < 10]
    assert short, "needs a short absence (< 10 s) that must NOT become an absent event"


@pytest.mark.parametrize("yaml_text, message", [
    ("steps: []", "non-empty list"),
    ("steps:\n  - {say: x, duration_s: 5}", "missing label"),
    ("steps:\n  - {say: x, label: teleport, duration_s: 5}", "unknown label 'teleport'"),
    ("steps:\n  - {say: x, label: present, duration_s: 0}", "duration_s must be a number > 0"),
    ("prepare_s: -1\nsteps:\n  - {say: x, label: present, duration_s: 5}", "prepare_s must be >= 0"),
])
def test_bad_protocol_files_give_clear_errors(tmp_path, yaml_text, message):
    f = tmp_path / "bad.yaml"
    f.write_text(yaml_text)
    with pytest.raises(ProtocolError, match=message):
        load_protocol(str(f))


def test_unknown_protocol_lists_available():
    with pytest.raises(ProtocolError, match="available: .*presence"):
        load_protocol("nope")


# --- timeline -----------------------------------------------------------------------
def test_full_run_writes_exact_planned_labels(tmp_path):
    r, store, out, beeps, clock = run(tmp_path, proto(("present", 60), ("absent", 30), ("present", 45)))
    res = r.run()
    assert res["status"] == "completed"
    w = 1_000_000.0
    assert res["labels"] == [("present", w + 5, w + 65), ("absent", w + 65, w + 95),
                             ("present", w + 95, w + 140)]
    rows = db_rows(store, "SELECT * FROM labels ORDER BY ts_start")
    assert [(x["label"], x["ts_start"], x["ts_end"], x["source"], x["run_id"]) for x in rows] == \
           [(l, a, b, "protocol", res["run_id"]) for l, a, b in res["labels"]]
    assert all(x["session_id"] == res["session_id"] for x in rows)
    assert beeps == [5.0, 65.0, 95.0, 140.0]          # one per step + "done"
    assert "[2/3]  do absent" in out.getvalue()


def test_slow_announcements_dont_shift_later_steps(tmp_path):
    clock = FakeClock()
    r, store, out, beeps, clock = run(tmp_path, proto(("present", 10), ("absent", 10), ("present", 10)),
                                      clock=clock)
    r.beep = lambda: setattr(clock, "t", clock.t + 0.7)   # every beep takes 0.7 s
    res = r.run()
    w = 1_000_000.0
    assert [l[1:] for l in res["labels"]] == [(w + 5, w + 15), (w + 15, w + 25), (w + 25, w + 35)]


def test_session_and_run_rows(tmp_path):
    r, store, out, beeps, clock = run(tmp_path, proto(("present", 10)))
    res = r.run()
    s = store.get_session(res["session_id"])
    assert s["topic"] == "protocol: test" and s["ended"] == 1_000_015.0
    run_row = db_rows(store, "SELECT * FROM protocol_runs")[0]
    assert (run_row["status"], run_row["grace_s"], run_row["started"], run_row["ended"]) == \
           ("completed", 3.0, 1_000_000.0, 1_000_015.0)


def test_ctrl_c_saves_partial_step_and_marks_aborted(tmp_path):
    clock = FakeClock()
    r, store, out, beeps, clock = run(tmp_path, proto(("present", 10), ("absent", 10), ("present", 10)),
                                      clock=clock)

    def sleep(s):
        clock.t += s
        if clock.t >= 27.0:                           # Ctrl+C 2 s into step 3
            raise KeyboardInterrupt
    r.sleep = sleep
    res = r.run()
    w = 1_000_000.0
    assert res["status"] == "aborted"
    assert res["labels"] == [("present", w + 5, w + 15), ("absent", w + 15, w + 25),
                             ("present", w + 25, w + 27)]
    assert db_rows(store, "SELECT status FROM protocol_runs")[0]["status"] == "aborted"
    assert store.open_session() is None               # session closed too
    assert "aborted" in out.getvalue()


def test_ctrl_c_during_countdown_saves_no_labels(tmp_path):
    clock = FakeClock()
    r, store, out, beeps, clock = run(tmp_path, proto(("present", 10)), clock=clock)

    def sleep(s):
        raise KeyboardInterrupt
    r.sleep = sleep
    res = r.run()
    assert res["status"] == "aborted" and res["labels"] == []
    assert store.open_session() is None


def test_refuses_when_a_session_is_open(tmp_path):
    r, store, out, beeps, clock = run(tmp_path, proto(("present", 10)))
    store.start_session("mine")
    with pytest.raises(SessionError, match="still open"):
        r.run()
    assert db_rows(store, "SELECT * FROM protocol_runs") == []


def test_tracker_running_uses_health_rows(tmp_path):
    store = Store(tmp_path / "h.db")
    assert tracker_running(store.path, 1000.0) is False      # no health table yet
    db = sqlite3.connect(store.path)
    with db:
        db.execute("CREATE TABLE health (ts REAL)")
        db.execute("INSERT INTO health VALUES (990.0)")
    assert tracker_running(store.path, 1000.0) is True        # 10 s old
    assert tracker_running(store.path, 1030.0) is False       # 40 s old


def test_cli_refuses_without_tracker(tmp_path, monkeypatch, capsys):
    import analytics.protocol as proto_mod
    monkeypatch.setattr("tracker.pipeline.load_config", lambda: {"store": {"path": str(tmp_path / "c.db")}})
    assert proto_mod.main(["presence"]) == 1
    assert "python -m tracker.main" in capsys.readouterr().err


def test_beep_rings_bell_and_survives_without_aplay(monkeypatch):
    out = io.StringIO()
    monkeypatch.setattr("shutil.which", lambda name: None)
    beep(out)
    assert out.getvalue() == "\a"


def test_add_label_instant(tmp_path):
    store = Store(tmp_path / "i.db")
    add_label(store.path, "blink", 5.0, None, None, "hotkey")
    assert db_rows(store, "SELECT label, ts_end, run_id FROM labels") == \
           [{"label": "blink", "ts_end": None, "run_id": None}]


def test_look_away_yaml_loads():
    p = load_protocol("look_away")
    assert len(p.steps) == 10 and p.grace_s == 2
    assert {s.label for s in p.steps} == {"present", "look_away", "still"}
    assert any(s.label == "still" and s.duration_s >= 20 for s in p.steps)
    assert any(s.label == "look_away" and s.duration_s < 5 for s in p.steps)     # must NOT fire


# --- beep steps (blink protocol) ----------------------------------------------------------
BEEP_YAML = """
name: beeps
seed: 7
steps:
  - {say: "warm up", label: present, duration_s: 4}
  - {say: "blink at each beep", label: present, beeps: 5, gap_s: [2, 5], beep_label: blink}
"""


def test_beep_step_gaps_are_random_within_range_and_set_the_duration(tmp_path):
    f = tmp_path / "beeps.yaml"
    f.write_text(BEEP_YAML)
    step = load_protocol(str(f)).steps[1]
    gaps = [b - a for a, b in zip([0.0] + step.beep_offsets, step.beep_offsets + [step.duration_s])]
    assert len(step.beep_offsets) == 5 and len(gaps) == 6           # a gap after the last beep too
    assert all(2 <= g <= 5 for g in gaps) and len(set(round(g, 3) for g in gaps)) > 1
    assert load_protocol(str(f)).steps[1].beep_offsets == step.beep_offsets   # seed: repeatable


def test_beep_step_writes_an_instant_label_at_each_beep(tmp_path):
    f = tmp_path / "beeps.yaml"
    f.write_text(BEEP_YAML)
    p = load_protocol(str(f))
    r, store, out, beeps, clock = run(tmp_path, p)
    result = r.run()
    offs = p.steps[1].beep_offsets
    start2 = p.prepare_s + 4                                        # beep step starts after warm-up
    rows = db_rows(store, "SELECT label, ts_start, ts_end FROM labels ORDER BY ts_start, id")
    instants = [x for x in rows if x["ts_end"] is None]
    assert [x["label"] for x in instants] == ["blink"] * 5
    assert [x["ts_start"] for x in instants] == pytest.approx([1_000_000 + start2 + o for o in offs])
    # beeps: step 1 start, the 5 blink beeps (no extra beep when the beep step starts), "done"
    assert beeps == pytest.approx([p.prepare_s] + [start2 + o for o in offs] + [start2 + p.steps[1].duration_s])
    intervals = [x for x in rows if x["ts_end"] is not None]
    assert [x["label"] for x in intervals] == ["present", "present"] and result["status"] == "completed"


@pytest.mark.parametrize("step, message", [
    ('{say: x, label: present, beeps: 0, gap_s: [2, 5], beep_label: blink}', "beeps"),
    ('{say: x, label: present, beeps: 3, gap_s: [5, 2], beep_label: blink}', "gap_s"),
    ('{say: x, label: present, beeps: 3, gap_s: [2, 5], beep_label: wink}', "beep_label"),
    ('{say: x, label: present, beeps: 3, gap_s: [2, 5]}', "missing beep_label"),
])
def test_bad_beep_steps_give_clear_errors(tmp_path, step, message):
    f = tmp_path / "bad.yaml"
    f.write_text(f"name: bad\nsteps:\n  - {step}\n")
    with pytest.raises(ProtocolError, match=message):
        load_protocol(str(f))


def test_blink_yaml_loads():
    p = load_protocol("blink")
    assert p.name == "blink" and p.grace_s == 0.8
    beep_steps = [s for s in p.steps if s.beep_offsets]
    assert len(beep_steps) == 1 and beep_steps[0].beep_label == "blink"
    assert len(beep_steps[0].beep_offsets) == 30                   # CLAUDE.md: 30 beeps
    assert 31 * 2 <= beep_steps[0].duration_s <= 31 * 5            # random 2-5 s gaps
