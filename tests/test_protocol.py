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


# --- cue steps (perclos protocol) -------------------------------------------------------------
CUE_YAML = """
name: cues
seed: 3
steps:
  - {say: "warm up", label: present, duration_s: 4}
  - say: "follow the cues"
    label: present
    gap_s: [6, 9]
    warn_s: 2
    cues:
      - {label: eyes_closed, say: "CLOSE your eyes", hold_s: [1, 2, 3]}
      - {label: look_down, say: "Look DOWN at the keyboard", hold_s: [3]}
"""


def test_cue_step_has_every_hold_in_random_order_with_gaps_in_range(tmp_path):
    f = tmp_path / "cues.yaml"
    f.write_text(CUE_YAML)
    step = load_protocol(str(f)).steps[1]
    got = sorted((c.label, round(c.end - c.start, 6)) for c in step.cues)
    assert got == [("eyes_closed", 1), ("eyes_closed", 2), ("eyes_closed", 3), ("look_down", 3)]
    ends = [0.0] + [c.end for c in step.cues]
    gaps = [c.start - e for c, e in zip(step.cues, ends)] + [step.duration_s - step.cues[-1].end]
    assert all(6 <= g <= 9 for g in gaps)
    orders = {tuple(c.end - c.start for c in load_protocol(str(f)).steps[1].cues)}
    f.write_text(CUE_YAML.replace("seed: 3", "seed: 4"))
    orders.add(tuple(c.end - c.start for c in load_protocol(str(f)).steps[1].cues))
    assert len(orders) == 2                                          # the order is shuffled


def test_cue_step_warns_beeps_and_writes_an_interval_label_per_action(tmp_path):
    f = tmp_path / "cues.yaml"
    f.write_text(CUE_YAML)
    p = load_protocol(str(f))
    r, store, out, beeps, clock = run(tmp_path, p)
    assert r.run()["status"] == "completed"
    start2 = p.prepare_s + 4
    cues = p.steps[1].cues
    rows = db_rows(store, "SELECT label, ts_start, ts_end FROM labels WHERE label != 'present' ORDER BY ts_start")
    assert [x["label"] for x in rows] == [c.label for c in cues]
    assert [x["ts_start"] for x in rows] == pytest.approx([1_000_000 + start2 + c.start for c in cues])
    assert [x["ts_end"] for x in rows] == pytest.approx([1_000_000 + start2 + c.end for c in cues])
    # step 1 start, then per action: start beep, stop beep, second stop beep 0.3 s later; then "done"
    expected = [p.prepare_s]
    for c in cues:
        expected += [start2 + c.start, start2 + c.end, start2 + c.end + 0.3]
    expected.append(start2 + p.steps[1].duration_s)
    assert beeps == pytest.approx(expected)
    text = out.getvalue()
    assert text.count("next: CLOSE your eyes") == 3 and "next: Look DOWN at the keyboard for 3 s" in text


@pytest.mark.parametrize("step, message", [
    ('{say: x, label: present, gap_s: [6, 9], cues: []}', "non-empty"),
    ('{say: x, label: present, gap_s: [1, 9], warn_s: 2, cues: [{label: look_down, say: y, hold_s: [3]}]}', "warn_s"),
    ('{say: x, label: present, gap_s: [6, 9], cues: [{label: nap, say: y, hold_s: [3]}]}', "cue label"),
    ('{say: x, label: present, gap_s: [6, 9], cues: [{label: look_down, say: y, hold_s: [0]}]}', "hold_s"),
    ('{say: x, label: present, gap_s: [6, 9], cues: [{label: look_down, hold_s: [3]}]}', "label, say and hold_s"),
])
def test_bad_cue_steps_give_clear_errors(tmp_path, step, message):
    f = tmp_path / "bad.yaml"
    f.write_text(f"name: bad\nsteps:\n  - {step}\n")
    with pytest.raises(ProtocolError, match=message):
        load_protocol(str(f))


def test_perclos_yaml_loads():
    p = load_protocol("perclos")
    assert p.name == "perclos" and p.grace_s == 0.5
    assert [s.label for s in p.steps] == ["present", "present", "heavy_blinks", "normal_blinks"]
    cues = p.steps[1].cues
    closed = sorted(round(c.end - c.start) for c in cues if c.label == "eyes_closed")
    assert closed == [2, 2, 2, 3, 3, 3, 4, 4, 4]                    # CLAUDE.md: closed 2, 3 and 4 s
    assert [round(c.end - c.start) for c in cues if c.label == "look_down"] == [3, 3, 3]
    assert p.steps[2].duration_s == 30 and p.steps[3].duration_s == 60
    assert 4 * 60 < p.total_s < 7 * 60


def test_pipeline_yaml_loads():
    p = load_protocol("pipeline")
    assert p.name == "pipeline" and p.grace_s == 0.8                # blink reaction time
    assert [s.label for s in p.steps] == ["normal_blinks", "still", "look_away", "present",
                                          "look_away", "present", "present"]
    assert p.steps[0].duration_s == 50 and p.steps[1].duration_s == 20   # warm-up first: ~25
                                                                    # natural blinks, as many as cued
    beeps = p.steps[-1]
    assert beeps.beep_label == "blink" and len(beeps.beep_offsets) == 25  # the ground truth
    assert beeps.duration_s < 105                                   # 26 gaps of at most 4 s
    assert "eyes open" not in beeps.say                             # no holding blinks back
    assert 2.5 * 60 < p.total_s < 3.5 * 60                          # ~3.1 min per Taguchi run


# --- speech (espeak) ------------------------------------------------------------------------
from analytics.protocol import Speaker  # noqa: E402


class FakeProc:
    def __init__(self, argv, **kw):
        self.argv, self.done, self.terminated = argv, False, False

    def poll(self):
        return 0 if self.done else None

    def terminate(self):
        self.terminated = True

    def wait(self):
        self.done = True


def test_speaker_runs_espeak_with_the_text_and_cuts_off_the_previous_cue():
    procs = []
    sp = Speaker(exe="/usr/bin/espeak-ng", popen=lambda argv, **kw: procs.append(FakeProc(argv)) or procs[-1],
                 delay=0)
    sp("Hold still", wait=False)
    import time
    deadline = time.monotonic() + 2
    while not procs and time.monotonic() < deadline:
        time.sleep(0.01)
    assert procs[0].argv == ["/usr/bin/espeak-ng", "-s", "160", "Hold still"]   # argv, not a shell
    sp("Turn left", wait=True)
    assert procs[0].terminated and procs[1].argv[-1] == "Turn left"


def test_speaker_without_espeak_does_nothing():
    calls = []
    Speaker(exe=None, popen=lambda *a, **k: calls.append(a))("Hold still", wait=True)
    assert calls == []


def test_runner_speaks_each_step_short_cue_or_its_text(tmp_path):
    p = proto(("present", 10), ("still", 10))
    p.steps[1].speak = "Hold still"
    said = []
    r, *_ = run(tmp_path, p, speak_fn=said.append)
    r.run()
    assert said == ["Get ready", "do present", "Hold still", "Done"]


def test_pipeline_yaml_has_short_spoken_cues():
    p = load_protocol("pipeline")
    assert [s.speak for s in p.steps] == ["Blink normally", "Hold still", "Turn left", "Back",
                                          "Turn right", "Back", "Blink once at each beep"]
