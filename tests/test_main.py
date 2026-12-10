"""Tests for tracker/main.py: fake camera, fake detector, fake clocks, temporary store."""

import threading
import time

import numpy as np
import pytest

from tracker.main import Tracker
from tracker.store import Store

CFG = {"pipeline": {"width": 32, "height": 24, "fps": 200},
       "events": {"presence": {"present_after_s": 3, "absent_after_s": 10,
                               "flicker_tolerance_s": 0.5, "max_gap_s": 2}}}


class FakeClock:
    """wall = 1_000_000 + mono, so conversions are easy to check."""
    def __init__(self):
        self.mono_now = 0.0

    def mono(self):
        return self.mono_now

    def wall(self):
        return 1_000_000.0 + self.mono_now


def make(tmp_path):
    clock = FakeClock()
    store = Store(tmp_path / "t.db")
    logs = []
    tr = Tracker(CFG, store=store, detectors=[], wall=clock.wall, mono=clock.mono, log=logs.append)
    return tr, store, clock, logs


def feed(tr, clock, start, end, present, fps=10):
    for i in range(round((end - start) * fps)):
        ts = start + i / fps
        clock.mono_now = ts
        tr.handle_result({"ts": ts, "results": {"presence": {"present": present}}})


def test_present_event_stored_with_wall_clock_time(tmp_path):
    tr, store, clock, logs = make(tmp_path)
    feed(tr, clock, 0.0, 4.0, True)
    ev = store.events(None)
    assert [(e["event"], e["ts"], e["source"]) for e in ev] == [("present", 1_000_000.0, "camera")]
    assert tr.stats()["events"] == 1 and tr.stats()["state"] == "present"
    assert tr.frames == 40
    assert "present" in logs[0] and "no session" in logs[0]


def test_backdated_event_converted_with_current_offset(tmp_path):
    tr, store, clock, _ = make(tmp_path)
    feed(tr, clock, 100.0, 104.0, True)          # present from mono 100, confirmed at 103
    assert store.events(None)[0]["ts"] == 1_000_100.0


def camera_events(store, sid):
    return [e["event"] for e in store.events(sid) if e["source"] == "camera"]


def test_events_get_the_open_manual_session(tmp_path):
    tr, store, clock, logs = make(tmp_path)
    sid = store.start_session("algebra", ts=999_999.0)["id"]
    feed(tr, clock, 0.0, 4.0, True)
    feed(tr, clock, 4.0, 15.0, False)
    # state was still unknown when the session was noticed: no snapshot
    assert camera_events(store, sid) == ["present", "absent"]
    assert f"session {sid}" in logs[-1]


def test_session_change_from_cli_noticed_within_2_s(tmp_path):
    tr, store, clock, _ = make(tmp_path)
    feed(tr, clock, 0.0, 4.0, True)               # present, no session
    sid = store.start_session("later", ts=1_000_004.0)["id"]   # CLI in another process
    feed(tr, clock, 4.0, 6.1, True)               # > 2 s later: refreshed
    feed(tr, clock, 6.1, 17.0, False)             # absent -> should carry the session
    assert [e["event"] for e in store.events(None)] == ["present"]
    # snapshot of the camera state at session start, then the real absent event
    assert camera_events(store, sid) == ["present", "absent"]


def test_snapshot_records_camera_state_at_session_start(tmp_path):
    tr, store, clock, logs = make(tmp_path)
    feed(tr, clock, 0.0, 4.0, True)               # confirmed present, no session
    started = store.start_session("reading", ts=1_000_003.5)
    feed(tr, clock, 4.0, 6.5, True)               # tracker notices within 2 s
    ev = store.events(started["id"])
    assert [(e["source"], e["event"], e["ts"]) for e in ev] == [
        ("session", "session_start", 1_000_003.5),
        ("camera", "present", 1_000_003.5)]       # timed at the session start
    assert "state at start of session" in logs[-1]
    feed(tr, clock, 6.5, 10.0, True)              # no second snapshot for the same session
    assert camera_events(store, started["id"]) == ["present"]


def test_frames_without_presence_are_counted_but_ignored(tmp_path):
    tr, store, clock, _ = make(tmp_path)
    tr.handle_result({"ts": 0.0, "results": {}})
    assert tr.frames == 1 and store.events(None) == []


class FakeCamera:
    def __init__(self):
        self.started = self.stopped = False
        self.seq = 0

    def start(self):
        self.started = True
        return self

    def stop(self):
        self.stopped = True

    def stats(self):
        return {"captured": self.seq, "dropped": 0, "read_errors": 0}

    def get_latest(self, out=None):
        self.seq += 1
        if out is None:
            out = np.zeros((480, 640, 3), np.uint8)
        return out, time.monotonic(), self.seq


class AlwaysFace:
    name = "presence"

    def process(self, frame, ts, ctx=None):
        return {"present": True, "confidence": 0.9, "faces": 1, "box": (1, 1, 5, 5), "ms": 0.1}


def test_start_runs_pipeline_thread_and_stop_releases_camera(tmp_path):
    cams = []

    def factory():
        cams.append(FakeCamera())
        return cams[-1]

    tr = Tracker(CFG, camera_factory=factory, detectors=[AlwaysFace()],
                 store=Store(tmp_path / "t.db"), log=lambda *_: None).start()
    deadline = time.monotonic() + 2
    while tr.frames < 20 and time.monotonic() < deadline:
        time.sleep(0.01)
    tr.stop()
    assert tr.frames >= 20
    assert cams[0].started and cams[0].stopped
    assert tr.pipeline._thread is None


# --- look_away (1b) ---------------------------------------------------------------------
LA_CFG = {**CFG,
          "detectors": {"headpose": {"enabled": True, "screen": {"yaw": [-20, 20], "pitch": [-10, 15]}}},
          "events": {**CFG["events"], "look_away": {"away_after_s": 5, "back_after_s": 1,
                                                    "flicker_tolerance_s": 0.5, "max_gap_s": 2}}}


def feed_head(tr, clock, start, end, yaw, fps=10, face=True):
    for i in range(round((end - start) * fps)):
        ts = start + i / fps
        clock.mono_now = ts
        r = {"presence": {"present": face}}
        if face:
            r["headpose"] = {"ok": True, "yaw": yaw, "pitch": 0.0}
        tr.handle_result({"ts": ts, "results": r})


def make_la(tmp_path, cfg=LA_CFG):
    clock = FakeClock()
    store = Store(tmp_path / "la.db")
    logs = []
    return Tracker(cfg, store=store, detectors=[], wall=clock.wall, mono=clock.mono, log=logs.append), \
        store, clock, logs


def look_aways(store):
    return [(e["ts"], e["value"]) for e in store.events(None) if e["event"] == "look_away"]


def test_look_away_written_at_5_s_and_duration_filled_on_return(tmp_path):
    tr, store, clock, logs = make_la(tmp_path)
    feed_head(tr, clock, 0.0, 10.0, yaw=0)            # on screen
    feed_head(tr, clock, 10.0, 14.9, yaw=45)          # away 4.9 s: nothing yet
    assert look_aways(store) == []
    feed_head(tr, clock, 14.9, 22.0, yaw=45)          # away -> confirmed at 15 s
    assert look_aways(store) == [(1_000_010.0, None)]  # timed from the turn, no duration yet
    feed_head(tr, clock, 22.0, 25.0, yaw=0)           # back; confirmed after 1 s
    assert look_aways(store) == [(1_000_010.0, 12.0)]
    assert "look_away ended after 12.0 s" in logs[-1]


def test_short_glance_is_not_a_look_away(tmp_path):
    tr, store, clock, _ = make_la(tmp_path)
    feed_head(tr, clock, 0.0, 10.0, yaw=0)
    feed_head(tr, clock, 10.0, 14.0, yaw=45)          # 4 s
    feed_head(tr, clock, 14.0, 30.0, yaw=0)
    assert look_aways(store) == []


def test_look_away_closed_when_face_disappears(tmp_path):
    tr, store, clock, _ = make_la(tmp_path)
    feed_head(tr, clock, 0.0, 5.0, yaw=0)
    feed_head(tr, clock, 5.0, 12.0, yaw=45)           # look_away confirmed at 10 s
    feed_head(tr, clock, 12.0, 25.0, yaw=0, face=False)   # face gone at 12 -> absent at 22 s
    assert look_aways(store) == [(1_000_005.0, 7.0)]  # ended where the absence began


def test_no_look_away_without_calibration(tmp_path):
    cfg = {**LA_CFG, "detectors": {"headpose": {"enabled": True}}}
    tr, store, clock, _ = make_la(tmp_path, cfg)
    assert tr.look_away is None
    feed_head(tr, clock, 0.0, 20.0, yaw=60)
    assert look_aways(store) == []


def test_look_away_uses_the_events_methods_own_range(tmp_path):
    cfg = {**LA_CFG, "detectors": {"headpose": {"enabled": True, "method": "both", "events_from": "full",
                                                "screen": {"yaw": [-90, 90], "pitch": [-90, 90]},
                                                "screen_full": {"yaw": [-20, 20], "pitch": [-10, 15]}}}}
    tr, store, clock, _ = make_la(tmp_path, cfg)
    assert tr.screen == {"yaw": [-20, 20], "pitch": [-10, 15]}
    feed_head(tr, clock, 0.0, 5.0, yaw=0)
    feed_head(tr, clock, 5.0, 12.0, yaw=45)            # outside screen_full -> look_away
    assert [e for e in look_aways(store)] == [(1_000_005.0, None)]


# --- eye path -----------------------------------------------------------------------------
class FakeEyes:
    name = "eyes"

    def __init__(self):
        self.frames, self.resets = 0, 0

    def process(self, frame, ts, ctx=None):
        self.frames += 1
        assert frame.shape == (480, 640, 3) and ctx["face_box"]
        return {"ok": True, "ear": 0.3}

    def reset_baseline(self):
        self.resets += 1


def test_eyes_run_on_their_own_thread_and_stop_cleanly(tmp_path):
    eyes = FakeEyes()
    cfg = {**CFG, "pipeline": {**CFG["pipeline"], "eye_fps": 200}}
    tr = Tracker(cfg, camera_factory=FakeCamera, detectors=[AlwaysFace(), eyes],
                 store=Store(tmp_path / "t.db"), log=lambda *_: None).start()
    deadline = time.monotonic() + 2
    while eyes.frames < 20 and time.monotonic() < deadline:
        time.sleep(0.01)
    tr.stop()
    assert eyes.frames >= 20
    assert [d.name for d in tr.pipeline.detectors] == ["presence"]   # not on the face path
    assert tr.eye_path._thread is None and tr.stats()["eyes"]["face_frames"] >= 20


def test_new_session_resets_the_open_eye_baseline(tmp_path):
    tr, store, clock, _ = make(tmp_path)
    eyes = FakeEyes()
    tr.eye_path = type("P", (), {"detectors": [eyes]})()           # only the detector list matters
    feed(tr, clock, 0.0, 4.0, True)
    assert eyes.resets == 0
    store.start_session("reading", ts=1_000_004.0)
    feed(tr, clock, 4.0, 6.5, True)
    assert eyes.resets == 1
    feed(tr, clock, 6.5, 10.0, True)                                # same session: no reset
    assert eyes.resets == 1


def test_blink_events_written_with_duration_and_cached_session(tmp_path):
    tr, store, clock, logs = make(tmp_path)
    sid = store.start_session("reading", ts=999_999.0)["id"]
    feed(tr, clock, 0.0, 2.5, True)                                 # face path reads the session
    clock.mono_now = 3.0
    tr.handle_eye_result({"ts": 3.0, "results": {"blink": {"ok": True, "blink": None}}})
    tr.handle_eye_result({"ts": 3.0, "results": {"blink": {"ok": True,
                                                           "blink": {"ts": 2.8, "duration_ms": 200.0}}}})
    tr.handle_eye_result({"ts": 3.1, "results": {}})                 # no face: nothing
    ev = [e for e in store.events(sid) if e["event"] == "blink"]
    assert [(e["ts"], e["value"], e["source"]) for e in ev] == [(1_000_002.8, 200.0, "camera")]
    assert "blink" in logs[-1] and "200 ms" in logs[-1]


def test_perclos_results_write_no_event(tmp_path):
    """PERCLOS is data only (signals table), never an event."""
    tr, store, clock, logs = make(tmp_path)
    sid = store.start_session("reading", ts=999_999.0)["id"]
    feed(tr, clock, 0.0, 2.5, True)
    clock.mono_now = 4.0
    before = len(store.events(sid))
    tr.handle_eye_result({"ts": 4.0, "results": {"perclos": {"ok": True, "perclos": 0.4,
                                                            "closure": {"ts": 2.9, "duration_ms": 1067}}}})
    assert len(store.events(sid)) == before


# --- step 18: --set overrides (config.yaml for this run only) -------------------------
from tracker.main import apply_overrides  # noqa: E402

BASE = {"pipeline": {"fps": 10, "eye_fps": 15}, "camera": {"controls": {"exposure_dynamic_framerate": 0}}}


def test_overrides_set_nested_keys_with_yaml_types():
    out = apply_overrides(BASE, ["pipeline.eye_fps=28", "camera.controls.auto_exposure=1",
                                 "pipeline.downsample=2.5", "camera.fourcc=MJPG", "pipeline.debug=true"])
    assert out["pipeline"] == {"fps": 10, "eye_fps": 28, "downsample": 2.5, "debug": True}
    assert out["camera"]["controls"] == {"exposure_dynamic_framerate": 0, "auto_exposure": 1}
    assert out["camera"]["fourcc"] == "MJPG"
    assert BASE["pipeline"]["eye_fps"] == 15            # the original dict is untouched


@pytest.mark.parametrize("bad", ["pipline.fps=5",          # typo in the section: refused
                                 "pipeline.fps",           # no '='
                                 "pipeline..fps=5",        # empty key part
                                 "pipeline.fps.x=5"])      # fps is a value, not a section
def test_bad_overrides_are_refused(bad):
    with pytest.raises(ValueError):
        apply_overrides(BASE, [bad])


def test_set_never_writes_config_yaml(monkeypatch):
    from tracker import api
    from tracker.pipeline import CONFIG_PATH
    before = CONFIG_PATH.read_bytes()
    seen = {}

    class FakeServer:
        def __init__(self, config):
            seen["app"] = config.app

        def run(self):
            seen["cfg"] = seen["app"].state.factory().cfg

    def fake_create_app(tracker_factory):
        app = type("A", (), {})()
        app.state = type("S", (), {"factory": staticmethod(tracker_factory)})()
        return app

    import uvicorn
    monkeypatch.setattr(api, "create_app", fake_create_app)
    monkeypatch.setattr(uvicorn, "Server", FakeServer)
    monkeypatch.setattr(uvicorn, "Config", lambda app, **kw: type("C", (), {"app": app})())
    from tracker.main import main
    main(["--set", "pipeline.eye_fps=28"])
    assert seen["cfg"]["pipeline"]["eye_fps"] == 28    # the Tracker gets the override ...
    assert CONFIG_PATH.read_bytes() == before          # ... and config.yaml is unchanged


def test_unknown_section_exits_with_a_usage_error(monkeypatch):
    from tracker.main import main
    with pytest.raises(SystemExit) as e:
        main(["--set", "pipline.fps=5"])
    assert e.value.code == 2


# --- step 19b-1: screen range from the database, reloaded at session start ------------
def test_newest_calibration_overrides_config_and_reloads_at_session_start(tmp_path):
    from tracker.detectors.headpose import save_screen
    cfg = {**CFG, "detectors": {"headpose": {"enabled": True, "screen": {"yaw": [-30, 30], "pitch": [-20, 20]}}}}
    clock = FakeClock()
    store = Store(tmp_path / "t.db")
    save_screen(store.path, {"yaw": [-10.0, 10.0], "pitch": [-5.0, 5.0]}, "baseline", ts=1.0)
    tr = Tracker(cfg, store=store, detectors=[], wall=clock.wall, mono=clock.mono, log=lambda *_: None)
    assert tr.screen == {"yaw": [-10.0, 10.0], "pitch": [-5.0, 5.0]}      # database beats config.yaml
    assert tr.look_away is not None
    # the camera moved: a new calibration, then a new session -> the tracker picks it up
    save_screen(store.path, {"yaw": [0.0, 25.0], "pitch": [-5.0, 5.0]}, "baseline", ts=2.0)
    assert tr.screen["yaw"] == [-10.0, 10.0]                               # not before the session
    store.start_session("work", ts=clock.wall())
    clock.mono_now = 5.0
    tr.session_id()
    assert tr.screen["yaw"] == [0.0, 25.0]


def test_without_a_stored_calibration_config_range_is_used(tmp_path):
    cfg = {**CFG, "detectors": {"headpose": {"enabled": True, "screen": {"yaw": [-30, 30], "pitch": [-20, 20]}}}}
    tr = Tracker(cfg, store=Store(tmp_path / "t.db"), detectors=[], log=lambda *_: None)
    assert tr.screen == {"yaw": [-30, 30], "pitch": [-20, 20]} and tr.look_away is not None


def test_reload_updates_the_headpose_detectors_away_flag(tmp_path):
    from tracker.detectors.headpose import HeadPoseDetector, save_screen
    cfg = {**CFG, "detectors": {"headpose": {"enabled": True}}}
    store = Store(tmp_path / "t.db")
    hp = HeadPoseDetector()
    save_screen(store.path, {"yaw": [-10.0, 10.0], "pitch": [-5.0, 5.0]}, "baseline", ts=1.0)
    Tracker(cfg, store=store, detectors=[hp], log=lambda *_: None)
    assert hp.screen == {"yaw": [-10.0, 10.0], "pitch": [-5.0, 5.0]}
