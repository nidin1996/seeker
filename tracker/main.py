"""Seeker tracker: camera -> pipeline -> presence -> events -> SQLite store, plus the API.

One process owns the camera. `python -m tracker.main` starts the API server, and the
API's start-up runs a `Tracker`; `uvicorn tracker.api:app` starts exactly the same
thing. So /stream and the stored events always come from the same camera.

Run:
  python -m tracker.main            # tracker + API on api.host:api.port from config.yaml
  python -m tracker.main --stats    # also print fps / RSS / CPU / temperature every 10 s
  python -m tracker.main --set pipeline.eye_fps=28 --set camera.controls.auto_exposure=1
                                    # override config.yaml for this run only (never written)
"""

import argparse
import copy
import threading
import time

import psutil
import yaml

from analytics import signals as signals_mod
from tracker.capture import Camera, cpu_temp_c
from tracker.detectors.headpose import latest_screen, outside_screen, screen_for
from tracker.events import Event, look_away_debouncer, presence_debouncer
from tracker.pipeline import (EyePath, Pipeline, apply_opencv_threads, load_config, load_detectors,
                              processing_size, split_detectors)
from tracker.store import Store

RSS_WARN_MB = 512  # CLAUDE.md: tracker target RSS


class Tracker:
    """Wires the parts together. Frame timestamps come from the monotonic clock (it never
    jumps, so a clock correction can't fake a 10 s absence); stored events get wall-clock
    time, converted only at the moment they're written."""

    SESSION_REFRESH_S = 2.0  # how often to re-read the open session (CLI may change it)

    def __init__(self, cfg: dict | None = None, camera_factory=None, detectors=None,
                 store: Store | None = None, wall=time.time, mono=time.monotonic, log=print):
        self.cfg = cfg if cfg is not None else load_config()
        # Default: the camera from config.yaml's `camera:` section. Tests pass a fake.
        self.camera_factory = camera_factory or (lambda: Camera.from_config(self.cfg))
        self._detectors = detectors      # None = load from config in start()
        self.store = store
        self.wall, self.mono, self.log = wall, mono, log
        self.debouncer = presence_debouncer(self.cfg.get("events", {}).get("presence"))
        # look_away needs a calibrated screen range; without one it stays off.
        hp = self.cfg.get("detectors", {}).get("headpose", {})
        events_method = hp.get("method", "baseline")
        if events_method == "both":
            events_method = hp.get("events_from", "baseline")
        # Each method has its own calibrated range (screen / screen_full). The newest
        # calibration in the database wins; config.yaml is only the fallback before the first.
        self._hp_enabled, self._events_method = bool(hp.get("enabled")), events_method
        self.screen = screen_for(hp, events_method) if self._hp_enabled else None
        self.look_away = None
        self._open_away = None           # (event id, monotonic start) of an unfinished look_away
        self.camera = self.pipeline = self.eye_path = None
        self.signals = None              # analytics.signals.SignalLogger when enabled
        self.frames = 0
        self.events_written = 0
        self.last_event = None
        self._session_id = None
        self._session_checked = float("-inf")
        self._lock = threading.Lock()
        if self.store is not None:
            self._load_screen()
        elif self.screen:
            self.look_away = look_away_debouncer(self.cfg.get("events", {}).get("look_away"))

    # --- lifecycle -----------------------------------------------------------
    def start(self) -> "Tracker":
        pcfg = self.cfg.get("pipeline", {})
        size = processing_size(self.cfg)     # capture size / pipeline.downsample
        if self.store is None:
            self.store = Store(self.cfg.get("store", {}).get("path", "data/seeker.db"))
        if self._detectors is None:
            # Models load BEFORE the camera opens: a missing model fails start-up
            # without leaving the camera running.
            apply_opencv_threads(pcfg.get("opencv_threads"))
            self._detectors = load_detectors(self.cfg.get("detectors"), size)
        self._load_screen()                  # newest calibration, also into the headpose detector
        self.camera = self.camera_factory().start()
        # Raw per-frame numbers + health (numbers only). handle_result runs first, so the
        # logger sees the session id it just refreshed.
        self.signals = signals_mod.from_config(self.cfg, self.store.path,
                                               session_id=lambda: self._session_id,
                                               camera_stats=self.camera.stats)
        on_result = [self.handle_result]
        if self.signals:
            on_result.append(self.signals.log_result)
            self.signals.start()
        face_dets, eye_dets = split_detectors(self._detectors)
        src_shape = getattr(self.camera, "shape", None) or (480, 640, 3)
        self.pipeline = Pipeline(self.camera, *size, detectors=face_dets, on_result=on_result,
                                 src_shape=src_shape)
        if eye_dets:
            # Fast path in its own thread (blinks need >= 15 fps). The face path starts
            # first so the eye path has a face box to work with.
            ecfg = self.cfg.get("detectors", {}).get("eyes", {})
            eye_hooks = [self.handle_eye_result] + ([self.signals.log_result] if self.signals else [])
            self.eye_path = EyePath(self.camera, self.pipeline, eye_dets, on_result=eye_hooks,
                                    max_box_age_s=ecfg.get("max_box_age_s", 0.5), src_shape=src_shape)
        self.pipeline.start(pcfg.get("fps", 10))
        if self.eye_path is not None:
            self.eye_path.start(pcfg.get("eye_fps", 15))
        return self

    def stop(self) -> None:
        if self.eye_path is not None:
            self.eye_path.stop()
        if self.pipeline is not None:
            self.pipeline.stop()
        if self.signals is not None:
            self.signals.stop()          # writes the last buffered rows
        if self.camera is not None:
            self.camera.stop()

    # --- per frame (pipeline thread) -------------------------------------------
    def to_wall(self, mono_ts: float) -> float:
        return self.wall() - (self.mono() - mono_ts)

    def session_id(self) -> int | None:
        """Open session id, re-read from the store at most every 2 s.

        When a new session appears, the camera's current confirmed state is written as
        its first event (timed at the session start), so every session's timeline
        starts with where I was, even if the state doesn't change during it."""
        now = self.mono()
        if now - self._session_checked >= self.SESSION_REFRESH_S:
            s = self.store.open_session()
            new_id = s["id"] if s else None
            if new_id is not None and new_id != self._session_id:
                self._snapshot(s)
                self._reset_eye_baseline()
                self._load_screen()          # a calibration made just before this session
            self._session_id = new_id
            self._session_checked = now
        return self._session_id

    def _load_screen(self) -> None:
        """Use the newest screen range from the database (the camera isn't fixed, so it is
        calibrated before sessions). Without one, config.yaml's range stays. look_away is
        off until there is a range."""
        if not self._hp_enabled:
            return
        stored = latest_screen(self.store.path, self._events_method)
        if stored is not None:
            screen = {"yaw": stored["yaw"], "pitch": stored["pitch"]}
            if screen != self.screen:
                self.log(f"screen range from calibration: yaw {screen['yaw']}, pitch {screen['pitch']}")
            self.screen = screen
        if self.screen and self.look_away is None:
            self.look_away = look_away_debouncer(self.cfg.get("events", {}).get("look_away"))
        for d in self._detectors or ():
            if getattr(d, "name", None) == "headpose":
                d.screen = self.screen       # its `away` flag (perclos skips those frames)

    def _reset_eye_baseline(self) -> None:
        """Each session calibrates its own open-eye EAR (first 120 s of face time):
        lighting, glasses and chair position change between sessions."""
        for d in (self.eye_path.detectors if self.eye_path else ()):
            if hasattr(d, "reset_baseline"):
                d.reset_baseline()

    def _snapshot(self, session: dict) -> None:
        state = self.debouncer.state  # None = camera hasn't confirmed a state yet
        if state is None:
            return
        event = "present" if state else "absent"
        self.store.add_event(session["started"], "camera", event, None, 1.0, session["id"])
        with self._lock:
            self.events_written += 1
        self.log(f"{time.strftime('%H:%M:%S', time.localtime(session['started']))}  {event:<8}"
                 f" (state at start of session {session['id']})")

    def _write(self, ev, refresh_session: bool = True) -> int:
        wall_ts = self.to_wall(ev.ts)
        # Only the face path refreshes the session (and writes its snapshot); the eye path
        # uses the id the face path last read, so two threads never race on a refresh.
        sid = self.session_id() if refresh_session else self._session_id
        event_id = self.store.add_event(wall_ts, ev.source, ev.event, ev.value, ev.confidence, sid)
        with self._lock:
            self.events_written += 1
            if ev.event in ("present", "absent"):
                self.last_event = ev.event
        where = f"session {sid}" if sid else "no session"
        if ev.event == "blink":
            detail = f"{ev.value:.0f} ms"
        else:
            detail = f"conf {ev.confidence:.2f}"
        self.log(f"{time.strftime('%H:%M:%S', time.localtime(wall_ts))}  {ev.event:<9}"
                 f" {detail}  ({where})")
        return event_id

    def _close_look_away(self, end_mono: float) -> None:
        event_id, start = self._open_away
        duration = round(max(0.0, end_mono - start), 1)
        self.store.set_event_value(event_id, duration)
        self._open_away = None
        self.log(f"{time.strftime('%H:%M:%S', time.localtime(self.to_wall(end_mono)))}  "
                 f"look_away ended after {duration:.1f} s")

    def handle_result(self, result: dict) -> None:
        with self._lock:
            self.frames += 1
        ts = result["ts"]
        presence = result["results"].get("presence")
        if presence is not None:
            ev = self.debouncer.update(ts, presence["present"])
            self.session_id()  # notices new sessions (and writes their snapshot) promptly
            if ev is not None:
                self._write(ev)
                if ev.event == "absent" and self._open_away:
                    # face gone: the look_away ends where the absence began
                    self._close_look_away(max(ev.ts, self._open_away[1]))
        head = result["results"].get("headpose")
        if self.look_away is not None and head and head.get("ok"):
            # Written when confirmed (5 s), timed from when I turned away; the duration
            # is filled in once the return to the screen is confirmed.
            ev = self.look_away.update(ts, outside_screen(head["yaw"], head["pitch"], self.screen))
            if ev is not None and ev.event == "look_away":
                self._open_away = (self._write(ev), ev.ts)
            elif ev is not None and ev.event == "look_back" and self._open_away:
                self._close_look_away(ev.ts)

    # --- per eye frame (eye path thread) -----------------------------------------
    def handle_eye_result(self, result: dict) -> None:
        """Writes `blink` events (value = duration in ms, ts = when the eyes closed).
        PERCLOS is data only: analytics/signals.py logs it, no event."""
        b = (result["results"].get("blink") or {}).get("blink")
        if b:
            self._write(Event(ts=b["ts"], source="camera", event="blink",
                              value=b["duration_ms"]), refresh_session=False)

    def stats(self) -> dict:
        with self._lock:
            out = {"frames": self.frames, "events": self.events_written,
                   "state": self.last_event or "unknown"}
        out["dropped"] = self.camera.stats()["dropped"] if self.camera else 0
        out["session"] = self._session_id
        out["signal_rows"] = self.signals.rows_written if self.signals else None
        out["eyes"] = self.eye_path.stats() if self.eye_path else None
        return out


def stats_loop(get_tracker, stop: threading.Event, interval: float = 10.0) -> None:
    """--stats: print fps, RSS, CPU and temperature every `interval` seconds."""
    proc = psutil.Process()
    proc.cpu_percent(None)
    last_frames, last_dropped, last_eye, last_t = 0, 0, 0, time.monotonic()
    while not stop.wait(interval):
        tracker = get_tracker()
        if tracker is None:
            continue
        s = tracker.stats()
        now = time.monotonic()
        rss = proc.memory_info().rss / 1e6
        temp = cpu_temp_c()
        warn = f"  WARNING: RSS above {RSS_WARN_MB} MB" if rss > RSS_WARN_MB else ""
        print(f"[stats] fps {(s['frames'] - last_frames) / (now - last_t):4.1f}  "
              f"dropped {s['dropped'] - last_dropped:3d}  RSS {rss:6.1f} MB  "
              f"CPU {proc.cpu_percent(None):5.1f}%  "
              f"temp {temp if temp is not None else float('nan'):4.1f} C  "
              f"state {s['state']}  events {s['events']}  session {s['session'] or '-'}  "
              f"signal rows {s['signal_rows'] if s['signal_rows'] is not None else 'off'}{warn}",
              flush=True)
        eyes = s.get("eyes")
        if eyes:
            ms = (f"{eyes['ms_p50']:.1f} / {eyes['ms_p95']:.1f} ms"
                  if eyes["ms_p50"] is not None else "no face yet")
            print(f"[stats] eye fps {(eyes['frames'] - last_eye) / (now - last_t):4.1f}  "
                  f"eye path p50 / p95 {ms}", flush=True)
            last_eye = eyes["frames"]
        last_frames, last_dropped, last_t = s["frames"], s["dropped"], now


def apply_overrides(cfg: dict, sets: list[str]) -> dict:
    """A copy of cfg with each "dotted.key=value" applied. Values are parsed as YAML
    (28 -> int, true -> bool, [1, 2] -> list). The top-level section must already exist
    in config.yaml, so a typo like `pipline.fps=5` fails instead of doing nothing.
    config.yaml itself is never written: overrides last for this run only."""
    out = copy.deepcopy(cfg)
    for item in sets:
        key, sep, raw = item.partition("=")
        parts = key.strip().split(".")
        if not sep or not all(parts):
            raise ValueError(f"--set needs dotted.key=value, got {item!r}")
        if parts[0] not in out:
            raise ValueError(f"--set {key}: no section {parts[0]!r} in config.yaml")
        node = out
        for p in parts[:-1]:
            if not isinstance(node.setdefault(p, {}), dict):
                raise ValueError(f"--set {key}: {p!r} is a value, not a section")
            node = node[p]
        node[parts[-1]] = yaml.safe_load(raw)
    return out


def main(argv: list[str] | None = None) -> None:
    import uvicorn

    from tracker.api import create_app  # its start-up runs the Tracker

    full = load_config()
    cfg = full.get("api", {})
    parser = argparse.ArgumentParser(description="Seeker tracker + API (frames stay in RAM).")
    parser.add_argument("--stats", action="store_true", help="print fps/RSS/CPU/temp every 10 s")
    parser.add_argument("--host", default=cfg.get("host", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=cfg.get("port", 8000))
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="override a config.yaml value for this run, e.g. pipeline.eye_fps=28 "
                             "(repeatable; the file is not changed)")
    args = parser.parse_args(argv)
    try:
        run_cfg = apply_overrides(full, args.set)
    except ValueError as e:
        parser.error(str(e))
    if args.set:
        print(f"[config] overrides: {' '.join(args.set)}  (hash {signals_mod.config_hash(run_cfg)})",
              flush=True)
    app = create_app(tracker_factory=lambda: Tracker(cfg=run_cfg))

    stop = threading.Event()
    if args.stats:
        threading.Thread(target=stats_loop, args=(lambda: getattr(app.state, "tracker", None), stop),
                         name="stats", daemon=True).start()
    try:
        uvicorn.Server(uvicorn.Config(app, host=args.host, port=args.port, log_level="info")).run()
    except KeyboardInterrupt:
        # uvicorn has already shut down cleanly; it re-raises Ctrl+C so the process
        # exits as "interrupted". No traceback needed for a normal stop.
        pass
    finally:
        stop.set()


if __name__ == "__main__":
    main()
