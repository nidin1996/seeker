"""Debounce raw per-frame signals into events (see the Events table in CLAUDE.md).

A detector says "face / no face" 10 times a second, and single frames are noisy. An
event is only emitted when a state has held long enough:

    present = face in frame for >= 3 s        absent = no face for >= 10 s

Only timestamps and booleans go in; no images. Thresholds live in config.yaml.
"""

from dataclasses import dataclass

EPS = 1e-9  # float tolerance so 30 readings 0.1 s apart count as a full 3.0 s


@dataclass(frozen=True)
class Event:
    """One row for store.py's events table (session_id is added there)."""
    ts: float                # when the state ACTUALLY started (first reading of the run)
    source: str              # camera | activity | fusion
    event: str               # e.g. present, absent
    value: float | str | None = None
    confidence: float = 1.0  # share of readings in the run that agreed with it


class BinaryDebouncer:
    """Turns a stream of (ts, bool) readings into on/off events.

    - on_event after the signal has been True for on_after seconds,
      off_event after it has been False for off_after seconds.
    - Events fire only when the confirmed state CHANGES (never repeated).
    - Flickers: a contrary reading only breaks the current run if contrary readings
      continue for at least flicker_tolerance seconds. One missed face frame doesn't
      restart the 3 s count; one false face frame doesn't restart the 10 s count.
    - Gaps: if no reading arrives for more than max_gap seconds (pipeline stalled,
      camera dropped out), the current run restarts. Missing data is never counted
      as present or absent. The last confirmed state is kept, so coming back to the
      same state after a gap doesn't emit a duplicate event.
    - The event's ts is the START of the run, so the timeline matches reality; the
      confirmation delay is always the threshold itself.
    """

    def __init__(self, on_event: str, off_event: str, on_after: float, off_after: float,
                 flicker_tolerance: float = 0.5, max_gap: float = 2.0, source: str = "camera"):
        if on_after <= 0 or off_after <= 0:
            raise ValueError("on_after and off_after must be > 0")
        self.on_event, self.off_event = on_event, off_event
        self.on_after, self.off_after = on_after, off_after
        self.flicker_tolerance = flicker_tolerance
        self.max_gap = max_gap
        self.source = source
        self.state: bool | None = None  # last CONFIRMED state; None = unknown
        self._last_ts: float | None = None
        self._reset_run()

    def _reset_run(self) -> None:
        self._cand: bool | None = None       # value of the current run
        self._run_start = 0.0
        self._run_n = 0                      # readings in the run
        self._run_agree = 0                  # ...that matched the run's value
        self._contra_start: float | None = None
        self._contra_n = 0

    def update(self, ts: float, value: bool) -> Event | None:
        if self._last_ts is not None:
            if ts < self._last_ts:
                raise ValueError(f"timestamps must not go backwards: {ts} < {self._last_ts}")
            if ts - self._last_ts > self.max_gap:
                self._reset_run()
        self._last_ts = ts
        value = bool(value)

        if self._cand is None:                       # start a new run
            self._cand, self._run_start = value, ts
            self._run_n = self._run_agree = 1
        elif value == self._cand:                    # run continues; any flicker is over
            self._run_n += 1
            self._run_agree += 1
            self._contra_start, self._contra_n = None, 0
        else:                                        # contrary reading
            if self._contra_start is None:
                self._contra_start = ts
            self._contra_n += 1
            self._run_n += 1
            if ts - self._contra_start >= self.flicker_tolerance - EPS:
                # Not a flicker: a new run starts where the contrary readings began.
                self._cand, self._run_start = value, self._contra_start
                self._run_n = self._run_agree = self._contra_n
                self._contra_start, self._contra_n = None, 0

        if self._cand != self.state:
            needed = self.on_after if self._cand else self.off_after
            # While contrary readings are in progress, the run only lasted until they
            # began: otherwise "gone 9.9 s, then back" would still fire absent at 10 s.
            run_end = self._contra_start if self._contra_start is not None else ts
            if run_end - self._run_start >= needed - EPS:
                self.state = self._cand
                return Event(ts=self._run_start, source=self.source,
                             event=self.on_event if self._cand else self.off_event,
                             confidence=self._run_agree / self._run_n)
        return None


def look_away_debouncer(cfg: dict | None = None) -> BinaryDebouncer:
    """look_away after the head pose has been outside the screen range for 5 s (CLAUDE.md).
    "look_back" (internal, not stored) confirms the return; the tracker then fills in the
    look_away event's duration."""
    c = cfg or {}
    return BinaryDebouncer(
        on_event="look_away", off_event="look_back",
        on_after=c.get("away_after_s", 5.0), off_after=c.get("back_after_s", 1.0),
        flicker_tolerance=c.get("flicker_tolerance_s", 0.5),
        max_gap=c.get("max_gap_s", 2.0), source="camera",
    )


def presence_debouncer(cfg: dict | None = None) -> BinaryDebouncer:
    """Debouncer for the presence detector, thresholds from config.yaml events.presence."""
    c = cfg or {}
    return BinaryDebouncer(
        on_event="present", off_event="absent",
        on_after=c.get("present_after_s", 3.0),
        off_after=c.get("absent_after_s", 10.0),
        flicker_tolerance=c.get("flicker_tolerance_s", 0.5),
        max_gap=c.get("max_gap_s", 2.0),
        source="camera",
    )
