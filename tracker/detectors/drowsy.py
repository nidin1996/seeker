"""Drowsy: PERCLOS (share of time the eyes are closed) and long eye closures.

Runs on the fast eye path right after `blink` (tracker/pipeline.py `EyePath`), on every eye
frame. Input from ctx["blink"]: the smoothed EAR, the recent open level (`ref`), the learned
blink k and `blink_depth` (how far my typical blink dips below the open level).

    closed   Face Mesh never draws a fully shut eye (a 5 s closure sat at ~0.72-0.77 x the
             open EAR), so "closed" can't mean EAR near 0. It is relative to my own blinks:
                 closed  <=>  EAR < ref * (1 - closed_fraction * blink_depth)
             closed_fraction 0.8 = "at least 80% of the way to my blink's lowest point",
             the P80 of the PERCLOS literature. Until blink_depth is learned, the blink
             threshold ref * k is the closed line.
    PERCLOS  closed face time / face time over the last `window_s` (60 s). Time without a
             face (gaps > max_gap_s) isn't counted; None until `min_face_s` (30 s) of face
             time is in the window. Normal blinking (~10/min x ~200 ms) gives ~3%.
             Threshold 0.15: the "very drowsy" level in Wierwille et al. (1994); the drowsy
             protocol tunes it.
    closure  a continuous closed stretch. > `long_closure_ms` (500 ms) is reported with its
             length (signal `closure_ms`); > `drowsy_closure_ms` (1 s) fires `drowsy`
             right away, while the eyes are still closed.
    drowsy   event (value = PERCLOS) when PERCLOS rises above the threshold, or on a
             closure > 1 s. PERCLOS fires again only after dropping `rearm_margin` below the
             threshold, and no two events come within `cooldown_s`: one tired stretch, one
             event.

Data only by default (`events=False`, decided 2026-12-04): PERCLOS and closure lengths are
logged, but no `drowsy` event fires. Two drowsy protocol runs (sessions 12 and 14) showed that
Face Mesh EAR can't tell a closure from a glance down at the keyboard: the best closure rule
that caught 13 of 15 closures also fired on 3 of 6 glances (analytics/README.md). The numbers
stay so PERCLOS can be tuned later; `events=True` brings the event back.

Frames with the head off screen (ctx["away"], e.g. looking at the lap) are skipped like
frames without a face: looking down narrows the eyes, which EAR can't tell from closing.

Why hold the reference: during a closure of several seconds blink.py's rolling open level
runs out of samples (it ignores samples in a dip), so the last known level is kept for up to
`ref_hold_s`.

`update()` is pure arithmetic on numbers, so analytics/tune.py can replay logged EAR.
"""

import time
from collections import deque


class DrowsyDetector:
    name = "drowsy"

    def __init__(self, closed_fraction: float = 0.8, window_s: float = 60.0, min_face_s: float = 30.0,
                 perclos_threshold: float = 0.15, rearm_margin: float = 0.03,
                 long_closure_ms: float = 500, drowsy_closure_ms: float = 1000,
                 cooldown_s: float = 10.0, max_gap_s: float = 0.3, ref_hold_s: float = 10.0,
                 log_every_s: float = 1.0, events: bool = False, **_ignored):
        if not 0 < closed_fraction <= 1:
            raise ValueError("drowsy closed_fraction must be in (0, 1]")
        self.closed_fraction, self.window_s, self.min_face_s = closed_fraction, window_s, min_face_s
        self.perclos_threshold, self.rearm_margin = perclos_threshold, rearm_margin
        self.long_closure_ms, self.drowsy_closure_ms = long_closure_ms, drowsy_closure_ms
        self.cooldown_s, self.max_gap_s, self.ref_hold_s = cooldown_s, max_gap_s, ref_hold_s
        self.log_every_s = log_every_s
        self.events = events                 # False: log PERCLOS and closures, fire no event
        self.count = 0                       # drowsy events since start (for /stream)
        self.reset()

    def reset(self) -> None:
        self._win: deque = deque()           # (ts, face seconds, closed seconds) per frame
        self._face_s = self._closed_s = 0.0
        self._last_ts: float | None = None
        self._ref: tuple | None = None       # (ts, open level) last seen
        self._closure_start: float | None = None
        self._closure_fired = False
        self._armed = True
        self._last_event: float | None = None
        self._last_log: float | None = None

    def closed_line(self, ref: float, blink_depth: float | None, k: float) -> float:
        """EAR below this = eyes closed."""
        if blink_depth:
            return ref * (1.0 - self.closed_fraction * blink_depth)
        return ref * k

    def _perclos(self) -> float | None:
        return self._closed_s / self._face_s if self._face_s >= self.min_face_s else None

    def _event(self, ts: float, at: float, reason: str, perclos, closure_ms=None) -> dict | None:
        if not self.events:
            return None
        if self._last_event is not None and ts - self._last_event < self.cooldown_s:
            return None
        self._last_event = ts
        self.count += 1
        return {"ts": at, "reason": reason, "perclos": perclos, "closure_ms": closure_ms}

    def update(self, ts: float, ear: float, ref: float | None, blink_depth: float | None = None,
               k: float = 0.8) -> dict:
        """One eye frame (smoothed EAR). "closure" is set on the frame that ends a closure
        > long_closure_ms, "drowsy" on the frame that fires an event."""
        gap = ts - self._last_ts if self._last_ts is not None else None
        if gap is not None and gap > self.max_gap_s:
            self._closure_start, self._closure_fired = None, False   # face lost: don't guess
        self._last_ts = ts
        if ref is not None:
            self._ref = (ts, ref)
        elif self._ref is not None and ts - self._ref[0] <= self.ref_hold_s:
            ref = self._ref[1]
        if ref is None:
            return {"ok": False, "closed": None, "perclos": self._perclos(), "closure": None,
                    "drowsy": None, "closed_ms": 0.0, "count": self.count, "perclos_log": False}
        closed = ear < self.closed_line(ref, blink_depth, k)

        # PERCLOS over the last window_s of face time
        dt = gap if gap is not None and gap <= self.max_gap_s else 0.0
        self._win.append((ts, dt, dt if closed else 0.0))
        self._face_s += dt
        self._closed_s += dt if closed else 0.0
        while self._win and ts - self._win[0][0] > self.window_s:
            _, f, c = self._win.popleft()
            self._face_s -= f
            self._closed_s -= c
        perclos = self._perclos()

        # closures
        closure = drowsy = None
        if closed:
            if self._closure_start is None:
                self._closure_start, self._closure_fired = ts, False
            ms = (ts - self._closure_start) * 1000
            if ms > self.drowsy_closure_ms and not self._closure_fired:
                self._closure_fired = True
                drowsy = self._event(ts, self._closure_start, "closure", perclos, round(ms))
        elif self._closure_start is not None:
            ms = (ts - self._closure_start) * 1000
            if ms > self.long_closure_ms:
                closure = {"ts": self._closure_start, "duration_ms": round(ms, 1)}
            self._closure_start = None
        closed_ms = (ts - self._closure_start) * 1000 if self._closure_start is not None else 0.0

        # PERCLOS crossing, with re-arm below threshold - margin
        if perclos is not None:
            if perclos < self.perclos_threshold - self.rearm_margin:
                self._armed = True
            elif perclos >= self.perclos_threshold and self._armed and drowsy is None:
                self._armed = False
                drowsy = self._event(ts, ts, "perclos", perclos)

        log = perclos is not None and (self._last_log is None or ts - self._last_log >= self.log_every_s)
        if log:
            self._last_log = ts
        return {"ok": True, "closed": closed, "perclos": perclos, "closure": closure, "drowsy": drowsy,
                "closed_ms": closed_ms, "count": self.count, "perclos_log": log}

    def process(self, frame, ts: float, ctx: dict | None = None) -> dict:
        t0 = time.perf_counter()
        ctx = ctx or {}
        b = ctx.get("blink") or {}
        if not b.get("ok") or ctx.get("away") is True:
            out = {"ok": False, "closed": None, "perclos": self._perclos(), "closure": None,
                   "drowsy": None, "closed_ms": 0.0, "count": self.count, "perclos_log": False}
        else:
            out = self.update(ts, b["ear_smooth"], b.get("ref"), b.get("blink_depth"), b.get("k", 0.8))
        out["ms"] = (time.perf_counter() - t0) * 1000
        return out
