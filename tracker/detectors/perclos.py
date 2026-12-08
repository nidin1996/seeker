"""PERCLOS (share of time the eyes are closed) and long eye closures: data only.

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
    closure  a continuous closed stretch; one longer than `long_closure_ms` (500 ms) is
             reported with its length (signal `closure_ms`).

No event: two protocol runs (sessions 12 and 14) showed that Face Mesh EAR can't tell a
closure from a glance down at the keyboard (analytics/README.md). The numbers are logged
(analytics/signals.py) and kept for later analysis.

Frames with the head off screen (ctx["away"], e.g. looking at the lap) are skipped like
frames without a face: looking down narrows the eyes, which EAR can't tell from closing.

Why hold the reference: during a closure of several seconds blink.py's rolling open level
runs out of samples (it ignores samples in a dip), so the last known level is kept for up to
`ref_hold_s`.

`update()` is pure arithmetic on numbers, so analytics/tune.py can replay logged EAR.
"""

import time
from collections import deque


class PerclosDetector:
    name = "perclos"

    def __init__(self, closed_fraction: float = 0.8, window_s: float = 60.0, min_face_s: float = 30.0,
                 long_closure_ms: float = 500, max_gap_s: float = 0.3, ref_hold_s: float = 10.0,
                 log_every_s: float = 1.0, **_ignored):
        if not 0 < closed_fraction <= 1:
            raise ValueError("perclos closed_fraction must be in (0, 1]")
        self.closed_fraction, self.window_s, self.min_face_s = closed_fraction, window_s, min_face_s
        self.long_closure_ms, self.max_gap_s, self.ref_hold_s = long_closure_ms, max_gap_s, ref_hold_s
        self.log_every_s = log_every_s
        self.reset()

    def reset(self) -> None:
        self._win: deque = deque()           # (ts, face seconds, closed seconds) per frame
        self._face_s = self._closed_s = 0.0
        self._last_ts: float | None = None
        self._ref: tuple | None = None       # (ts, open level) last seen
        self._closure_start: float | None = None
        self._last_log: float | None = None

    def closed_line(self, ref: float, blink_depth: float | None, k: float) -> float:
        """EAR below this = eyes closed."""
        if blink_depth:
            return ref * (1.0 - self.closed_fraction * blink_depth)
        return ref * k

    def _perclos(self) -> float | None:
        return self._closed_s / self._face_s if self._face_s >= self.min_face_s else None

    def _off(self) -> dict:
        return {"ok": False, "closed": None, "perclos": self._perclos(), "closure": None,
                "closed_ms": 0.0, "perclos_log": False}

    def update(self, ts: float, ear: float, ref: float | None, blink_depth: float | None = None,
               k: float = 0.8) -> dict:
        """One eye frame (smoothed EAR). "closure" is set on the frame that ends a closure
        > long_closure_ms."""
        gap = ts - self._last_ts if self._last_ts is not None else None
        if gap is not None and gap > self.max_gap_s:
            self._closure_start = None       # face lost: don't guess
        self._last_ts = ts
        if ref is not None:
            self._ref = (ts, ref)
        elif self._ref is not None and ts - self._ref[0] <= self.ref_hold_s:
            ref = self._ref[1]
        if ref is None:
            return self._off()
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
        closure = None
        if closed:
            if self._closure_start is None:
                self._closure_start = ts
        elif self._closure_start is not None:
            ms = (ts - self._closure_start) * 1000
            if ms > self.long_closure_ms:
                closure = {"ts": self._closure_start, "duration_ms": round(ms, 1)}
            self._closure_start = None
        closed_ms = (ts - self._closure_start) * 1000 if self._closure_start is not None else 0.0

        log = perclos is not None and (self._last_log is None or ts - self._last_log >= self.log_every_s)
        if log:
            self._last_log = ts
        return {"ok": True, "closed": closed, "perclos": perclos, "closure": closure,
                "closed_ms": closed_ms, "perclos_log": log}

    def process(self, frame, ts: float, ctx: dict | None = None) -> dict:
        t0 = time.perf_counter()
        ctx = ctx or {}
        b = ctx.get("blink") or {}
        if not b.get("ok") or ctx.get("away") is True:
            out = self._off()
        else:
            out = self.update(ts, b["ear_smooth"], b.get("ref"), b.get("blink_depth"), b.get("k", 0.8))
        out["ms"] = (time.perf_counter() - t0) * 1000
        return out
