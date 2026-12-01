"""Blink: a short dip of the eye aspect ratio (EAR) below the recent open-eye level.

Runs on the fast eye path right after `eyes` (tracker/pipeline.py `EyePath`), on every
eye frame (15 fps). Input: the mean EAR of both eyes from ctx["eyes"].

    1. smooth   EAR with a One-Euro filter (filters.py): removes frame-to-frame landmark
                noise but follows fast changes, so a 2-5 frame dip survives
    2. ref      rolling median of the last `ref_window_s` seconds of smoothed EAR, without
                the samples taken during a dip. Why not only the session baseline: the open
                level drifts (0.19-0.27 within minutes in the eyes Check), and a new session
                (e.g. a protocol run) has no baseline for its first 120 s. The session
                baseline is only the fallback until `ref_min_s` of history exists.
    3. dip      starts when EAR < ref * k, ends when EAR >= ref * (k + release_margin).
                The gap between the two (hysteresis) stops noise from flickering at one line.
    4. blink    a dip that lasted min_ms..max_ms (100-500 ms) -> blink event,
                ts = dip start, value = duration in ms. Longer dips are not blinks.

At 15 fps durations come in steps of ~67 ms, so a very fast blink may last one frame
(67 ms) and be dropped by min_ms; the blink protocol measures how often that happens.
A face gap longer than `max_gap_s` cancels a dip in progress (we can't know what happened).

`update(ts, ear, fallback_ref)` is pure arithmetic on numbers, so analytics/tune.py can
replay logged EAR through exactly the same code.
"""

import statistics
import time
from collections import deque

from tracker.filters import OneEuroFilter


class BlinkDetector:
    name = "blink"

    def __init__(self, k: float = 0.8, release_margin: float = 0.05, min_ms: float = 100,
                 max_ms: float = 500, ref_window_s: float = 3.0, ref_min_s: float = 1.0,
                 min_cutoff: float = 3.0, beta: float = 0.5, d_cutoff: float = 1.0,
                 max_gap_s: float = 0.3, **_ignored):
        if not 0 < k < 1:
            raise ValueError("blink k must be between 0 and 1")
        self.k, self.release_margin = k, release_margin
        self.min_ms, self.max_ms = min_ms, max_ms
        self.ref_window_s, self.ref_min_s = ref_window_s, ref_min_s
        self.max_gap_s = max_gap_s
        self._filter = OneEuroFilter(min_cutoff, beta, d_cutoff, max_gap=max_gap_s)
        self.count = 0                       # blinks since start (for /stream)
        self.reset()

    def reset(self) -> None:
        """Forget history (filter, reference, dip in progress). Keeps the count."""
        self._filter.reset()
        self._hist: deque = deque()          # (ts, smoothed EAR) outside dips
        self._last_ts: float | None = None
        self._dip_start: float | None = None

    def _ref(self, fallback: float | None) -> float | None:
        if self._hist and self._hist[-1][0] - self._hist[0][0] >= self.ref_min_s:
            return statistics.median(v for _, v in self._hist)
        return fallback

    def update(self, ts: float, ear: float, fallback_ref: float | None = None) -> dict:
        """One EAR sample. Returns the state, with "blink" = {ts, duration_ms} on the
        sample that completes a blink, else None."""
        if self._last_ts is not None and ts - self._last_ts > self.max_gap_s:
            self._dip_start = None           # face lost mid-dip: don't guess
        self._last_ts = ts
        smooth = self._filter(ear, ts)
        while self._hist and ts - self._hist[0][0] > self.ref_window_s:
            self._hist.popleft()
        ref = self._ref(fallback_ref)
        blink = None
        if ref is None:                      # no reference yet: only learn
            self._hist.append((ts, smooth))
        elif self._dip_start is None:
            if smooth < ref * self.k:
                self._dip_start = ts
            else:
                self._hist.append((ts, smooth))
        elif smooth >= ref * (self.k + self.release_margin):
            duration_ms = (ts - self._dip_start) * 1000
            if self.min_ms <= duration_ms <= self.max_ms:
                blink = {"ts": self._dip_start, "duration_ms": round(duration_ms, 1)}
                self.count += 1
            self._dip_start = None
            self._hist.append((ts, smooth))
        return {"ok": True, "ear_smooth": smooth, "ref": ref,
                "in_dip": self._dip_start is not None, "blink": blink, "count": self.count}

    def process(self, frame, ts: float, ctx: dict | None = None) -> dict:
        t0 = time.perf_counter()
        eyes = (ctx or {}).get("eyes") or {}
        if not eyes.get("ok"):
            return {"ok": False, "blink": None, "count": self.count,
                    "ms": (time.perf_counter() - t0) * 1000}
        out = self.update(ts, eyes["ear"], eyes.get("baseline"))
        out["ms"] = (time.perf_counter() - t0) * 1000
        return out
