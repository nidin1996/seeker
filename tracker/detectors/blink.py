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

Adaptive k (step 2c). How deep a blink dips differs per person, per day and with strain
(session 9: blinks dipped 0.15-0.45 below the open level, sessions 7/9 needed different k).
So k is learned from my own eyes instead of fixed:
    - every trough of smoothed EAR more than `min_depth` (3%) below the reference is
      recorded with its depth (1 - lowest / ref). Over minutes these fall into two groups:
      open-eye wobble (depth ~0.03-0.1) and blinks (~0.15-0.45).
    - Otsu's method (1979) puts the cut where the two groups are most apart: it tries every
      split of the sorted depths and keeps the one with the largest between-group variance.
      k = 1 - cut, clamped to k_range.
    - It is used only with >= `min_dips` troughs in the last `adapt_window_s` and when the
      two groups' means are >= `min_separation` apart; otherwise the configured k is the
      fallback (start, short sessions, or no clear blinks).
    - `blink_depth` = median depth of the troughs above the cut (my typical blink), or None.
      perclos.py uses it to say what "80% closed" means for my eyes. It is learned with
      `adaptive: false` too: that setting only keeps k fixed (config.yaml since step 21b).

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


def otsu_cut(depths, min_n: int = 20, min_separation: float = 0.08) -> float | None:
    """Otsu's threshold on 1-D values: the cut between two groups that maximises the
    between-group variance w0 * w1 * (mean1 - mean0)^2. None if fewer than min_n values or
    the two groups' means are less than min_separation apart (no clear second group)."""
    v = sorted(depths)
    n = len(v)
    if n < min_n:
        return None
    total = sum(v)
    best, best_i, left = -1.0, None, 0.0
    for i in range(1, n):                    # group 0 = v[:i], group 1 = v[i:]
        left += v[i - 1]
        if v[i] == v[i - 1]:
            continue
        m0, m1 = left / i, (total - left) / (n - i)
        var = i * (n - i) * (m1 - m0) ** 2
        if var > best:
            best, best_i, sep = var, i, m1 - m0
    if best_i is None or sep < min_separation:
        return None
    return (v[best_i - 1] + v[best_i]) / 2


class BlinkDetector:
    name = "blink"

    def __init__(self, k: float = 0.8, release_margin: float = 0.05, min_ms: float = 100,
                 max_ms: float = 500, ref_window_s: float = 3.0, ref_min_s: float = 1.0,
                 min_cutoff: float = 3.0, beta: float = 0.5, d_cutoff: float = 1.0,
                 max_gap_s: float = 0.3, adaptive: bool = True, adapt_window_s: float = 180.0,
                 min_dips: int = 20, min_depth: float = 0.03, min_separation: float = 0.08,
                 k_range: tuple = (0.6, 0.92), **_ignored):
        if not 0 < k < 1:
            raise ValueError("blink k must be between 0 and 1")
        self.k_fixed, self.release_margin = k, release_margin
        self.adaptive, self.adapt_window_s, self.min_dips = adaptive, adapt_window_s, min_dips
        self.min_depth, self.min_separation = min_depth, min_separation
        self.k_range = tuple(k_range)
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
        self._troughs: deque = deque()       # (ts, depth) of recent troughs, for adaptive k
        self._trough: float | None = None    # deepest depth of the trough in progress
        self.k = self.k_fixed
        self.k_adapted = False
        self.blink_depth: float | None = None

    def _adapt(self, ts: float) -> None:
        """Learn blink_depth from the recent trough depths (Otsu), and k too if adaptive.
        Without a clear split: k_fixed and no depth."""
        while self._troughs and ts - self._troughs[0][0] > self.adapt_window_s:
            self._troughs.popleft()
        cut = otsu_cut([d for _, d in self._troughs], self.min_dips, self.min_separation)
        self.blink_depth = (None if cut is None else
                            statistics.median(d for _, d in self._troughs if d > cut))
        self.k_adapted = self.adaptive and cut is not None
        self.k = (min(max(1.0 - cut, self.k_range[0]), self.k_range[1]) if self.k_adapted
                  else self.k_fixed)

    def _track_trough(self, ts: float, depth: float) -> None:
        if depth > self.min_depth:
            self._trough = depth if self._trough is None else max(self._trough, depth)
        elif self._trough is not None and depth < self.min_depth / 2:   # back up: trough done
            self._troughs.append((ts, self._trough))
            self._trough = None
            self._adapt(ts)

    def _ref(self, fallback: float | None) -> float | None:
        if self._hist and self._hist[-1][0] - self._hist[0][0] >= self.ref_min_s:
            return statistics.median(v for _, v in self._hist)
        return fallback

    def update(self, ts: float, ear: float, fallback_ref: float | None = None) -> dict:
        """One EAR sample. Returns the state, with "blink" = {ts, duration_ms} on the
        sample that completes a blink, else None."""
        if self._last_ts is not None and ts - self._last_ts > self.max_gap_s:
            self._dip_start = None           # face lost mid-dip: don't guess
            self._trough = None
        self._last_ts = ts
        smooth = self._filter(ear, ts)
        while self._hist and ts - self._hist[0][0] > self.ref_window_s:
            self._hist.popleft()
        ref = self._ref(fallback_ref)
        blink = None
        if ref:
            self._track_trough(ts, 1.0 - smooth / ref)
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
        return {"ok": True, "ear_smooth": smooth, "ref": ref, "k": self.k, "k_adapted": self.k_adapted,
                "blink_depth": self.blink_depth,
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
