"""One-Euro filter: smooth a noisy signal without making fast movements lag.

Casiez, Roussel & Vogel (2012), "1€ Filter". The idea in one line: a low-pass filter whose
cut-off frequency rises with the signal's speed.

- Head still   -> speed ~0 -> cut-off = min_cutoff (e.g. 1 Hz)  -> strong smoothing: jitter gone.
- Head turning -> speed high -> cut-off = min_cutoff + beta*|speed| -> weak smoothing: little lag.

A fixed low-pass filter has to pick one of the two; this one picks per sample.
Pure arithmetic on floats: no allocation, no state outside the object.
"""

import math


def _alpha(cutoff_hz: float, dt: float) -> float:
    """Smoothing factor of a first-order low-pass filter for this cut-off and time step."""
    tau = 1.0 / (2 * math.pi * cutoff_hz)
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter:
    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.05, d_cutoff: float = 1.0,
                 max_gap: float = 1.0):
        """
        min_cutoff: cut-off (Hz) when the signal is still. Lower = smoother, more lag.
        beta:       how fast the cut-off rises with speed. Higher = less lag when moving.
        d_cutoff:   cut-off (Hz) for the speed estimate itself (it's noisy too).
        max_gap:    if no sample arrives for this long (s), start over: the value may have
                    changed a lot meanwhile (e.g. the face was lost while turning).
        """
        self.min_cutoff, self.beta, self.d_cutoff, self.max_gap = min_cutoff, beta, d_cutoff, max_gap
        self.reset()

    def reset(self) -> None:
        self._x = None      # last filtered value
        self._dx = 0.0      # last filtered speed
        self._t = None

    def __call__(self, x: float, t: float) -> float:
        if self._t is None or t - self._t > self.max_gap:
            self._x, self._dx, self._t = x, 0.0, t
            return x
        dt = t - self._t
        if dt <= 0:                       # same or older timestamp: nothing new to learn
            return self._x
        dx = (x - self._x) / dt           # raw speed
        self._dx += _alpha(self.d_cutoff, dt) * (dx - self._dx)
        cutoff = self.min_cutoff + self.beta * abs(self._dx)
        self._x += _alpha(cutoff, dt) * (x - self._x)
        self._t = t
        return self._x
