"""Eyes: eye aspect ratio (EAR) per eye from Facemark LBF landmarks, on the fast eye path.

Runs in its own thread (tracker/pipeline.py `EyePath`) at `pipeline.eye_fps`, because
blinks last only 100-400 ms. It doesn't detect faces itself: it takes the face path's
latest YuNet box (at most `max_box_age_s` old) and fits LBF's 68 points inside it on the
full-resolution grayscale frame (eyes are only ~30 px wide at 640x480, so no downscaling).

Why LBF on every eye frame, and not "last landmarks + a light eye-only refit":
- LBF can't fit an eye on its own: it is a whole-face model, so it needs the face box.
- Its cost is fixed per face (~11.4 ms on the Pi 4) -> ~17% of one core at 15 fps. The
  alternative still needs LBF on the face path to find the eyes (~11% at 10 fps) plus a
  home-made eyelid measure that glasses and lighting can break. ~5% CPU is not worth that.
- Each fit starts fresh from the face box, so EAR has no lag from earlier frames.
Known risk: LBF learned mostly open eyes, so closures may look shallower than they are.

EAR (Soukupova & Cech 2016), 6 points per eye p0..p5 (p0, p3 = corners):
    EAR = (|p1 - p5| + |p2 - p4|) / (2 |p0 - p3|)
Open eyes ~0.25-0.35, closed ~0.05-0.15. It is a ratio, so distance to the camera cancels.

Naming is the PERSON's side (as in YuNet): LBF 36-41 = right eye (image left),
42-47 = left eye (image right).

Open-eye baseline: everyone's open EAR differs (eye shape, camera angle), so blink and
drowsy thresholds are relative to `baseline`, the median EAR over the first `baseline_s`
seconds of face time after start / each session start. The median ignores the ~3-5% of
time spent blinking. Samples taken while the head is off screen (looking at the lap
narrows the eyes) are skipped.
"""

import statistics
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LBF = "models/lbfmodel.yaml"
RIGHT_EYE = slice(36, 42)   # person's right eye, image left
LEFT_EYE = slice(42, 48)


def eye_aspect_ratio(p) -> float | None:
    """EAR from 6 eye points (p0 outer/inner corner ... p3 other corner), or None."""
    p = np.asarray(p, dtype=np.float64).reshape(6, 2)
    width = np.linalg.norm(p[0] - p[3])
    if width < 1e-6:
        return None
    return float((np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])) / (2.0 * width))


class OpenEyeBaseline:
    """Median EAR over the first `window_s` seconds of usable face time.

    Face time is summed from the gaps between samples, each capped at `max_step_s`, so
    time without a face (no samples) doesn't count. Until then `value` is None."""

    def __init__(self, window_s: float = 120.0, max_step_s: float = 0.5):
        self.window_s, self.max_step_s = window_s, max_step_s
        self.reset()

    def reset(self) -> None:
        self.value: float | None = None
        self._samples: list[float] = []
        self._face_time = 0.0
        self._last_ts: float | None = None

    @property
    def ready(self) -> bool:
        return self.value is not None

    @property
    def progress(self) -> float:
        """0..1 share of the calibration window collected."""
        return 1.0 if self.ready else min(1.0, self._face_time / self.window_s)

    def add(self, ts: float, ear: float, use: bool = True) -> bool:
        """Add one sample. Returns True exactly when the baseline becomes ready."""
        if self.ready:
            return False
        if self._last_ts is not None and ts > self._last_ts:
            step = ts - self._last_ts
            if use and step <= self.max_step_s:
                self._face_time += step
        self._last_ts = ts
        if use:
            self._samples.append(ear)
        if self._face_time >= self.window_s and self._samples:
            self.value = float(statistics.median(self._samples))
            self._samples = []          # free the memory; only the median is kept
            return True
        return False


class EyesDetector:
    name = "eyes"

    def __init__(self, lbf_model: str = DEFAULT_LBF, baseline_s: float = 120.0,
                 max_box_age_s: float = 0.5, facemark=None, **_ignored):
        self.max_box_age_s = max_box_age_s
        self.baseline = OpenEyeBaseline(baseline_s)
        self._fm = facemark or self._load_lbf(lbf_model)   # loaded once (~74 MB in the pipeline)
        self._gray = None                                  # reused grayscale buffer

    @staticmethod
    def _load_lbf(model: str):
        path = Path(model)
        path = path if path.is_absolute() else PROJECT_ROOT / path
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing. Download it with: bash scripts/get_models.sh")
        fm = cv2.face.createFacemarkLBF()
        fm.loadModel(str(path))
        return fm

    def reset_baseline(self) -> None:
        """Start a new open-eye calibration (tracker start, new session)."""
        self.baseline.reset()

    def process(self, frame, ts: float, ctx: dict | None = None) -> dict:
        """frame: full-resolution BGR. ctx["face_box"]: (x, y, w, h) in frame pixels from
        the face path; ctx["away"]: True if the head is off screen (None = unknown)."""
        t0 = time.perf_counter()
        ctx = ctx or {}
        box = ctx.get("face_box")
        if box is None or box[2] <= 0 or box[3] <= 0:
            return {"ok": False, "ms": (time.perf_counter() - t0) * 1000}
        h, w = frame.shape[:2]
        if self._gray is None or self._gray.shape != (h, w):
            self._gray = np.empty((h, w), np.uint8)
        cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY, dst=self._gray)
        ok, lms = self._fm.fit(self._gray, np.array([box], dtype=np.int32))
        if not ok or not len(lms):
            return {"ok": False, "ms": (time.perf_counter() - t0) * 1000}
        pts = np.asarray(lms[0], dtype=np.float32).reshape(-1, 2)
        right, left = eye_aspect_ratio(pts[RIGHT_EYE]), eye_aspect_ratio(pts[LEFT_EYE])
        if right is None or left is None:
            return {"ok": False, "ms": (time.perf_counter() - t0) * 1000}
        ear = (right + left) / 2
        became_ready = self.baseline.add(ts, ear, use=ctx.get("away") is not True)
        return {
            "ok": True,
            "ear_right": right, "ear_left": left, "ear": ear,
            "baseline": self.baseline.value,
            "baseline_new": became_ready,              # True on the one frame it is set
            "baseline_progress": self.baseline.progress,
            # 12 eye points (frame pixels) for the /stream overlay only; never stored
            "points": pts[36:48].tolist(),
            "frame_w": w,                              # so the overlay can scale the points
            "ms": (time.perf_counter() - t0) * 1000,
        }
