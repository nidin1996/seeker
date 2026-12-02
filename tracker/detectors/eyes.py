"""Eyes: eye aspect ratio (EAR) per eye from Face Mesh landmarks, on the fast eye path.

Runs in its own thread (tracker/pipeline.py `EyePath`) at `pipeline.eye_fps`, because
blinks last only 100-400 ms. It doesn't detect faces itself: it takes the face path's
latest YuNet box (at most `max_box_age_s` old), cuts a square crop 1.5x the box from the
full-resolution frame, scales it to 192x192 and runs the Face Mesh model (468 points) on it.

Why Face Mesh and not Facemark LBF (measured 2026-12-01, analytics/README.md, Eye path):
- LBF can't see closed eyes. It starts from an average face learned on photos with mostly
  open eyes, so it keeps drawing open eyelids: 5 s with eyes shut moved its EAR from 0.318
  to 0.300 (AUC 0.55, a coin flip). 1280x720 instead of 640 px changed nothing: it is a
  bias of the model, not a lack of pixels.
- Face Mesh on the same frames: open 0.201, closed 0.146, AUC 0.95, less noise.
- 24 ms per frame vs 13 ms, but 1.2 MB instead of ~90 MB of RAM.
- The model file (Apache-2.0) is run by OpenCV's cv2.dnn (it reads .tflite). The
  `mediapipe` Python package is NOT used: it crashes on the Pi 4.
- Its eye-refined variant (face_landmark_with_attention) needs operators cv2.dnn lacks.
- 640x480 is enough: the crop (~240 px at 60 cm) is scaled down to 192 px anyway.

EAR (Soukupova & Cech 2016), 6 points per eye p0..p5 (p0, p3 = corners):
    EAR = (|p1 - p5| + |p2 - p4|) / (2 |p0 - p3|)
It is a ratio, so distance to the camera cancels. Absolute values depend on where a model
puts its eye points (Face Mesh open ~0.20), which is why thresholds use the baseline.

Naming is the PERSON's side (as in YuNet): mesh 33/160/158/133/153/144 = right eye
(image left), 362/385/387/263/373/380 = left eye (image right).

Eye-openness MEASURES (step 2, under comparison; tune.py measures picks one for blink.py).
The first blink protocol (session 7) showed EAR moves too little in a blink (median dip to
0.81 x open, AUC 0.73 against no-blink windows). So two more measures are computed from
the same frame:
- lid_gap: only the middle eyelid points (mesh 159-145 / 386-374) / eye width. The middle
  of the lid moves most; EAR averages it with the outer pairs, which move less.
- eye_dark: 1 - mean(eye centre) / mean(cheek just below the eye), from the PIXELS. Open:
  the dark iris/pupil shows (high value); closed: eyelid skin, about as bright as the
  cheek (near 0). It doesn't depend on where the model believes the lid is, and as a ratio
  lighting cancels. Glasses glare can disturb it: the study will show.
The crop is rotated so the eye line (YuNet's two eye points) is level, as Google's own
pipeline does: the model was trained on level faces.

Open-eye baseline: everyone's open EAR differs (eye shape, camera angle), so blink and
drowsy thresholds are relative to `baseline`, the median EAR over the first `baseline_s`
seconds of face time after start / each session start. The median ignores the ~3-5% of
time spent blinking. Samples taken while the head is off screen (looking at the lap
narrows the eyes) are skipped.
"""

import math
import statistics
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MESH = "models/face_landmark.tflite"
MESH_SIZE = 192                                   # the model's input is 192x192 RGB, 0..1
CROP_SCALE = 1.5                                  # crop side = 1.5 x the face box (checked live)
RIGHT_EYE = [33, 160, 158, 133, 153, 144]         # person's right eye, image left
LEFT_EYE = [362, 385, 387, 263, 373, 380]
EYE_POINTS = RIGHT_EYE + LEFT_EYE                 # the 12 points for the /stream overlay
# Middle of the upper / lower lid and the two corners, per eye (for lid_gap and eye_dark).
RIGHT_LID = (159, 145, 33, 133)
LEFT_LID = (386, 374, 362, 263)
DARK_CENTRE = (0.20, 0.12)    # eye-centre box half-size, in eye widths (about the iris)
DARK_CHEEK = (0.25, 0.12, 0.55)   # cheek box half-size and its offset below the eye centre
MIN_FACE_SCORE = 0.5                              # the model's own "is this a face" output


def eye_aspect_ratio(p) -> float | None:
    """EAR from 6 eye points (p0 outer/inner corner ... p3 other corner), or None."""
    p = np.asarray(p, dtype=np.float64).reshape(6, 2)
    width = np.linalg.norm(p[0] - p[3])
    if width < 1e-6:
        return None
    return float((np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])) / (2.0 * width))


def lid_gap(pts, idx) -> float | None:
    """Middle-lid distance / eye width (idx = upper, lower, corner, corner)."""
    up, low, c0, c1 = (np.asarray(pts[i], np.float64) for i in idx)
    width = np.linalg.norm(c1 - c0)
    return float(np.linalg.norm(up - low) / width) if width > 1e-6 else None


def _box_mean(img, cx, cy, hw, hh) -> float | None:
    h, w = img.shape[:2]
    x0, x1 = max(0, int(round(cx - hw))), min(w, int(round(cx + hw)) + 1)
    y0, y1 = max(0, int(round(cy - hh))), min(h, int(round(cy + hh)) + 1)
    if x1 <= x0 or y1 <= y0:
        return None
    return float(img[y0:y1, x0:x1].mean())


def eye_darkness(img, corner0, corner1) -> float | None:
    """1 - mean(eye centre box) / mean(cheek box below it), on a level crop. Open eye:
    dark iris -> high; closed: lid skin ~ cheek -> about 0. None if a box is outside."""
    (x0, y0), (x1, y1) = corner0, corner1
    w = float(np.hypot(x1 - x0, y1 - y0))
    if w < 2:
        return None
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    centre = _box_mean(img, cx, cy, DARK_CENTRE[0] * w, DARK_CENTRE[1] * w)
    cheek = _box_mean(img, cx, cy + DARK_CHEEK[2] * w, DARK_CHEEK[0] * w, DARK_CHEEK[1] * w)
    if centre is None or cheek is None or cheek < 1:
        return None
    return 1.0 - centre / cheek


def crop_matrix(box, eye_line=None, size: int = MESH_SIZE, scale: float = CROP_SCALE) -> np.ndarray:
    """2x3 affine: frame pixels -> crop pixels. A square 1.5x the face box around its
    centre, scaled to size x size, and rotated so that eye_line ((x, y), (x, y)) is level."""
    x, y, w, h = box
    s = size / (scale * max(w, h))
    a = 0.0
    if eye_line is not None:
        (ex0, ey0), (ex1, ey1) = eye_line
        a = np.arctan2(ey1 - ey0, ex1 - ex0)
    c, sn = np.cos(a) * s, np.sin(a) * s
    A = np.array([[c, sn], [-sn, c]])                 # rotate by -a, then scale
    centre = np.array([x + w / 2, y + h / 2])
    t = np.array([size / 2, size / 2]) - A @ centre
    return np.hstack([A, t[:, None]]).astype(np.float32)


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

    def __init__(self, mesh_model: str = DEFAULT_MESH, baseline_s: float = 120.0,
                 net=None, **_ignored):
        self.baseline = OpenEyeBaseline(baseline_s)
        self._net = net or self._load_mesh(mesh_model)     # loaded once (1.2 MB)
        self._outs = self._net.getUnconnectedOutLayersNames()
        # Reused buffers: the crop (BGR, uint8) and the model input (1, 3, 192, 192) float.
        self._crop = np.empty((MESH_SIZE, MESH_SIZE, 3), np.uint8)
        self._blob = np.empty((1, 3, MESH_SIZE, MESH_SIZE), np.float32)

    @staticmethod
    def _load_mesh(model: str):
        path = Path(model)
        path = path if path.is_absolute() else PROJECT_ROOT / path
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing. Download it with: bash scripts/get_models.sh")
        return cv2.dnn.readNetFromTFLite(str(path))

    def reset_baseline(self) -> None:
        """Start a new open-eye calibration (tracker start, new session)."""
        self.baseline.reset()

    def _fail(self, t0: float) -> dict:
        return {"ok": False, "ms": (time.perf_counter() - t0) * 1000}

    def process(self, frame, ts: float, ctx: dict | None = None) -> dict:
        """frame: full-resolution BGR. ctx["face_box"]: (x, y, w, h) in frame pixels from
        the face path; ctx["away"]: True if the head is off screen (None = unknown)."""
        t0 = time.perf_counter()
        ctx = ctx or {}
        box = ctx.get("face_box")
        if box is None or box[2] <= 0 or box[3] <= 0:
            return self._fail(t0)
        # Level square crop around the face, straight into the 192x192 buffer: one warp
        # does crop + rotate + scale (parts outside the frame become black).
        M = crop_matrix(box, ctx.get("eye_line"))
        cv2.warpAffine(frame, M, (MESH_SIZE, MESH_SIZE), dst=self._crop, flags=cv2.INTER_LINEAR)
        for c in range(3):                         # BGR -> RGB planes, 0..1
            np.multiply(self._crop[:, :, 2 - c], 1 / 255, out=self._blob[0, c], casting="unsafe")
        self._net.setInput(self._blob)
        lms, flag = self._net.forward(self._outs)
        score = 1 / (1 + math.exp(-float(np.asarray(flag).ravel()[0])))
        if score < MIN_FACE_SCORE:
            return self._fail(t0)
        pts = np.asarray(lms, np.float32).reshape(-1, 3)[:, :2]
        right, left = eye_aspect_ratio(pts[RIGHT_EYE]), eye_aspect_ratio(pts[LEFT_EYE])
        if right is None or left is None:
            return self._fail(t0)
        ear = (right + left) / 2
        became_ready = self.baseline.add(ts, ear, use=ctx.get("away") is not True)
        gap_r, gap_l = lid_gap(pts, RIGHT_LID), lid_gap(pts, LEFT_LID)
        dark_r = eye_darkness(self._crop, pts[RIGHT_LID[2]], pts[RIGHT_LID[3]])
        dark_l = eye_darkness(self._crop, pts[LEFT_LID[2]], pts[LEFT_LID[3]])
        Mi = cv2.invertAffineTransform(M)                 # crop pixels -> frame pixels
        eye_pts = pts[EYE_POINTS] @ Mi[:, :2].T + Mi[:, 2]
        return {
            "ok": True,
            "ear_right": right, "ear_left": left, "ear": ear,
            "baseline": self.baseline.value,
            "baseline_new": became_ready,              # True on the one frame it is set
            "baseline_progress": self.baseline.progress,
            "face_score": score,
            # candidate measures (None if not measurable this frame)
            "lid_gap_right": gap_r, "lid_gap_left": gap_l,
            "eye_dark_right": dark_r, "eye_dark_left": dark_l,
            # 12 eye points (frame pixels) for the /stream overlay only; never stored
            "points": eye_pts.tolist(),
            "frame_w": frame.shape[1],                 # so the overlay can scale the points
            "ms": (time.perf_counter() - t0) * 1000,
        }
