"""Head pose, baseline method: yaw, roll and rough pitch from YuNet's 5 face points.

No extra model: presence (YuNet) already finds both eye centres, the nose tip and both
mouth corners. This detector reads them from `ctx["presence"]`.

Geometry (all distances divided by the eye distance, so the result doesn't depend on how
far you sit or the image size):

    roll  = angle of the eye line                              (exact, 2D)
    yaw   = atan( r / k_yaw ),   r = (nose.x - eyes_mid.x) / eye_distance
    pitch = atan( (p - p0) / k_pitch ),
            p = (nose.y - eyes_mid.y) / (mouth_mid.y - eyes_mid.y)

Why yaw works: the nose tip sticks out by depth d in front of the eyes. Turning by θ moves
it sideways by d·sinθ while the eye distance shrinks to IOD·cosθ, so r = (d/IOD)·tanθ.
k_yaw = d/IOD ≈ 0.5 for an average face; pitch works the same way with the eye-to-mouth
height (k_pitch ≈ 0.45, neutral p0 ≈ 0.5). The k's only scale the angles; the screen
calibration measures *your* range in these units, so look_away doesn't depend on them.

The points are first rotated back by -roll, so a tilted head isn't read as a turn.
Signs (image coordinates): yaw > 0 = nose towards image right, pitch > 0 = nose down
(looking down), roll > 0 = clockwise in the image.

Raw and One-Euro-smoothed angles are both returned (raw for analysis, smoothed for events).

FULL method (method: full): Facemark LBF finds 68 landmarks inside the YuNet box (on the
640x480 grayscale frame, every `landmarks_every_n` frames), then cv2.solvePnP turns a
generic 3D face model until its 6 points (nose tip, chin, outer eye corners, mouth
corners) line up with the landmarks. That is real 3D, so turning and nodding together is
handled correctly. method: both computes and logs both (for comparisons); events then use
`events_from`.
"""

import math
import time
from pathlib import Path

import cv2
import numpy as np

from tracker.filters import OneEuroFilter

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LBF = "models/lbfmodel.yaml"

# Generic 3D face (the classic head-pose model), in a right-handed frame aligned with the
# camera when facing it: x = image right, y = image down, z = away from the camera. Nose
# tip at the origin; units are roughly 0.3 mm (scale only affects distance, not angles).
FACE_3D = np.array([(0.0, 0.0, 0.0),          # nose tip            LBF 30
                    (0.0, 330.0, 65.0),       # chin                LBF 8
                    (-225.0, -170.0, 135.0),  # outer eye corner, image left   LBF 36
                    (225.0, -170.0, 135.0),   # outer eye corner, image right  LBF 45
                    (-150.0, 150.0, 125.0),   # mouth corner, image left       LBF 48
                    (150.0, 150.0, 125.0)])   # mouth corner, image right      LBF 54
LBF_INDEX = [30, 8, 36, 45, 48, 54]


def camera_matrix(width: int, height: int) -> np.ndarray:
    """Approximate intrinsics: focal length = image width, centre = image middle. A wrong
    focal length only scales the angles a little; the screen calibration absorbs it."""
    return np.array([[width, 0, width / 2], [0, width, height / 2], [0, 0, 1]], float)


def pose_from_landmarks(points6, width: int, height: int, guess=None):
    """(yaw, pitch, roll) in degrees + (rvec, tvec) from the 6 image points, or None.

    solvePnP finds the rotation + translation of FACE_3D that best reprojects onto the
    points. `guess` (last rvec, tvec) makes it faster and steadier between frames.
    Signs match the baseline: yaw > 0 = nose towards image right, pitch > 0 = looking down,
    roll > 0 = clockwise."""
    img = np.asarray(points6, dtype=np.float64).reshape(-1, 1, 2)
    k = camera_matrix(width, height)
    if guess is not None:
        ok, rvec, tvec = cv2.solvePnP(FACE_3D, img, k, None, guess[0].copy(), guess[1].copy(),
                                      useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
    else:
        ok, rvec, tvec = cv2.solvePnP(FACE_3D, img, k, None, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok or tvec[2, 0] <= 0:          # behind the camera: a wrong solution
        return None
    r, _ = cv2.Rodrigues(rvec)
    yaw = -math.degrees(math.asin(max(-1.0, min(1.0, -r[2, 0]))))   # mirrored to match baseline
    pitch = math.degrees(math.atan2(r[2, 1], r[2, 2]))
    roll = math.degrees(math.atan2(r[1, 0], r[0, 0]))
    return (yaw, pitch, roll), (rvec, tvec)


def angles_from_points(points, k_yaw: float = 0.5, k_pitch: float = 0.45,
                       p0: float = 0.5) -> tuple[float, float, float] | None:
    """(yaw, pitch, roll) in degrees from YuNet's 5 points, or None if they're unusable.

    points: [right_eye, left_eye, nose, right_mouth, left_mouth], each (x, y). "Right eye"
    is the person's right eye, which appears on the LEFT of the image.
    """
    (ex0, ey0), (ex1, ey1), (nx, ny), (mx0, my0), (mx1, my1) = points
    iod = math.hypot(ex1 - ex0, ey1 - ey0)
    if iod < 1e-6:
        return None
    roll = math.atan2(ey1 - ey0, ex1 - ex0)
    # Rotate everything by -roll around the eye midpoint: eye line becomes horizontal.
    cx, cy = (ex0 + ex1) / 2, (ey0 + ey1) / 2
    c, s = math.cos(-roll), math.sin(-roll)
    rot = lambda x, y: (c * (x - cx) - s * (y - cy), s * (x - cx) + c * (y - cy))
    nose_x, nose_y = rot(nx, ny)
    _, mouth_y = rot((mx0 + mx1) / 2, (my0 + my1) / 2)
    if mouth_y < 1e-6:                     # mouth not below the eyes: points are garbage
        return None
    yaw = math.atan((nose_x / iod) / k_yaw)
    pitch = math.atan((nose_y / mouth_y - p0) / k_pitch)
    return math.degrees(yaw), math.degrees(pitch), math.degrees(roll)


class HeadPoseDetector:
    name = "headpose"
    METHODS = ("baseline", "full", "both")

    def __init__(self, k_yaw: float = 0.5, k_pitch: float = 0.45, p0: float = 0.5,
                 min_cutoff: float = 1.0, beta: float = 0.05, d_cutoff: float = 1.0, size=None,
                 screen: dict | None = None, screen_full: dict | None = None, method: str = "baseline",
                 landmarks_every_n: int = 2, lbf_model: str = DEFAULT_LBF, events_from: str = "baseline",
                 facemark=None, **_ignored):
        if method not in self.METHODS:
            raise ValueError(f"headpose method must be one of {self.METHODS}")
        self.k_yaw, self.k_pitch, self.p0 = k_yaw, k_pitch, p0
        self.method = method
        self.events_from = method if method != "both" else events_from
        # Each method measures in its own units, so each has its own calibrated range.
        # Here it only marks "away" for /stream; look_away itself is decided in tracker/main.py.
        self.screen = {"baseline": screen, "full": screen_full}[self.events_from]
        self.every_n = max(1, int(landmarks_every_n))
        new_filters = lambda: {a: OneEuroFilter(min_cutoff, beta, d_cutoff) for a in ("yaw", "pitch", "roll")}
        self._filters = {"baseline": new_filters(), "full": new_filters()}
        self._fm = None
        if method in ("full", "both"):
            self._fm = facemark or self._load_lbf(lbf_model)   # loaded once (~84 MB)
        self._gray = None             # reused grayscale buffer for LBF
        self._face_frames = 0
        self._last_full = None        # (raw angles, smoothed angles) from the last LBF frame
        self._guess = None            # last solvePnP pose, the next frame's starting point

    @staticmethod
    def _load_lbf(model: str):
        path = Path(model)
        path = path if path.is_absolute() else PROJECT_ROOT / path
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing. Download it with: bash scripts/get_models.sh")
        fm = cv2.face.createFacemarkLBF()
        fm.loadModel(str(path))
        return fm

    def _smooth(self, method: str, raw, ts: float) -> dict:
        f = self._filters[method]
        out = {}
        for name, value in zip(("yaw", "pitch", "roll"), raw):
            out[f"{name}_raw"] = value
            out[name] = f[name](value, ts)
        return out

    def _full(self, small, presence: dict, ctx: dict, ts: float) -> dict | None:
        """LBF + solvePnP every `every_n` face frames; in between, the last result is reused."""
        self._face_frames += 1
        if self._last_full is not None and (self._face_frames - 1) % self.every_n:
            return self._last_full
        full = ctx.get("_frame") if ctx.get("_frame") is not None else small
        h, w = full.shape[:2]
        if self._gray is None or self._gray.shape != (h, w):
            self._gray = np.empty((h, w), np.uint8)
        cv2.cvtColor(full, cv2.COLOR_BGR2GRAY, dst=self._gray)
        s = w / small.shape[1]                         # YuNet box is in 320x240 coordinates
        x, y, bw, bh = presence["box"]
        ok, lms = self._fm.fit(self._gray, np.array([[x * s, y * s, bw * s, bh * s]], dtype=np.int32))
        if not ok or not len(lms):
            return None
        pts = np.asarray(lms[0]).reshape(-1, 2)[LBF_INDEX]
        res = pose_from_landmarks(pts, w, h, self._guess)
        if res is None:
            self._guess = None
            return None
        angles, self._guess = res
        self._last_full = self._smooth("full", angles, ts)
        return self._last_full

    def process(self, frame, ts: float, ctx: dict | None = None) -> dict:
        t0 = time.perf_counter()
        ctx = ctx or {}
        presence = ctx.get("presence") or {}
        points = presence.get("points") if presence.get("present") else None
        if points is None:
            self._last_full = None                     # face gone: don't reuse old landmarks
            return {"ok": False, "ms": (time.perf_counter() - t0) * 1000}
        results = {}
        if self.method in ("baseline", "both"):
            angles = angles_from_points(points, self.k_yaw, self.k_pitch, self.p0)
            if angles is not None:
                results["baseline"] = self._smooth("baseline", angles, ts)
        if self.method in ("full", "both") and presence.get("box"):
            t1 = time.perf_counter()
            full = self._full(frame, presence, ctx, ts)
            if full is not None:
                results["full"] = full
            landmarks_ms = (time.perf_counter() - t1) * 1000
        else:
            landmarks_ms = 0.0
        main = results.get(self.events_from)
        if main is None:
            return {"ok": False, "ms": (time.perf_counter() - t0) * 1000}
        out = {"ok": True, **main, "method": self.events_from}
        if self.method == "both":                      # both sets, for comparison runs
            for m, r in results.items():
                out.update({f"{k}_{m}": v for k, v in r.items()})
            out["landmarks_ms_full"] = landmarks_ms
        out["away"] = outside_screen(out["yaw"], out["pitch"], self.screen) if self.screen else None
        out["landmarks_ms"] = landmarks_ms
        out["ms"] = (time.perf_counter() - t0) * 1000
        return out


# --- screen range + calibration -------------------------------------------------------
CORNERS = ("top-left", "top-right", "bottom-right", "bottom-left")


def outside_screen(yaw: float, pitch: float, screen: dict) -> bool:
    """True if the (smoothed) head pose is outside the calibrated screen range."""
    (y0, y1), (p0, p1) = screen["yaw"], screen["pitch"]
    return not (y0 <= yaw <= y1 and p0 <= pitch <= p1)


def screen_range(corners: dict[str, list[tuple[float, float]]], margin: float = 5.0,
                 min_span: tuple[float, float] = (5.0, 3.0)) -> dict:
    """Screen range from (yaw, pitch) samples per corner: the median per corner (robust to a
    stray frame), then min/max over the corners, widened by `margin` degrees each side."""
    import statistics
    med = {}
    for name, samples in corners.items():
        if len(samples) < 5:
            raise ValueError(f"too few head-pose samples while looking at the {name} corner "
                             f"({len(samples)}); stay in view of the camera")
        med[name] = (statistics.median(s[0] for s in samples), statistics.median(s[1] for s in samples))
    yaws, pitches = [m[0] for m in med.values()], [m[1] for m in med.values()]
    # A screen seen from ~60 cm spans tens of degrees. If the head hardly moved, the user
    # didn't follow the prompts (or moved only the eyes): saving that range would make
    # look_away fire almost all the time, so refuse instead.
    if max(yaws) - min(yaws) < min_span[0] and max(pitches) - min(pitches) < min_span[1]:
        raise ValueError(f"your head hardly moved (yaw span {max(yaws) - min(yaws):.1f}°, "
                         f"pitch span {max(pitches) - min(pitches):.1f}°). Turn your head towards "
                         "each corner, not just your eyes, and run the calibration again")
    return {"yaw": [round(min(yaws) - margin, 1), round(max(yaws) + margin, 1)],
            "pitch": [round(min(pitches) - margin, 1), round(max(pitches) + margin, 1)],
            "corners": {k: [round(v[0], 1), round(v[1], 1)] for k, v in med.items()}}


SCREEN_KEYS = {"baseline": "screen", "full": "screen_full"}


def screen_for(headpose_cfg: dict, method: str) -> dict | None:
    """The calibrated screen range for one method (baseline: `screen`, full: `screen_full`)."""
    return (headpose_cfg or {}).get(SCREEN_KEYS[method])


def calibrated_methods(method: str) -> list[str]:
    """Which methods a calibration run measures: both of them in method 'both'."""
    return ["baseline", "full"] if method == "both" else [method]


SCREEN_TABLE = """
CREATE TABLE IF NOT EXISTS screen_calibrations (
    ts          REAL NOT NULL,      -- Unix time of the calibration
    session_id  INTEGER,            -- the session it was made for (NULL: none yet)
    method      TEXT NOT NULL,      -- baseline | full: each has its own zero point
    yaw_lo REAL, yaw_hi REAL, pitch_lo REAL, pitch_hi REAL,   -- range incl. margin, degrees
    corners     TEXT                -- JSON: median (yaw, pitch) per corner
);
CREATE INDEX IF NOT EXISTS screen_calibrations_by_method ON screen_calibrations(method, ts);
"""


def save_screen(db_path, screen: dict, method: str, ts: float, session_id: int | None = None) -> None:
    """Store one calibration in the database (kept forever: a history of where the camera
    was). Not in config.yaml: that file is in git and would change every session."""
    import json
    import sqlite3
    from contextlib import closing
    with closing(sqlite3.connect(db_path, timeout=5.0)) as db, db:
        db.executescript(SCREEN_TABLE)
        db.execute("INSERT INTO screen_calibrations VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                   (ts, session_id, method, *screen["yaw"], *screen["pitch"],
                    json.dumps(screen.get("corners", {}))))


def latest_screen(db_path, method: str) -> dict | None:
    """The newest stored range for one method, or None (no calibration in the database yet:
    callers fall back to config.yaml's `screen` / `screen_full`)."""
    import sqlite3
    from contextlib import closing
    try:
        with closing(sqlite3.connect(db_path, timeout=5.0)) as db:
            row = db.execute("SELECT yaw_lo, yaw_hi, pitch_lo, pitch_hi, ts FROM screen_calibrations "
                             "WHERE method = ? ORDER BY ts DESC LIMIT 1", (method,)).fetchone()
    except sqlite3.OperationalError:                 # no table yet
        return None
    if row is None:
        return None
    return {"yaw": [row[0], row[1]], "pitch": [row[2], row[3]], "ts": row[4]}


def read_angles(db_path, t0: float, t1: float, suffix: str = "") -> list[tuple[float, float, float]]:
    """(ts, yaw, pitch) smoothed angles the running tracker logged between t0 and t1.
    suffix "_full" / "_baseline" reads one method's own angles (logged in method 'both')."""
    import sqlite3
    from contextlib import closing
    yaw, pitch = f"yaw{suffix}", f"pitch{suffix}"
    with closing(sqlite3.connect(db_path, timeout=5.0)) as db:
        rows = db.execute("SELECT ts, name, value FROM signals WHERE detector = 'headpose' "
                          "AND name IN (?, ?) AND ts >= ? AND ts <= ? ORDER BY ts",
                          (yaw, pitch, t0, t1)).fetchall()
    by_ts: dict[float, dict] = {}
    for ts, name, value in rows:
        by_ts.setdefault(ts, {})[name] = value
    return [(ts, v[yaw], v[pitch]) for ts, v in sorted(by_ts.items()) if len(v) == 2]


def calibrate(db_path, out=print, wall=None, sleep=None, beep=None,
              hold_s: float = 2.5, skip_s: float = 0.8, margin: float = 5.0,
              methods: tuple = ("baseline",), session_id: int | None = None,
              speak=lambda text: None) -> dict:
    """Ask the user to look at each screen corner for hold_s seconds and save the range
    in the database (screen_calibrations); the tracker loads it at the next session start.

    Doesn't open the camera: reads the angles the running tracker logs (analytics.signals),
    so the tracker keeps the camera. The first skip_s of each corner is ignored (the head is
    still moving there). Signals are written every 5 s, so we wait for them at the end.

    methods: which head-pose methods to calibrate. With the tracker in method 'both', pass
    ("baseline", "full"): the SAME head movements give each method its own range.
    Returns {method: range}."""
    import time as _t
    wall, sleep = wall or _t.time, sleep or _t.sleep
    if beep is None:
        from analytics.protocol import beep
    both = len(methods) > 1
    suffix = (lambda m: f"_{m}") if both else (lambda m: "")
    now = wall()
    for m in methods:
        if not read_angles(db_path, now - 10, now, suffix(m)):
            raise RuntimeError(f"no {m} head angles logged in the last 10 s. Is the tracker running "
                               f"(python -m tracker.main) with headpose method "
                               f"{'both' if both else m}, and are you in view?")
    out("Look at each corner of your screen when asked; turn your head, not just your eyes.")
    speak("Calibration. Turn your head to each corner.")
    for i in (3, 2, 1):
        out(f"  starting in {i}...")
        sleep(1)
    windows = {}
    for name in CORNERS:
        beep()
        out(f"  -> look at the {name.upper()} corner")
        speak(name.replace("-", " "))
        t0 = wall()
        sleep(hold_s)
        windows[name] = (t0 + skip_s, wall())
    beep()
    out("  done, reading the angles...")
    speak("Done")
    deadline = wall() + 8                            # signals are flushed every 5 s
    end = windows[CORNERS[-1]][1]
    while not all(read_angles(db_path, end - 0.3, end + 5, suffix(m)) for m in methods) \
            and wall() < deadline:
        sleep(0.5)
    screens = {}
    for m in methods:                                # compute all first: save nothing if one fails
        samples = {n: [(y, p) for _, y, p in read_angles(db_path, a, b, suffix(m))]
                   for n, (a, b) in windows.items()}
        screens[m] = screen_range(samples, margin)
    ts = wall()
    for m, screen in screens.items():
        save_screen(db_path, screen, m, ts, session_id)
    return screens


def main(argv=None) -> int:
    import argparse
    import sys

    from tracker.pipeline import load_config
    from tracker.store import PROJECT_ROOT
    parser = argparse.ArgumentParser(prog="python -m tracker.detectors.headpose")
    parser.add_argument("command", choices=["calibrate"])
    args = parser.parse_args(argv)
    cfg = load_config()
    db = PROJECT_ROOT / cfg.get("store", {}).get("path", "data/seeker.db")
    method = cfg.get("detectors", {}).get("headpose", {}).get("method", "baseline")
    try:
        from analytics.protocol import speak
        screens = calibrate(db, methods=tuple(calibrated_methods(method)), speak=speak)
    except (RuntimeError, ValueError) as e:
        print(f"Calibration failed: {e}", file=sys.stderr)
        return 1
    for m, screen in screens.items():
        print(f"\n{m} method, corner medians (yaw, pitch):")
        for k, v in screen["corners"].items():
            print(f"  {k:<13} {v[0]:+6.1f}  {v[1]:+6.1f}")
        print(f"  screen range (with margin): yaw {screen['yaw']}, pitch {screen['pitch']}"
              f"  ({m})")
    print("\nSaved to the database (screen_calibrations). The running tracker uses it from the "
          "next session start (or restart it).")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
