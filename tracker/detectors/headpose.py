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
"""

import math
import time

from tracker.filters import OneEuroFilter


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

    def __init__(self, k_yaw: float = 0.5, k_pitch: float = 0.45, p0: float = 0.5,
                 min_cutoff: float = 1.0, beta: float = 0.05, d_cutoff: float = 1.0, size=None,
                 **_ignored):
        self.k_yaw, self.k_pitch, self.p0 = k_yaw, k_pitch, p0
        self._filters = {a: OneEuroFilter(min_cutoff, beta, d_cutoff) for a in ("yaw", "pitch", "roll")}

    def process(self, frame, ts: float, ctx: dict | None = None) -> dict:
        t0 = time.perf_counter()
        presence = (ctx or {}).get("presence") or {}
        points = presence.get("points") if presence.get("present") else None
        angles = angles_from_points(points, self.k_yaw, self.k_pitch, self.p0) if points else None
        if angles is None:
            return {"ok": False, "ms": (time.perf_counter() - t0) * 1000}
        out = {"ok": True}
        for name, raw in zip(("yaw", "pitch", "roll"), angles):
            out[f"{name}_raw"] = raw
            out[name] = self._filters[name](raw, ts)
        out["ms"] = (time.perf_counter() - t0) * 1000
        return out
