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
                 screen: dict | None = None, **_ignored):
        self.k_yaw, self.k_pitch, self.p0 = k_yaw, k_pitch, p0
        self.screen = screen          # calibrated range, only used to mark "away" for /stream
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
        out["away"] = outside_screen(out["yaw"], out["pitch"], self.screen) if self.screen else None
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


def write_screen_to_config(path, screen: dict, when: str) -> None:
    """Replace (or add) the `screen:` block under detectors.headpose in config.yaml.
    Text edit, not a YAML round-trip, so every comment in the file stays as it is."""
    from pathlib import Path
    p = Path(path)
    lines = p.read_text().splitlines(keepends=True)
    start = next((i for i, l in enumerate(lines) if l.rstrip() == "  headpose:"), None)
    if start is None:
        raise ValueError("config.yaml has no detectors.headpose section")
    end = start + 1                                  # end of the headpose block
    while end < len(lines) and (lines[end].startswith("    ") or not lines[end].strip()):
        end += 1
    while end > start + 1 and not lines[end - 1].strip():
        end -= 1                                     # keep blank lines outside the block
    block = [f"    screen:             # calibrated {when}: python -m tracker.detectors.headpose calibrate\n",
             f"      yaw: [{screen['yaw'][0]}, {screen['yaw'][1]}]       # degrees, smoothed\n",
             f"      pitch: [{screen['pitch'][0]}, {screen['pitch'][1]}]\n"]
    old = next((i for i in range(start + 1, end) if lines[i].startswith("    screen:")), None)
    if old is None:
        lines[end:end] = block
    else:
        stop = old + 1
        while stop < end and lines[stop].startswith("      "):
            stop += 1
        lines[old:stop] = block
    p.write_text("".join(lines))


def read_angles(db_path, t0: float, t1: float) -> list[tuple[float, float, float]]:
    """(ts, yaw, pitch) smoothed angles the running tracker logged between t0 and t1."""
    import sqlite3
    from contextlib import closing
    with closing(sqlite3.connect(db_path, timeout=5.0)) as db:
        rows = db.execute("SELECT ts, name, value FROM signals WHERE detector = 'headpose' "
                          "AND name IN ('yaw', 'pitch') AND ts >= ? AND ts <= ? ORDER BY ts",
                          (t0, t1)).fetchall()
    by_ts: dict[float, dict] = {}
    for ts, name, value in rows:
        by_ts.setdefault(ts, {})[name] = value
    return [(ts, v["yaw"], v["pitch"]) for ts, v in sorted(by_ts.items()) if len(v) == 2]


def calibrate(db_path, config_path, out=print, wall=None, sleep=None, beep=None,
              hold_s: float = 2.5, skip_s: float = 0.8, margin: float = 5.0) -> dict:
    """Ask the user to look at each screen corner for hold_s seconds and save the range.

    Doesn't open the camera: reads the angles the running tracker logs (analytics.signals),
    so the tracker keeps the camera. The first skip_s of each corner is ignored (the head is
    still moving there). Signals are written every 5 s, so we wait for them at the end."""
    import time as _t
    from datetime import datetime
    wall, sleep = wall or _t.time, sleep or _t.sleep
    if beep is None:
        from analytics.protocol import beep
    now = wall()
    if not read_angles(db_path, now - 10, now):
        raise RuntimeError("no head angles logged in the last 10 s. Is the tracker running "
                           "(python -m tracker.main) with headpose enabled, and are you in view?")
    out("Look at each corner of your screen when asked; turn your head, not just your eyes.")
    for i in (3, 2, 1):
        out(f"  starting in {i}...")
        sleep(1)
    windows = {}
    for name in CORNERS:
        beep()
        out(f"  -> look at the {name.upper()} corner")
        t0 = wall()
        sleep(hold_s)
        windows[name] = (t0 + skip_s, wall())
    beep()
    out("  done, reading the angles...")
    deadline = wall() + 8                            # signals are flushed every 5 s
    while not read_angles(db_path, windows[CORNERS[-1]][1] - 0.3, windows[CORNERS[-1]][1] + 5) \
            and wall() < deadline:
        sleep(0.5)
    samples = {n: [(y, p) for _, y, p in read_angles(db_path, a, b)] for n, (a, b) in windows.items()}
    screen = screen_range(samples, margin)
    write_screen_to_config(config_path, screen, datetime.fromtimestamp(wall()).strftime("%Y-%m-%d %H:%M"))
    return screen


def main(argv=None) -> int:
    import argparse
    import sys

    from tracker.pipeline import CONFIG_PATH, load_config
    from tracker.store import PROJECT_ROOT
    parser = argparse.ArgumentParser(prog="python -m tracker.detectors.headpose")
    parser.add_argument("command", choices=["calibrate"])
    args = parser.parse_args(argv)
    db = PROJECT_ROOT / load_config().get("store", {}).get("path", "data/seeker.db")
    try:
        screen = calibrate(db, CONFIG_PATH)
    except (RuntimeError, ValueError) as e:
        print(f"Calibration failed: {e}", file=sys.stderr)
        return 1
    print("\nCorner medians (yaw, pitch):")
    for k, v in screen["corners"].items():
        print(f"  {k:<13} {v[0]:+6.1f}  {v[1]:+6.1f}")
    print(f"Screen range (with margin): yaw {screen['yaw']}, pitch {screen['pitch']}")
    print("Saved to config.yaml (detectors.headpose.screen). Restart the tracker to use it.")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
