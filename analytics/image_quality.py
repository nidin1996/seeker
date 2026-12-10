"""Image quality checks. For now: a light meter, to tell a bright room from a dim one.

Why a FIXED exposure: on auto, the camera compensates for the light (a dim room gets a
longer exposure), so the picture looks about the same everywhere and neither the image nor
the fps says how much light there is. With a fixed 30 ms exposure and gain 0, the grey
level follows the room's light: twice the light, twice the level. Measured 2026-12-10 in
lamp light: 18.5 at 10 ms, 34.9 at 20 ms, 48.1 at 30 ms (linear, black level ~2), so 30 ms,
the longest that fits a 30 fps frame, leaves the most room to tell dim rooms apart. In
daylight it may clip, which counts as bright.

What it measures: the mean grey level (0-255) of the centre of the frame (where the face
is) over 30 frames, and the share of clipped pixels (>= 250). bright / dim is decided by
`light_boundary` in analytics/studies/pipeline/l9.yaml, set from one reading in each of my
own setups (it depends on the room and the camera, so there's no universal number).

Frames are numpy arrays in RAM only; nothing is saved. The camera goes back to the
config's controls (auto exposure) afterwards, even after an error.

Run (tracker stopped: it holds the camera):
  python -m analytics.image_quality light
"""

import argparse
import sys
import time

import cv2
import numpy as np

# Fixed exposure for the meter. auto_exposure first: exposure_time is refused while auto is on.
METER_CONTROLS = {"auto_exposure": 1, "exposure_dynamic_framerate": 0,
                  "exposure_time_absolute": 300, "gain": 0}     # 300 x 100 us = 30 ms
METER_SIZE = (640, 480)        # YUYV: no decoding, and plenty of pixels for a mean
SETTLE_S = 1.0                 # the sensor needs a few frames after an exposure change
N_FRAMES = 30
CLIP = 250                     # grey level counted as clipped (white)
TOO_BRIGHT_CLIPPED = 0.2       # more than 20% clipped: the level reads too low


def centre(gray: np.ndarray) -> np.ndarray:
    """The middle half of the frame in each direction (where the face is)."""
    h, w = gray.shape[:2]
    return gray[h // 4: h - h // 4, w // 4: w - w // 4]


def light_level(frames) -> dict:
    """Mean centre grey level and clipped share over BGR or grey frames."""
    means, clipped = [], []
    for f in frames:
        g = centre(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) if f.ndim == 3 else f)
        means.append(float(g.mean()))
        clipped.append(float((g >= CLIP).mean()))
    if not means:
        raise RuntimeError("no frames to measure")
    return {"level": round(float(np.mean(means)), 1), "clipped": round(float(np.mean(clipped)), 3),
            "frames": len(means)}


def classify(level: float, clipped: float, boundary: float | None) -> str | None:
    """'bright' or 'dim' by the boundary (None until it is set)."""
    if clipped > TOO_BRIGHT_CLIPPED:
        return "bright"                      # clipping only happens in plenty of light
    if boundary is None:
        return None
    return "bright" if level >= boundary else "dim"


def measure(device: str, restore: dict, open_fn=None, set_fn=None, mono=time.monotonic) -> dict:
    """Open the camera with the fixed exposure, let it settle, average N_FRAMES centre
    levels, then put the camera back to `restore` (the config's controls)."""
    if open_fn is None or set_fn is None:
        from tracker.capture import open_camera, set_controls
        open_fn = open_fn or (lambda: open_camera(device, *METER_SIZE, "YUYV", 30, METER_CONTROLS))
        set_fn = set_fn or (lambda controls: set_controls(device, controls))
    cap = None
    try:
        cap = open_fn()
        end = mono() + SETTLE_S
        while mono() < end:                   # discard frames taken before the exposure settled
            cap.grab()
        frames = []
        for _ in range(N_FRAMES):
            ok, frame = cap.read()
            if ok and frame is not None:
                frames.append(frame)
        return light_level(frames)
    finally:
        if cap is not None:
            cap.release()
        set_fn(restore)                       # back to auto exposure, even after an error


def boundary_from_design() -> float | None:
    from analytics.studies.pipeline.taguchi import load_design
    return load_design().get("light_boundary")


def describe(m: dict, boundary: float | None) -> str:
    cls = classify(m["level"], m["clipped"], boundary)
    text = f"light level {m['level']:.0f} (fixed 30 ms exposure), {m['clipped']:.0%} clipped"
    if m["clipped"] > TOO_BRIGHT_CLIPPED:
        return text + ": bright (too bright to measure exactly)"
    if cls is None:
        return text + ". No bright/dim boundary yet: measure once in each setup, then set " \
                      "light_boundary in analytics/studies/pipeline/l9.yaml"
    return text + f": {cls} (boundary {boundary:g})"


def main(argv: list[str] | None = None) -> int:
    from analytics.protocol import tracker_running
    from tracker.capture import camera_settings
    from tracker.pipeline import load_config
    from tracker.store import Store

    parser = argparse.ArgumentParser(prog="python -m analytics.image_quality")
    parser.add_argument("command", choices=["light"], help="light: is the room bright or dim?")
    parser.parse_args(argv)
    cfg = load_config()
    store = Store(cfg.get("store", {}).get("path", "data/seeker.db"))
    if tracker_running(store.path, time.time()):
        print("The tracker is running and holds the camera. Stop it first.", file=sys.stderr)
        return 1
    cam = camera_settings(cfg)
    try:
        m = measure(cam["device"], cam["controls"])
    except RuntimeError as e:
        print(f"Can't measure: {e}", file=sys.stderr)
        return 1
    print(describe(m, boundary_from_design()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
