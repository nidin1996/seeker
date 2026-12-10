"""Camera capture: a background thread that keeps only the LATEST frame in RAM.

Nothing is written to disk: frames only ever exist as numpy arrays.

Settings come from the `camera:` section of config.yaml (`camera_settings()`): device,
width, height, fps, fourcc and V4L2 `controls`. The camera must deliver the requested size;
if it doesn't, opening fails (no silent fallback to another size).

V4L2 controls (e.g. exposure_dynamic_framerate) are set with `v4l2-ctl`, one at a time and
in the order given, because they depend on each other: exposure_time_absolute is refused
while auto_exposure is on. Why exposure_dynamic_framerate matters: when it is on (the
camera's default), auto-exposure may lengthen the exposure and drop the frame rate. On the
UGREEN camera that meant 16.7 fps with 60 ms gaps; with it off, 28.7 fps at every size
(measured 2026-12-09, analytics/README.md).

Run:
  python -m tracker.capture                         # grab one frame and describe it
  python -m tracker.capture --stats                 # 5-minute fps / RSS / dropped-frame run
  python -m tracker.capture --stats --duration 30   # shorter run
  python -m tracker.capture --stats --width 1920 --height 1080 --fourcc MJPG   # other mode
"""

import argparse
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import psutil

DEVICE = "/dev/video0"  # UGREEN Camera
WIDTH, HEIGHT = 640, 480
DEFAULTS = {"device": DEVICE, "width": WIDTH, "height": HEIGHT, "fps": 30, "fourcc": "YUYV",
            "buffers": 2, "controls": {}}
# Frames thrown away so auto-exposure can settle. analytics/camera_warmup.py measured
# 12-13 frames until brightness is stable, so 15 leaves a small margin.
WARMUP_GRABS = 15


def rss_mb() -> float:
    return psutil.Process().memory_info().rss / 1e6


def cpu_temp_c() -> float | None:
    try:
        return int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000
    except (OSError, ValueError):
        return None


def camera_settings(cfg: dict | None) -> dict:
    """The `camera:` section of config.yaml over DEFAULTS, checked."""
    s = {**DEFAULTS, **((cfg or {}).get("camera") or {})}
    s["controls"] = dict(s.get("controls") or {})
    if not isinstance(s["fourcc"], str) or len(s["fourcc"]) != 4:
        raise ValueError(f"camera.fourcc must be 4 letters (e.g. YUYV, MJPG), not {s['fourcc']!r}")
    for k in ("width", "height", "fps", "buffers"):
        if not isinstance(s[k], (int, float)) or s[k] <= 0:
            raise ValueError(f"camera.{k} must be a number > 0")
    return s


def set_controls(device: str, controls: dict, run=subprocess.run) -> list[str]:
    """Set V4L2 controls with v4l2-ctl, one at a time, in order. Returns the problems
    (also printed); a missing v4l2-ctl or a refused control doesn't stop the tracker."""
    if not controls:
        return []
    if run is subprocess.run and shutil.which("v4l2-ctl") is None:
        msg = "v4l2-ctl not found: camera controls not set (apt package v4l-utils)"
        print(f"camera: {msg}", file=sys.stderr)
        return [msg]
    problems = []
    for name, value in controls.items():
        r = run(["v4l2-ctl", "-d", device, "-c", f"{name}={int(value)}"],
                capture_output=True, text=True)
        if r.returncode != 0:
            problems.append(f"{name}={value}: {(r.stderr or r.stdout).strip()}")
    for p in problems:
        print(f"camera: control not set: {p}", file=sys.stderr)
    return problems


def open_camera(device: str = DEVICE, width: int = WIDTH, height: int = HEIGHT, fourcc: str = "YUYV",
                fps: float | None = None, controls: dict | None = None, run=subprocess.run,
                capture=None, buffers: int = 2) -> cv2.VideoCapture:
    # CAP_V4L2: talk to the Linux camera driver directly. Without it OpenCV may
    # try GStreamer first, which is slower to open and uses more memory.
    cap = capture if capture is not None else cv2.VideoCapture(device, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {device} (in use by another process?)")
    # YUYV = uncompressed, no decoding; MJPG = JPEG per frame, needed above 640x480 at
    # full frame rate (USB 2 bandwidth), and costs ~22 ms of CPU per 1080p frame.
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if fps:
        cap.set(cv2.CAP_PROP_FPS, fps)
    # Driver buffers: with 1, a frame that arrives while the previous one is still being
    # read/decoded is lost, which halved the rate (1080p MJPG 14.3 fps, 640x480 YUYV 20.7).
    # With 2: 28.7 fps at both, for at most one frame (~35 ms) of extra delay. Our own
    # single slot (Camera) still keeps only the newest frame.
    cap.set(cv2.CAP_PROP_BUFFERSIZE, int(buffers))
    got = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    if got != (int(width), int(height)):
        cap.release()
        raise RuntimeError(f"{device} gives {got[0]}x{got[1]}, not the requested {width}x{height} "
                           f"{fourcc} (list modes: v4l2-ctl --list-formats-ext)")
    set_controls(device, controls or {}, run)       # after the format: some reset on a mode change
    return cap


def warm_up(cap) -> None:
    # The first frames after opening are overexposed while auto-exposure adjusts.
    # grab() fetches a frame without converting it to an array, so it's cheap.
    for _ in range(WARMUP_GRABS):
        cap.grab()


def grab_one_frame(device: str = DEVICE, width: int = WIDTH, height: int = HEIGHT) -> np.ndarray:
    cap = open_camera(device, width, height)
    try:
        warm_up(cap)
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError(f"Could not read a frame from {device}")
        return frame
    finally:
        cap.release()  # always free the camera, even on error


class Camera:
    """Background capture into a single "latest frame" slot.

    Memory is fixed: two preallocated buffers inside the camera (the slot and the one
    being filled) plus whatever buffer the caller passes to get_latest(). A slow
    consumer never makes anything pile up; old frames are simply overwritten and
    counted as dropped.

        with Camera() as cam:
            buf = np.empty((HEIGHT, WIDTH, 3), np.uint8)
            got = cam.get_latest(buf)   # (frame, ts, seq) or None
    """

    def __init__(self, device: str = DEVICE, width: int = WIDTH, height: int = HEIGHT,
                 open_source=None, fourcc: str = "YUYV", fps: float | None = None,
                 controls: dict | None = None, buffers: int = 2):
        self.device = device
        self.width = width
        self.height = height
        self.fourcc, self.fps, self.controls, self.buffers = fourcc, fps, dict(controls or {}), buffers
        # open_source() returns a cv2.VideoCapture-like object. Tests pass a fake one.
        self._open_source = open_source or (lambda: open_camera(device, width, height, fourcc,
                                                                fps, self.controls, buffers=buffers))
        self._cap = None
        self._thread = None
        self._stop = threading.Event()
        self._lock = threading.Lock()

        # Guarded by self._lock:
        self._slot = None      # latest complete frame
        self._ts = 0.0         # time.monotonic() when it arrived
        self._seq = 0          # frame number; 0 = no frame yet
        self._unread = False   # slot holds a frame nobody has fetched yet
        self._dropped = 0      # frames overwritten before anyone fetched them
        self._read_errors = 0

        self._back = None      # buffer the thread is filling (thread-only)

    @classmethod
    def from_config(cls, cfg: dict | None) -> "Camera":
        s = camera_settings(cfg)
        return cls(s["device"], int(s["width"]), int(s["height"]), fourcc=s["fourcc"],
                   fps=s["fps"], controls=s["controls"], buffers=int(s["buffers"]))

    @property
    def shape(self) -> tuple:
        return (self.height, self.width, 3)

    # --- lifecycle -------------------------------------------------------
    def _open(self) -> None:
        self._cap = self._open_source()
        warm_up(self._cap)
        shape = (self.height, self.width, 3)
        self._slot = np.empty(shape, np.uint8)
        self._back = np.empty(shape, np.uint8)

    def start(self) -> "Camera":
        if self._thread is not None:
            return self
        self._open()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="camera", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "Camera":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    # --- capture thread --------------------------------------------------
    def _run(self) -> None:
        while not self._stop.is_set():
            if not self._capture_once():
                time.sleep(0.01)  # don't spin if the camera hiccups

    def _capture_once(self) -> bool:
        # read() blocks until the next frame and decodes it INTO self._back, so no
        # new array is allocated per frame. This happens outside the lock, so
        # get_latest() is never blocked for a whole frame interval.
        ok, img = self._cap.read(self._back)
        if not ok or img is None:
            with self._lock:
                self._read_errors += 1
            return False
        if img is not self._back:  # OpenCV had to allocate (size changed); adopt it
            self._back = img
        ts = time.monotonic()
        with self._lock:
            # Swap: the freshly filled buffer becomes the slot, the old slot gets refilled.
            self._slot, self._back = self._back, self._slot
            self._ts = ts
            self._seq += 1
            if self._unread:
                self._dropped += 1  # previous frame was overwritten without being read
            self._unread = True
        return True

    # --- consumer side ---------------------------------------------------
    def get_latest(self, out: np.ndarray | None = None):
        """Copy the newest frame into `out` and return (out, ts, seq), or None if no frame yet.

        Pass the same preallocated `out` every time to avoid allocating in the hot loop.
        It's a copy, so the capture thread can keep overwriting its own buffers safely.
        """
        with self._lock:
            if self._seq == 0:
                return None
            if out is None:
                out = self._slot.copy()
            else:
                np.copyto(out, self._slot)
            self._unread = False
            return out, self._ts, self._seq

    def stats(self) -> dict:
        with self._lock:
            return {"captured": self._seq, "dropped": self._dropped,
                    "read_errors": self._read_errors}


# --- CLI -----------------------------------------------------------------
def run_stats(duration: float, interval: float, consumer_fps: float, settings: dict | None = None) -> None:
    """Simulate the pipeline: a consumer fetches the latest frame at consumer_fps."""
    proc = psutil.Process()
    proc.cpu_percent(None)  # start the CPU measurement window
    leak_after = 60.0       # CLAUDE.md: RSS baseline taken after 60 s warm-up
    leak_limit_mb = 20.0

    st = settings or camera_settings(None)
    cam_obj = Camera(st["device"], int(st["width"]), int(st["height"]), fourcc=st["fourcc"],
                     fps=st["fps"], controls=st["controls"], buffers=int(st["buffers"]))
    rss_start = rss_mb()
    print(f"{st['device']} {st['width']}x{st['height']} {st['fourcc']}, controls {st['controls']}, "
          f"consumer at {consumer_fps:.0f} fps, "
          f"{duration:.0f} s, report every {interval:.0f} s")
    print(f"RSS before camera: {rss_start:.1f} MB")

    buf = np.empty(cam_obj.shape, np.uint8)  # reused for every get_latest()
    with cam_obj as cam:
        print(f"RSS after start  : {rss_mb():.1f} MB\n")
        print(f"{'t s':>5} {'cam fps':>8} {'use fps':>8} {'dropped':>8} {'total':>7} "
              f"{'RSS MB':>7} {'growth':>7} {'CPU %':>6} {'temp C':>7}")

        t0 = time.monotonic()
        last_t, last = t0, cam.stats()
        used, used_last = 0, 0
        last_seq = 0
        rss_baseline = None
        rss_max_growth = 0.0
        next_report = t0 + interval
        period = 1.0 / consumer_fps

        while (now := time.monotonic()) - t0 < duration:
            got = cam.get_latest(buf)
            if got is not None and got[2] != last_seq:  # only count NEW frames as used
                used += 1
                last_seq = got[2]

            if now >= next_report:
                s = cam.stats()
                dt = now - last_t
                rss = rss_mb()
                elapsed = now - t0
                if rss_baseline is None and elapsed >= min(leak_after, duration / 2):
                    rss_baseline = rss
                growth = rss - rss_baseline if rss_baseline is not None else 0.0
                rss_max_growth = max(rss_max_growth, growth)
                temp = cpu_temp_c()
                print(f"{elapsed:5.0f} {(s['captured'] - last['captured']) / dt:8.1f} "
                      f"{(used - used_last) / dt:8.1f} {s['dropped'] - last['dropped']:8d} "
                      f"{s['dropped']:7d} {rss:7.1f} {growth:+7.1f} "
                      f"{proc.cpu_percent(None):6.1f} {temp if temp is not None else float('nan'):7.1f}")
                last_t, last, used_last = now, s, used
                next_report += interval

            time.sleep(max(0.0, period - (time.monotonic() - now)))

        final = cam.stats()

    print(f"\ncaptured {final['captured']}, used {used}, dropped {final['dropped']}, "
          f"read errors {final['read_errors']}")
    if duration < leak_after + 2 * interval:
        print(f"Short run: max RSS growth {rss_max_growth:+.1f} MB "
              f"(use the full 5 min for the leak check)")
    else:
        verdict = "PASS" if rss_max_growth <= leak_limit_mb else "FAIL"
        print(f"Leak check: max RSS growth after {leak_after:.0f} s = {rss_max_growth:+.1f} MB "
              f"(limit {leak_limit_mb:.0f} MB) -> {verdict}")


def describe_one_frame() -> None:
    before = rss_mb()
    frame = grab_one_frame()
    after = rss_mb()
    print(f"shape : {frame.shape}  (height, width, channels: BGR)")
    print(f"dtype : {frame.dtype}")
    print(f"size  : {frame.nbytes / 1e6:.2f} MB")
    print(f"mean  : {frame.mean():.1f}  (0 = black, 255 = white)")
    print(f"RSS   : {before:.0f} MB -> {after:.0f} MB")


def main() -> None:
    parser = argparse.ArgumentParser(description="Camera capture (frames stay in RAM).")
    parser.add_argument("--stats", action="store_true", help="run the fps / RSS / dropped-frame monitor")
    parser.add_argument("--duration", type=float, default=300, help="seconds for --stats (default 300)")
    parser.add_argument("--interval", type=float, default=10, help="seconds between reports (default 10)")
    parser.add_argument("--consumer-fps", type=float, default=10,
                        help="how often the simulated pipeline fetches a frame (default 10)")
    parser.add_argument("--width", type=int, help="override camera.width from config.yaml")
    parser.add_argument("--height", type=int, help="override camera.height")
    parser.add_argument("--fourcc", help="override camera.fourcc (YUYV, MJPG)")
    args = parser.parse_args()

    if args.stats:
        from tracker.pipeline import load_config
        st = camera_settings(load_config())
        st.update({k: v for k, v in (("width", args.width), ("height", args.height),
                                     ("fourcc", args.fourcc)) if v})
        run_stats(args.duration, args.interval, args.consumer_fps, st)
    else:
        describe_one_frame()


if __name__ == "__main__":
    main()
