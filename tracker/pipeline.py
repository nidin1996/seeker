"""Pipeline: take the latest camera frame at a fixed fps, downscale it and make a grayscale copy.

No detectors yet. All work happens in preallocated buffers (dst=), so the hot loop
allocates nothing per frame. Frames stay in RAM; nothing is written to disk.

Run:
  python -m tracker.pipeline                      # per-frame time / RSS / page faults
  python -m tracker.pipeline --mode alloc         # same work, new arrays every frame
  python -m tracker.pipeline --compare            # reuse vs alloc, each in a fresh process
"""

import argparse
import json
import resource
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from tracker.capture import HEIGHT, WIDTH, Camera, rss_mb

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"
# Count page faults for this thread only (the pipeline loop), not the camera thread.
_RUSAGE = getattr(resource, "RUSAGE_THREAD", resource.RUSAGE_SELF)


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def minor_faults() -> int:
    """Minor page faults so far: each one is the OS handing us a fresh (zeroed) memory page."""
    return resource.getrusage(_RUSAGE).ru_minflt


class Pipeline:
    """Latest frame -> 320x240 BGR -> 320x240 grayscale.

    reuse=True : three buffers allocated once, every OpenCV call writes into them (dst=).
    reuse=False: same work, but every call returns a brand-new array (for comparison only).
    """

    def __init__(self, camera, width: int = 320, height: int = 240, reuse: bool = True,
                 src_shape: tuple = (HEIGHT, WIDTH, 3)):
        self.camera = camera
        self.size = (width, height)  # OpenCV takes (width, height); numpy shapes are (h, w)
        self.reuse = reuse
        self.last_seq = 0
        # Guards small/gray/last_seq while step() rewrites them, so a reader such as the
        # MJPEG stream never sees a half-old, half-new frame.
        self._lock = threading.Lock()
        self._thread = None
        self._stop = threading.Event()
        if reuse:
            self.frame = np.empty(src_shape, np.uint8)        # copy of the camera frame
            self.small = np.empty((height, width, 3), np.uint8)
            self.gray = np.empty((height, width), np.uint8)
        else:
            self.frame = self.small = self.gray = None

    def step(self) -> dict | None:
        """Process the newest frame. Returns timing info, or None if there's no new frame."""
        t0 = time.perf_counter()
        got = self.camera.get_latest(self.frame if self.reuse else None)
        if got is None or got[2] == self.last_seq:
            return None  # nothing new: don't process the same frame twice
        frame, ts, seq = got

        with self._lock:  # held ~1 ms; readers wait at most that long
            if self.reuse:
                # INTER_AREA averages blocks of pixels when shrinking. The default (bilinear)
                # skips pixels, which aliases edges and makes detections flicker.
                cv2.resize(frame, self.size, dst=self.small, interpolation=cv2.INTER_AREA)
                # Grayscale after the resize: 4x fewer pixels to convert.
                cv2.cvtColor(self.small, cv2.COLOR_BGR2GRAY, dst=self.gray)
            else:
                self.frame = frame
                self.small = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
                self.gray = cv2.cvtColor(self.small, cv2.COLOR_BGR2GRAY)
            self.last_seq = seq
        return {"seq": seq, "ts": ts, "ms": (time.perf_counter() - t0) * 1000}

    def copy_small(self, out: np.ndarray) -> int:
        """Copy the latest small BGR frame into `out`. Returns its seq (0 = no frame yet)."""
        with self._lock:
            if self.last_seq == 0:
                return 0
            np.copyto(out, self.small)
            return self.last_seq

    # --- background loop (used by tracker/api.py) ---------------------------
    def start(self, fps: float) -> "Pipeline":
        if self._thread is None:
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, args=(fps,), name="pipeline",
                                            daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None

    def _run(self, fps: float) -> None:
        period = 1.0 / fps
        next_t = time.monotonic()
        while not self._stop.is_set():
            self.step()
            next_t += period
            # Event.wait instead of sleep: stop() wakes the thread immediately.
            self._stop.wait(max(0.0, next_t - time.monotonic()))


def run(mode: str, duration: float, fps: float, width: int, height: int, quiet: bool) -> dict:
    rss_before_camera = rss_mb()
    max_frames = int(duration * fps * 1.5) + 10
    # Per-frame measurements go into preallocated arrays, not growing lists.
    ms_log = np.zeros(max_frames)
    rss_log = np.zeros(max_frames)
    fault_log = np.zeros(max_frames, dtype=np.int64)
    n = 0

    with Camera() as cam:
        pipe = Pipeline(cam, width, height, reuse=(mode == "reuse"))
        while cam.get_latest() is None:  # wait for the first frame
            time.sleep(0.01)
        rss_start = rss_mb()

        if not quiet:
            print(f"mode={mode}  {WIDTH}x{HEIGHT} -> {width}x{height} + gray  at {fps:g} fps "
                  f"for {duration:g} s")
            print(f"RSS before camera {rss_before_camera:.1f} MB, after start {rss_start:.1f} MB\n")
            print(f"{'seq':>6} {'ms':>6} {'RSS MB':>7} {'faults':>7}")

        period = 1.0 / fps
        t0 = next_t = time.monotonic()
        while time.monotonic() - t0 < duration and n < max_frames:
            f0 = minor_faults()
            r = pipe.step()
            f1 = minor_faults()
            if r is not None:
                rss = rss_mb()
                ms_log[n], rss_log[n], fault_log[n] = r["ms"], rss, f1 - f0
                n += 1
                if not quiet:
                    print(f"{r['seq']:6d} {r['ms']:6.2f} {rss:7.1f} {f1 - f0:7d}")
            next_t += period
            time.sleep(max(0.0, next_t - time.monotonic()))
        elapsed = time.monotonic() - t0
        cam_stats = cam.stats()

    ms, rss_v, faults = ms_log[:n], rss_log[:n], fault_log[:n]
    return {
        "mode": mode,
        "frames": n,
        "fps": n / elapsed,
        "ms_p50": float(np.percentile(ms, 50)),
        "ms_p95": float(np.percentile(ms, 95)),
        "rss_before_camera": rss_before_camera,
        "rss_start": rss_start,
        "rss_end": float(rss_v[-1]),
        "rss_max": float(rss_v.max()),
        "faults_per_frame": float(faults.mean()),
        "camera_dropped": cam_stats["dropped"],
    }


def print_summary(s: dict) -> None:
    print(f"\n{s['frames']} frames at {s['fps']:.1f} fps (mode={s['mode']})")
    print(f"processing ms : p50 {s['ms_p50']:.2f}   p95 {s['ms_p95']:.2f}")
    print(f"RSS MB        : start {s['rss_start']:.1f}   end {s['rss_end']:.1f}   "
          f"max {s['rss_max']:.1f}   growth {s['rss_end'] - s['rss_start']:+.1f}")
    print(f"page faults   : {s['faults_per_frame']:.1f} per frame")


def compare(duration: float) -> None:
    """Run each mode in its own fresh process so one can't affect the other's memory."""
    results = []
    for mode in ("reuse", "alloc"):
        print(f"running mode={mode} for {duration:g} s ...", flush=True)
        out = subprocess.run(
            [sys.executable, "-m", "tracker.pipeline", "--mode", mode,
             "--duration", str(duration), "--quiet", "--json"],
            capture_output=True, text=True, check=True,
        ).stdout
        results.append(json.loads(out.strip().splitlines()[-1]))

    rows = [
        ("frames processed", "frames", "{:.0f}"),
        ("fps", "fps", "{:.1f}"),
        ("processing ms p50", "ms_p50", "{:.2f}"),
        ("processing ms p95", "ms_p95", "{:.2f}"),
        ("RSS at start MB", "rss_start", "{:.1f}"),
        ("RSS at end MB", "rss_end", "{:.1f}"),
        ("RSS max MB", "rss_max", "{:.1f}"),
        ("page faults / frame", "faults_per_frame", "{:.1f}"),
    ]
    print(f"\n{'':22}{'reuse (dst=)':>14}{'alloc (new)':>14}")
    for label, key, fmt in rows:
        print(f"{label:22}" + "".join(f"{fmt.format(r[key]):>14}" for r in results))


def main() -> None:
    cfg = load_config().get("pipeline", {})
    parser = argparse.ArgumentParser(description="Downscale + grayscale pipeline (no detectors).")
    parser.add_argument("--mode", choices=("reuse", "alloc"), default="reuse")
    parser.add_argument("--duration", type=float, default=60)
    parser.add_argument("--compare", action="store_true", help="run reuse and alloc, print a table")
    parser.add_argument("--quiet", action="store_true", help="no per-frame lines")
    parser.add_argument("--json", action="store_true", help="print the summary as one JSON line")
    args = parser.parse_args()

    if args.compare:
        compare(args.duration)
        return
    s = run(args.mode, args.duration, cfg.get("fps", 10), cfg.get("width", 320),
            cfg.get("height", 240), args.quiet)
    print(json.dumps(s) if args.json else "", end="\n" if args.json else "")
    if not args.json:
        print_summary(s)


if __name__ == "__main__":
    main()
