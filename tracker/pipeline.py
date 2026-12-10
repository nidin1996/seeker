"""Pipeline: take the latest camera frame at a fixed fps, downscale it, make a grayscale
copy, and run the detectors enabled in config.yaml.

Two rates (CLAUDE.md): `Pipeline` is the slow FACE path (YuNet + head pose at `fps`);
`EyePath` is the fast EYE path (eyes detector at `eye_fps`), a second thread that reads
the same camera slot and the face path's latest face box.

All work happens in preallocated buffers (dst=), so the hot loop allocates nothing per
frame for the image work. Frames stay in RAM; nothing is written to disk.

Run:
  python -m tracker.pipeline                      # per-frame time / RSS / page faults / detections
  python -m tracker.pipeline --detectors off      # same, without detectors
  python -m tracker.pipeline --compare-detectors  # detectors off vs on, each in a fresh process
  python -m tracker.pipeline --compare            # buffer reuse vs alloc (detectors off)
"""

import argparse
import json
import resource
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import psutil
import yaml

from tracker.capture import HEIGHT, WIDTH, Camera, camera_settings, rss_mb

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"
# Count page faults for this thread only (the pipeline loop), not the camera thread.
_RUSAGE = getattr(resource, "RUSAGE_THREAD", resource.RUSAGE_SELF)


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def processing_size(cfg: dict) -> tuple[int, int]:
    """Face-path size (width, height) = capture size / pipeline.downsample. Without
    `downsample`, the older pipeline.width / height. Downsampling keeps the capture's
    aspect ratio, so YuNet's box scales back to the frame with one factor."""
    cam = camera_settings(cfg)
    p = cfg.get("pipeline", {})
    r = p.get("downsample")
    if r is None:
        return int(p.get("width", 320)), int(p.get("height", 240))
    if not isinstance(r, (int, float)) or r < 1:
        raise ValueError("pipeline.downsample must be a number >= 1")
    return int(round(cam["width"] / r)), int(round(cam["height"] / r))


def minor_faults() -> int:
    """Minor page faults so far: each one is the OS handing us a fresh (zeroed) memory page."""
    return resource.getrusage(_RUSAGE).ru_minflt


def apply_opencv_threads(n: int | None) -> int:
    """Limit OpenCV's worker threads (resize, cvtColor, DNN models). Returns the active count.

    Why: by default OpenCV spreads each YuNet run over all 4 cores. That is faster
    (26 ms vs 37 ms per frame) but costs 2.6x the CPU, and 37 ms easily fits the 100 ms
    a frame gets at 10 fps. See analytics/README.md for the measurements.
    """
    if n:
        cv2.setNumThreads(int(n))
    return cv2.getNumThreads()


def load_detectors(detectors_cfg: dict, size: tuple) -> list:
    """Create each ENABLED detector once (models load here, never per frame)."""
    detectors = []
    for name, dcfg in (detectors_cfg or {}).items():
        if not dcfg or not dcfg.get("enabled", False):
            continue
        opts = {k: v for k, v in dcfg.items() if k != "enabled"}
        if name == "presence":
            from tracker.detectors.presence import PresenceDetector  # import only if enabled
            detectors.append(PresenceDetector(size=size, **opts))
        elif name == "headpose":
            from tracker.detectors.headpose import HeadPoseDetector
            detectors.append(HeadPoseDetector(**opts))
        elif name == "eyes":
            from tracker.detectors.eyes import EyesDetector
            detectors.append(EyesDetector(**opts))
        elif name == "blink":
            from tracker.detectors.blink import BlinkDetector
            detectors.append(BlinkDetector(**opts))
        elif name == "perclos":
            from tracker.detectors.perclos import PerclosDetector
            detectors.append(PerclosDetector(**opts))
        else:
            raise ValueError(f"unknown detector in config.yaml: {name}")
    # Run order matters: headpose reads presence's points from ctx.
    order = {"presence": 0, "headpose": 1, "eyes": 2, "blink": 3, "perclos": 4}
    names = {d.name for d in detectors}
    if "headpose" in names and "presence" not in names:
        raise ValueError("headpose needs presence enabled (it uses YuNet's 5 points)")
    if "eyes" in names and "presence" not in names:
        raise ValueError("eyes needs presence enabled (it uses YuNet's face box)")
    if "blink" in names and "eyes" not in names:
        raise ValueError("blink needs eyes enabled (it uses the EAR)")
    if "perclos" in names and "blink" not in names:
        raise ValueError("perclos needs blink enabled (it uses blink's open level and blink depth)")
    return sorted(detectors, key=lambda d: order.get(d.name, 99))


EYE_DETECTORS = ("eyes", "blink", "perclos")  # run on the fast eye path (EyePath), not in Pipeline


def split_detectors(detectors) -> tuple[list, list]:
    """(face path detectors, eye path detectors)."""
    detectors = list(detectors)
    return ([d for d in detectors if d.name not in EYE_DETECTORS],
            [d for d in detectors if d.name in EYE_DETECTORS])


class Pipeline:
    """Latest frame -> 320x240 BGR -> 320x240 grayscale -> detectors.

    reuse=True : buffers allocated once, every OpenCV call writes into them (dst=).
    reuse=False: same work, but every call returns a brand-new array (for comparison only).

    After each frame, the small frame and the detector results are PUBLISHED together
    (copied into `display` under a lock), so readers like the MJPEG stream always get a
    frame and the results that belong to it.
    """

    def __init__(self, camera, width: int = 320, height: int = 240, reuse: bool = True,
                 src_shape: tuple = (HEIGHT, WIDTH, 3), detectors=(), on_result=()):
        self.camera = camera
        self.size = (width, height)  # OpenCV takes (width, height); numpy shapes are (h, w)
        self.reuse = reuse
        self.detectors = list(detectors)
        # Called with each frame's result dict, in the pipeline thread, after publishing.
        # Used by tracker/main.py to feed events and sessions. Keep them fast.
        self.on_result = list(on_result)
        self.last_seq = 0
        self._lock = threading.Lock()  # guards display / _results / _published_seq
        self._thread = None
        self._stop = threading.Event()
        self.display = np.empty((height, width, 3), np.uint8)  # published copy of `small`
        self._results: dict = {}
        self._published_seq = 0
        self._published_ts = 0.0
        self._side: dict = {}   # latest results of other threads (eye path), for the stream
        if reuse:
            self.frame = np.empty(src_shape, np.uint8)        # copy of the camera frame
            self.small = np.empty((height, width, 3), np.uint8)
            self.gray = np.empty((height, width), np.uint8)
        else:
            self.frame = self.small = self.gray = None

    def step(self) -> dict | None:
        """Process the newest frame. Returns timing + results, or None if there's no new frame."""
        t0 = time.perf_counter()
        got = self.camera.get_latest(self.frame if self.reuse else None)
        if got is None or got[2] == self.last_seq:
            return None  # nothing new: don't process the same frame twice
        frame, ts, seq = got

        # Only this thread writes small/gray, so no lock is needed while working on them.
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

        # Detectors see the clean frame; drawing happens later, on the stream's own copy.
        # ctx: results of the detectors that ran before, plus the full-resolution frame
        # under "_frame" (headpose's landmarks need more pixels than 320x240). "_frame" is
        # removed before publishing, so it never reaches the stream or the logger.
        results = {"_frame": frame}
        for d in self.detectors:
            results[d.name] = d.process(self.small, ts, results)
        results.pop("_frame", None)

        with self._lock:  # ~0.05 ms: one 230 KB copy
            np.copyto(self.display, self.small)
            self._results = results
            self._published_seq = seq
            self._published_ts = ts
        self.last_seq = seq
        result = {"seq": seq, "ts": ts, "ms": (time.perf_counter() - t0) * 1000, "results": results}
        for fn in self.on_result:
            try:
                fn(result)
            except Exception:  # a broken consumer must not stop frame processing
                traceback.print_exc()
        return result

    def copy_small(self, out: np.ndarray) -> tuple[int, dict]:
        """Copy the latest published small frame into `out`.

        Returns (seq, results) for that same frame; seq 0 = no frame yet.
        """
        with self._lock:
            if self._published_seq == 0:
                return 0, {}
            np.copyto(out, self.display)
            return self._published_seq, {**self._results, **self._side}

    def latest_results(self) -> tuple[float, dict]:
        """(capture ts, results) of the last processed frame, without copying the image.
        Used by EyePath to get the latest face box and head pose."""
        with self._lock:
            return self._published_ts, self._results

    def publish_side(self, name: str, result: dict) -> None:
        """Another thread's latest result (e.g. "eyes"), shown on /stream with this frame."""
        with self._lock:
            self._side[name] = result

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
        run_at(self.step, fps, self._stop)


def run_at(step, fps: float, stop: threading.Event) -> None:
    """Call step() fps times a second until stop is set (shared by both paths)."""
    period = 1.0 / fps
    next_t = time.monotonic()
    while not stop.is_set():
        step()
        next_t += period
        if next_t < time.monotonic() - period:   # fell behind: don't burst to catch up
            next_t = time.monotonic()
        # Event.wait instead of sleep: stop() wakes the thread immediately.
        stop.wait(max(0.0, next_t - time.monotonic()))


class EyePath:
    """The fast eye path: newest camera frame at `eye_fps` -> eye detectors, own thread.

    It finds no faces itself: it uses the face path's latest YuNet box, scaled to the
    full-resolution frame, if that box is at most `max_box_age_s` older/newer than this
    frame (a head moves little in 0.5 s, and LBF only needs a rough box). No recent face
    -> the detectors don't run and nothing is logged, like the face path's signals.

    Results go to `on_result` hooks (signals logger now; blink/perclos later) and to the
    face path's `publish_side`, so /stream can draw the eye points.
    """

    MS_WINDOW = 300  # eye-path cost stats over the last 300 detector frames (~20 s)

    def __init__(self, camera, face: Pipeline, detectors, on_result=(),
                 max_box_age_s: float = 0.5, src_shape: tuple = (HEIGHT, WIDTH, 3)):
        self.camera, self.face = camera, face
        self.detectors = list(detectors)
        self.on_result = list(on_result)
        self.max_box_age_s = max_box_age_s
        self.frame = np.empty(src_shape, np.uint8)   # reused copy of the camera frame
        self.last_seq = 0
        self.frames = 0                  # new frames taken (-> fps_eye)
        self.face_frames = 0             # ...of which had a face box and ran the detectors
        self._ms = np.zeros(self.MS_WINDOW)
        self._lock = threading.Lock()    # guards the counters / _ms for stats()
        self._stop = threading.Event()
        self._thread = None

    def face_ctx(self, ts: float, frame_w: int) -> dict:
        """{"face_box": (x, y, w, h) in frame pixels, "away": bool | None, "eye_line":
        ((x, y), (x, y)) eye centres in frame pixels if known}, or {} if no recent face."""
        face_ts, res = self.face.latest_results()
        p = res.get("presence") or {}
        if not p.get("present") or not p.get("box") or abs(ts - face_ts) > self.max_box_age_s:
            return {}
        s = frame_w / self.face.size[0]          # YuNet box is in processing-size pixels
        box = tuple(int(round(v * s)) for v in p["box"])
        head = res.get("headpose") or {}
        out = {"face_box": box, "away": head.get("away") if head.get("ok") else None}
        if p.get("points"):                      # YuNet's two eye centres: to level the eye crop
            out["eye_line"] = tuple((px * s, py * s) for px, py in p["points"][:2])
        return out

    def step(self) -> dict | None:
        t0 = time.perf_counter()
        got = self.camera.get_latest(self.frame)
        if got is None or got[2] == self.last_seq:
            return None
        frame, ts, seq = got
        self.last_seq = seq
        ctx = self.face_ctx(ts, frame.shape[1])
        results = {}
        if ctx:
            for d in self.detectors:
                results[d.name] = d.process(frame, ts, {**ctx, **results})
        ms = (time.perf_counter() - t0) * 1000
        with self._lock:
            self.frames += 1
            if ctx:
                self._ms[self.face_frames % self.MS_WINDOW] = ms
                self.face_frames += 1
        for d in self.detectors:                 # no face: clear the old eye points
            self.face.publish_side(d.name, results.get(d.name, {"ok": False}))
        result = {"seq": seq, "ts": ts, "ms": ms, "results": results, "path": "eye"}
        for fn in self.on_result:
            try:
                fn(result)
            except Exception:                    # a broken consumer must not stop the path
                traceback.print_exc()
        return result

    def stats(self) -> dict:
        """Counters + eye-path ms p50/p95 over the last MS_WINDOW face frames."""
        with self._lock:
            n = min(self.face_frames, self.MS_WINDOW)
            ms = self._ms[:n].copy()
            out = {"frames": self.frames, "face_frames": self.face_frames}
        out["ms_p50"] = float(np.percentile(ms, 50)) if n else None
        out["ms_p95"] = float(np.percentile(ms, 95)) if n else None
        return out

    def start(self, fps: float) -> "EyePath":
        if self._thread is None:
            self._stop.clear()
            self._thread = threading.Thread(target=run_at, args=(self.step, fps, self._stop),
                                            name="eyes", daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None


def run(mode: str, duration: float, fps: float, width: int, height: int, quiet: bool,
        detectors_cfg: dict | None, threads: int | None = None, cfg: dict | None = None) -> dict:
    proc = psutil.Process()
    threads = apply_opencv_threads(threads)  # before any model is created
    rss_before_models = rss_mb()
    face_cfg = {k: v for k, v in (detectors_cfg or {}).items() if k not in EYE_DETECTORS}
    detectors = load_detectors(face_cfg, (width, height))   # face path only; eye path: tracker --stats
    rss_after_models = rss_mb()

    max_frames = int(duration * fps * 1.5) + 10
    # Per-frame measurements go into preallocated arrays, not growing lists.
    ms_log = np.zeros(max_frames)
    det_ms_log = np.zeros(max_frames)
    rss_log = np.zeros(max_frames)
    fault_log = np.zeros(max_frames, dtype=np.int64)
    present_log = np.zeros(max_frames, dtype=bool)
    n = 0

    with Camera.from_config(cfg) as cam:
        pipe = Pipeline(cam, width, height, reuse=(mode == "reuse"), detectors=detectors,
                        src_shape=cam.shape)
        while cam.get_latest() is None:  # wait for the first frame
            time.sleep(0.01)
        rss_start = rss_mb()
        names = [d.name for d in detectors] or ["none"]

        if not quiet:
            print(f"mode={mode}  {cam.width}x{cam.height} -> {width}x{height} + gray  at {fps:g} fps "
                  f"for {duration:g} s  detectors: {', '.join(names)}  OpenCV threads: {threads}")
            print(f"RSS before models {rss_before_models:.1f} MB, after models "
                  f"{rss_after_models:.1f} MB, after camera start {rss_start:.1f} MB\n")
            print(f"{'seq':>6} {'ms':>6} {'det ms':>7} {'RSS MB':>7} {'faults':>7}  presence")

        proc.cpu_percent(None)  # start the CPU measurement window
        period = 1.0 / fps
        t0 = next_t = time.monotonic()
        while time.monotonic() - t0 < duration and n < max_frames:
            f0 = minor_faults()
            r = pipe.step()
            f1 = minor_faults()
            if r is not None:
                rss = rss_mb()
                p = r["results"].get("presence")
                det_ms = sum(res.get("ms", 0.0) for res in r["results"].values())
                ms_log[n], det_ms_log[n], rss_log[n], fault_log[n] = r["ms"], det_ms, rss, f1 - f0
                present_log[n] = bool(p and p["present"])
                n += 1
                if not quiet:
                    pres = "-" if p is None else (
                        f"face {p['confidence']:.2f} {p['box']}" if p["present"] else "no face")
                    print(f"{r['seq']:6d} {r['ms']:6.2f} {det_ms:7.2f} {rss:7.1f} {f1 - f0:7d}  {pres}")
            next_t += period
            time.sleep(max(0.0, next_t - time.monotonic()))
        elapsed = time.monotonic() - t0
        cpu = proc.cpu_percent(None)
        cam_stats = cam.stats()

    ms, rss_v, faults = ms_log[:n], rss_log[:n], fault_log[:n]
    return {
        "mode": mode,
        "detectors": names,
        "threads": threads,
        "frames": n,
        "fps": n / elapsed,
        "ms_p50": float(np.percentile(ms, 50)),
        "ms_p95": float(np.percentile(ms, 95)),
        "det_ms_p50": float(np.percentile(det_ms_log[:n], 50)),
        "det_ms_p95": float(np.percentile(det_ms_log[:n], 95)),
        "max_fps": 1000.0 / float(np.percentile(ms, 95)),
        "cpu_pct": cpu,
        "rss_before_models": rss_before_models,
        "rss_after_models": rss_after_models,
        "rss_start": rss_start,
        "rss_end": float(rss_v[-1]),
        "rss_max": float(rss_v.max()),
        "faults_per_frame": float(faults.mean()),
        "present_pct": 100.0 * float(present_log[:n].mean()),
        "camera_dropped": cam_stats["dropped"],
    }


def print_summary(s: dict) -> None:
    print(f"\n{s['frames']} frames at {s['fps']:.1f} fps (mode={s['mode']}, "
          f"detectors: {', '.join(s['detectors'])}, OpenCV threads: {s['threads']})")
    print(f"processing ms : p50 {s['ms_p50']:.2f}   p95 {s['ms_p95']:.2f}   "
          f"(detectors p50 {s['det_ms_p50']:.2f}, p95 {s['det_ms_p95']:.2f})")
    print(f"max fps       : {s['max_fps']:.0f} (from p95)   CPU {s['cpu_pct']:.1f}% of one core")
    print(f"RSS MB        : models +{s['rss_after_models'] - s['rss_before_models']:.1f}   "
          f"start {s['rss_start']:.1f}   end {s['rss_end']:.1f}   max {s['rss_max']:.1f}   "
          f"growth {s['rss_end'] - s['rss_start']:+.1f}")
    print(f"page faults   : {s['faults_per_frame']:.1f} per frame")
    if s["detectors"] != ["none"]:
        print(f"face present  : {s['present_pct']:.0f}% of frames")


def _run_child(args: list[str]) -> dict:
    out = subprocess.run([sys.executable, "-m", "tracker.pipeline", *args, "--quiet", "--json"],
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out.strip().splitlines()[-1])


def _print_table(headers: list[str], results: list[dict], rows: list[tuple]) -> None:
    print(f"\n{'':24}" + "".join(f"{h:>16}" for h in headers))
    for label, fn in rows:
        print(f"{label:24}" + "".join(f"{fn(r):>16}" for r in results))


def _threads_args(threads: int | None) -> list[str]:
    return ["--threads", str(threads)] if threads else []


def compare(duration: float, threads: int | None = None) -> None:
    """Buffer reuse vs alloc, each in its own fresh process (detectors off)."""
    results = []
    for mode in ("reuse", "alloc"):
        print(f"running mode={mode} for {duration:g} s ...", flush=True)
        results.append(_run_child(["--mode", mode, "--duration", str(duration), "--detectors", "off",
                                   *_threads_args(threads)]))
    _print_table(["reuse (dst=)", "alloc (new)"], results, [
        ("frames processed", lambda r: f"{r['frames']:.0f}"),
        ("fps", lambda r: f"{r['fps']:.1f}"),
        ("processing ms p50", lambda r: f"{r['ms_p50']:.2f}"),
        ("processing ms p95", lambda r: f"{r['ms_p95']:.2f}"),
        ("RSS at start MB", lambda r: f"{r['rss_start']:.1f}"),
        ("RSS at end MB", lambda r: f"{r['rss_end']:.1f}"),
        ("RSS max MB", lambda r: f"{r['rss_max']:.1f}"),
        ("page faults / frame", lambda r: f"{r['faults_per_frame']:.1f}"),
    ])


def compare_detectors(duration: float, threads: int | None = None) -> None:
    """Detectors off vs on, each in its own fresh process, to measure their cost."""
    results = []
    for state in ("off", "on"):
        print(f"running detectors={state} for {duration:g} s ...", flush=True)
        results.append(_run_child(["--detectors", state, "--duration", str(duration),
                                   *_threads_args(threads)]))
    off, on = results
    print(f"\nOpenCV threads: {on['threads']}")
    _print_table(["detectors off", "detectors on"], results, [
        ("frames processed", lambda r: f"{r['frames']:.0f}"),
        ("fps", lambda r: f"{r['fps']:.1f}"),
        ("processing ms p50", lambda r: f"{r['ms_p50']:.2f}"),
        ("processing ms p95", lambda r: f"{r['ms_p95']:.2f}"),
        ("max fps (from p95)", lambda r: f"{r['max_fps']:.0f}"),
        ("CPU % of one core", lambda r: f"{r['cpu_pct']:.1f}"),
        ("RSS model load MB", lambda r: f"+{r['rss_after_models'] - r['rss_before_models']:.1f}"),
        ("RSS at start MB", lambda r: f"{r['rss_start']:.1f}"),
        ("RSS at end MB", lambda r: f"{r['rss_end']:.1f}"),
        ("RSS max MB", lambda r: f"{r['rss_max']:.1f}"),
        ("face present % frames", lambda r: f"{r['present_pct']:.0f}" if r["detectors"] != ["none"] else "-"),
    ])
    print(f"\ncost of {', '.join(on['detectors'])}: "
          f"+{on['ms_p50'] - off['ms_p50']:.1f} ms/frame (p50), "
          f"+{on['cpu_pct'] - off['cpu_pct']:.1f}% CPU, "
          f"+{on['rss_max'] - off['rss_max']:.1f} MB RSS (max)")


def main() -> None:
    cfg = load_config()
    pcfg = cfg.get("pipeline", {})
    parser = argparse.ArgumentParser(description="Downscale + grayscale + detectors pipeline.")
    parser.add_argument("--mode", choices=("reuse", "alloc"), default="reuse")
    parser.add_argument("--detectors", choices=("on", "off"), default="on",
                        help="on = the detectors enabled in config.yaml")
    parser.add_argument("--duration", type=float, default=60)
    parser.add_argument("--threads", type=int, default=None,
                        help="OpenCV threads (default: pipeline.opencv_threads in config.yaml)")
    parser.add_argument("--compare", action="store_true", help="reuse vs alloc table")
    parser.add_argument("--compare-detectors", action="store_true", help="detectors off vs on table")
    parser.add_argument("--quiet", action="store_true", help="no per-frame lines")
    parser.add_argument("--json", action="store_true", help="print the summary as one JSON line")
    args = parser.parse_args()

    threads = args.threads or pcfg.get("opencv_threads")
    if args.compare:
        compare(args.duration, threads)
        return
    if args.compare_detectors:
        compare_detectors(args.duration, threads)
        return
    s = run(args.mode, args.duration, pcfg.get("fps", 10), *processing_size(cfg), args.quiet,
            cfg.get("detectors") if args.detectors == "on" else None, threads, cfg)
    if args.json:
        print(json.dumps(s))
    else:
        print_summary(s)


if __name__ == "__main__":
    main()
