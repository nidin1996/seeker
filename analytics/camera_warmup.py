"""How long does the camera take to open, deliver a frame, and settle its exposure?

Runs N rounds of open -> read frames -> release. Numbers only: frames live in RAM
and are dropped immediately; nothing is written to disk.
Run:  python -m analytics.camera_warmup [--rounds 10]
"""

import argparse
import statistics
import time

import cv2
import numpy as np

from tracker.capture import DEVICE, HEIGHT, WIDTH

WATCH_SECONDS = 4.0   # how long to watch each round for the brightness to settle
SETTLE_TOLERANCE = 3  # "settled" = mean brightness within ±3 (of 0-255) of its final value
PAUSE_BETWEEN = 0.5   # give the driver a moment to fully release the device


def one_round() -> dict:
    t0 = time.perf_counter()
    cap = cv2.VideoCapture(DEVICE, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {DEVICE}")
    try:
        # Same settings as tracker/capture.py, so we measure the real start-up.
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        t_open = time.perf_counter()

        # Read frames for a fixed window, keeping only (time, mean brightness).
        times, means = [], []
        while time.perf_counter() - t0 < WATCH_SECONDS:
            ok, frame = cap.read()
            if not ok:
                continue
            times.append(time.perf_counter() - t0)
            means.append(float(frame.mean()))
            del frame  # the pixels are not needed any more
    finally:
        cap.release()
    t_released = time.perf_counter()

    if not means:
        raise RuntimeError("No frames received")

    # Final brightness = median of the last 10 frames (by then exposure is stable).
    final = statistics.median(means[-10:])
    # Settled = first frame after which every frame stays within the tolerance.
    settle_idx = len(means) - 1
    for i in range(len(means) - 1, -1, -1):
        if abs(means[i] - final) > SETTLE_TOLERANCE:
            break
        settle_idx = i

    return {
        "open_ms": (t_open - t0) * 1000,
        "first_frame_ms": times[0] * 1000,
        "settled_ms": times[settle_idx] * 1000,
        "frames_to_settle": settle_idx + 1,
        "first_mean": means[0],
        "final_mean": final,
        "fps": (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else 0.0,
        "release_ms": (t_released - t0 - times[-1]) * 1000,
    }


def summarize(name: str, values: list[float]) -> str:
    p95 = float(np.percentile(values, 95))
    return (f"{name:<16} median {statistics.median(values):7.0f}   p95 {p95:7.0f}   "
            f"min {min(values):7.0f}   max {max(values):7.0f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rounds", type=int, default=10)
    args = parser.parse_args()

    print(f"{DEVICE} at {WIDTH}x{HEIGHT}, {args.rounds} rounds, watching {WATCH_SECONDS:.0f} s each\n")
    print(f"{'round':>5} {'open ms':>8} {'1st frame ms':>13} {'settled ms':>11} "
          f"{'frames':>7} {'1st mean':>9} {'final':>6} {'fps':>5}")

    results = []
    for r in range(1, args.rounds + 1):
        res = one_round()
        results.append(res)
        print(f"{r:>5} {res['open_ms']:8.0f} {res['first_frame_ms']:13.0f} {res['settled_ms']:11.0f} "
              f"{res['frames_to_settle']:7d} {res['first_mean']:9.1f} {res['final_mean']:6.1f} {res['fps']:5.1f}")
        time.sleep(PAUSE_BETWEEN)

    print("\nSummary (ms):")
    for key in ("open_ms", "first_frame_ms", "settled_ms"):
        print("  " + summarize(key, [res[key] for res in results]))
    frames = [res["frames_to_settle"] for res in results]
    print(f"  frames to settle: median {statistics.median(frames):.0f}, max {max(frames)}")


if __name__ == "__main__":
    main()
