"""Step 1: grab ONE frame from the USB camera into RAM and describe it.

Nothing is written to disk: the frame only ever exists as a numpy array.
Run:  python -m tracker.capture
"""

import cv2
import numpy as np
import psutil

DEVICE = "/dev/video0"  # UGREEN Camera
WIDTH, HEIGHT = 640, 480
WARMUP_GRABS = 10  # frames thrown away so auto-exposure can settle


def rss_mb() -> float:
    return psutil.Process().memory_info().rss / 1e6


def grab_one_frame(device: str = DEVICE, width: int = WIDTH, height: int = HEIGHT) -> np.ndarray:
    # CAP_V4L2: talk to the Linux camera driver directly. Without it OpenCV may
    # try GStreamer first, which is slower to open and uses more memory.
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {device} (in use by another process?)")
    try:
        # YUYV = uncompressed. At 640x480 USB 2 has enough bandwidth for it, and
        # it skips JPEG decoding, which would cost CPU on every frame (MJPG).
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # keep only the newest frame in the driver

        # The first frames after opening are often dark while auto-exposure adjusts.
        # grab() fetches a frame without converting it to an array, so it's cheap.
        for _ in range(WARMUP_GRABS):
            cap.grab()

        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError(f"Could not read a frame from {device}")
        return frame
    finally:
        cap.release()  # always free the camera, even on error


def main() -> None:
    before = rss_mb()
    frame = grab_one_frame()
    after = rss_mb()

    print(f"shape : {frame.shape}  (height, width, channels: BGR)")
    print(f"dtype : {frame.dtype}")
    print(f"size  : {frame.nbytes / 1e6:.2f} MB")
    print(f"mean  : {frame.mean():.1f}  (0 = black, 255 = white)")
    print(f"RSS   : {before:.0f} MB -> {after:.0f} MB")


if __name__ == "__main__":
    main()
