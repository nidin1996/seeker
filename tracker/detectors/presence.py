"""Presence: is a face at the desk? OpenCV YuNet face detector on the 320x240 frame.

Why YuNet and not MediaPipe Face Detection: every MediaPipe wheel for Python 3.13 on
ARM is built with AES CPU instructions, which the Pi 4 (Cortex-A72) doesn't have, so
it crashes. YuNet ships inside OpenCV (cv2.FaceDetectorYN), takes BGR frames directly,
and runs in ~21 ms per 320x240 frame on the Pi 4.

The model file is downloaded by `python -m models.download` (not committed to git).
"""

import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = "models/face_detection_yunet_2023mar.onnx"


def summarize(faces: np.ndarray | None, width: int, height: int, ms: float) -> dict:
    """Turn YuNet's raw output into the presence result.

    YuNet returns one row per face: x, y, w, h, 5 landmark (x, y) pairs, score.
    With several faces we report the largest, which is the person closest to the camera.
    """
    if faces is None or len(faces) == 0:
        return {"present": False, "confidence": 0.0, "faces": 0, "box": None, "points": None, "ms": ms}
    i = int(np.argmax(faces[:, 2] * faces[:, 3]))
    x, y, w, h = faces[i, :4]
    # Boxes can stick out of the frame when a face is at the edge: clip to the image.
    x0, y0 = max(0, int(round(x))), max(0, int(round(y)))
    x1, y1 = min(width, int(round(x + w))), min(height, int(round(y + h)))
    return {
        "present": True,
        "confidence": float(faces[i, 14]),
        "faces": int(len(faces)),
        "box": (x0, y0, max(0, x1 - x0), max(0, y1 - y0)),
        # 5 points: right eye, left eye, nose tip, right & left mouth corner (used by headpose)
        "points": [(float(faces[i, 4 + 2 * k]), float(faces[i, 5 + 2 * k])) for k in range(5)],
        "ms": ms,
    }


class PresenceDetector:
    name = "presence"

    def __init__(self, model: str = DEFAULT_MODEL, size: tuple = (320, 240),
                 min_confidence: float = 0.6, nms_threshold: float = 0.3):
        path = Path(model)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing. Download it with: python -m models.download")
        self.size = tuple(size)  # (width, height), as OpenCV wants it
        # min_confidence: faces scoring below this are ignored. 0.6 favours catching me
        # (recall); short false detections are filtered later by the 3 s debounce in
        # events.py. We'll tune it from analytics data, not by guessing.
        # nms_threshold: overlapping boxes above this IoU are merged into one.
        # top_k=50: at most 50 candidate boxes before merging; a desk has one person.
        self._det = cv2.FaceDetectorYN.create(str(path), "", self.size,
                                              min_confidence, nms_threshold, 50)

    def process(self, frame: np.ndarray, ts: float, ctx: dict | None = None) -> dict:
        h, w = frame.shape[:2]
        if (w, h) != self.size:
            self._det.setInputSize((w, h))
            self.size = (w, h)
        t0 = time.perf_counter()
        _, faces = self._det.detect(frame)
        ms = (time.perf_counter() - t0) * 1000
        result = summarize(faces, w, h, ms)
        result["ts"] = ts
        return result
