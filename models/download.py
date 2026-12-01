"""Download the model files Seeker needs into models/ (they are not committed to git).

Each model is pinned to an exact version and checked against its SHA-256, so every
machine runs exactly the same model. Already-present files with the right hash are skipped.

Run:  python -m models.download
"""

import hashlib
import sys
import urllib.request
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent

MODELS = {
    # OpenCV YuNet face detector (2023mar). Used by tracker/detectors/presence.py
    # through cv2.FaceDetectorYN. MIT licence. The URL follows the main branch of
    # opencv_zoo; the SHA-256 below pins the exact file, so a changed upload is rejected.
    "face_detection_yunet_2023mar.onnx": {
        "url": "https://github.com/opencv/opencv_zoo/raw/main/models/"
               "face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "sha256": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    },
    # Face Mesh landmarks (468 points, Google MediaPipe model, Apache-2.0). Used by
    # tracker/detectors/eyes.py for EAR. Only the model file: OpenCV's cv2.dnn runs it
    # (readNetFromTFLite); the mediapipe Python package is never installed. About 1.2 MB.
    "face_landmark.tflite": {
        "url": "https://storage.googleapis.com/mediapipe-assets/face_landmark.tflite",
        "sha256": "1055cb9d4a9ca8b8c688902a3a5194311138ba256bcc94e336d8373a5f30c814",
    },
    # Facemark LBF 68-point landmarks (the model OpenCV's Facemark docs use). Used by the
    # "full" head-pose method (tracker/detectors/headpose.py), off by default. About 56 MB.
    "lbfmodel.yaml": {
        "url": "https://raw.githubusercontent.com/kurnianggoro/GSOC2017/master/data/lbfmodel.yaml",
        "sha256": "70dd8b1657c42d1595d6bd13d97d932877b3bed54a95d3c4733a0f740d1fd66b",
    },
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def download(name: str, url: str, expected: str) -> None:
    dest = MODELS_DIR / name
    if dest.exists() and sha256(dest) == expected:
        print(f"ok        {name} (already present)")
        return
    part = dest.with_suffix(dest.suffix + ".part")
    print(f"download  {name} ...", flush=True)
    with urllib.request.urlopen(url, timeout=60) as resp, open(part, "wb") as f:
        while chunk := resp.read(1 << 16):
            f.write(chunk)
    got = sha256(part)
    if got != expected:
        part.unlink()
        raise SystemExit(f"checksum mismatch for {name}: expected {expected}, got {got}")
    part.replace(dest)  # only a verified file ever gets the real name
    print(f"ok        {name} ({dest.stat().st_size / 1e3:.0f} KB)")


def main() -> None:
    for name, m in MODELS.items():
        download(name, m["url"], m["sha256"])


if __name__ == "__main__":
    sys.exit(main())
