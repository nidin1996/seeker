# Models

Model files are **not committed** (gitignored). Download them, pinned by URL and SHA-256:

```bash
bash scripts/get_models.sh        # = python -m models.download; skips files that are already correct
```

| file | used by | source | size | SHA-256 | memory cost (measured, Pi 4) |
|---|---|---|---|---|---|
| `face_detection_yunet_2023mar.onnx` | `tracker/detectors/presence.py` (YuNet via `cv2.FaceDetectorYN`): face box, confidence, 5 points | [opencv_zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) (MIT) | 233 KB | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` | +5 MB to load, about +12 MB with the network's working memory after the first frames |
| `face_landmark.tflite` | `tracker/detectors/eyes.py`: Face Mesh, 468 points on a 192x192 face crop, run by `cv2.dnn.readNetFromTFLite` (no `mediapipe` package) | [mediapipe-assets](https://storage.googleapis.com/mediapipe-assets/face_landmark.tflite) (Google, Apache-2.0) | 1.2 MB | `1055cb9d4a9ca8b8c688902a3a5194311138ba256bcc94e336d8373a5f30c814` | +8 MB to load, +23 MB after the first frames (the network's working memory); tracker RSS 127–131 MB with it (the LBF eye path was 197 MB) |
| `lbfmodel.yaml` | `tracker/detectors/headpose.py`, method `full`/`both` only (Facemark LBF, 68 landmarks). Rejected for the eyes: it can't see closed eyes (`analytics/README.md`) | [kurnianggoro/GSOC2017](https://github.com/kurnianggoro/GSOC2017/tree/master/data) (the model used in OpenCV's Facemark docs) | 56 MB | `70dd8b1657c42d1595d6bd13d97d932877b3bed54a95d3c4733a0f740d1fd66b` | +84–88 MB to load (1.8 s), about +74 MB in the running pipeline compared with baseline |

## Measured speed
2026-12-01, Raspberry Pi 4, `opencv_threads: 1`:

| model | time per call | at 10 fps |
|---|---|---|
| YuNet on 320x240 | about 37 ms (with presence's bookkeeping) | every frame |
| LBF `fit` on the 640x480 grayscale frame (one face) | 11.4 ms, the same at 320x240 (LBF works on the face box, not the whole image) | every `landmarks_every_n` face frames (2): about +12.7 ms per frame median, +6.7% of one core |
| `solvePnP` (6 points) | well under 1 ms | with each LBF result |
| Face Mesh via `cv2.dnn` on 192x192 (alone, 1 thread) | 20.8 ms | |
| eye path: frame copy + crop + Face Mesh + EAR (in the running tracker, next to the face path) | p50 27.3 ms, p95 42.6 ms | every eye frame at `eye_fps` 15: +52% of one core |

Whole pipeline at 10 fps: baseline head pose 44.0% CPU and 78 MB RSS; full 50.7% CPU and 152 MB RSS.
With the eye path (face 10 fps + eyes 15 fps with Face Mesh, baseline head pose): about 96% of one core and 127–131 MB RSS (see `analytics/README.md`, Eye path).
