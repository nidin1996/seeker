# Analytics

Tools that measure how well Seeker works. They record **numbers only**: no frames, crops or images ever reach the disk.

Run everything from the project root with the venv active:

```bash
cd ~/seeker && source .seeker/bin/activate
```

| Tool | What it answers | Status |
|---|---|---|
| [`camera_warmup.py`](camera_warmup.py) | How long until the camera gives a usable frame? | ✅ done |
| `tracker.pipeline --compare-detectors` | What do the detectors cost in fps, CPU and memory? (see [OpenCV results](#opencv-detector-cost-and-threads)) | ✅ done |
| `signals.py` | Per-frame numeric log (confidences, angles, EAR, latency, fps, RSS, temp) | planned |
| `labels.py` | Ground truth from hotkeys during real sessions | planned |
| `protocol.py` | Scripted test runs that write their own ground truth | planned |
| `metrics.py` | Precision / recall / F1, latency, false alarms per hour | planned |
| `tune.py` | Replay logged signals with other thresholds | planned |
| `report.py` | HTML report + `metrics.json`, appends to `reports/history.csv` | planned |

The planned tools are described in the **Analytics** section of [`../CLAUDE.md`](../CLAUDE.md).

---

## camera_warmup.py: camera start-up time

```bash
python -m analytics.camera_warmup              # 10 rounds (default)
python -m analytics.camera_warmup --rounds 20
```

### What it measures
Each round opens `/dev/video0` with the same settings as `tracker/capture.py` (640x480, YUYV, V4L2), reads frames for 4 s, then releases the camera and waits 0.5 s. For each frame it keeps only the timestamp and mean brightness, then drops the pixels.

| Column | Meaning |
|---|---|
| `open ms` | `VideoCapture()` plus setting the format |
| `1st frame ms` | from open until the first frame arrives |
| `settled ms` | from open until brightness stays within ±3 (of 0–255) of its final value |
| `frames` | frames received until settled |
| `1st mean` / `final` | brightness of the first frame and once settled (median of the last 10 frames) |
| `fps` | frame rate the camera actually delivered |

### Latest results
2026-11-30, Raspberry Pi 4, UGREEN Camera, desk lighting, 10 rounds:

| | median | worst |
|---|---|---|
| Open camera | 41 ms | 372 ms (round 1 only) |
| First frame | 612 ms | 955 ms |
| Brightness settled | 1336 ms | 1552 ms |
| Frames until settled | 12 | 13 |
| Delivered fps | 16.6 | 16.6 |

### What we learned
- **Round 1 is slower** (372 ms to open, against about 40 ms after) because the first open loads the driver and libraries.
- **Starting the stream is the slow part:** about 0.6 s to the first frame.
- **The first frames are overexposed:** brightness starts around 165 and settles near 107. Use frames only after about 1.3 s or 13 frames.
- **10 warm-up grabs weren't enough:** `tracker/capture.py` now uses 15.
- **The camera delivers 16.6 fps**, below the 30 fps the mode can usually reach, probably because auto-exposure lengthens exposures in dim light. It's still above the 5–10 fps processing target.
- **In the tracker the camera stays open**, so the 1.3 s delay happens once per session, not per frame.

When you re-run this after changing the lighting, camera or settings, add a new dated results table above the old one rather than overwriting it.

---

## OpenCV: detector cost and threads

```bash
python -m tracker.pipeline --compare-detectors               # detectors off vs on (60 s each)
python -m tracker.pipeline --compare-detectors --threads 4   # same, with another OpenCV thread count
```

### What it measures
It runs the full pipeline (camera → 320x240 → gray → detectors) at the configured 10 fps, once with detectors **off** and once **on**, each in a fresh process so memory readings don't mix. Per frame it records processing time, detector time, RSS and page faults, plus CPU over the whole run. `--threads N` overrides `pipeline.opencv_threads` in `config.yaml`.

| Row | Meaning |
|---|---|
| `processing ms` | whole frame: copy + resize + gray + detectors |
| `max fps (from p95)` | `1000 / p95 ms`: the fastest the pipeline could run if the camera allowed it |
| `CPU % of one core` | 100% = one full core; the Pi 4 has 4 |
| `RSS model load MB` | memory added by creating the detectors, before the first frame |
| `face present %` | share of frames with a face (a sanity check: someone sat at the desk) |

### Why not MediaPipe
Every `mediapipe` wheel for Python 3.13 on ARM (1.0.0, 1.1.1, 1.2.0, 1.2.3 tested) crashes with `compiled with aes enabled, but this feature is not available on this processor`. The Pi 4's Cortex-A72 has no AES instructions (`/proc/cpuinfo` features: `fp asimd evtstrm crc32 cpuid`). Presence therefore uses **OpenCV YuNet** (`cv2.FaceDetectorYN`, model `face_detection_yunet_2023mar.onnx`, 233 KB), and `mediapipe` was removed from `requirements.txt`.

### Latest results: presence (YuNet) with the chosen setting
2026-11-30, Raspberry Pi 4, someone at the desk, **`opencv_threads: 1`**, 60 s each:

| | detectors off | presence on | cost |
|---|---|---|---|
| fps | 10.0 | 10.0 | none: target held |
| processing ms p50 / p95 | 1.99 / 2.52 | 39.56 / 43.84 | +37.6 ms per frame |
| max fps (from p95) | 397 | 23 | still 2.3x the 10 fps target |
| CPU % of one core | 7.5 | 44.1 | +36.6 |
| RSS model load | – | +4.9 MB | |
| RSS max | 66.3 MB | 78.4 MB | +12.1 MB |
| face present | – | 100% of frames | |

Temperature after the run: 45.8 °C. Importing all libraries (cv2, numpy, ncnn, fastapi, uvicorn, yaml, psutil) costs 90 MB RSS.

### OpenCV threads: why 1
By default OpenCV spreads its work (resize, colour conversion, and the YuNet network) over all 4 cores.

**YuNet alone**, 15 s at 10 fps on a 320x240 frame (a one-off measurement script, not committed; the full-pipeline numbers below can be reproduced with `--compare-detectors --threads N`):

| OpenCV threads | detection ms p50 | p95 | CPU % of one core |
|---|---|---|---|
| **1 (chosen)** | 36.5 | 39.2 | **37.5** |
| 2 | 33.1 | 36.2 | 61.3 |
| 4 (OpenCV default) | 25.7 | 29.6 | 96.7 |

**Full pipeline**, same 60 s test as above:

| | 4 threads (default) | 1 thread | change |
|---|---|---|---|
| processing ms p50, presence on | 27.68 | 39.56 | +12 ms (still well under 100 ms) |
| CPU, detectors off | 31.8% | 7.5% | −24 |
| CPU, presence on | 111.3% | 44.1% | **−67** |
| RSS max, presence on | 78.5 MB | 78.4 MB | same |

### What we learned
- **More threads buy speed with a lot of CPU.** 4 threads make YuNet 30% faster but cost 2.6x the CPU. Most likely the worker threads spin while waiting for work, so the extra CPU is overhead rather than useful computation.
- **Even the plain resize paid for it:** with detectors off, 4 threads used 31.8% of a core against 7.5% with 1 thread.
- **At 10 fps the speed doesn't matter:** each frame gets 100 ms, and 1 thread needs about 40 ms. So 1 thread is the optimum: same fps, a third of the CPU, and three cores left free for the gaze and object detectors.
- **Revisit it when a detector no longer fits:** if the p95 processing time approaches `1000 / fps` ms (100 ms at 10 fps), try `--threads 2` first.
- **Memory is the same either way** (about 78 MB) and stays flat after the first two frames.
