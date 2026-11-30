# Analytics

Tools that measure how well Seeker works. They record **numbers only**: no frames, crops or images ever reach the disk.

Run everything from the project root with the venv active:

```bash
cd ~/seeker && source .seeker/bin/activate
```

| Tool | What it answers | Status |
|---|---|---|
| [`camera_warmup.py`](camera_warmup.py) | How long until the camera gives a usable frame? | ✅ done |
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
- **`tracker/capture.py` uses 10 warm-up grabs, which isn't enough:** it should be about 15.
- **The camera delivers 16.6 fps**, below the 30 fps the mode can usually reach, probably because auto-exposure lengthens exposures in dim light. It's still above the 5–10 fps processing target.
- **In the tracker the camera stays open**, so the 1.3 s delay happens once per session, not per frame.

When you re-run this after changing the lighting, camera or settings, add a new dated results table above the old one rather than overwriting it.
