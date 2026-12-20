# Analytics

Tools that measure how well Seeker works. They record **numbers only**: no frames, crops or images ever reach the disk.

Run everything from the project root with the venv active:

```bash
cd ~/seeker && source .seeker/bin/activate
```

| Tool | What it answers | Status |
|---|---|---|
| [`camera_warmup.py`](camera_warmup.py) | How long until the camera gives a usable frame? | ✅ done |
| [`signals.py`](signals.py) | Raw per-frame numbers + health every 10 s (see [signals results](#signalspy-per-frame-raw-values-and-health)) | ✅ done |
| `tracker.pipeline --compare-detectors` | What do the detectors cost in fps, CPU and memory? (see [OpenCV results](#opencv-detector-cost-and-threads)) | ✅ done |
| [`protocol.py`](protocol.py) | Scripted test runs (`protocols/*.yaml`: presence, look_away, blink) that write their own ground truth; beep steps write an instant label per beep | ✅ done |
| [`metrics.py`](metrics.py) | Precision / recall / F1, latency, false alarms per hour, cost (see [presence score](#presence-score-metricspy--reportpy)) | ✅ done |
| [`tune.py`](tune.py) | Replay logged signals with other settings and suggest values (blink: k × smoothing); never writes config | ✅ done |
| [`report.py`](report.py) | HTML report with SVG timeline, appends to `reports/history.csv` | ✅ done |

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

---

## signals.py: per-frame raw values and health

```bash
python -m analytics.signals --benchmark --duration 600   # signals off vs on, ~22 min, camera must be free
```

### What it logs
Numbers only, in `data/seeker.db` (never images):

| table | row | written |
|---|---|---|
| `signals(ts, session_id, detector, name, value, latency_ms)` | per processed frame **with a face present** (since 2026-12-01; no face = no rows): presence `confidence`, `face_h_px`; headpose `yaw_raw`, `pitch_raw`, `roll_raw`, `yaw`, `pitch`, `roll` (degrees, smoothed = One-Euro) | buffered in RAM, one transaction every 5 s |
| `health(ts, session_id, fps_face, fps_eye, dropped, rss_mb, cpu_pct, temp_c)` | one row | every 10 s |

- **`ts`:** the frame's capture time (wall clock).
- **`latency_ms`:** time from capture to the detector's result.
- **`fps_eye`:** NULL until the eye path exists.
- **Retention:** rows older than 14 days are deleted at start-up and hourly.
- **Memory cap:** the in-RAM buffer is capped at 20,000 rows; if the database is stuck, the oldest rows are dropped and counted.
- **Config:** `analytics.signals` in `config.yaml` (`enabled: false` switches it off).

### What the benchmark measures
It runs the real `Tracker` (camera, presence at 10 fps, events) without the API, twice, each in a fresh process with a temporary database in `data/` that is deleted afterwards:
- once with signals off, once with them on;
- after a 60 s warm-up, it samples RSS every 5 s and CPU over the whole run;
- it then counts rows and measures the database size, with the WAL folded in.

### Latest results
2026-12-01, Raspberry Pi 4, YuNet presence, `opencv_threads: 1`, 10 fps, 600 s each (+60 s warm-up):

| | signals off | signals on | cost |
|---|---|---|---|
| CPU % of one core | 43.6 | 43.9 | **+0.3** |
| RSS after warm-up → end | 80.9 → 81.1 MB | 81.5 → 81.5 MB | **+0.4 MB**, no growth over 10 min |
| frames processed | 6,600 | 6,601 | no fps loss |
| rows dropped from the buffer | – | 0 | |
| temperature after the run | | 49.7 °C | |

**Disk growth** (scaled by the full 660 s run, since rows are also written during warm-up):

| | per hour | per row |
|---|---|---|
| signal rows | 72,000 (10 fps × 2 values × 3,600 s) | |
| health rows | 360 | |
| database growth | **4.8 MB** | about 66 bytes (row + `ts` index) |

**Steady-state size with 14-day retention:**

| tracker running | size |
|---|---|
| 8 h/day | about **540 MB** |
| 24 h/day | about **1.6 GB** |

### What we learned
- **Logging is almost free at runtime:** +0.3% of a core and +0.4 MB. Collecting a frame's numbers in the pipeline thread is just two tuples, and the disk write happens once every 5 s in another thread.
- **Memory stayed flat** over 10 minutes (+0.0 MB), and no rows were dropped.
- **Disk is the real cost:** 66 bytes per row is mostly the repeated `detector`/`name` text and the `ts` index. Each new detector adds its values per frame on top. The 14-day retention keeps the total bounded.
- **The tracker logged even when nobody was at the desk,** at 2 rows per frame; running all day would have been the 1.6 GB case. **Since 2026-12-01 signals are only logged while a face is present**, which also keeps the headpose angles (8 rows per frame in total, about 19 MB per hour at the desk) affordable. The benchmark numbers above are from before that change.
- **Benchmark bug, found and fixed:** the first version scaled "per hour" by the 600 s measurement only, while rows were also written during the 60 s warm-up, so it reported about 10% too much (79,212 rows/h and 5.3 MB/h). It now uses the whole run time.

---

## Presence score: metrics.py + report.py

```bash
python -m tracker.main                       # terminal 1
python -m analytics.protocol presence        # terminal 2, ~4 min, writes the true timeline
python -m analytics.metrics <session_id>     # table in the terminal
python -m analytics.report [<session_id>]    # HTML in analytics/reports/ + a row in history.csv
```

### How it's scored
- **Expected events** come from the protocol's labels, after applying the event rules:
  - a new state must last at least `present` 3 s / `absent` 10 s (from `config.yaml`);
  - so the 6 s lean-out expects no `absent`, and the return from it expects no `present`.
- **Matching:**
  - a detected event matches if it lies within **[expected − 3 s, expected + grace + 3 s]**, where grace is 3 s in `presence.yaml`, covering the walk to or from the desk;
  - pairs keep their time order: the most matches, then the smallest total offset;
  - an unmatched detection is a **false alarm**, an unmatched expectation a **miss**.
- **Offset** = detected − expected: how late the detector's start time is, mostly your reaction.
- **Latency** = offset + the rule's wait: when the event actually exists.
- **Not scored:** the session-start snapshot.

### Latest result: presence, first run
2026-12-01, session 3, Raspberry Pi 4, YuNet, `opencv_threads: 1`, 10 fps, desk lighting:

| | TP | FP | FN | precision | recall | F1 | offset median | latency median / p95 | false alarms / h |
|---|---|---|---|---|---|---|---|---|---|
| all | 3 | 1 | 1 | 0.75 | 0.75 | **0.75** | 4.9 s | 8.1 s / 14.2 s | 15.3 |
| `present` | 2 | 0 | 0 | 1.00 | 1.00 | 1.00 | 5.0 s | 8.0 s / 8.1 s | 0 |
| `absent` | 1 | 1 | 1 | 0.50 | 0.50 | 0.50 | 4.9 s | 14.9 s | 15.3 |

Cost: 10.0 fps (min 9.9), CPU 44.3% of one core, RSS 113 MB flat, max 47.2 °C.

### What we learned
- **All 4 real changes were detected, and nothing happened that didn't:**
  - looking down at the lap: the face was still seen in 100% of frames;
  - the 6 s lean-out: the face never left the frame, so this step didn't actually test the 10 s rule.
- **The single error is one late `absent`, counted twice:** as a miss *and* as a false alarm (normal for event scoring).
  - **What happened:** after "Leave again", the face disappeared at +4.3 s, came back for 1.2 s at +5.0 s (turning or standing up), and only left for good at +6.2 s.
  - **Correct debouncing, just outside the window:** both changes lasted longer than the 0.5 s flicker tolerance, so the debouncer correctly timed `absent` from +6.2 s. That's 0.2 s outside the 6 s window.
- **Offsets of about 5 s are human reaction** (hearing the beep, standing up, walking out of view), not the detector.
  - **Absent latency is long by design:** the 10 s rule makes `absent` latency about 15 s.
- **One run is a small sample (4 expected events),** so a single late event moves F1 from 1.0 to 0.75. The Definition of done (presence F1 ≥ 0.95) needs more runs.
- **Options for later:** `tune.py` can replay these signals with other tolerances. A protocol that announces each change in advance would also shrink the offsets.

---

## look_away score: head pose (baseline) + jitter

```bash
python -m tracker.detectors.headpose calibrate      # once: the screen range
python -m analytics.protocol look_away              # ~2.5 min
python -m analytics.report
```
`look_away` is expected after ≥ 5 s with the head off screen; `present` and `still` count as on screen. The 3 s glance must not fire. Jitter is the standard deviation of each angle during the 20 s `still` step, around its mean, with the first 3 s skipped.

### Latest result: look_away, first run
2026-12-01, session 4, baseline head pose (YuNet 5 points), One-Euro `min_cutoff 1.0, beta 0.05`, screen range yaw −21.2…+6.9°, pitch 1.2…20.6°:

| | TP | FP | FN | F1 | offset median | latency median / p95 | false alarms / h |
|---|---|---|---|---|---|---|---|
| `look_away` | 3 | 0 | 0 | **1.00** | 2.2 s | 7.2 s / 8.1 s | 0 |

The 3 s glance correctly produced no event.

| stored duration vs label (10 s each) | stored | why |
|---|---|---|
| left (yaw +45…+60°) | 8.0 s | starts ~2 s after the prompt (turning the head) |
| lap (pitch up to +21…+30°) | 6.6 s | pitch only just exceeded the screen's 20.6° upper limit |
| right (yaw −23…−43°) | **23.6 s** | during "back to the screen" yaw stayed at −20…−32°, just past the −21.2° limit, for 15 s |

**Jitter while still (std, degrees):**

| | raw | smoothed |
|---|---|---|
| yaw | 2.55 | **2.12** (target ≤ 2) |
| pitch | 1.35 | 1.04 |
| roll | 0.84 | 0.68 |

Cost: 10.0 fps, CPU 44.9% of one core, RSS 113 MB flat (+0.2 MB), max 47.2 °C. Head pose itself costs 20 µs per frame.

### What we learned
- **Sign:** turning to *my* left gives **positive** yaw with this camera.
- **YuNet keeps the face at large turns:** ±45–76° were tracked without losing the face, so look_away works for clear turns.
- **The calibrated range is narrow on the right:** the 23.6 s look_away happened because "back to the screen" after the right turn rested at about −25°, which is probably the right edge of the screen (the terminal), just outside the range. Options: recalibrate turning fully to the screen's right edge, or widen the margin from 5° to about 10°.
- **Looking at the lap only just crosses the pitch limit:** pitch is the rough angle, and the screen's bottom edge is already at about 15°. The full method (`solvePnP`, step 2) should separate these better.
- **One-Euro, replayed on this run's raw yaw (no new recording needed):**

  | min_cutoff | beta | jitter yaw | extra delay crossing 30° |
  |---|---|---|---|
  | 1.0 | 0.05 | 2.12° | 200 ms (current) |
  | **0.3** | **0.01** | **1.73°** | **200 ms** |
  | 0.2 | 0.01 | 1.66° | 250 ms |
  | 0.3 | 0 | 1.48° | 950 ms (plain low-pass: too slow) |

  `min_cutoff 0.3, beta 0.01` meets the 2° target without extra delay on real turns. Suggested, not applied yet (CLAUDE.md: tuning never writes config without OK).

---

## Head pose: baseline vs full (step 2)

```bash
# config.yaml: detectors.headpose.method: both  (computes and logs both methods)
python -m tracker.main
python -m tracker.detectors.headpose calibrate     # one range PER METHOD from the same head movements
python -m analytics.protocol look_away
python -m analytics.report                         # includes the baseline-vs-full table
```
Each method's logged angles are **replayed** through the same look_away rule with **its own** calibrated range and scored against the same labels, so the two are compared on one recording. The ranges differ because the methods have different zero points (looking at the screen: baseline pitch ≈ +12°, full ≈ −4…−17°).

### Result
2026-12-01, session 6, calibrated 17:51 (`screen`: yaw −18.4…+17.0, pitch 1.1…22.1; `screen_full`: yaw −33.0…+36.5, pitch −16.9…+4.8):

| | baseline (YuNet 5 points) | full (LBF 68 points + solvePnP) |
|---|---|---|
| look_away F1 (precision / recall) | **1.00** (1.00 / 1.00) | 0.67 (0.67 / 0.67): missed the left turn, 1 false alarm while still |
| latency median | 6.8 s | 6.9 s |
| jitter while still, smoothed yaw / pitch / roll | **1.74° / 1.33° / 0.46°** | 8.89° / 2.92° / 3.38° |
| jitter raw yaw | 2.05° | 10.99° |
| time per frame | 20 µs | LBF 11 ms per call, about 6.9 ms per face frame (every 2nd frame) |
| memory / CPU | +0 | +74 MB, +6.7% of one core (2a) |

The replayed baseline gives the same F1 and timing as the live look_away events of the run, which confirms the replay.

### Why full lost
- **Yaw is unstable even with the head still:** raw full yaw jumped between −26° and +27° while baseline stayed within ±1°. Frame-to-frame changes: median 4°, p95 19°, max **85°**.
- **Sign flips on large turns:** during the right turn full yaw went −47° → **+52°** → −40°. That's `solvePnP`'s mirror ambiguity: with only 6 noisy landmarks and a generic face model, a mirrored pose fits almost as well.
- **Pitch is fine:** looking at the lap clearly raises full's pitch. The weak part is yaw from LBF landmarks.
- **Possible improvements** (not done): more landmark pairs in the 3D model (nose bridge, inner eye corners), running LBF on every frame, a different `solvePnP` solver (SQPnP), or rejecting poses that jump more than ~20° between frames. Each costs time to build and test, and baseline already meets the targets.

### Recommendation
**Keep baseline.** It meets the Definition-of-done targets (look_away F1 1.0, jitter ≤ 2°) at no extra cost; full is worse on every measure here and costs 74 MB and 6.7% CPU. The choice is `detectors.headpose.method` in `config.yaml`; full stays available (`method: full | both`) for a later study.

---

## Eye path: EAR from landmarks (Part B, eyes step 1)

```bash
python -m tracker.main --stats     # prints "eye fps" and eye-path ms p50 / p95 every 10 s
```

The eye path is a second thread (`EyePath` in `tracker/pipeline.py`). At `eye_fps: 15` it takes the newest camera frame and the face path's latest YuNet box, runs a landmark model and computes EAR per eye. Signals per eye frame with a face: `ear_right`, `ear_left`, and `ear_baseline` once it is set. `fps_eye` is in the health table.

### First try: Facemark LBF (rejected)
I first used Facemark LBF, fitted on every eye frame. It's a whole-face model, so it can't be fitted to an eye crop alone. The cheaper plan, LBF for the eye corners plus a home-made eyelid-brightness measure, would have been fragile.

Measured cost: 17.5 ms per eye frame (p95 26.5), ~79% of one core in total, 197 MB RSS.

**The Check failed.** In my open/closed test through the tracker, 5-second closures were hard to tell apart from the drift while my eyes were open. My closed EAR never dropped below ~0.17.

### Comparison: LBF at two resolutions vs Face Mesh
A one-off script (not committed) captured 1280x720 MJPG and ran three methods on every frame while beeps guided me: 10 s open, then 3 × (5 s closed, 15 s open). It skipped the first second after each change.
- **LBF640:** LBF on the frame downscaled to 640 px wide (today's pixel density).
- **LBF720:** LBF on the full 1280x720.
- **Face Mesh:** the 468-point `face_landmark.tflite`, run by `cv2.dnn`, on a 192x192 crop 1.5× the face box.

| method | open EAR p50 | closed p50 | closed/open | d-prime | AUC | open noise (frame-to-frame p95) | ms p50 |
|---|---|---|---|---|---|---|---|
| LBF640 | 0.318 | 0.300 | 0.94 | 0.1 | 0.55 | 0.064 | 13.1 |
| LBF720 | 0.316 | 0.302 | 0.96 | 0.1 | 0.53 | 0.063 | 12.8 |
| **Face Mesh** | 0.201 | 0.146 | **0.72** | **2.3** | **0.95** | **0.044** | 24.4 |

How to read the columns:
- **d-prime:** the open/closed difference measured in noise widths.
- **AUC:** the chance that a random open frame has a higher EAR than a random closed one. 0.5 is a coin flip.

What the table shows:
- **LBF is at chance level, and resolution doesn't fix it.** LBF starts from an average face learned on photos with mostly open eyes, so it keeps drawing open eyelids. That's a bias of the model, not a lack of pixels.
- **Face Mesh's absolute EAR is lower** because its eye points sit in different places. It doesn't matter, since thresholds are relative to the personal baseline.
- **640x480 is enough for Face Mesh,** because the crop (~240 px) is scaled down to 192 px anyway.
- **The eye-refined variant (`face_landmark_with_attention`) won't load in `cv2.dnn`** (unsupported operator `Landmarks2TransformMatrix`).

**Decision (2026-12-01): Face Mesh.** Only the model file is used, through `cv2.dnn`. The `mediapipe` package is still not installed.

### Result with Face Mesh: 2026-12-01, 5.5 min, me at the desk, no session
| | face path only | eye path, LBF (rejected) | **eye path, Face Mesh** |
|---|---|---|---|
| face fps / eye fps | 10.0 / – | 10.0 / 15.0 | **10.0 / 15.0** (held the whole run) |
| eye path ms per frame | – | p50 17.5, p95 26.5 | **p50 27.3, p95 42.6** (crop + model + EAR, next to the face path) |
| CPU (% of one core) | 44% | ~79% | **~96%** (+52%, about 13% of the Pi's 4 cores) |
| RSS | 78 MB | 197 MB | **127–131 MB**; +3.7 MB over 5 min with two `/stream` clients connecting (leak rule: ≤ 20 MB) |
| temperature | | 41–47 °C | 45–52 °C |
| swap | | none | none |
| EAR noise while open (frame-to-frame p95) | | 0.07 | **0.04** |

The open-eye baseline came out at 0.215 (Face Mesh units).

**Check through the real tracker (21:00–21:04): 3 × 5 s eyes closed, while looking at the screen.** There's no labelled protocol yet, so I found the closures in the EAR timeline: three blocks of 8–10 s where the 1-second medians drop to 0.13–0.18. Each was compared with the 15 s of open eyes before it:

| closure | closed EAR p50 | open p50 (15 s before) | closed/open | AUC |
|---|---|---|---|---|
| 21:02:04 | 0.155 | 0.186 | 0.83 | 0.82 |
| 21:02:43 | 0.171 | 0.236 | 0.73 | 0.95 |
| 21:03:32 | 0.173 | 0.226 | 0.76 | 0.96 |
| all | 0.168 | 0.217 | 0.77 | 0.87 (d-prime 1.8) |

- **The closures stand out** in the live tracker, though a little less cleanly than in the comparison script (AUC 0.87 vs 0.95).
- **The open-eye level drifts.** Its 1-second medians move between ~0.19 and ~0.27 over a few minutes. A fixed session baseline × k will either miss closures while the level is high or fire falsely while it is low.

**For blink.py:** detect a blink as a short dip below the *recent* open level (e.g. a rolling median of the last few seconds), with the session baseline only as a fallback. Tune it on the blink protocol.

### What we learned
- **Check whether a landmark model can see the state you need** before building on it. LBF finds faces well, but it can't see closed eyes.
- **Face Mesh costs more CPU** (+17% of one core compared with LBF). It is still within one core, and fps held. It uses 70 MB less RAM.
- **Next (blink.py):**
  - smooth EAR with `filters.py`;
  - set the threshold as a fraction of the baseline;
  - require a dip of 100–500 ms.

  With d-prime 2.3 this has to be tuned on the blink protocol (`tune.py`).

---

## Blink protocol and eye measures (Part B, step 2)

```bash
python -m analytics.protocol blink         # 15 s free, then 30 beeps at random 2-5 s: blink once per beep
python -m analytics.report                 # HTML: EAR lane, beep ticks, matched / missed / false blinks
python -m analytics.tune blink             # replay logged EAR with 27 settings (k x smoothing), suggest
python -m analytics.tune measures          # which eye measure shows blinks best (AUC)
```

### First run: session 7, 2026-12-01 22:02, EAR, k 0.8
| | live | best replayed (k 0.875, min_cutoff 6) | target |
|---|---|---|---|
| recall / precision | 0.23 / 0.70 | 0.63 / 0.56 | ≥ 0.9 / ≥ 0.9 |
| F1 | 0.35 | 0.59 | |
| blink-rate error | 11.0/min | 2.2/min | ≤ 2/min |

- **Replay = live:** replaying the logged EAR with the live settings gave exactly the live result (7 TP, 3 FP, 23 FN), so `tune.py` can be trusted.
- **Why no threshold fixes it:**
  - At the beeps, EAR typically fell only to **0.81× the open level**, for 1–2 frames.
  - At random no-beep moments it fell to 0.92× typically and to 0.85× often.
  - Six beeps showed no dip at all.
  - `tune.py measures` gives EAR an **AUC of 0.65**: blink dips barely stand out from noise.
- **Likely causes:**
  - The face model never draws a fully closed eye: a 5 s closure gave only 0.72–0.77×.
  - At ~16.5 fps (one frame per 60 ms), a quick blink's closed phase fits in one frame or falls between two. The frame rate is left for the Part C pipeline study.
- **Decision (2026-12-02):**
  - Don't adopt the tuned `k`. A fixed blink range doesn't fit everyone, and strained or tired eyes blink differently.
  - First find a better eye measure. Then decide how blink.py's threshold should adapt to the person.

### Candidate measures (logged from now on)
| measure | what | why it might be better |
|---|---|---|
| `ear` | 2 eyelid pairs / eye width | baseline |
| `lid_gap` | middle eyelid points (159–145, 386–374) / eye width | the middle of the lid moves most |
| `eye_dark` | 1 − mean(eye-centre box) / mean(cheek box below), from the pixels | iris visible vs eyelid skin: doesn't depend on where the model puts the lid; a ratio, so lighting cancels |

The crop is now rotated so the eye line is level, using YuNet's eye points, as the model expects.

First live minute (no protocol): open-eye medians were EAR 0.27, lid_gap 0.31 and eye_dark 0.59, with eye_dark's 5th percentile at 0.27. Cost: eye path 29 ms per frame (was 27), CPU about 103% of one core.

### Second run: session 9, 2026-12-02, level crop, three measures
`python -m analytics.tune measures` (dip = 1 − lowest / open level, at each beep vs at random moments ≥ 1.5 s from a beep):

| measure | AUC | beep dip (median) | no-beep dip (median) | no-beep p90 |
|---|---|---|---|---|
| ear | 0.75 (session 7: 0.65) | 0.27 | 0.07 | 0.31 |
| lid_gap | 0.75 | 0.26 | 0.07 | 0.31 |
| eye_dark | 0.43 | 0.04 | 0.04 | 0.13 |

- **The level crop helped EAR** (0.65 → 0.75). lid_gap is no better than EAR.
- **eye_dark has no blink signal.** At 192 px the eye is ~30 px wide, so the sampled box doesn't sit reliably on the iris. Removed.
- **The no-beep dips are two groups, not noise:** dip depth 0–0.1 at 43 of 87 moments, 0.15–0.5 at 38. A no-beep window is 1.4 s long; at a natural blink every 3–4 s, ~40% of windows hold one. So most "false alarms" in the blink score are probably real, uncued blinks. The protocol's ground truth only knows the cued ones, and a protocol that cues blinks makes blinking unnatural anyway.
- 5 of 30 beeps had a dip below 0.12: likely blinks too quick for ~15 fps (Part C).

### Decision (2026-12-02): EAR, a learned k, rate from ordinary sessions
- **Measure:** EAR (published standard; lid_gap stays logged for later comparisons).
- **Threshold:** learned per person and session instead of a fixed k (blink.py, `adaptive`). Every trough of smoothed EAR > 3% below the open level is recorded with its depth; over 3 min they fall into "open-eye wobble" and "blink". Otsu's method puts the cut between them (k = 1 − cut, kept in 0.6–0.92). With < 20 troughs or groups < 0.08 apart, k 0.8 is the fallback.
- Replayed on the logged EAR, the learned k settled without any ground truth where the tuning grid had put it:

| session | k | cued blinks found | blinks/min (incl. 30 cued) |
|---|---|---|---|
| 7 | fixed 0.8 | 7 / 30 | 7.2 |
| 7 | learned, median 0.871 | 17 / 30 | 13.9 |
| 9 | fixed 0.8 | 13 / 30 | 16.7 |
| 9 | learned, median 0.875 | 19 / 30 | 23.9 |

- **Blink rate is read from ordinary sessions** (`python -m analytics.tune rate [session]`: blinks per minute of face time, per 5-min block, with the k in use), not from a protocol. Expected roughly 15–17/min at rest and lower at a screen; fps and the rest are tuned in Part C.
- Cost after removing eye_dark: eye path 26.6 ms per frame (p50).

## Drowsiness (Part B, step 3)
`tracker/detectors/drowsy.py`, on the eye path after blink.
- **Closed** is relative to my own blinks: EAR < open level × (1 − 0.8 × typical blink depth), with the blink depth taken from blink.py's learned "blink" group. Face Mesh never draws a fully shut eye, so P80 can't mean "EAR at 20% of open".
- **PERCLOS** = closed share of face time over 60 s. **Closures** > 500 ms are logged; > 1 s, or PERCLOS ≥ 0.15, fires `drowsy`. Frames with the head off screen are skipped.

### 3a replay on earlier sessions (2026-12-02, untuned)
| session | PERCLOS median / p95 / max | closures > 500 ms | drowsy events |
|---|---|---|---|
| 10, work, 36 min | 0.063 / 0.133 / 0.201 | 58 | 18 (17 closure, 1 PERCLOS) |
| 9, blink protocol, 2 min | 0.045 / 0.105 / 0.116 | 1 | 1 |

- The closed line sat at 0.83 × open.
- The long "closures" in session 10 went deep, as deep as real eyes-shut: 2–3 s at 0.44–0.77 × open.
- Head pitch during them was normal (~10°), so the head wasn't tilting down. They may be real closures, eye rubbing, or looking down at the keyboard with the eyes only, which lowers the lids just as much. EAR alone can't tell these apart.
- 17 closure events in 36 min is too many for a normal session. The drowsy protocol (3b) gives the ground truth to tune `drowsy_closure_ms`, the PERCLOS threshold and the closed line.

### 3b: closure or a glance at the keyboard?
Looking at the keyboard is normal behaviour that varies from day to day, so the detector has to cope with it; I don't change how I work for it. Both a glance down and a closure lower the upper lid, so EAR can't tell them apart.
- **Hypothesis:** looking down moves the **lower** lid down with the gaze, while closing leaves it in place.
- **Measure:** `lower_lid` = distance of the lower-lid middle (mesh 145 / 374) below the line between the eye corners, divided by eye width. It is logged per eye. In the first 30 s live, with eyes open, it was about 0.12–0.14.
- **Test:** `python -m analytics.protocol drowsy` (~5 min) cues 9 closures (1, 2, 3 s) and 3 looks at the keyboard (3 s, eyes open) in random order, then 30 s of heavy blinks and 60 s of normal blinks. Every action is an exact interval label.


### 3b results: two protocol runs (2026-12-02 and 2026-12-04)
Run 9 (session 12) cued closures of 1, 2 and 3 s. The 1 s cues gave 600 ms or nothing: the reaction to the beeps and the EAR smoothing cut about 0.5–0.8 s. So run 11 (session 14) cued closures of 2, 3 and 4 s instead. Both runs cued three 3 s looks at the keyboard.

Live detector, `drowsy_closure_ms` 1 s:

| | session 12 | session 14 |
|---|---|---|
| `drowsy` on closures ≥ 2 s | 3 / 6 | 2 / 9 |
| `drowsy` on looks down (false alarms) | 0 / 3 | 1 / 3 |
| EAR with eyes shut, median of each cue | 0.74–0.99 × open | 0.69–0.90 × open |
| EAR looking down, lowest point | 0.69–0.78 × open | 0.72–0.99 × open |
| `lower_lid` shut / looking down | 0.10–0.12 / 0.11 | 0.10–0.12 / 0.11–0.12 |
| PERCLOS during 30 s of heavy blinks | 0.075 | 0.079 |
| PERCLOS warm-up false alarm (≥ 0.15) | yes, at 88 s | no |

Offline replay over both runs: 15 closures of 2–4 s and 6 looks down. The rule:
- open level = 80th percentile of EAR over the last 60 s, so it doesn't sink with drooping lids;
- closed = EAR below 0.75 / 0.80 / 0.85 × that level;
- short gaps (0.2–0.4 s) are bridged;
- a closure must last at least 1–1.5 s.

| closed line | closures caught | looks down fired | other false alarms |
|---|---|---|---|
| 0.75 × | 5–7 / 15 | 1 / 6 | 11–45 per hour |
| 0.85 × | 12–13 / 15 | 3 / 6 | 60–120 per hour |

**What we learned:**
- When I shut my eyes, Face Mesh closes its drawn eye only about 23 %. Looking down narrows it about as much, and so does ordinary EAR wobble.
- Every shape measure (EAR, lid_gap, lower_lid) sees these as the same thing.
- No threshold reaches drowsy precision ≥ 0.9. `lower_lid` showed no difference.
- Heavy blinks were missed because blink.py's 3 s open level sinks with the lids.

**Decision (2026-12-04): data only.**
- `drowsy.py` keeps logging PERCLOS and `closure_ms`, but fires no `drowsy` event (`events: false` in config.yaml).
- `lower_lid` was removed.
- Seeker's goal is data on blink rate and head movement, with no nudges. Drowsiness is low priority: the logged PERCLOS can be tuned later.
- If it ever matters, the next idea is a small open/closed eye classifier that looks at pixels (iris vs lid), not at the mesh's eye shape.

### Renamed to perclos (2026-12-08)
The detector is now `tracker/detectors/perclos.py` (config `detectors.perclos`), and the protocol is `analytics/protocols/perclos.yaml`. The dormant event logic is gone: threshold, re-arm, cooldown and the closure > 1 s rule. What it logs is unchanged (`perclos` once a second, `closure_ms` per closure > 500 ms), but under detector `perclos`. Older rows (sessions up to 14) are under `drowsy`, and protocol runs 9 and 11 are named `drowsy`.

## Minute summaries: long-term data (2026-12-08; removed 2026-12-20)
**Removed on 2026-12-20** with the hotkey labeller (`labels.py`): the project is now limited to detectors and pipeline analysis, and long-term tracking may become a separate project. The `minute_summaries` rows already written stay in the database. The notes below are kept as a record.
Raw `signals` are deleted after 14 days, and Seeker is meant to collect head-movement and blink data over weeks. So `analytics/summaries.py` keeps one row per minute with a face in `minute_summaries`, **never deleted**. Each row holds head pose (yaw/pitch/roll median, 10th and 90th percentile), head speed, look_away count and seconds, blink count and median duration, PERCLOS mean/max and closures.
- **Built from the database, not the live frames:** the live tracker and the backfill share one code path, and the live tracker recomputes the last 15 minutes once a minute, so look_aways still open get their final length.
- **Head speed:** deg/s between consecutive seconds, on per-second mean yaw and pitch. Taken frame to frame, it read ~9°/s while sitting still, because head-pose jitter is ~1.7° per frame. On per-second means: ~2.2°/s in the protocol sessions, ~4.2°/s in the 36-min work session (10).
- **A look_away left open** (the tracker was stopped while I looked away, event 41 on 2026-12-01) first filled every later minute with 60 s. Now it ends where the face frames stop (a gap > 10 s) or at the next present/absent/look_away event.
- **Backfill on 2026-12-08:** 201 minutes from 1–8 December (134 outside sessions). Session 10 gives 9.2 blinks/min of eye time (9.0 in the earlier analysis), and 7 look_aways for 49.5 s.

## Camera frame rate: the cause of uneven eye frames (Part C, T1, 2026-12-09/10)
The eye path asked for 15 fps but got frames 60 ms and 105–118 ms apart (38% of the time in gaps over 100 ms), so short blinks fell between frames. Two separate causes, both in the capture, not in the detectors:

| setting | 1080p MJPG | 640x480 YUYV |
|---|---|---|
| `exposure_dynamic_framerate=1` (the camera's default), auto exposure | 16.7 fps, gaps to 60 ms | 16.7 fps |
| dynamic framerate off, auto or manual 10–33 ms | 28.7 fps, gaps ≤ 36 ms | 28.7 fps |
| driver buffers 1 (`CAP_PROP_BUFFERSIZE`), reading with `read()` | 14.3 fps | 20.7 fps |
| driver buffers 2 or 4 | 28.6–28.7 fps | 28.6–28.7 fps |

- **Dynamic framerate:** with it on, auto-exposure may lengthen the exposure beyond one frame time, so the camera slows down in ordinary room light. Off, it keeps 28.7 fps at every size. The "30 fps" on the box is nominal: frames arrive every 33–36 ms. In dim light the image gets darker instead (the Taguchi study's dim condition will show how much).
- **One driver buffer:** a frame that arrives while the previous one is still being read and decoded has nowhere to go and is lost, which halves the rate. Two buffers add at most one frame (~35 ms) of delay. The Camera's own single slot still keeps only the newest frame.
- **Cost:** decoding 1080p MJPG takes ~22 ms per frame. At 28.7 fps the capture thread alone uses ~63% of one core, because it decodes every frame, including those the paths don't use.

**Now (config.yaml `camera:`):** 640x480 YUYV, 2 buffers, dynamic framerate off, face path ÷2 = 320x240. A 70 s tracker run gave eye frames at a median of 69 ms (p95 73 ms), no gaps over 100 ms, CPU 91% of one core, RSS 129 MB. The capture size, `downsample`, rates and exposure are chosen by the Taguchi study (L9 × L4).

## Pipeline protocol: one Taguchi run (Part C, step 19, 2026-12-10)
`analytics/protocols/pipeline.yaml`, 3.1 min plus 10 s to get ready (version 2, 2026-12-11; version 1 was 3.7 min with 60 s of natural blinking and 30 cued blinks). Every run of the study restarts the tracker with other settings (`tracker.main --set ...`), so one run has to carry everything the study scores:

| part | label | s | response |
|---|---|---|---|
| blink normally | `normal_blinks` | 50 (~25 blinks, as many as cued) | warm-up (blink.py learns k from ~20 troughs before the cued blinks) and the natural blink rate for the over-counting guard |
| hold still | `still` | 20 | head-pose jitter |
| look left, back, right, back | `look_away` / `present` | 10 each | look_away F1 |
| blink once at each of 25 beeps, 2–4 s apart, otherwise blink as you like | `blink` (instant) | ~78 (< 105) | cued-blink recall, the blink ground truth |

- The face is on screen the whole time, for the face detection rate. Dip separation (the tie-breaker) comes from the EAR of the whole run.
- `grace_s` 0.8 is the reaction time to a beep, as in `blink.yaml`. look_away's ±3 s tolerance covers the turn.
- **Version 2 (2026-12-11):** version 1 also asked to keep the eyes open between beeps. Holding blinks back while waiting for the next beep was a cognitive load, and recall doesn't need it, so it was dropped; 25 beeps at 2–4 s keep the cued part under 105 s. The N1 sitting done with version 1 is a pilot (study README).
- `analytics.metrics` scores look_away, jitter and blinks from the labels, so `python -m analytics.report <session_id>` works on a single run. The study's runner (step 20) adds the detection rate, the blink-rate guard and dip separation.

## Screen range in the database (Part C, step 19b-1, 2026-12-10)
The camera isn't fixed, and the head-pose screen range only holds for the camera position it was calibrated at.

**Old vs new range (2026-12-10).** A fresh calibration (15:28) gave yaw −15.3…15.9°, pitch 1.4…21.5°, against −18.4…17.0° and 1.1…22.1° on 2026-12-01: the camera had hardly moved, and the new range is ~3° narrower on one side. An earlier hint of a ~7° shift (today's yaw median +6.6°, 14.4% of frames past the right edge) came from only a few minutes of data that included the calibration's own head turns; it was not a camera move. Replaying the logged angles through the look_away rule:

| data | frames | off screen, old → new | look_aways, old → new | seconds away, old → new |
|---|---|---|---|---|
| 1–8 Dec, work (no protocol) | 79,948 | 10.6% → 12.9% | 30 → 41 | 364 → 467 |
| 10 Dec, work (no protocol) | 3,413 | 21.8% → 22.2% | 3 → 3 | 73 → 73 |
| 10 Dec, session 16 (pipeline protocol) | 2,389 | 7.9% → 8.0% | 2 → 2 (2 expected) | 19 → 19 |

- With the camera where it was, 3° moves look_away counts by about a third in ordinary work (30 → 41), with no labels to say which is right. The protocol's big 10 s turns are scored the same either way.
- The corner medians show the top corners were reached mostly by nodding (yaw +1.7° and +2.5°) and the bottom ones by turning (+10.9°, −10.3°), so the yaw edges come from the bottom corners. How carefully the head turns sets the range to within a few degrees: **calibration itself varies by ~3°**.
- `python -m tracker.detectors.headpose calibrate` now saves to a `screen_calibrations` table (time, session, method, yaw/pitch range, corner medians), kept forever as a history of where the camera was. config.yaml's `screen:` / `screen_full:` are only the fallback before the first stored calibration; the file no longer changes on every calibration.
- The tracker loads the newest range at start and again when a session starts, so calibrate → start the session works without a restart. The headpose detector's `away` flag gets the same range.
- **Decision (2026-12-10): no calibration every day.** A daily run isn't worth it when the setup hasn't changed (the new range differed by ~3°, the same as calibration's own spread), so the planned calibrate-before-every-session (19b-2) was dropped. The rule is instead: **calibrate for every new camera setup** (new camera or machine, camera or chair moved, new capture settings), and once at the start of each Taguchi sitting.
