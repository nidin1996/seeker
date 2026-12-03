# Seeker: ADHD attention tracker (Phase 2 of AI Learning Lab)

I think I have ADHD. Seeker helps me see my own attention patterns (time at the desk, looking away, focus stretches, blink rate, tiredness, hyperfocus, breaks) so I can understand them and build habits that work for me. It is a self-insight tool, **not a diagnosis**. Its data may be useful to bring to a doctor.

**Standalone and general:** Seeker runs on any machine with a webcam. My main setup is a Raspberry Pi 4 with a USB webcam, but camera settings are never hard-coded: each machine + camera gets its own measured **pipeline profile** (see Pipeline profiles). The dashboard is viewed from any browser on my home network.

## Status and roadmap
| Part | Steps | Goal | Status |
|---|---|---|---|
| A. Foundations | 0–7 | in-memory capture pipeline, debug stream, YuNet presence, debounced events, SQLite store, manual sessions, `main.py` wiring | **done** |
| B. Detectors | 8–16 | head pose, blink rate, drowsiness, each scored against ground truth | next |
| C. Pipeline study | 17–21 | find the best width / height / fps for any webcam + machine; auto-profile | |
| D. Daily use | 22–25 | focus/hyperfocus, patterns, dashboard, nudges, run on boot | |

Steps are in `PHASE2_PROMPTS.md`.

## Design principles
- **Non-judgmental:** neutral wording in reports and nudges ("blink rate 8/min, your usual is 15/min"), never good/bad scores.
- **Low friction:** works without me starting, labelling or calibrating by hand every day.
- **Gentle nudges:** few, short, easy to snooze.
- **Hyperfocus counts too:** long stretches without breaks are a pattern to surface, not a success.
- **Patterns over moments:** trends across days and times of day, compared with my own baseline.
- **Health data:** everything stays on the device. No cloud, no third-party analytics, nothing leaves my home network.

I'm building this to learn, so explain *why* when you choose a model, threshold or library.

## Working style: step by step (important)
- Work through `PHASE2_PROMPTS.md` **one step at a time**. Do **only** the current step: no building ahead, no files from later steps, no unrelated refactors.
- Before writing code, show a short plan (files to change, how we'll test) and wait for my OK.
- After the step, tell me exactly how to run its **Check**, then **stop and wait** for me to confirm.
- Keep each change small enough to read in a few minutes. If a step turns out bigger, split it and ask.
- When a step finishes, update the Status table above if a Part is complete.

## Git: commit every changed file
- **One commit per changed file**, message `<file>: <what changed>` in the imperative; add a body explaining *why* when it isn't obvious.
- Check `git status` first and stage only that file (`git add <file>`), never `git add -A`. Never commit the venv, `.env`, images, model files, generated reports, profiles' raw results or the SQLite database. Exception: hand-made artwork such as the cover `seeker.svg` (vector, no camera content).
- If a change only makes sense with another file (e.g. module + its test), say so and commit them together.
- **Don't push**: I push myself.
- **Edit CLAUDE.md here on the Pi** (or tell Claude what to change). Pasting in a copy from elsewhere overwrites rules added in between.

## Environment
- Project folder: `~/seeker`. I develop over **VS Code Remote-SSH** from my Mac; Claude Code runs on the Pi inside that window.
- Venv **`.seeker`** at `~/seeker/.seeker`: `source ~/seeker/.seeker/bin/activate`. If missing, run `which python` / ask me; don't create a new venv.
- Install with `pip` inside the venv only, from `requirements.txt` (exact versions in `requirements.lock`). **The only OpenCV package is `opencv-contrib-python==5.1.0.95`** (contrib provides `cv2.face` for Facemark LBF). Never add `opencv-python` or `opencv-python-headless`: they share the `cv2/` folder and break each other.
- **The `mediapipe` package is not used** (it crashes on this Pi: no AES instructions). Don't suggest or install it. Exception, decided 2026-12-01: the Face Mesh **model file** (`face_landmark.tflite`, Apache-2.0) is run by OpenCV's `cv2.dnn` for the eyes; that needs no `mediapipe` package.
- Models live in `models/` (gitignored); `models/README.md` lists file, source URL, size, SHA256 and measured RSS cost; `bash scripts/get_models.sh` (= `python -m models.download`) downloads them, pinned and checked.
- No monitor on the Pi: never `cv2.imshow` or GUI windows. Debug views go through the MJPEG stream (`http://localhost:8000/stream` via VS Code port forwarding).
- **Cross-platform code (planned for Part C; today the camera code is `tracker/capture.py`):** camera access goes through `tracker/camera/` only. Linux uses V4L2 (`cv2.CAP_V4L2`, `v4l2-ctl`), macOS uses AVFoundation (`cv2.CAP_AVFOUNDATION`). No Pi-only calls outside `tracker/platform.py` (e.g. `vcgencmd` for temperature, with a fallback when it doesn't exist).
- Don't run `sudo` or apt installs without asking me first.

## Image pipeline rules: in memory only
- **Never save frames**: no `cv2.imwrite`, video files, temp files, or pickled frames/face/eye crops. Frames exist only as numpy arrays in RAM.
- **One frame slot, not a queue:** the capture thread overwrites a single latest-frame slot; slow processing drops frames instead of piling them up.
- **Capture size ≠ processing size:** capture at the profile's width/height/fps, then resize into preallocated buffers for each model (`cv2.resize(src, size, dst=buf)`). Use grayscale where a model allows it.
- **Two rates:**
  - **fast path:** eye region only, for blinks. It runs at the profile's `eye_fps`, because blinks last 100–400 ms and are missed at low fps.
  - **slow path:** YuNet, landmarks and head pose. Runs at `face_fps`.
  - Both come from the pipeline profile.
- **Load each model once**, only for detectors enabled in config.
- MJPEG debug stream encodes in memory (`cv2.imencode`) and only while a client is connected.
- **Measure every step:** RSS (`psutil`) and `free -m` before/after; RSS must not grow over a 5-minute run.

## Memory caps (measured on the Pi 4, 7.8 GB)
Baseline: about 5.8 GB available at idle, 2 GB swap unused; base imports about 90 MB RSS (cv2, numpy, ncnn, fastapi, uvicorn, yaml, psutil); camera + pipeline without detectors about 66 MB RSS.
- **Tracker process: target RSS ≤ 512 MB, hard cap 1 GB.** API process if separate: ≤ 256 MB.
- **Leak rule:** after 60 s warm-up, RSS may grow by at most 20 MB over 5 minutes.
- **No swap** during a run. systemd: `MemoryHigh=768M`, `MemoryMax=1G`. `--stats` warns above 512 MB.
- Each model's RSS cost is measured when added and recorded in `models/README.md`.
- Other machines: caps are recorded in their pipeline profile by the Part C study.

## Detectors
| detector | method | signals logged | events | status |
|---|---|---|---|---|
| `presence.py` | YuNet (`cv2.FaceDetectorYN`): box, confidence, 5 points | confidence, face height px | `present`, `absent` | done |
| `headpose.py` | **baseline (done; look_away F1 1.0, yaw jitter 1.73° after One-Euro tuning, 20 µs/frame):** geometry of YuNet's 5 points → yaw, roll, rough pitch (exact per axis; yaw off by up to ~8° when also nodding). **full (built):** Facemark LBF 68 points on the 640x480 gray frame every `landmarks_every_n` face frames + `cv2.solvePnP` (6-point generic 3D face) → yaw, pitch, roll; exact for combined turns on synthetic faces; +74 MB RSS, +6.7% CPU. `method: baseline | full | both`. Smoothed with a One-Euro filter. **Chosen: baseline** (session 6: look_away F1 1.00 vs 0.67, yaw jitter 1.74° vs 8.89°; full's yaw is unstable and flips sign, see analytics/README.md). | yaw, pitch, roll, method | `look_away` | |
| `eyes.py` | **built:** Face Mesh (`face_landmark.tflite`, 468 points, run by `cv2.dnn`) on a 192x192 crop 1.5× the face path's latest YuNet box, on every eye-path frame (`EyePath` thread at `eye_fps` 15). EAR per eye from mesh points 33/160/158/133/153/144 and 362/385/387/263/373/380. Facemark LBF was tried first and rejected: it can't see closed eyes (AUC 0.55 vs 0.95 for Face Mesh, see analytics/README.md). Open-eye baseline = median EAR over the first 120 s of on-screen face time, after start and after each session start. Cost: 27 ms per eye frame, +52% of one core, tracker RSS ~130 MB. **Measure chosen (step 2c): EAR.** The crop is level (rotated by YuNet's eye line), which raised blink AUC 0.65 → 0.75; `lid_gap` (middle lid points / eye width) scored the same and stays logged; `eye_dark` (pixels) had no signal and was removed. | `ear_*`, `lid_gap_*`, `lower_lid_*`, `ear_baseline` | – | |
| `blink.py` | **built (2c), fps not tuned:** One-Euro-smoothed EAR; reference = rolling 3 s median of the open level outside dips (session baseline only as fallback); a blink = a dip below `reference × k` that recovers above `reference × (k + 0.05)` within 100–500 ms. **k is learned** from my own blinks: depths of EAR troughs over the last 3 min split into open-eye wobble and blinks by Otsu's method (k kept in 0.6–0.92; fixed k 0.8 until ≥ 20 troughs and a clear split). Blink rate is checked on ordinary sessions (`python -m analytics.tune rate`), not on a cued protocol (cueing makes blinking unnatural). eye_fps is tuned in Part C. | `blink_ms` | `blink` | |
| `drowsy.py` | **built (3a), not tuned:** PERCLOS (% of face time eyes ≥ 80% closed over 60 s; "closed" = EAR < open × (1 − 0.8 × my learned blink depth), since Face Mesh never draws a fully shut eye) + long closures (> 500 ms logged; > 1 s fires `drowsy` while still closed). `lower_lid_*` (eyes.py) is logged to tell a closure from a glance at the keyboard (3b). PERCLOS threshold 0.15 (Wierwille 1994), re-arm 0.03 below, 10 s cooldown; head-off-screen frames skipped. Replay of a 36-min work session gave 17 closure events (deep 2–3 s dips, possibly looking down at the keyboard): tuned on the drowsy protocol (3b). | PERCLOS, closure ms | `drowsy` | |

Each detector exposes `process(frame, ts, ctx) -> dict` (`ctx` = results from detectors that ran earlier this frame), holds its own model and keeps no global state. Blink rate (blinks/min) is derived from `blink` events, not stored separately.

## Pipeline profiles (general webcam support)
A **profile** = the measured best settings for one machine + one camera, stored in `profiles/<host>__<camera_id>.yaml`:
```yaml
camera: {id: "046d:0825", backend: v4l2, width: 640, height: 480, fps: 30, fourcc: MJPG, exposure: auto}
processing: {face_size: [320, 240], face_fps: 8, eye_fps: 20, landmarks_every_n: 2}
measured: {cpu_pct: 55, rss_mb: 310, face_px_at_60cm: 118, blink_recall: 0.93, date: 2026-12-10}
```
- `camera_id` = USB vendor:product on Linux, or the device name on macOS (`tracker/camera/discover.py`).
- On start, `main.py` loads the profile that matches host + camera. If none exists, it runs **auto-calibration** (a short version of the Part C study, about 2 minutes) and saves one. It never silently falls back to hard-coded values.
- Key idea from the study: **what matters is the face size in pixels and the fps, not the resolution itself.** Landmarks need roughly ≥ 100 px face height; blinks need roughly ≥ 15 fps on the eye path. The study measures the real limits.

## Evaluation (ground truth + metrics)
Every detector and every pipeline profile is scored. Numbers only, never images.
- **Signals** (`signals` table): per processed frame **with a face present** (no face = no rows) `ts, session_id, detector, name, value, latency_ms`; health every 10 s `fps_face, fps_eye, dropped, rss_mb, cpu_pct, temp_c`. Buffered in memory, batch-written every 5 s, deleted after 14 days.
- **Ground truth** (`labels(run_id, session_id, source, label, ts_start, ts_end)` + `protocol_runs(protocol, session_id, started, ended, status, grace_s)`): `analytics/protocol.py` runs scripted protocols from `analytics/protocols/*.yaml` (`presence.yaml`, `look_away.yaml`). Label `still` = on screen, holding still: used for head-pose jitter. Each run starts and stops its own session, refuses if one is open or the tracker isn't running, and labels the true physical state (metrics apply the event rules). `ts_end` NULL = instant label. It announces actions in the terminal (and with a beep or `espeak` if a speaker exists) and writes the true timeline. Examples:
  - **blink protocol:** blink once at each beep, 30 beeps at random 2–5 s intervals
  - **look-away protocol:** look at the screen, then left, lap and right for 10 s each
  - **drowsy protocol:** eyes closed 2 s, 3 s and 4 s (three each; 1 s was dropped: too close to the 1 s drowsy line once reaction time is cut off) and three 3 s looks at the keyboard (eyes open, a negative control), in random order on beeps; slow heavy blinks for 30 s; normal blinking 60 s
  - `analytics/labels.py` is an optional hotkey labeller for real sessions. Nothing may depend on it.
- **Metrics** (`analytics/metrics.py`): event precision / recall / F1 (±0.3 s tolerance for blinks, ±3 s for others), latency median/p95, false alarms per hour, blink-rate error (counted vs true per minute), head-pose jitter (deg std while still), and cost (fps, CPU, RSS, temperature).
- **Reports** (`analytics/report.py`): HTML with in-memory SVG charts → `analytics/reports/` (gitignored); one row per run appended to `analytics/reports/history.csv` with git commit, profile and config hash.
- **Tuning** (`analytics/tune.py`): replays logged signals with other thresholds. It suggests config values and never writes them without my OK.

## Pipeline study (Part C)
Lab-report README in `analytics/studies/pipeline/README.md`: question, setup, method, results, decision, open issues.
- **Question:** which capture width/height/fps and processing sizes/rates give reliable presence, head pose and blinks within the machine's budget, for any webcam?
- **Variables:**
  - capture: width × height, fps, fourcc (MJPG/YUYV), auto vs manual exposure
  - processing: face input size, `face_fps`, `eye_fps`, `landmarks_every_n`
  - conditions: lighting (daylight / lamp / dim), distance (50 / 70 / 90 cm), glasses on/off
- **Metrics:**
  - face px height, face detection rate
  - landmark and head-pose jitter
  - blink recall/precision and blink-rate error (blink protocol)
  - achieved fps for each path, end-to-end latency
  - CPU, RSS, temperature, warm-up time
- **Decision rule:**
  1. Drop configs that break the budget: CPU > 70%, RSS over cap, temperature > 75 °C, or swap.
  2. Require detection rate ≥ 0.98 and blink recall ≥ 0.9.
  3. Choose the cheapest remaining config (lowest CPU).
  4. Then write a **general rule** (face px and fps thresholds) that auto-calibration uses on new machines.

## Sessions (manual, done in Part A)
- **Manual only:** a session starts with `python -m tracker.sessions start <topic>` and ends only with `python -m tracker.sessions stop`. No automatic start or end, no break events, no intent command.
- `start` / `stop` write `session_start` / `session_end` events (source `session`) in the same transaction as the session row. At most one open session (enforced by the database).
- The CLI works with or without the tracker running; the tracker re-reads the open session every 2 s.
- **Start snapshot:** when the tracker notices a new session, it writes the camera's current confirmed state (`present`/`absent`) as the session's first camera event, timed at the session start. If the camera hasn't confirmed a state yet, the first real event follows when it does.
- Events outside a session are stored with `session_id` NULL.
- Session data is private: SQLite `data/seeker.db` (gitignored); the API listens on `127.0.0.1` for now (Pi + VS Code/SSH tunnel). Home-network access for the dashboard is decided in Part D.

## Attention patterns (Part D)
Per session, per day and per hour of day, compared with my own 7-day median, never with a "normal" value:
- focus stretches: count, median, longest
- time to refocus after `focus_end`
- `look_away` count per hour and median length
- blink rate per hour, and its change over a session (a falling rate often means screen strain or tiredness)
- `drowsy` episodes and PERCLOS trend
- breaks (absences ≥ 3 min, derived from `absent` events), and the longest stretch without one
- `hyperfocus` episodes

## Nudges (Part D)
- Types (each can be switched off in config):
  - **eye rest:** blink rate stays below 50% of my session baseline for 10 min → "Blink rate is low; look 20 s at something far away."
  - **break:** `hyperfocus` started
  - **drowsy:** repeated `drowsy` events within 10 min
  - **water:** time-based (45 min since the last logged drink); a one-tap "I drank" button on the dashboard logs it
- **At most 3 per hour**, at least 15 min apart; neutral one-liners; 30-min snooze; quiet hours.
- **Outputs:** the dashboard at `http://<host>.local:8000/` with browser notifications; optional speaker/GPIO, off by default.
- Log every nudge and snooze, so we can see which nudges help.

## Architecture
```
~/seeker/
  .seeker/                 # venv (don't touch)
  models/                  # model files (gitignored) + README.md
  profiles/                # pipeline profiles per host + camera (yaml, committed)   [planned, Part C]
  scripts/get_models.sh    # downloads models (python -m models.download)
  tracker/
    camera/
      discover.py          # list cameras + supported modes, camera_id (V4L2 / AVFoundation)
      capture.py           # capture thread, single latest-frame slot, applies profile camera settings
    platform.py            # host name, CPU/temp readers with fallbacks   [planned, Part C]
    profile.py             # load/save profile, auto-calibration entry point
    pipeline.py            # two-rate loop (face path + eye path), reused buffers
    detectors/             # presence (done), headpose, eyes, blink, drowsy
    filters.py             # One-Euro filter for angles and EAR
    events.py              # debounce signals into events (done)
    fusion.py              # focus, hyperfocus (Part D)
    store.py, sessions.py  # SQLite + manual sessions (done)
    patterns.py, nudges.py # Part D
    api.py                 # /stream, /sessions, /analytics, later /, /patterns, /nudges, /snooze, /drink
    web/                   # dashboard (Part D)
    main.py
  analytics/
    signals.py, protocol.py, protocols/, labels.py, metrics.py, report.py, tune.py
    camera_warmup.py, image_quality.py
    studies/pipeline/      # README.md (lab report), sweep.py, candidates.yaml, results.csv
    reports/               # generated (gitignored except history.csv)
  config.yaml              # detector thresholds, session + nudge settings (camera settings live in profiles/)
  tests/  (+ README.md)    # pytest with synthetic arrays / fake timestamps, no stored images
  pytest.ini, requirements.txt, requirements.lock
```

## Commands
- Activate: `source ~/seeker/.seeker/bin/activate`
- Models: `bash scripts/get_models.sh`
- Tracker: `python -m tracker.main` (`--stats` for fps/RSS/CPU)
- API (same process as the tracker): `python -m tracker.main`, or `uvicorn tracker.api:app --host 127.0.0.1 --port 8000`
- Sessions: `python -m tracker.sessions start <topic>` / `python -m tracker.sessions stop`
- Tests: `pytest -q`
- Protocol: `python -m analytics.protocol <name>` → report: `python -m analytics.report <session_id>`
- Pipeline sweep: `python -m analytics.studies.pipeline.sweep --lighting <daylight|lamp|dim> --distance <cm>`
- Auto-calibrate a new camera/machine: `python -m tracker.profile calibrate`
- Head-pose screen range (tracker must be running, you in view): `python -m tracker.detectors.headpose calibrate` → `detectors.headpose.screen` (baseline) and/or `screen_full` (full) in config.yaml, **one range per method** (they have different zero points: looking at the screen, baseline pitch ≈ +12°, full ≈ −4°). With `method: both` one calibration fills both from the same head movements. Restart the tracker afterwards. **Recalibrate whenever the webcam or chair position changes:** the range is relative to the camera, and this webcam sits off-centre (range yaw −21…+7°).

## Events (contract for the dashboard and Phase 3)
| source | event | value | meaning |
|---|---|---|---|
| camera | `present` / `absent` | – | face in frame ≥ 3 s / gone ≥ 10 s (done) |
| camera | `look_away` | duration s | smoothed head pose outside the calibrated screen range ≥ 5 s; written when confirmed (ts = when I turned away), duration filled in once I'm back ≥ 1 s or the face is gone; off until calibrated |
| camera | `blink` | duration ms | one blink |
| camera | `drowsy` | PERCLOS | PERCLOS above threshold over 60 s, or a closure > 1 s |
| session | `session_start` / `session_end` | – / duration s | `tracker.sessions start` / `stop` (done) |
| fusion | `focus_start` / `focus_end` | duration s | present AND looking at screen AND not drowsy, ≥ 60 s |
| fusion | `hyperfocus` | duration s | present > 90 min (config) with no absence ≥ 3 min |
| user | `drink` | – | tapped "I drank" on the dashboard |
| nudge | `nudge` / `nudge_snoozed` | type | nudge shown / snoozed |

Don't rename or remove events without updating this table.

## Definition of done (Phase 2)
- **Detectors:** look-away F1 ≥ 0.85, blink recall ≥ 0.9 and precision ≥ 0.9, blink-rate error ≤ 2/min, drowsy precision ≥ 0.9, head-pose jitter ≤ 2° while still.
- **Pipeline study:** README has results across lighting, distance and glasses. The Pi profile is saved. Auto-calibration produces a working profile on a second camera or machine (e.g. the Mac's built-in camera).
- **System:** all detectors on → RSS flat and within the cap, no swap, temperature ≤ 75 °C.
- **Daily use:** sessions, patterns, nudges (rate limit respected) and dashboard work for a week without me touching the terminal.
- No image is ever written to disk.
