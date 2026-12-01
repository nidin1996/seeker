# Seeker: ADHD attention tracker (Phase 2 of AI Learning Lab)

I think I have ADHD. Seeker helps me see my own attention patterns (focus stretches, looking away, phone use, restlessness, hyperfocus, forgetting to drink) so I can understand them and build habits that work for me. It is a self-insight tool, **not a diagnosis**. Its data may be useful to bring to a doctor.

**Standalone:** Seeker runs entirely on a Raspberry Pi 4 with a USB webcam. It doesn't need the Mac or any other device: I view the dashboard from any browser on my home network.

Design principles:
- **Non-judgmental:** use neutral wording in reports and nudges ("45 min since your last sip", not "you forgot to drink"). Never score me as good or bad.
- **Low friction:** it must work without me remembering to start or label things. Sessions start automatically when I sit down.
- **Gentle nudges:** few, short, and easy to snooze. Too many alerts become noise I'll ignore.
- **Hyperfocus counts too:** long stretches with no breaks and no water are a pattern to surface, not a success.
- **Patterns over moments:** a single distracted minute means nothing. Reports show trends across days and times of day.
- **Treat it as health data:** everything stays on the Pi. No cloud services, no third-party analytics, nothing sent outside my home network.

I'm building this to learn, so explain *why* when you choose a model, threshold or library.

## Working style: step by step (important)
- We work through `PHASE2_PROMPTS.md` **one step at a time**.
- Do **only** the current step. Don't build ahead, don't add files that belong to later steps, and don't refactor unrelated code.
- Before writing code, show a short plan (files to change and how we'll test) and wait for my OK.
- After the step, tell me exactly how to run its **Check**, then **stop and wait** for me to confirm it passed.
- Keep each change small enough to read in a few minutes. If a step turns out bigger, split it and ask.

## Git: commit every changed file
- **Always commit after changing files: one commit per file**, so each file's history stays readable and easy to revert.
- Message: `<file>: <what changed>` in the imperative, e.g. `tracker/capture.py: grab one frame into RAM`. Add a body that explains *why* when it isn't obvious.
- Check `git status` first and stage only that file (`git add <file>`), never `git add -A`. Never commit the venv, `.env`, images, model files, generated reports or the SQLite database (see `.gitignore`).
- If a change only makes sense with another file (e.g. a module and its test), say so and commit them together.
- **Don't push**: I push myself (`git push`).
- **Edit CLAUDE.md here on the Pi** (or tell Claude what to change). Pasting in a copy from elsewhere overwrites rules added in between.

## Environment
- Project folder on the Pi: `~/seeker`
- I develop over **VS Code Remote-SSH** from my Mac. Claude Code runs on the Pi inside that VS Code window. The Mac is only my editor; Seeker never depends on it.
- Python virtual environment **`.seeker`** at `~/seeker/.seeker`: activate with `source ~/seeker/.seeker/bin/activate`. If it isn't there, run `which python` / ask me; don't create a new venv.
- Install with `pip` inside that venv only, from `requirements.txt` (exact versions in `requirements.lock`). **The only OpenCV package is `opencv-contrib-python==5.1.0.95`**: the contrib build provides `cv2.face` (Facemark LBF). Never add `opencv-python` or `opencv-python-headless`: they all install into the same `cv2/` folder and break each other.
- **MediaPipe is not used:** it doesn't run on this Pi. Don't suggest or install it.
- Model files live in `models/` (gitignored). `models/README.md` lists each file, its source URL, size and SHA256; `scripts/get_models.sh` downloads them.
- No monitor on the Pi: never call `cv2.imshow` or open GUI windows. Debug views go through the MJPEG stream. VS Code forwards the port, so I open `http://localhost:8000/stream` on the Mac.
- Don't run `sudo` or apt installs without asking me first.

## Image pipeline rules: in memory only, low RAM
The Pi has limited memory and nothing image-like may touch the disk.
- **Never save frames**: no `cv2.imwrite`, no video files, no temp files, no pickling frames or face crops. Frames exist only as numpy arrays in RAM.
- **One frame slot, not a queue:** the capture thread overwrites a single "latest frame" slot. If processing is slow, frames are dropped and never pile up in memory.
- **Small frames:** capture at the resolution chosen in Study 1, then downscale for each model to the smallest size that is still accurate enough. Use grayscale where a model allows it.
- **Reuse buffers:** preallocate arrays and use `dst=` arguments (`cv2.resize(src, size, dst=buf)`) in the hot loop. Don't build new lists of frames.
- **Load each model once** at startup, and only the detectors enabled in `config.yaml`.
- **Run heavy models less often:** each detector has an `every_n_frames` setting in `config.yaml`. Landmarks run only when a face is present; sip detection runs only when a bottle or cup is visible.
- The MJPEG debug stream encodes in memory (`cv2.imencode`) and only while a client is connected.
- **Measure every step:** report process RSS (`psutil`) and `free -m` before and after. RSS must not grow over a 5-minute run (no leaks).
- Budget: processing 5–10 fps, CPU under about 70%, temperature under 75 °C (`vcgencmd measure_temp`).

## Memory caps
Measured baseline (Pi 4, 7.8 GB): about 5.8 GB available at idle, 2 GB swap unused. Importing the base libraries (cv2, numpy, ncnn, fastapi, psutil) costs about 136 MB RSS. Camera + pipeline without detectors: about 66 MB RSS.
- **Tracker process (`tracker.main`): target RSS ≤ 512 MB, hard cap 1 GB.** Leaves ≥ 4.5 GB for the OS, VS Code Remote server and page cache.
- **API process (`uvicorn tracker.api:app`), if run separately: RSS ≤ 256 MB.**
- **Leak rule:** after 60 s warm-up, RSS may grow by at most 20 MB over a 5-minute run. Anything more is a leak to fix, not to cap.
- **No swap:** swap used must stay at 0 during a run (`free -m`). Swapping means we're over budget.
- **Enforce the hard cap** when running as a service: systemd `MemoryHigh=768M` and `MemoryMax=1G`. In code, `--stats` warns when RSS > 512 MB.
- **Analytics buffers count too:** the in-memory `signals` batch (flushed every 5 s) must stay small, a few MB at most.
- Rough per-item costs to budget with: 640x480 BGR frame ≈ 0.9 MB, 320x240 ≈ 0.23 MB. Each model must be measured (RSS before/after load) when it's added and recorded in `models/README.md`.

## Camera detectors (no MediaPipe)
| detector | model / method | outputs (signals) | events |
|---|---|---|---|
| `presence.py` | YuNet (`cv2.FaceDetectorYN`, ~0.3 MB ONNX) | face box, confidence, 5 points (eyes, nose, mouth corners) | `present`, `absent` |
| `headpose.py` | **baseline:** geometry of YuNet's 5 points → yaw, roll, rough pitch. **full:** Facemark LBF 68 points (`cv2.face`, ~54 MB) + `cv2.solvePnP` → yaw, pitch, roll | yaw, pitch, roll, which method | `look_away` |
| `drowsy.py` | eye aspect ratio (EAR) from the LBF eye points (shares the LBF result) | EAR, blinks/min | `drowsy` |
| `objects.py` | YOLO-nano (NCNN) for bottle, cup, cell phone, every Nth frame | class confidences, boxes | `phone` |
| `pose.py` | YOLO-nano-pose (NCNN): 17 keypoints (nose, eyes, ears, shoulders, wrists…) | keypoints, movement energy | `restless` |
| `drinking.py` | bottle/cup box (objects) + wrist-to-nose distance (pose) | wrist–nose distance | `sip` |

Each detector exposes `process(frame, ts, ctx) -> dict`, where `ctx` holds results from detectors that already ran this frame (e.g. the face box). It holds its own model and keeps no global state. The baseline vs full head-pose choice is a `config.yaml` setting decided by Study 2 numbers.

## Architecture
```
~/seeker/
  .seeker/              # venv (don't touch)
  models/               # model files (gitignored) + README.md (source, size, SHA256, RSS cost)
  scripts/get_models.sh # downloads the models
  tracker/              # everything runs on the Pi
    capture.py          # camera thread -> single latest-frame slot, fps limit, camera controls
    pipeline.py         # pulls latest frame, resizes into reused buffers, runs detectors in order
    detectors/          # presence, headpose, drowsy, objects, pose, drinking (see table)
    events.py           # debounce signals into events
    fusion.py           # combine detector events: focus, hyperfocus, breaks
    store.py            # SQLite: events(ts, session_id, source, event, value, confidence)
    sessions.py         # automatic desk sessions from presence (optional manual intent)
    patterns.py         # attention patterns per session/day (see Attention patterns)
    nudges.py           # nudge rules, rate limit, snooze, quiet hours, outputs
    api.py              # FastAPI: /, /stream, /sessions, /summary, /patterns, /nudges, /snooze, /analytics
    web/                # dashboard page (plain HTML + JS), served by api.py
    main.py
  analytics/            # numbers only, see Studies
    README.md           # how to run each tool + links to each study's results
    camera_warmup.py    # camera start-up timing: open, first frame, exposure settled (N rounds)
    signals.py          # per-frame numeric log: confidences, angles, EAR, latency, fps, RSS, temp
    image_quality.py    # in-memory frame stats: brightness, clipping, sharpness, noise
    labels.py           # optional ground truth: hotkey labeller in the terminal
    protocol.py         # scripted test runs: tells me what to do and when = automatic ground truth
    protocols/          # one YAML script per protocol
    metrics.py          # precision/recall/F1, per-second accuracy, latency, false alarms/hour
    tune.py             # replay logged signals with other thresholds (no camera needed)
    report.py           # HTML report + metrics.json per run, appends to history.csv
    studies/
      01_camera_config/ # Study 1: README.md (question, method, results, decision), sweep.py, results.csv
      02_detection/     # Study 2: README.md (question, method, results per detector, decision)
    reports/            # generated reports (gitignored except history.csv)
  config.yaml           # camera settings, detector settings, thresholds, session + nudge settings
  tests/                # pytest with synthetic arrays or fake timestamps, no stored images
    README.md           # every test explained + latest pytest results (update when tests change)
  pytest.ini            # puts the project root on the import path for tests
  requirements.txt      # Pi packages; requirements.lock = exact versions (pip freeze)
```

## Sessions (automatic)
- A session **starts automatically** after I've been `present` for 30 s and **ends** after I've been `absent` for 15 min (both in `config.yaml`). Shorter absences are breaks inside the session.
- Optional: `python -m tracker.sessions intent "<what I want to do>"`, or a field on the dashboard, attaches an intention to the current session. Never required.

## Attention patterns (what Seeker reports to me)
`patterns.py` turns events into these numbers per session, per day and per time of day. Wording stays neutral and descriptive.
| pattern | how it's measured |
|---|---|
| focus stretches | count, median and longest `focus` duration |
| time to refocus | median time from `focus_end` to the next `focus_start` |
| looking away | `look_away` count per hour and median length |
| phone | `phone` count per hour and total minutes |
| restlessness | `restless` minutes per hour |
| breaks | number and length of `break`s; longest stretch without one |
| hyperfocus | number and length of `hyperfocus` episodes |
| water | sips per hour, longest gap without a sip |
| tiredness | `drowsy` count and blinks/min trend |
| time of day | the above per hour of day, to see when focus comes easiest |

The daily summary compares with my own 7-day median, never with a "normal" or ideal value.

## Nudges
- Types (each can be switched off in `config.yaml`): **water** (no sip for 45 min), **hyperfocus break** (`hyperfocus` started), **phone** (phone in view for 10 min in a session, off by default).
- **At most 3 nudges per hour**, at least 15 min apart; one short line, neutral wording, e.g. "45 min since your last sip."
- **Outputs, all on the Pi's own network:**
  - the dashboard at `http://<pi>.local:8000/` shows the nudge and uses browser notifications, on any device where the page is open
  - optional: a sound from a speaker on the Pi (`aplay`), or an LED/buzzer on a GPIO pin. Configured in `config.yaml`, off by default.
- **Snooze** 30 min with one click on the dashboard (via `POST /snooze`), plus **quiet hours** in config.
- Log every nudge and whether I snoozed it, so we can see which nudges help.

## Studies
Two separate studies, each with its own folder in `analytics/studies/` and a `README.md` written like a short lab report: **question, setup, method, results (tables/charts), decision, open issues**. Update the README whenever new results come in. Results are numbers only, never images.

### Study 1: Camera recording config (`01_camera_config/`)
**Question:** which camera settings give the most reliable face detection and landmarks within the Pi's CPU/RAM budget, in my real lighting?
- **Variables:** capture resolution and pixel format (MJPG vs YUYV), capture fps, auto vs manual exposure, exposure time, gain, brightness, white balance, buffer size, the processing resolution fed to each model, and lighting condition (daylight, evening lamp, dim).
- **Image-quality metrics** (in memory, from `image_quality.py`): mean brightness, % clipped pixels (dark/bright), sharpness (variance of the Laplacian on the face region), temporal noise (pixel std over 1 s while I sit still).
- **Detection metrics:** face detection rate while I'm known to be present, mean YuNet confidence, landmark jitter (std of the 5 points while I sit still), head-pose angle jitter.
- **Cost metrics:** achieved fps, frame interval jitter, warm-up time (`camera_warmup.py`), CPU %, RSS, temperature.
- **Method:** `sweep.py` reads candidate configs from `candidates.yaml` (only modes the camera reports via `v4l2-ctl --list-formats-ext`), runs each for a fixed time with a short protocol (sit still facing screen → turn head left/right → lean back), and writes one row per config × lighting to `results.csv`.
- **Decision rule:** drop configs that miss the budget (fps < 5, CPU > 70%, RSS over cap, temp > 75 °C), then rank by face detection rate, then landmark jitter, then CPU. The winner goes into `config.yaml` (`camera:` block) only after my OK. Re-check briefly whenever a heavy model is added.

### Study 2: Detection quality (`02_detection/`)
**Question:** how well does each detector (and the fusion rules) match what really happened, and which thresholds work best?
- **Logged signals (`signals` table, SQLite):** per processed frame: `ts, session_id, detector, value` (e.g. face confidence, yaw, pitch, EAR, wrist–nose distance, movement energy), `latency_ms`, plus health every 10 s: `fps, dropped_frames, rss_mb, cpu_pct, temp_c`. Rows are buffered in memory and written in batches every 5 s. Signals older than 14 days are deleted.
- **Ground truth (`labels` table):**
  - `protocol.py` is the main source: it runs scripted tests, e.g. "sit 60 s → leave 30 s → return → look at lap 10 s → hold phone 20 s → take 3 sips". It announces each action in the terminal (and with `espeak`/`aplay` on the Pi if a speaker is attached) and writes the true timeline itself.
  - `labels.py` is **optional**: a hotkey labeller for real sessions (`a` away/back, `l` look-away start/end, `s` sip, `p` phone, `r` restless). Nothing may depend on me labelling.
- **Metrics (`metrics.py`), per detector:**

| metric | what it tells me |
|---|---|
| precision / recall / F1 (event level, ±3 s tolerance) | does it catch real events and avoid fake ones? |
| per-second accuracy + confusion matrix | how much of the timeline is right? |
| detection latency (median, p95) | how long after the real event it reacts |
| false alarms per hour | how annoying the nudges would be |
| signal stats (mean, spread, % frames with no face) | is the raw signal stable? lighting problems? |
| head pose: baseline vs full method | is the 54 MB LBF model worth its cost? |
| fps, processing ms p50/p95, RSS, temperature | is the Pi keeping up? |

- **Reports (`report.py`):** `python -m analytics.report <session_id>` writes `analytics/reports/<date>_<session>.html` (charts as inline SVG generated in memory, plus a signal timeline with labels and events overlaid) and `metrics.json`. It appends one row to `analytics/reports/history.csv` with git commit, config hash and the main metrics. Also served at `GET /analytics/{session_id}`.
- **Tuning (`tune.py`):** replays the logged signals with a grid of thresholds and shows the F1/latency trade-off, so I can tune without re-recording. Suggests config values but never writes them without my OK.

## Commands
- Activate: `source ~/seeker/.seeker/bin/activate`
- Models: `bash scripts/get_models.sh`
- Tracker: `python -m tracker.main`
- API + dashboard: `uvicorn tracker.api:app --host 0.0.0.0 --port 8000`
- Tests: `pytest -q`
- Memory: `free -m` and the RSS printout from `tracker.main --stats`
- Study 1 sweep: `python -m analytics.studies.01_camera_config.sweep --lighting <daylight|lamp|dim>`
- Report: `python -m analytics.report <session_id>`

## Events (contract for the dashboard and Phase 3)
| source | event | value | meaning |
|---|---|---|---|
| camera | `present` / `absent` | – | face in frame for >= 3 s / gone for >= 10 s |
| camera | `look_away` | duration s | head pose outside the calibrated screen range for >= 5 s |
| camera | `drowsy` | EAR | eye aspect ratio below threshold for >= 2 s |
| camera | `phone` | duration s | phone visible for >= 3 s |
| camera | `restless` | duration s | upper-body movement energy above threshold for >= 30 s |
| camera | `sip` | – | one drinking motion (cooldown 20 s) |
| session | `session_start` / `session_end` | duration s | automatic, see Sessions |
| session | `break_start` / `break_end` | duration s | absent >= 3 min (config) inside a session |
| fusion | `focus_start` / `focus_end` | duration s | present AND looking at screen AND no phone, for >= 60 s |
| fusion | `hyperfocus` | duration s | present for > 90 min (config) with no break and no sip |
| nudge | `nudge` / `nudge_snoozed` | nudge type | a nudge was shown / I snoozed it |

Don't rename or remove events without updating this table.

## Definition of done (Phase 2)
- **Study 1:** README has results for all three lighting conditions and the chosen camera config is in `config.yaml`.
- **Study 2:** on scripted protocol runs plus one normal 1-hour session, the report shows presence F1 >= 0.95, look-away F1 >= 0.85, phone F1 >= 0.85, drowsy precision >= 0.9, sip recall >= 0.9 with <= 2 false sips/hour, restless F1 >= 0.75. README records the decision on baseline vs full head pose.
- With all detectors on: RSS flat and within the cap, no swap, fps >= 5.
- Sessions start and end without any command from me, nudges stay within the rate limit, and the daily patterns summary works on the dashboard.
- No image is ever written to disk.