# Seeker: study habit tracker (Phase 2 of AI Learning Lab)

Seeker logs **attention** and **water-drinking** during my study sessions using two sources:
1. **Camera layer (Raspberry Pi 4):** a USB webcam watches my desk.
2. **Screen layer (Mac):** a screen grabber on my Mac works out what I'm looking at and sends only the *results* (small JSON, never images) to the Pi.

The Pi combines both into events. For example, focused = eyes on the screen AND the screen shows study material.

I'm building this to learn, so explain *why* when you choose a model, threshold or library.

## Working style: step by step (important)
- We work through `PHASE2_PROMPTS.md` **one step at a time**.
- Do **only** the current step. Don't build ahead, don't add files that belong to later steps, and don't refactor unrelated code.
- Before writing code, show a short plan (files to change and how we'll test) and wait for my OK.
- After the step, tell me exactly how to run its **Check**, then **stop and wait** for me to confirm it passed.
- Keep each change small enough to read in a few minutes. If a step turns out bigger, split it and ask.

## Git: commit every changed file
- **Always commit after changing files: one commit per file**, so each file's history stays readable and easy to revert.
- Message: short imperative summary naming the file and what changed, e.g. `tracker/capture.py: grab one frame into RAM`. Add a body that explains *why* when it isn't obvious.
- Check `git status` first and stage only that file (`git add <file>`), never `git add -A`. Never commit the venv, `.env`, images or generated reports (see `.gitignore`).
- If a change only makes sense with another file (e.g. a new module and its test), say so and commit them together.
- **Don't push**: I push myself (`git push`).

## Environment
- Project folder on the Pi: `~/seeker`
- I develop over **VS Code Remote-SSH** from my Mac. Claude Code runs on the Pi inside that VS Code window.
- Python virtual environment **`.seeker`** at `~/seeker/.seeker`: activate with `source ~/seeker/.seeker/bin/activate`. If it isn't there, run `which python` / ask me; don't create a new venv.
- Install with `pip` inside that venv only, from `requirements.txt` (exact versions in `requirements.lock`). **The only OpenCV package is `opencv-contrib-python==5.1.0.95`** (MediaPipe needs it). Never add `opencv-python` or `opencv-python-headless`: they all install into the same `cv2/` folder and break each other.
- No monitor on the Pi: never call `cv2.imshow` or open GUI windows. Debug views go through the MJPEG stream. VS Code forwards the port, so I open `http://localhost:8000/stream` on the Mac.
- Don't run `sudo` or apt installs without asking me first.

## Image pipeline rules: in memory only, low RAM
The Pi has limited memory and nothing image-like may touch the disk.
- **Never save frames**: no `cv2.imwrite`, no video files, no temp files, no pickling frames. Frames exist only as numpy arrays in RAM.
- **One frame slot, not a queue:** the capture thread overwrites a single "latest frame" slot. If processing is slow, frames are dropped and never pile up in memory.
- **Small frames:** capture 640x480, then downscale to 320x240 (or smaller) before models when it's accurate enough. Use grayscale where a model allows it.
- **Reuse buffers:** preallocate arrays and use `dst=` arguments (`cv2.resize(src, size, dst=buf)`) in the hot loop. Don't build new lists of frames.
- **Load each model once** at startup, and only the detectors enabled in `config.yaml`.
- The MJPEG debug stream encodes in memory (`cv2.imencode`) and only while a client is connected.
- **Measure every step:** report process RSS (`psutil`) and `free -m` before and after. RSS must not grow over a 5-minute run (no leaks).
- Budget: processing 5–10 fps, CPU under about 70%, temperature under 75 °C (`vcgencmd measure_temp`).

## Memory caps
Measured baseline (Pi 4, 7.8 GB): about 5.8 GB available at idle, 2 GB swap unused. Importing all libraries (cv2, numpy, mediapipe, ncnn, fastapi, psutil) costs about 136 MB RSS.
- **Tracker process (`tracker.main`): target RSS ≤ 512 MB, hard cap 1 GB.** Leaves ≥ 4.5 GB for the OS, VS Code Remote server and page cache.
- **API process (`uvicorn tracker.api:app`), if run separately: RSS ≤ 256 MB.**
- **Leak rule:** after 60 s warm-up, RSS may grow by at most 20 MB over a 5-minute run. Anything more is a leak to fix, not to cap.
- **No swap:** swap used must stay at 0 during a run (`free -m`). Swapping means we're over budget.
- **Enforce the hard cap** when running as a service: systemd `MemoryHigh=768M` and `MemoryMax=1G`. In code, `--stats` warns when RSS > 512 MB.
- **Analytics buffers count too:** the in-memory `signals` batch (flushed every 5 s) must stay small, a few MB at most.
- Rough per-item costs to budget with: 640x480 BGR frame ≈ 0.9 MB, 320x240 ≈ 0.23 MB; each model must be measured (RSS before/after load) when it's added.

## Architecture
```
~/seeker/
  .seeker/              # venv (don't touch)
  tracker/              # runs on the Pi
    capture.py          # camera thread -> single latest-frame slot, fps limit
    pipeline.py         # pulls latest frame, resizes into reused buffers, runs detectors
    detectors/
      presence.py       # face at desk (MediaPipe Face Detection)
      gaze.py           # head pose -> looking at screen (Face Mesh + solvePnP)
      drowsy.py         # eye aspect ratio (shares Face Mesh with gaze)
      objects.py        # one YOLO-nano pass for bottle/cup/phone (NCNN), every Nth frame
      drinking.py       # bottle/cup near mouth + hand-to-mouth (objects + MediaPipe Hands)
    events.py           # debounce signals into events
    fusion.py           # combine camera events + screen events
    store.py            # SQLite: events(ts, session_id, source, event, value, confidence)
    sessions.py         # start/stop study sessions
    api.py              # FastAPI: /stream, /screen (POST), /sessions, /summary
    main.py
  analytics/            # how well does detection work? (numbers only, see Analytics section)
    README.md           # how to run each analytics tool + latest measured results
    camera_warmup.py    # camera start-up timing: open, first frame, exposure settled (N rounds)
    signals.py          # per-frame numeric log: confidences, angles, EAR, latency, fps, RSS, temp
    labels.py           # ground truth: hotkey labeller in the terminal
    protocol.py         # scripted test runs: tells me what to do and when = automatic ground truth
    metrics.py          # precision/recall/F1, per-second accuracy, latency, false alarms/hour
    tune.py             # replay logged signals with other thresholds (no camera needed)
    report.py           # HTML report + metrics.json per run, appends to history.csv
    reports/            # generated reports (gitignored except history.csv)
  mac_agent/            # runs on the MAC, not the Pi (Claude writes it, I run it on the Mac)
    agent.py            # screen grabber -> in-memory analysis -> POST JSON to the Pi
    config.yaml
  config.yaml           # Pi thresholds, fps, enabled detectors
  tests/                # pytest with synthetic arrays or fake timestamps, no stored images
    README.md           # every test explained + latest pytest results (update when tests change)
```
Each detector exposes `process(frame, ts) -> dict`, holds its model, and keeps no global state.

## Analytics: measuring detection quality
Every detector must be measurable. Analytics stores **numbers only**: no frames, crops or thumbnails, and reports contain no camera images.

**What gets logged (`signals` table, SQLite):** per processed frame: `ts, session_id, detector, value` (e.g. face confidence, yaw, pitch, EAR, box distance to mouth), `latency_ms`, plus health every 10 s: `fps, dropped_frames, rss_mb, cpu_pct, temp_c`. Rows are buffered in memory and written in batches every 5 s. Signals older than 14 days are deleted.

**Ground truth (`labels` table):**
- `protocol.py` runs scripted tests, e.g. "sit 60 s → leave for 30 s → return → look at lap 10 s → take 3 sips". It announces each action in the terminal (and with `say` on the Mac if available) and writes the true timeline itself.
- `labels.py` is a hotkey labeller for real sessions: `a` away/back, `l` look-away start/end, `s` sip, `p` phone, `d` distraction on screen.

**Metrics (`metrics.py`), per detector:**
| metric | what it tells me |
|---|---|
| precision / recall / F1 (event level, ±3 s tolerance) | does it catch real events and avoid fake ones? |
| per-second accuracy + confusion matrix | how much of the timeline is right? |
| detection latency (median, p95) | how long after the real event it reacts |
| false alarms per hour | how annoying the nudges would be |
| signal stats (mean, spread, % frames with no face) | is the raw signal stable? lighting problems? |
| fps, processing ms p50/p95, RSS, temperature | is the Pi keeping up? |
| screen layer: accuracy of `category` vs my labels | is the Mac classifier right? |

**Reports (`report.py`):** `python -m analytics.report <session_id>` writes `analytics/reports/<date>_<session>.html` (charts as inline SVG generated in memory, plus a signal timeline with labels and events overlaid) and `metrics.json`. It appends one row to `analytics/reports/history.csv` with git commit, config hash and the main metrics, so I can see whether a change made things better or worse.

**Tuning (`tune.py`):** replays the logged signals with a grid of thresholds and shows the F1/latency trade-off, so I can tune without re-recording. Suggests config values but never writes them without my OK.

Also served at `GET /analytics/{session_id}` on the Pi.

## Screen layer contract (Mac -> Pi)
The Mac grabs the screen into memory, analyses it there and discards the pixels. It sends this to `POST http://<pi-host>:8000/screen` every 5 s:
```json
{"ts": 1764512345.2, "app": "Safari", "title": "Backpropagation - Wikipedia",
 "category": "study", "confidence": 0.8}
```
`category` is one of `study | distraction | neutral | unknown`. No pixels, no OCR dumps, at most 200 characters of title.

## Commands
- Activate: `source ~/seeker/.seeker/bin/activate`
- Tracker: `python -m tracker.main`
- API: `uvicorn tracker.api:app --host 0.0.0.0 --port 8000`
- Tests: `pytest -q`
- Memory: `free -m` and the RSS printout from `tracker.main --stats`

## Events (contract for the dashboard and Phase 3)
| source | event | value | meaning |
|---|---|---|---|
| camera | `present` / `absent` | – | face in frame for >= 3 s / gone for >= 10 s |
| camera | `look_away` | duration s | head pose outside screen range for >= 5 s |
| camera | `drowsy` | EAR | eye aspect ratio below threshold for >= 2 s |
| camera | `phone` | duration s | phone visible for >= 3 s |
| camera | `sip` | – | one drinking motion (cooldown 20 s) |
| screen | `screen` | category | category changed on the Mac |
| fusion | `focus_start` / `focus_end` | duration s | looking at screen AND screen = study |

Don't rename or remove events without updating this table.

## Definition of done (Phase 2)
On a 1-hour labelled session, the analytics report shows: presence F1 >= 0.95, look-away F1 >= 0.85, sip recall >= 0.9 with <= 2 false sips/hour, screen category accuracy >= 0.85, RSS flat and fps >= 5. No image is ever written to disk on either machine.