# Seeker: ADHD attention tracker (Phase 2 of AI Learning Lab)

I think I have ADHD. Seeker helps me see my own attention patterns (focus stretches, distraction, task-switching, hyperfocus, forgetting to drink) so I can understand them and build habits that work for me. It is a self-insight tool, **not a diagnosis**. Its data may be useful to bring to a doctor.

Design principles that follow from this:
- **Non-judgmental:** use neutral wording in reports and nudges ("you switched 14 times in 5 min", not "you were distracted"). Never score me as good or bad.
- **Low friction:** it must work without me remembering to start or label things. Sessions can start automatically when I sit down.
- **Gentle nudges:** few, short, and easy to snooze. Too many alerts become noise I'll ignore.
- **Hyperfocus counts too:** long stretches with no breaks and no water are a pattern to surface, not a success.

Seeker logs **attention** and **water-drinking** during my work and study sessions using two sources:
1. **Camera layer (Raspberry Pi 4):** a USB webcam watches my desk.
2. **Activity layer (Mac):** a small agent on my Mac reads which apps are open, which one is in front, how many browser tabs are open, and how often I switch apps and tabs. It sends only these numbers and names (small JSON) to the Pi. **No screenshots or screen pixels are used anywhere.**

The Pi combines both into events. For example, focused = eyes on the screen AND the front app/tab is study material AND I'm not switching constantly.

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
- Check `git status` first and stage only that file (`git add <file>`), never `git add -A`. Never commit the venv, `.env`, images or generated reports (see `.gitignore`).
- If a change only makes sense with another file (e.g. a module and its test), say so and commit them together.
- **Don't push**: I push myself (`git push`).
- **Edit CLAUDE.md here on the Pi** (or tell Claude what to change). Pasting in a copy from elsewhere overwrites rules added in between.

## Environment
- Project folder on the Pi: `~/seeker`
- I develop over **VS Code Remote-SSH** from my Mac. Claude Code runs on the Pi inside that VS Code window.
- Python virtual environment **`.seeker`** at `~/seeker/.seeker`: activate with `source ~/seeker/.seeker/bin/activate`. If it isn't there, run `which python` / ask me; don't create a new venv.
- Install with `pip` inside that venv only, from `requirements.txt` (exact versions in `requirements.lock`). **The only OpenCV package is `opencv-contrib-python==5.1.0.95`** (contrib adds `cv2.face` Facemark, a candidate for gaze/drowsy). Never add `opencv-python` or `opencv-python-headless`: they all install into the same `cv2/` folder and break each other.
- No monitor on the Pi: never call `cv2.imshow` or open GUI windows. Debug views go through the MJPEG stream. VS Code forwards the port, so I open `http://localhost:8000/stream` on the Mac.
- Don't run `sudo` or apt installs without asking me first.
- **MediaPipe does not run on this Pi 4.** Every mediapipe wheel for Python 3.13 on ARM (1.0.0–1.2.3) is built with AES CPU instructions; the Pi 4's Cortex-A72 has none, so it crashes with `compiled with aes enabled`. `import mediapipe` works, but creating any detector crashes. Use OpenCV models (`cv2.FaceDetectorYN`, `cv2.face` Facemark) or NCNN instead, and ask me before choosing a replacement for a MediaPipe model.
- **Model files are not committed.** `python -m models.download` fetches them into `models/` (pinned URL + SHA-256). Every detector raises a clear error pointing to that command if its model is missing.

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
- **OpenCV threads:** `pipeline.opencv_threads: 1` in `config.yaml`. With 4 threads YuNet is 30% faster but costs 2.6x the CPU; at 10 fps one thread fits easily. Raise it only if p95 processing time nears `1000/fps` ms (see `analytics/README.md`).

## Memory caps
Measured baseline (Pi 4, 7.8 GB): about 5.8 GB available at idle, 2 GB swap unused. Importing all libraries (cv2, numpy, ncnn, fastapi, uvicorn, yaml, psutil) costs about 90 MB RSS (mediapipe removed). Camera + pipeline without detectors: about 66 MB RSS. With presence (YuNet): about 79 MB RSS (+5.5 MB model, +7 MB DNN working memory after the first frames).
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
      presence.py       # face at desk (OpenCV YuNet, cv2.FaceDetectorYN)
      gaze.py           # head pose -> looking at screen (Face Mesh + solvePnP)
      drowsy.py         # eye aspect ratio (shares Face Mesh with gaze)
      objects.py        # one YOLO-nano pass for bottle/cup/phone (NCNN), every Nth frame
      drinking.py       # bottle/cup near mouth + hand-to-mouth (objects + MediaPipe Hands)
    events.py           # debounce signals into events
    fusion.py           # combine camera events + Mac activity events
    store.py            # SQLite: events(ts, session_id, source, event, value, confidence)
    sessions.py         # start/stop study sessions
    api.py              # FastAPI: /stream, /activity (POST), /sessions, /summary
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
    agent.py            # main loop: collect activity, classify, POST JSON to the Pi
    apps.py             # open apps (NSWorkspace), front app, app-switch events
    browsers.py         # tab count, active tab title + domain, tab switches (AppleScript)
    classify.py         # app/domain/title keyword rules -> study | distraction | neutral
    config.yaml
  models/               # downloaded model files (gitignored)
    download.py         # python -m models.download: pinned URLs + SHA-256 check
  config.yaml           # Pi thresholds, fps, enabled detectors
  tests/                # pytest with synthetic arrays or fake timestamps, no stored images
    README.md           # every test explained + latest pytest results (update when tests change)
  pytest.ini            # puts the project root on the import path for tests
  requirements.txt      # Pi packages; requirements.lock = exact versions (pip freeze)
```
Each detector exposes `process(frame, ts) -> dict`, holds its model, and keeps no global state.

## Analytics: measuring detection quality
Every detector must be measurable. Analytics stores **numbers only**: no frames, crops or thumbnails, and reports contain no camera images.

**What gets logged (`signals` table, SQLite):** per processed frame: `ts, session_id, detector, value` (e.g. face confidence, yaw, pitch, EAR, box distance to mouth), `latency_ms`, plus health every 10 s: `fps, dropped_frames, rss_mb, cpu_pct, temp_c`. Rows are buffered in memory and written in batches every 5 s. Signals older than 14 days are deleted.

**Ground truth (`labels` table):**
- `protocol.py` runs scripted tests, e.g. "sit 60 s → leave for 30 s → return → look at lap 10 s → take 3 sips". It announces each action in the terminal (and with `say` on the Mac if available) and writes the true timeline itself.
- `labels.py` is a hotkey labeller for real sessions: `a` away/back, `l` look-away start/end, `s` sip, `p` phone, `d` distraction on the Mac.

**Metrics (`metrics.py`), per detector:**
| metric | what it tells me |
|---|---|
| precision / recall / F1 (event level, ±3 s tolerance) | does it catch real events and avoid fake ones? |
| per-second accuracy + confusion matrix | how much of the timeline is right? |
| detection latency (median, p95) | how long after the real event it reacts |
| false alarms per hour | how annoying the nudges would be |
| signal stats (mean, spread, % frames with no face) | is the raw signal stable? lighting problems? |
| fps, processing ms p50/p95, RSS, temperature | is the Pi keeping up? |
| activity layer: `category` accuracy vs my labels | is the study/distraction classifier right? |
| activity layer: counted vs real app/tab switches | does the agent catch every switch (poll interval fast enough)? |
| activity layer: open apps / tabs vs reality | are app and tab counts correct per browser? |

**Reports (`report.py`):** `python -m analytics.report <session_id>` writes `analytics/reports/<date>_<session>.html` (charts as inline SVG generated in memory, plus a signal timeline with labels and events overlaid) and `metrics.json`. It appends one row to `analytics/reports/history.csv` with git commit, config hash and the main metrics, so I can see whether a change made things better or worse.

**Tuning (`tune.py`):** replays the logged signals with a grid of thresholds and shows the F1/latency trade-off, so I can tune without re-recording. Suggests config values but never writes them without my OK.

Also served at `GET /analytics/{session_id}` on the Pi.

## Activity layer contract (Mac -> Pi)
**How the Mac agent collects data (no screenshots):**
- Open apps: `NSWorkspace.sharedWorkspace().runningApplications()` with a regular activation policy (pyobjc). No special permission needed.
- Front app and app switches: listen for `NSWorkspaceDidActivateApplicationNotification`, which is event-driven so no switch is missed.
- Browser tabs: AppleScript via `osascript`, polled every 2 s, only for browsers that are running:
  - Safari, Google Chrome, Brave, Microsoft Edge, Arc: tab count per window, active tab title and URL
  - Firefox has no AppleScript tab support: report `tabs: null` and use the window title only
  - needs the macOS **Automation** permission per browser (System Settings → Privacy & Security → Automation)
- A tab switch = the active tab of the front browser window changed between polls.
- Privacy: send the **domain only** (e.g. `wikipedia.org`), never the full URL or page content; titles at most 200 characters, and the title can be switched off in config.

**Transport: SSH tunnel, nothing open on the network.** The Pi API listens on `127.0.0.1:8000` only. On the Mac, an always-on SSH tunnel (`ssh -N -L 8000:localhost:8000 <pi>`, kept alive by `launchd`) forwards `localhost:8000` to the Pi, so the agent posts to `http://localhost:8000/activity` on the Mac. Encrypted, and only your SSH key gets in.

**Payload**, sent to `POST http://localhost:8000/activity` (through the tunnel) every 5 s and immediately on an app switch:
```json
{"ts": 1764512345.2,
 "front_app": "Safari", "front_title": "Backpropagation - Wikipedia", "front_domain": "wikipedia.org",
 "open_apps": 9, "open_tabs": {"Safari": 14, "Google Chrome": 6},
 "app_switches": 3, "tab_switches": 7,
 "category": "study", "confidence": 0.8}
```
- `app_switches` / `tab_switches` = counts since the previous payload.
- `category` is one of `study | distraction | neutral | unknown`, decided on the Mac from rules in `mac_agent/config.yaml` (app names, domains, title keywords).
- If the Pi is unreachable, the agent keeps at most 100 payloads in memory and drops the oldest. Nothing is written to disk.

## Sessions
- **Store:** SQLite `data/seeker.db` (`store.path` in config.yaml), tables `sessions(id, topic, started, ended, started_by, ended_by)` and `events`. Times are Unix seconds. At most one open session (enforced by the database).
- **Automatic sessions (camera + Mac):** start when I'm at the desk (camera `present`) AND the Mac is in use, for 60 s; end when `absent` OR Mac idle for more than 5 min. Camera part first, Mac part when the Mac agent exists. `started_by` / `ended_by` record `camera`, `mac` or `manual`.
- **Manual overrides:** `python -m tracker.sessions start <topic>` / `stop` always work, with or without the tracker running.
- **Events outside a session** are stored with `session_id` NULL.
- **Session start snapshot:** the first event of every session is the camera's current confirmed state (`present`/`absent`) at the start time; if the camera hasn't confirmed a state yet, the first real event follows when it does.
- **Private to the Pi:** session data is only served to localhost (programs on the Pi and my own SSH/VS Code tunnel); any other client gets 403. Never sent anywhere else.

## Commands
- Activate: `source ~/seeker/.seeker/bin/activate`
- Tracker: `python -m tracker.main`
- API: `uvicorn tracker.api:app --host 127.0.0.1 --port 8000` (localhost only; reach it through the VS Code / SSH tunnel)
- Sessions: `python -m tracker.sessions start <topic>` / `python -m tracker.sessions stop`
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
| activity | `category` | category | front app/tab category changed |
| activity | `app_switch` / `tab_switch` | to app / to domain | one switch |
| activity | `switching_burst` | switches/min | more than N switches in 60 s (N in config.yaml) |
| fusion | `focus_start` / `focus_end` | duration s | looking at screen AND category = study AND no switching_burst |
| fusion | `hyperfocus` | duration s | present for > 90 min (config) with no break and no sip |

Don't rename or remove events without updating this table.

## Definition of done (Phase 2)
On a 1-hour labelled session, the analytics report shows: presence F1 >= 0.95, look-away F1 >= 0.85, sip recall >= 0.9 with <= 2 false sips/hour, activity category accuracy >= 0.85, switch-count recall >= 0.95, RSS flat and fps >= 5. No image is ever written to disk on either machine.