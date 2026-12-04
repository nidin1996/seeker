<p align="center">
  <img src="seeker.svg" alt="Seeker" width="80%">
</p>

# Seeker

An attention tracker for my attention self-insight. A webcam on a Raspberry Pi 4 notices when I'm at the desk, when I look away, how often I blink and when I get tired. It shows the patterns across days so I can build habits that work for me. This can be used to expand the behavior pattern. The end goal of the project would be understand the head turns and blink rate when I am sitting at the desk. This can be extended into a project of behviorial science.

It is a self-insight tool, **not a diagnosis**.

- **Everything stays on the device:** frames live only in memory and are never saved. Only numbers are stored, in a local SQLite file.
- **Any webcam:** settings come from a measured profile per machine and camera, not hard-coded values.
- **Neutral:** reports compare me with my own baseline, never with a "normal" score.

## Status
| Part | Goal | Status |
|---|---|---|
| A. Foundations | capture pipeline, presence, events, store, sessions | done |
| B. Detectors | head pose, eyes and blinks, drowsiness, scored against ground truth | in progress |
| C. Pipeline study | best resolution and fps per webcam + machine; auto-profile | |
| D. Daily use | focus and hyperfocus, patterns of blink rate and head movement, dashboard | |

## Quick start
```bash
source .seeker/bin/activate
pip install -r requirements.txt
bash scripts/get_models.sh             # model files, pinned and checked
python -m tracker.main --stats         # tracker + debug stream on http://localhost:8000/stream
python -m tracker.sessions start work  # ... and later: python -m tracker.sessions stop
pytest -q
```

## More
- [CLAUDE.md](CLAUDE.md): design, rules and roadmap
- [analytics/README.md](analytics/README.md): measurements and decisions (lab notes)
- [tests/README.md](tests/README.md): what each test checks
- [models/README.md](models/README.md): model files, sources and memory cost
