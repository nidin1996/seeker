<p align="center">
  <img src="seeker.svg" alt="Seeker" width="75%">
</p>

A head position and blink rate monitor for cognitive analysis while working constantly on screen. It is a self-insight tool that can be extended to understand human cognition in a world where screens are a big part of work life. The idea stems from my own observation that my head tilts to a certain angle and the blink rate changes rapidly depending on what's going on in my mind. 

A webcam on a Raspberry Pi 4 detects when I'm at the desk, when I look away, how often I blink, and the head's yaw, pitch, and roll. This can be used to expand the behavior pattern analysis. This can be extended into a behavioral science project. A brief overview of the project.

- **Everything stays on the device:** frames live only in memory and are never saved. Only numbers are stored, in a local SQLite file.
- **Any webcam:** settings come from a measured profile per machine and camera, not hard-coded values.
- **Neutral:** reports compare me with my own baseline, never with a "normal" score.

## Status
| Part | Goal | Status |
|---|---|---|
| A. Foundations | capture pipeline, presence, events, store, sessions | done |
| B. Detectors | head pose, eyes and blinks | done |
| C. Pipeline study | Analyzing the pipeline study for accurate blink rate, head jitter, and CPU usage based on the configuration of the camera | in progress |
| D. Daily use | focus and hyperfocus, patterns of blink rate and head movement, dashboard | |

## Quick start
```bash
source .seeker/bin/activate
pip install -r requirements.txt
bash scripts/get_models.sh             # model files, pinned and checked
python -m tracker.main --stats         # tracker + debug stream on http://localhost:8000/stream
python -m tracker.detectors.headpose calibrate  # screen range: needed for every new camera setup
python -m tracker.sessions start work  # ... and later: python -m tracker.sessions stop
pytest -q
```

### Head-pose calibration: for every new camera setup
look_away compares your head angles with the range of your screen, measured from the camera. Run the calibration (about 15 s: look at each screen corner, turning your head) with the tracker running, **whenever the camera setup changes**:
- a new camera, or another machine;
- the camera or your chair moved;
- new capture settings (size, fps, exposure).

It isn't needed every day: on 2026-12-10 a new calibration differed from the one of 2026-12-01 by only ~3°, about what two calibrations in a row differ by. The range is saved in the database; the tracker uses it from the next session start.

## More
- [analytics/README.md](analytics/README.md): measurements and decisions (lab notes)
- [tests/README.md](tests/README.md): what each test checks
- [models/README.md](models/README.md): model files, sources and memory cost
