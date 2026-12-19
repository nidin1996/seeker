# Pipeline study (Part C): Taguchi L9 × light × glasses

Lab report. Filled in as the study goes: question, setup and method now; results, decision and open issues after the sittings (step 21).

## Question
Which pipeline settings give reliable presence, head pose and **blinks** (cued-blink recall ≥ 0.9) on the Pi, whatever the light and glasses? Among those, the most reliable blinks; CPU is the price, accepted when it buys recall and justified when it does.

## Setup
- Raspberry Pi 4 (4 cores, 7.8 GB), UGREEN USB webcam `0c45:2283`, always captured at its maximum resolution: **1920x1080 MJPG, 30 fps** (~28.7 real), 2 driver buffers.
- Detectors as chosen in Part B: YuNet presence, baseline head pose, Face Mesh EAR on a crop of the full 1080p frame (eye path), blink with learned k, PERCLOS (data only).

## Method
**Inner array L9(3⁴): what we can set** (`l9.yaml`)

| run | A: eye fps | B: face fps | C: downsample → face path | D: exposure |
|---|---|---|---|---|
| 1 | 10 | 5 | ÷3 → 640x360 | sharp 10 ms |
| 2 | 10 | 8 | ÷6 → 320x180 | auto |
| 3 | 10 | 12 | ÷9 → 213x120 | blurred 30 ms |
| 4 | 15 | 5 | ÷6 | blurred 30 ms |
| 5 | 15 | 8 | ÷9 | sharp 10 ms |
| 6 | 15 | 12 | ÷3 | auto |
| 7 | 28 | 5 | ÷9 | auto |
| 8 | 28 | 8 | ÷3 | blurred 30 ms |
| 9 | 28 | 12 | ÷6 | sharp 10 ms |

- No ÷1 or ÷2: YuNet's cost grows with the pixel count (36.5 ms at 320x240), so 1920x1080 (~1 s per frame) and 960x540 (~250 ms) can't reach even 5 face fps. Blinks don't need them: the eye crop is always cut from the full 1080p frame.
- ÷9 instead of ÷12: the face is ~520 px tall at 1080p at my desk, so ~58 px at ÷9 (~39 px if I sat at 90 cm); ÷12 (~43 px, ~29 at 90 cm) risks losing the face, which would also stop the eye path and muddle the effect of eye fps on blinks. ÷3/÷6/÷9 are also evenly spaced.
- Exposure = sharpness vs noise for a fast-moving eyelid, all at the full ~28.7 fps (dynamic framerate off):
  - sharp: manual 10 ms, gain 100 (`auto_exposure 1`, `exposure_time_absolute 100`): little motion blur, more gain;
  - auto: `auto_exposure 3`, the camera decides (today's setting);
  - blurred: manual 30 ms, gain 0 (`exposure_time_absolute 300`): clean, but the eyelid smears, and darkest in dim light.

  Controls outlive the tracker, so every run sets all of them, and the camera goes back to auto after a sitting.
- **Auto + dynamic framerate was dropped (2026-12-10).** In my room's light it falls to 16.7 fps (62 ms gaps), so run 9 would have asked for 28 eye fps and got ≤ 16.7: a blink missed there would count against eye fps when exposure caused it. A first look at the three levels in dim light (level 31–44): all 28.6–28.7 fps; picture brightness sharp 64, auto 39, blurred 42.

**Outer array: what we can't control**: light × glasses, all 4 combinations (one sitting each, ~40 min)

| sitting | light | glasses |
|---|---|---|
| N1 | bright | off |
| N2 | bright | on |
| N3 | dim | on |
| N4 | dim | off |

Distance was dropped from the noise (2026-12-10): I always sit at the same place. Each run records the face height in pixels, so the distance is in the data. With two noise factors, 4 sittings cover every combination (a full 2×2, not a fraction), so a light × glasses interaction is visible too.

**One run** = the `pipeline` protocol (`analytics/protocols/pipeline.yaml`, version 2, 3.1 min): blink normally 50 s, hold still 20 s, look left and right 10 s each, then 25 cued blinks 2–4 s apart (always under 105 s). Instruction for the cued part: blink once at each beep, otherwise blink as you like. The natural part is about as many blinks as the cued part: ~31/min at 15 eye fps in the pilot, so ~25 blinks in 50 s. It is a fixed time, not "until 25 blinks", so the setting under test can't decide how long its own test lasts.

**Responses** (scored per run in step 20b): cued-blink recall (the blink ground truth) and precision; natural blink rate (over-counting guard, stable across N1–N4); dip separation S/N (tie-breaker); face detection rate; head-pose jitter; look_away F1; achieved fps per path and eye-frame gaps; CPU, RSS, temperature.

**Decision rule** (CLAUDE.md; changed 2026-12-11 from "lowest CPU" to "best recall"):
1. Hard limits only: RSS over cap, > 75 °C, swap, or a setting that can't reach its own fps (then it isn't measuring what it claims).
2. Required: cued-blink recall ≥ 0.9 in **every** noise condition, face detection ≥ 0.98.
3. Choose the highest recall over N1–N4 (Taguchi S/N, larger is better). Settings within noise of each other: the lower CPU. Still tied: dip separation.
4. 200% of one core is a **soft budget**: a chosen setting above it is justified here (the recall it gains over the cheapest setting that passes).

Then a general rule (face px, fps) for auto-calibration.

## Bright or dim? The light meter
`python -m analytics.image_quality light` (tracker stopped, ~3 s) reads the room's light through the camera at a **fixed 30 ms exposure, gain 0**. On auto exposure the camera compensates for the light, so neither the picture nor the fps would tell a dim room from a bright one; at a fixed exposure the grey level follows the light (linear: 18.5 / 34.9 / 48.1 at 10 / 20 / 30 ms in lamp light, 2026-12-10).
- Light level = mean grey level (0–255) of the centre of the frame (where the face is) over 30 frames, plus the share of clipped pixels. Three readings in a row: 18.2–19.4 at 10 ms.
- bright / dim: by `light_boundary` in `l9.yaml`, set from one reading in each of my setups (no universal number: it depends on the room and the camera). Heavy clipping (> 20%) counts as bright.
- **My setups (2026-12-10): bright 49, dim 33, boundary 41** (midway). Dim has about 2/3 of bright's light; readings repeat within ±1, so the two are clearly apart.
- The runner measures it before every run, **after Enter**, while I sit facing the screen and before the tracker takes the camera, and records `light_level` in `results.csv`. A reading that doesn't match the sitting is measured once more after 2 s; if it still doesn't match, it warns and asks before running.
- Why after Enter (changed 2026-12-11): the meter reads the middle of the picture, which is my face when I'm seated. Measured during the break before Enter, it read 21 for one run of N1 (the others 79–105) and 9.7 once in the pilot. A camera fault was ruled out (the same sequence repeated read 79–93 from the first frame), and that run's face height and YuNet confidence were normal, so most likely I was standing or leaning in front of the camera.

## How to run a sitting
1. Stop your tracker and any open session (`python -m tracker.sessions stop`): each run starts its own tracker and session.
2. Set up the sitting's conditions (table above) and keep them for the whole sitting. `python -m analytics.image_quality light` confirms bright or dim.
3. `python -m analytics.studies.pipeline.taguchi run --sitting N1`
   - The 9 runs come in a random order, drawn once per sitting (`orders.json`), so tiredness or changing daylight doesn't always hit the same settings.
   - Before each run it waits for Enter, so you can rest between runs.
   - **Spoken cues** (espeak-ng on the Pi's headphone output, if installed): the light reading or a warning, "Run 3 of 9. Press Enter when ready", the calibration corners, each protocol step ("Blink normally", "Hold still", "Turn left", "Back", ...). So a sitting without glasses can be followed by ear. The 25 cued blinks stay beeps: a spoken word is too long for their timing.
   - The head-pose screen range is calibrated once, with the first run's tracker (`--no-calibrate` to skip).
   - Ctrl+C stops the sitting; the same command resumes it (completed runs are skipped, an aborted run is redone).
   - `--redo RUN` does one completed L9 run of the sitting again (e.g. after a wrong light reading). The old row stays in `results.csv` with status `replaced` (left out of the analysis), marked only once the new run completes; `status` lists the redone runs.
   - Each run adds a row to `results.csv` (session, config hash, median face height in full-frame px, light level). The tracker's output goes to `data/taguchi_tracker.log`.
4. `python -m analytics.studies.pipeline.taguchi status` shows the runs done per sitting.
5. `python -m analytics.studies.pipeline.responses` scores every completed run into `responses.csv` (next section); `--sitting N4` prints only that sitting.

`results*.csv`, `responses*.csv` and `orders*.json` are raw results and stay out of git; this README gets the summarised results.

## Responses (step 20b)
`analytics/studies/pipeline/responses.py` turns each completed run of `results.csv` into one row of `responses.csv` (`replaced` runs are skipped). It recomputes all runs every time, from the database, with the same code as the daily metrics (`analytics/metrics.py`) and the blink detector (`tracker/detectors/blink.py`). About 4 s per run (see Open issues).

| group | column | how it is computed |
|---|---|---|
| ids | `sitting`, `run`, `A`–`D`, `session_id`, `light_level`, `face_px_full` | copied from `results.csv` |
| blinks | `recall`, `precision` | cued blinks as `score_blink`: a detection from 0.3 s before to grace 0.8 + 0.3 s after a beep is a hit. Inflated by chance hits (see Corrected results) |
| | `reaction_share`, `reaction_chance` | share of beeps with a blink 0.35–0.75 s after them, and the share unrelated blinks would give (from the rate of the blinks outside these windows) |
| | **`recall_corr`** | (share − chance) / (1 − chance): the score settings are compared on; can be slightly below 0 |
| | `recall_1st`, `recall_2nd` | wide recall of the first and second half of the cues (12 and 13): are late cued blinks missed more? |
| | `extra_cued` | detections in the cued part that match no beep (my own blinks plus false ones) |
| | `natural_rate` | blinks/min in the 50 s natural part, without its first 10 s (k is still the fixed fallback then): the over-counting guard |
| | `cue_dip` | median over the beeps of: lowest EAR from 0.3 s before to 1.2 s after / median EAR from 3 s to 0.3 s before (lower = deeper blink) |
| | `dip_sep_db` | dip separation (CLAUDE.md, tie-breaker): `blink.py` replayed on the logged EAR collects every trough; Otsu splits them into wobble and blinks; 20·log10((median blink − median wobble) / std of wobble). Empty when there is no clear split (fewer than 20 troughs or groups < 0.08 apart) |
| face | `detection_rate` | presence rows / (achieved face fps × protocol time), at most 1 |
| head | `jitter_yaw/pitch/roll` | std (deg) while still, as `score_look_away` |
| | `look_away_f1` | the protocol's two look-aways |
| cost | `fps_face`, `fps_eye` and `*_target` | mean achieved fps per path from the health rows, and the run's settings |
| | `reaches_fps` | 1 if both paths reach ≥ 90% of their target (decision rule hard limit) |
| | `eye_gap_p95_ms` | 95th percentile of the gaps between eye frames during the protocol |
| | `cpu_mean`, `cpu_p95`, `rss_max`, `rss_growth`, `temp_max`, `dropped` | from the health rows (`metrics.cost`); CPU in % of one core |

Warm-up time is not scored: the database doesn't record when each run's tracker started (see Open issues).

## Corrected results (2026-12-20)
**These replace the recall numbers, main effects and ranking in "Results" and "Blink detector replay" below.** Those used the wide-window recall, which turned out to be mostly chance.

### What was wrong with the old recall
It counted a hit for any blink from 0.3 s before to 1.1 s after a beep. I blink as I like between the beeps, so with about two detections per beep many hits were luck. Shifting the detected blinks in time, so they no longer line up with the beeps, still scored 0.58 of 0.63 (study config, 24 runs) and 0.76 of 0.79 (config from step 21b). A setting could raise its recall by firing more often, and the over-counting guard missed it because the natural rate rose too.

The answers to the beeps are real and sharply timed: they start 0.40–0.70 s after the beep at 10, 15 and 28 eye fps alike. **`recall_corr`** counts only blinks 0.35–0.75 s after a beep and takes off the share unrelated blinks would give: (share − chance) / (1 − chance). With shifted timing it averages 0.03 over the 42 real runs. Beeps I didn't answer, or answered outside the window, count as misses, so it is a cautious number: 0.5 does not mean that half of my blinks go undetected.

### Corrected recall per setting
| row | eye fps | face fps | ÷ | exposure | N1 | N2 | N3 | N4 | mean | worst | S/N dB | CPU % | reaches fps |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 10 | 5 | 3 | sharp | 0.49 | 0.27 | 0.00 | 0.00 | 0.19 | 0.00 | −25.0 | 191 | yes |
| **2** | **10** | **8** | **6** | **auto** | 0.60 | 0.50 | 0.32 | 0.64 | **0.51** | **0.32** | **−6.8** | **142** | yes |
| 3 | 10 | 12 | 9 | blurred | 0.60 | 0.54 | 0.08 | 0.13 | 0.34 | 0.08 | −17.3 | 150 | yes |
| 4 | 15 | 5 | 6 | blurred | 0.51 | −0.02 | 0.45 | 0.15 | 0.27 | −0.02 | −22.3 | 143 | yes |
| 5 | 15 | 8 | 9 | sharp | 0.51 | 0.60 | −0.01 | 0.14 | 0.31 | −0.01 | −22.3 | 146 | yes |
| 6 | 15 | 12 | 3 | auto | 0.46 | 0.58 | 0.03 | 0.18 | 0.31 | 0.03 | −22.2 | 242 | **no** |
| 7 | 28 | 5 | 9 | auto | −0.03 | 0.25 | 0.62 | 0.43 | 0.32 | −0.03 | −22.1 | 178 | yes |
| 8 | 28 | 8 | 3 | blurred | 0.32 | 0.36 | 0.37 | 0.84 | 0.47 | 0.32 | −8.2 | 273 | **no** |
| 9 | 28 | 12 | 6 | sharp | 0.44 | 0.47 | 0.00 | 0.18 | 0.27 | 0.00 | −22.2 | 235 | yes |

- **Row 2 still wins**, in S/N and in mean recall, at the lowest CPU.
- **No factor is significant any more** (F must reach 19): face fps 10.1, exposure 5.0, eye fps 3.2, downsample pooled. S/N is dominated by single runs near zero, so the order of the factors is uncertain.
- **Sharp exposure still fails in N3** (dim, glasses): no reactions detected in any of its three runs. That doesn't depend on the score.
- **Light and glasses:** N1 0.43, N2 0.39, N3 0.21, N4 0.30. Dim light costs 0.16, glasses 0.07, less than the old score said.

### Face, head and natural blink rate
Mean over all runs with that level (12 runs each):

| factor | level | face detection | yaw jitter (deg) | look_away F1 | natural blinks/min |
|---|---|---|---|---|---|
| eye fps | 10 / 15 / 28 | 0.989 / 0.985 / 0.990 | 2.1 / 2.8 / 2.2 | 0.79 / 0.84 / 0.77 | **13.6 / 18.4 / 24.8** |
| face fps | 5 / 8 / 12 | 0.990 / 0.984 / 0.991 | 2.8 / 2.5 / 1.8 | 0.79 / 0.81 / 0.80 | 20.6 / 16.4 / 19.8 |
| downsample | ÷3 / ÷6 / ÷9 | 0.990 / 0.990 / 0.984 | 2.5 / 2.6 / 2.0 | 0.73 / 0.81 / 0.85 | 14.6 / 18.2 / 23.9 |
| exposure | sharp / auto / blurred | **0.971** / 0.998 / 0.996 | 2.1 / 2.1 / 2.9 | **0.59** / 0.90 / 0.91 | 12.8 / 23.1 / 20.9 |

- **The face path is robust:** ÷9 (213x120) finds the face as often as ÷3, and 5 face fps as often as 12. Only sharp exposure hurts it.
- **The counted blink rate rises with eye fps** (13.6 to 24.8 per minute). Blink rates recorded at different eye fps must not be compared.

### Confirmation runs (step 21c, 2026-12-18)
Row 2 with the blink config from step 21b, three runs per condition (sessions 64–69). N3 at light ~35; N1 at ~58 under lamps, not daylight as in the study (79–115).

| | corrected recall per run | mean | natural blinks/min per run |
|---|---|---|---|
| N3 (dim, glasses) | 0.40, 0.63, 0.57 | 0.53 | 27, 13.5, 15 (mean 18.5) |
| N1 (bright, no glasses) | 0.36, 0.38, 0.79 | 0.51 | 37.5, 16.5, 27 (mean 27.0) |

Row 2 reaches about 0.5 in both conditions. The natural rate differs 1.46× between them, just inside the 1.5 guard. One setting gave 0.36 and 0.79 within ten minutes, so **a single run is very noisy** and small differences between rows mean nothing. Wide-window recall was 0.79 and 0.77, which "passed" a target (0.66) that shifted timing passes too.

### Blink settings again
The 60 settings ranked on corrected recall: the top one is again fixed k 0.88, release 0.03, min_cutoff 6, the current config. Old against new config on the same recordings:

| runs | old (learned k) | new (fixed k 0.88) | difference (95% interval) |
|---|---|---|---|
| study, 24 runs | 0.38 | 0.45 | +0.07 (0.00 to 0.14) |
| of these, held-out rows 3, 6, 8 | 0.38 | 0.41 | +0.03 (−0.07 to 0.16) |
| confirmation, 6 runs | 0.57 | 0.55 | −0.02 (−0.08 to 0.03) |

**The new config is not shown to find more blinks** on recordings it wasn't chosen from. Its clear gain is stability: the natural rate varies 1.1× between the conditions instead of 2.0×. It is kept for that reason.

## Results (old wide-window recall, superseded)
All 36 runs, protocol version 2, 2026-12-11 to 2026-12-13 (N1 row 5 redone after a wrong light reading). Scored with `responses.py`, analysed with `python -m analytics.studies.pipeline.analysis --score recall` (step 21a). One run per cell and 25 cues per run, so a single recall has an uncertainty of about ±0.09, and the same setting can swing 0.24 ↔ 0.88 between sittings; only differences of ~0.2 or more mean something.

### Cued recall per setting and condition
S/N = −10·log10(mean(1/recall²)) over N1–N4 (Taguchi, larger is better; recall floored at 0.04 = one cue of 25, so a run with no hit doesn't make it infinite). It punishes the worst condition. Natural S/N = 10·log10(mean² / variance) of the natural blink rate over N1–N4: the over-counting guard (higher = more stable).

| row | eye fps | face fps | ÷ | exposure | N1 | N2 | N3 | N4 | mean | worst | S/N dB | natural S/N | CPU % | reaches fps |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 10 | 5 | 3 | sharp | 0.80 | 0.60 | 0.00 | 0.00 | 0.35 | 0.00 | −25.0 | −2.4 | 191 | yes |
| **2** | **10** | **8** | **6** | **auto** | 0.80 | 0.68 | 0.52 | 0.88 | **0.72** | **0.52** | **−3.4** | 7.3 | **142** | yes |
| 3 | 10 | 12 | 9 | blurred | 1.00 | 0.64 | 0.28 | 0.24 | 0.54 | 0.24 | −9.2 | 3.5 | 150 | yes |
| 4 | 15 | 5 | 6 | blurred | 0.96 | 0.36 | 0.88 | 0.24 | 0.61 | 0.24 | −8.4 | 6.8 | 143 | yes |
| 5 | 15 | 8 | 9 | sharp | 0.72 | 0.84 | 0.00 | 0.36 | 0.48 | 0.00 | −22.0 | 3.7 | 146 | yes |
| 6 | 15 | 12 | 3 | auto | 1.00 | 0.64 | 0.12 | 0.68 | 0.61 | 0.12 | −12.7 | 7.8 | 242 | **no** |
| 7 | 28 | 5 | 9 | auto | 0.32 | 0.40 | 0.76 | 0.84 | 0.58 | 0.32 | −6.8 | 4.2 | 178 | yes |
| 8 | 28 | 8 | 3 | blurred | 0.72 | 0.60 | 0.56 | 0.96 | 0.71 | 0.56 | −3.5 | 12.3 | 273 | **no** |
| 9 | 28 | 12 | 6 | sharp | 0.92 | 0.76 | 0.00 | 0.32 | 0.50 | 0.00 | −22.0 | 0.9 | 235 | yes |

### Main effects and ANOVA (on S/N)
| factor | levels: mean S/N dB / mean recall | range dB | % of variation | F |
|---|---|---|---|---|
| **exposure** | sharp −23.0 / 0.44, auto −7.6 / 0.64, blurred −7.0 / 0.62 | **16.0** | **87.6%** | **52.9 (significant)** |
| face fps | 5: −13.4 / 0.51, 8: −9.6 / 0.64, 12: −14.7 / 0.55 | 5.0 | 7.3% | 4.4 |
| eye fps | 10: −12.5 / 0.54, 15: −14.4 / 0.57, 28: −10.8 / 0.60 | 3.6 | 3.4% | 2.1 |
| downsample | ÷3: −13.7 / 0.56, ÷6: −11.3 / 0.61, ÷9: −12.7 / 0.53 | 2.5 | 1.7% | pooled as error |

An L9 with four factors uses all 8 degrees of freedom, so the weakest factor (downsample) is pooled as the error. With 2 and 2 degrees of freedom, F must reach 19.0 to be significant at 5%: **only exposure is.**
- **Exposure:** sharp (10 ms, gain 100) fails in dim light: recall 0 in all three N3 runs and 0–0.36 in N4. The picture is dark and grainy, Face Mesh can't find the eyelids and draws a nearly fixed open eye (EAR varied only 6–12% around its median, against ~20% otherwise), so `blink.py` sees no dips (dip separation empty, natural rate 0–9/min). Auto and blurred are equal within noise.
- **Face fps, eye fps, downsample:** within noise. Face fps 8 is the best level in S/N and recall; face fps 5 the weakest. The eye crop is cut from the full frame, so downsampling only moves the crop's position, which fits its small effect.
- The N1 pilot's "eye fps decides recall" (10 fps 0.72) did not hold up across the four conditions.

### Noise: light and glasses
| | glasses off | glasses on | mean |
|---|---|---|---|
| bright | 0.80 (N1) | 0.61 (N2) | 0.71 |
| dim | 0.50 (N4) | 0.35 (N3) | 0.42 |
| mean | 0.65 | 0.48 | |

**The conditions matter more than any setting except exposure:** dim light costs 0.29 recall, glasses 0.17, and the two add up (interaction −0.04). The median EAR drop at a cue follows the same order: 0.64 (N1), 0.74 (N2), 0.76 (N4), 0.79 (N3). The blinks are there, but they look shallower to Face Mesh through glass and in less light, and `blink.py`'s learned threshold (k) then misses many of them.

### Cost
CPU depends on the setting only (the same within ±6% in every condition). ÷3 rows 6 and 8 never reached their fps (face 6 of 12 and 5.5 of 8; eye 22 of 28 in row 8): the face path at 640x360 is too slow. Temperature ≤ 61 °C, RSS ≤ 196 MB, detection rate ≥ 0.91 everywhere (≥ 0.99 except the sharp runs in dim light).

### Pilot: N1 with protocol version 1 (2026-12-10/11, sessions 18–26, archived as `results_v1.csv`)
Version 1 asked for 30 cued blinks 2–5 s apart **and eyes kept open between the beeps**. Holding blinks back while waiting for the next beep was a cognitive load (and I blinked ~8–9 extra times per run anyway), so the protocol was changed to version 2 and the whole study restarts with it. One run per setting, one noise condition: trends only.
- **Eye fps decides recall:** 10 fps 0.72 (run 1: 0.43), 15 fps 0.94, 28 fps 0.93.
- **28 eye fps over-counts:** in the cued part, the runs that really reached ~26–27 fps detected 14 and 19 blinks beyond the cued ones, against the ~8–9 I counted myself; 15 fps runs 6–10. At 28 fps the 100 ms minimum spans only 3 frames and the EAR filter is tuned for 15 fps, so wobbles pass as blinks.
- **Exposure:** sharp (10 ms, gain 100) 0.76, auto 0.90, blurred (30 ms, gain 0) 0.94: the grain of gain 100 seems to cost more than the blur.
- **Face fps and downsample:** little effect on blinks, large on CPU. ÷3 averaged 237% of one core and couldn't reach its face fps (asked 12 and 8, got 6.0 and 5.5); runs over the 200% budget were all ÷3 or eye 28. Face detection was 1.00 everywhere, also at ÷9 (face ~37–45 px).
- **Face height at 1080p:** 336–408 px, not the ~520 px estimated (1080p shows a wider view than 640x480).
- **look_away:** two false alarms came from a narrow calibration (pitch −4.3…10.7° while looking at the screen sits near +12°), not from the settings.
- **Jitter** 0.5–6.3°, mixed with how still I held; not judged from one run each.
- Run 9's light level was 9.7 (the others 41–55): the room or the camera's view changed during that run.
- Candidate from the main effects (not an L9 run): eye 15, face 8, ÷9, blurred.

First look, smoke test 2026-12-10 (no protocol, first 10 s health row only), with the earlier exposure levels: run 8 (eye 28, face 8, ÷3, manual 20 ms) came up in 13 s with face 5.7 fps, eye 22.4 fps, CPU 277% of one core, RSS 178 MB. The start-up seconds are included, so this isn't a result, but ÷3 with 28 eye fps may be over budget.

### N1 with protocol version 2 (2026-12-11, sessions 27–35)
Quick look before the step 20b scoring; one run per setting, trends only. Daylight: light levels 79–105 (yesterday's lamp-only bright: 49).

| L9 run | eye fps | face fps | ÷ | exposure | light | cued recall | look_away F1 | CPU % |
|---|---|---|---|---|---|---|---|---|
| 1 | 10 | 5 | 3 | sharp | 86 | 0.80 | 1.00 | 198 |
| 2 | 10 | 8 | 6 | auto | 92 | 0.80 | 1.00 | 142 |
| 3 | 10 | 12 | 9 | blurred | 79 | 1.00 | 1.00 | 151 |
| 4 | 15 | 5 | 6 | blurred | 105 | 0.96 | 1.00 | 145 |
| 5 | 15 | 8 | 9 | sharp | 21 | 0.40 | 1.00 | 150 |
| 6 | 15 | 12 | 3 | auto | 97 | 1.00 | 1.00 | 242 |
| 7 | 28 | 5 | 9 | auto | 90 | 0.32 | 1.00 | 177 |
| 8 | 28 | 8 | 3 | blurred | 99 | 0.72 | 0.67 | 274 |
| 9 | 28 | 12 | 6 | sharp | 101 | 0.92 | 1.00 | 237 |

- Run 5's light reading (21) was probably me in front of the camera, not the room (see the light meter section). It is redone with `--redo 5`; the first try stays in `results.csv` as `replaced`.
- The two low recalls (runs 5 and 7) share ÷9, but run 3 (÷9) reached 1.00: one sitting can't separate the factors.
- Every setting detected 13–54 blinks in the ~80 s cued part beyond the 25 cues, far more than the extra blinks I count myself: step 20b looks at this as the over-counting guard.

## Blink detector replay (step 21b, 2026-12-15; old recall, superseded)
`python -m analytics.studies.pipeline.blink_replay` (~3.5 min) feeds the logged EAR of the 24 runs without sharp exposure (rows 2, 3, 4, 6, 7, 8 × N1–N4, 600 cued blinks) through `blink.py` with other settings, from the start of each run as live, and scores them on the cued blinks. Only existing `blink.py` parameters are varied (60 settings): learned k on (with the deepest allowed k 0.60–0.85) or off (fixed k 0.75–0.90), `release_margin` 0.03/0.05, `min_cutoff` 1.5/3/6 (higher = less smoothing). Settings are ranked on rows 2, 4, 7 and checked on rows 3, 6, 8. **Over-counting guard** (both on all 24 runs): the natural rate varies at most 1.5× between the conditions, and extras per minute in the cued part are at most 1.5× the natural rate. Full table: `blink_replay.csv` (gitignored).

**The replay is faithful:** the current config replayed differs from the live events by at most 0.03 recall per condition.

| setting | N1 | N2 | N3 | N4 | worst | S/N dB | natural/min N1–N4 | extras/min | guard |
|---|---|---|---|---|---|---|---|---|---|
| live (current config) | 0.80 | 0.55 | 0.52 | 0.64 | 0.52 | −4.4 | 28 14 27 21 (spread 2.0) | 20 | **fails** |
| **fixed k 0.88, release 0.03, min_cutoff 6** | 0.87 | 0.75 | 0.71 | 0.83 | **0.71** | **−2.2** | 36 33 36 36 (spread 1.1) | 29 | ok |
| same, train rows 2, 4, 7 | 0.87 | 0.76 | 0.84 | 0.77 | 0.76 | −1.9 | | | ok |
| same, test rows 3, 6, 8 | 0.88 | 0.73 | 0.57 | 0.88 | 0.57 | −2.7 | | | ok |
| same, row 2 only | 0.84 | 0.80 | 0.76 | 0.92 | 0.76 | −1.7 | 27 22 42 32 (spread 1.9) | 29 | (4 runs) |

- **The current config fails its own guard:** with learned k, the natural rate drops to half in N2 (14/min vs 28 in N1). Learning k from the last 3 minutes sets the threshold too deep when blinks look shallow (glasses), so the detector counts fewer blinks there: the blink rate would depend on whether I wear glasses.
- **A fixed, shallower k (0.88) with less smoothing and a smaller release margin** raises the worst-condition recall from 0.52 to 0.71 (S/N +2.2 dB) and makes the natural rate stable across the conditions (33–36/min, spread 1.1). Extras in the cued part (29/min) stay below the natural rate (36/min), so it doesn't fire on noise more than the guard allows. 48 of the 60 settings fail the guard, mostly by an unstable natural rate.
- **On the held-out rows N3 drops to 0.57**, so part of the train gain is fitting; the confirmation runs (21c) give the real number.
- **No setting reaches 0.9 in the worst condition.** The remaining gap (dim light with glasses) needs a new rule in `blink.py` (a code change, a separate step), not a config value.

Written to config.yaml on 2026-12-15 after my OK, to be confirmed in 21c: `detectors.blink`: `adaptive: false`, `k: 0.88`, `release_margin: 0.03`, `min_cutoff: 6.0`.

**PERCLOS side effect, fixed 2026-12-18.** PERCLOS defines "closed" from the blink depth that `blink.py` learns. `adaptive: false` also switched that learning off, so the closed line fell back to 0.88 × the open level. `blink.py` now always learns the depth; `adaptive` only decides whether k follows it. Replayed on all 55 recorded sessions with eye data (mean PERCLOS per session, head-away frames not excluded):

| | learned k (before 21b) | fixed k, no depth | fixed k, depth learned (now) |
|---|---|---|---|
| median of 55 sessions | 10.3% | 22.5% | 13.0% |
| session 10 (36 min, work) | 6.3% | 14.4% | 7.0% |
| session 17 (92 min) | 8.7% | 18.5% | 9.7% |

Blink events are identical with and without the fix. PERCLOS still reads slightly higher than before 21b (about 1 point in the two long sessions, more in 3-minute runs): the lighter smoothing keeps deeper dips, and until the depth is learned the closed line is 0.88 instead of 0.80. So compare PERCLOS across 2026-12-15 with care. No data was logged between the config change and the fix.

## Decision
**Current (2026-12-20), on the corrected recall:**
- **Pipeline setting: row 2** (eye 10 fps, face 8 fps, ÷6, auto exposure): best S/N and mean recall, 142% CPU, within the soft budget. No predicted setting is worth chasing: the best one (blurred instead of auto) is only 1.1 dB ahead, which is noise.
- **Blink config: unchanged** (fixed k 0.88), for its stable natural rate.
- **No setting meets the 0.9 goal**, which was set for the old recall. The best single run reaches 0.84 corrected. A goal on the corrected score is still to be chosen.

**To do later (step 21d, postponed 2026-12-20):**
- save the Pi profile
- write the general rule (face px, fps) for auto-calibration
- build auto-calibration, including the head-pose screen range
- get a working profile on a second camera or machine (e.g. the Mac)

Until then the settings stay in `config.yaml`, which does **not** yet hold row 2's capture and pipeline settings.

**Earlier decision (step 21a, 2026-12-14, old recall).** The decision rule, step by step:
1. **Hard limits:** rows 6 and 8 are out (÷3: they missed their fps in all four conditions). No RSS, temperature or swap problem.
2. **Recall ≥ 0.9 in every condition and detection ≥ 0.98: no row passes.** The best worst-case recall is 0.52 (row 2).
3. **Most robust row within the hard limits: row 2**: eye 10 fps, face 8 fps, ÷6, auto exposure. S/N −3.4 dB, recall 0.52–0.88, CPU 142%, within the 200% soft budget.

Predicted from the main effects (additive model, ÷3 excluded), not run yet:

| prediction | setting | S/N dB | CPU % |
|---|---|---|---|
| best S/N | eye 28, face 8, ÷6, blurred | −1.0 | ~211 (over the soft budget) |
| cheapest within noise (best exposure, cheapest level of the non-significant factors) | eye 10, face 5, ÷9, blurred | −7.9 | ~112 |
| measured row 2 | eye 10, face 8, ÷6, auto | −3.4 | 142 |

The best-S/N prediction gains only 2.4 dB over row 2 for ~70% more CPU, and that gain comes from factors that aren't significant, so it doesn't justify going over the soft budget. The cheapest prediction loses more than it saves. **Row 2 is the setting to carry forward**, with auto or blurred exposure (equal within noise), never sharp.

**Why no setting reaches 0.9:** the camera settings explain little of the variation compared with light and glasses, and the blinks that are missed are visible as shallow dips in the logged EAR. The limit is how `blink.py` reads shallow blinks, not the pipeline. Next:
- **21b:** replay `blink.py` on the 36 recorded runs with other threshold rules (fixed or differently learned k), scored on the same cued blinks, with the natural rate and extras as the over-counting guard. It suggests values; nothing is written without my OK.
- **21c:** confirmation runs of row 2 (+ the 21b detector) in N1 and N3, the best and worst condition.
- **21d:** the Pi profile and the general rule for auto-calibration (postponed, see above).

## Open issues
- **Dip separation** is always replayed with the current blink config, so the `dip_sep_db` values in `responses.csv` changed when the config did (32 of 36 runs). It is only the tie-breaker.
- **Raw signals are deleted after 14 days:** the study's from 2026-12-24 14:38 on. After that its runs can't be rescored or replayed; `responses.csv` keeps the scores, so don't rerun `responses.py` then: it would overwrite them.
- **Warm-up time** (a CLAUDE.md metric) isn't measured: the runner would have to record when each tracker started and when its first health row came.
- **`responses.py` is slow** (~2 min for 36 runs): `signals` has no index on `session_id`, so every session query scans all 2.8 million rows. An index in `analytics/signals.py` would fix it for every metric; not changed in step 20b.
- `face_px_full` will show whether the face really is ~520 px at 1080p (the estimate assumes 1080p shows the same width as 640x480).
