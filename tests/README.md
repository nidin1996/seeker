# Tests

Unit tests run with **synthetic arrays and fake timestamps only**: no camera, no stored images. They run anywhere, including on the Mac.

```bash
cd ~/seeker && source .seeker/bin/activate
pytest -q          # all tests
pytest -v          # one line per test
```

`pytest.ini` puts the project root on the import path, so tests can `import tracker` and `import analytics`.

## All tests

### `test_presence.py`: `tracker/detectors/presence.py` (OpenCV YuNet)
Synthetic arrays only. A test image of a real face would break the "no stored images" rule, so detecting a real face is checked live through `/stream`. The two tests that need the model are **skipped** (not failed) if `models/` is empty; run `python -m models.download` first.

| Test | What it checks | Why it matters |
|---|---|---|
| `test_summarize_no_faces` | `None` or zero rows from YuNet gives `present=False`, confidence 0, no box | The "nobody at the desk" result always has the same fields |
| `test_summarize_picks_largest_face` | With two faces, the largest one's box, its own score and its 5 points are reported | The person at the desk is closest to the camera, so the biggest face |
| `test_summarize_clips_box_to_frame` | A box that sticks out of the frame is clipped to 0..320 x 0..240 | Drawing and later crops never go out of bounds |
| `test_missing_model_gives_clear_error` | A missing model raises `FileNotFoundError` that names `python -m models.download` | Easy fix on a fresh checkout |
| `test_blank_frame_has_no_face` | The real model finds no face in a black frame and passes `ts` through | No false face in an empty, dark image |
| `test_noise_frame_gives_valid_result_and_handles_other_sizes` | On random noise at 320x240 and 160x120, the result has the right fields, confidence is between 0 and 1, and any box stays inside the frame | Works on any input; the resize path (`setInputSize`) works |

### `test_metrics.py`: `analytics/metrics.py` (hand-made lists with known answers)

| Test | What it checks | Why it matters |
|---|---|---|
| `test_prf_known_values` | 3/0/0 gives 1.0; TP 1, FP 1, FN 2 gives P ½, R ⅓, F1 0.4; nothing detected or expected gives None | The formulas, checked by hand |
| `test_percentile_known_values` | median of 1..5 is 3; p95 of [0, 10] is 9.5; empty gives None | Latency statistics |
| `test_perfect_match` | 2 events with offsets 1 s and 4 s both match | Basic matching |
| `test_window_edges_with_grace` | −3 s and +6 s (grace 3 + tol 3) match; +6.2 s and −3.1 s don't; without grace +4 s doesn't | The exact window, including the case from the first presence run |
| `test_two_detections_near_one_expected_give_one_match_one_false_alarm` | The detection with the smaller offset matches; the other is a false alarm | Duplicates are punished |
| `test_wrong_type_does_not_match` | `present` doesn't match an expected `absent` | Per-type matching |
| `test_pairs_keep_time_order_and_minimise_total_offset` | 100/104 vs 103/105 pair as 100↔103 and 104↔105, not 104↔103 and 100↔105 | Regression: greedy "closest first" gave wrong offsets |
| `test_more_matches_beat_smaller_offsets` | Pairing that matches both events wins over one with a single smaller offset | Recall first, then offsets |
| `test_expected_events_from_the_presence_protocol` | The presence protocol's labels expect exactly 4 events; the 6 s absence and the return from it expect none | Truth respects the event rules |
| `test_first_label_and_short_states_expect_nothing` | The first label and a 2 s return (< 3 s) expect no event | Same |
| `test_adjacent_same_labels_merge_for_duration` | Two 6 s absent labels back to back count as a 12 s absence | Labels are merged before applying rules |
| `test_score_latency_and_false_alarms_per_hour` | 1 false alarm in 0.5 h gives 2.0/h; latency = offset + rule wait (2+10, 1+3) | The derived metrics |
| `test_cost_from_health_rows` | fps mean/min, CPU mean, RSS start/max/growth, max temperature (ignoring missing), dropped frames summed | Cost section of the report |
| `test_score_presence_ignores_snapshot_and_events_outside_labels` | The session-start snapshot and an event far after the labels don't count | Only the labelled time is scored |
| `test_look_away_expected_events_from_the_protocol` | `look_away.yaml`'s labels expect 3 look_aways (20, 45, 70 s); the 3 s glance expects none | Truth for look_away |
| `test_still_and_present_both_count_as_on_screen` | `still` and `present` are both "on screen" | The jitter window doesn't create events |
| `test_label_durations_merge_adjacent_runs` | Durations per look_away run; two adjacent runs (4 + 6 s) are one 10 s run | The duration check's truth |
| `test_jitter_known_values` | Values alternating ±1° give std 1.0; a second still window at another angle doesn't add its offset; the settling time is skipped; one sample gives None | Jitter as CLAUDE.md defines it |
| `test_score_look_away_with_durations_and_presence_events_ignored` | 3 matched + the 3 s glance as a false alarm; an `absent` event is ignored; duration errors −0.5, 0, +1 (median 0.5); latency = offset 1 + wait 5 | The full look_away score |
| `test_score_all_scores_only_labelled_detectors` | A look_away run scores only look_away; adding `absent` labels adds presence | One report, the right detectors |
| `test_replay_finds_look_aways_with_durations` | Replaying the look_away rule on logged angles finds a 10 s turn with its 10 s duration | The comparison uses the same rule as the live tracker |
| `test_replay_short_glance_and_face_loss` | A 3 s glance gives nothing; when the face is lost the look_away ends at the last sample (6.9 s) | Same behaviour as live (where `absent` closes it) |
| `test_compare_uses_each_methods_own_angles_and_range` | Baseline and full are each replayed with their own angles and range; full reports its LBF time (11 ms per call, 5.5 ms per face frame) and jitter; without `screen_full` only baseline is compared | Fair baseline-vs-full comparison from one recording |
| `test_blink_window_is_the_beep_step` | The scoring window is the interval label holding the beeps; no beeps gives `None` | Free blinks in the warm-up aren't scored |
| `test_blink_score_with_reaction_time_tolerance_and_rate_error` | Beeps at 20/23/27/30 s: +0.4 s and +1.0 s match, +1.2 s doesn't (window −0.3 … +1.1 s), a missing blink and an extra one count; a warm-up blink is ignored; rate error 0 when counts agree | The blink score and why rate error alone isn't enough |
| `test_blink_slightly_before_the_beep_counts` | −0.25, −0.2 and −0.29 s match; −0.4 s doesn't | The ±0.3 s tolerance (CLAUDE.md) |
| `test_score_all_adds_blink_when_there_are_blink_beeps` | A session with blink beeps gets a blink score | Reports pick up blink runs automatically |
| `test_load_session_reads_instant_labels_and_ear` | From a real temporary database: instant labels (ts_end NULL), the mean EAR of both eyes, and blink events with their duration | The data the blink score and tune.py use |

### `test_tune.py`: `analytics/tune.py` (replay logged EAR, suggest settings)
`session()` builds a blink protocol session with EAR at 15 fps: open 0.22, two deep blinks (0.12) and two shallow ones (0.18 = 0.82 × open) 0.4 s after their beeps, so the right k is known.

| Test | What it checks | Why it matters |
|---|---|---|
| `test_replay_finds_the_deep_blinks_with_their_times` | Replaying with the config values finds the deep blinks at the right times, 100–500 ms long | Replay uses the same detector code as the live tracker |
| `test_tune_ranks_a_k_that_also_catches_shallow_blinks_first` | Current k 0.8 misses the shallow blinks (recall 0.5); the top grid row has k > 0.8, F1 1.0 and rate error 0; 27 settings, sorted by F1 | Tuning finds the better value |
| `test_live_row_scores_the_logged_events` | The first row scores the events the tracker actually logged | Compare live with replay |
| `test_cli_suggests_but_never_writes_config` | On a temporary database, `main()` prints the table and "k: 0.825"; `config.yaml` is byte-identical afterwards | CLAUDE.md: tuning never writes config without my OK |
| `test_cli_without_a_blink_run` | Without a blink run it says how to record one | Clear next step |
| `test_dip_depth_and_separability_rank_a_clear_measure_above_a_noisy_one` | A measure with clear dips at the beeps gets AUC 1.0 and dip 0.8 and ranks above pure noise; an unlogged measure shows as missing | `tune.py measures` picks the measure that shows blinks |
| `test_load_measures_averages_both_eyes` | Each measure (EAR, lid_gap) is the mean of both eyes per frame; a frame with one eye missing is skipped; eye_dark is gone | Fair comparison between measures |
| `test_blink_rate_per_minute_of_face_time_and_per_block` | 10 min with a blink every 4 s and 1 min without a face: 9.0 face minutes, 15 blinks/min, two 5-min blocks; clean data keeps the fixed k | `tune.py rate` counts per minute of face time, not wall time |
| `test_cli_rate_on_the_latest_session_with_ear` | `main(["rate"])` picks the latest session with logged EAR and prints its rate | Blink rate from ordinary sessions |
| `test_cli_rate_without_ear` | Without logged EAR (no signals table) it says what to do | Clear next step |

### `test_report.py`: `analytics/report.py` (HTML, SVG, history.csv)

| Test | What it checks | Why it matters |
|---|---|---|
| `test_thin_keeps_minimum_of_each_bucket` | 10,000 points thin to 100 and keep a one-point drop to 0; short lists stay unchanged | Lost-face moments stay visible on long timelines |
| `test_svg_has_labels_signal_and_markers` | 3 label rectangles, 1 signal line, 2 matched markers, 1 missed, 1 snapshot | The timeline shows what the metrics say |
| `test_svg_signal_is_thinned` | 1,200 points stay 1,200; 5,000 become 2,000 | Report size stays small |
| `test_signal_line_breaks_where_no_face_was_logged` | A 20 s gap without rows splits the confidence line into 2 segments | No straight line drawn across an absence |
| `test_angle_lane_with_screen_range_and_look_away_section` | With head angles: yaw and pitch lines, the calibrated screen range shaded, and the look_away and jitter sections in the HTML | The look_away report |
| `test_history_header_is_migrated_once` | An old 18-column `history.csv` gets the new header once; old rows keep their values with empty new columns | Adding columns doesn't break existing history |
| `test_blink_report_has_ear_lane_beeps_and_rate` | The timeline gets an EAR lane and a tick per beep; matched, missed and false-alarm blinks are marked; the HTML shows the blink-rate error; history.csv gets `rate_error_per_min` | See every blink against its beep |
| `test_comparison_section_for_replayed_scores` | The report has a baseline-vs-full table with one row per method and the LBF time | The comparison is visible in one report |
| `test_html_is_self_contained` | One HTML page with inline SVG, no scripts, no external links, dark mode | Works offline; nothing leaves the Pi |
| `test_write_report_and_history` | The report file name, and `history.csv` with the header once and one row per report | Runs can be compared over time |

### `test_protocol.py`: `analytics/protocol.py` (scripted protocols → `labels`)
A `FakeClock` whose `sleep()` advances time instantly, so a 4-minute protocol runs in milliseconds. Beeps are recorded instead of played. Temporary database.

| Test | What it checks | Why it matters |
|---|---|---|
| `test_presence_yaml_loads` | `presence.yaml` has 8 steps, 236 s, `present`/`absent` labels and a short absence (< 10 s) | The protocol includes the "must NOT fire absent" case |
| `test_bad_protocol_files_give_clear_errors` (5 cases) | Empty steps, a missing label, an unknown label, duration 0 and a negative `prepare_s` each give a clear `ProtocolError` | Mistakes in a YAML file are caught before a run |
| `test_unknown_protocol_lists_available` | A wrong name lists the available protocols | Easy fix for typos |
| `test_full_run_writes_exact_planned_labels` | Labels start after `prepare_s` and follow the planned durations exactly; one beep per step plus "done"; labels carry run and session id | Exact ground truth |
| `test_slow_announcements_dont_shift_later_steps` | Beeps that take 0.7 s each don't move any later step | Fixed schedule from the start: no drift over a long protocol |
| `test_session_and_run_rows` | The run starts and stops its own session "protocol: test"; the run row is `completed` with `grace_s` | Labels, events and signals share one session id |
| `test_ctrl_c_saves_partial_step_and_marks_aborted` | Ctrl+C 2 s into step 3 keeps steps 1–2 plus the 2 s of step 3, marks the run `aborted` and closes the session | Nothing is lost or left open |
| `test_ctrl_c_during_countdown_saves_no_labels` | Ctrl+C before step 1 saves no labels and closes the session | No fake labels from the countdown |
| `test_refuses_when_a_session_is_open` | With your own session open, the run refuses and writes no run row | Doesn't mix protocol labels into a real session |
| `test_tracker_running_uses_health_rows` | No health table → not running; a health row 10 s old → running; 40 s old → not running | Protocols only run when the tracker is recording |
| `test_cli_refuses_without_tracker` | `python -m analytics.protocol presence` exits with 1 and says to start `python -m tracker.main` | Clear next step |
| `test_beep_rings_bell_and_survives_without_aplay` | Without `aplay` the beep is just the terminal bell `\a` | Works on machines without sound |
| `test_add_label_instant` | An instant label (blink) has `ts_end` NULL and no run | For hotkey labels and later the blink protocol |
| `test_look_away_yaml_loads` | `look_away.yaml`: 10 steps, grace 2 s, a 20 s `still` and a glance shorter than 5 s | The protocol has the jitter window and the must-not-fire case |
| `test_beep_step_gaps_are_random_within_range_and_set_the_duration` | 5 beeps give 6 gaps (one after the last), all 2–5 s and not all equal; the same `seed` gives the same gaps | Random but known-length protocol; repeatable when needed |
| `test_beep_step_writes_an_instant_label_at_each_beep` | An instant `blink` label at each beep's exact time; no extra beep when the beep step starts; interval labels still written | Every beep means "blink now", and the truth is exact |
| `test_bad_beep_steps_give_clear_errors` | 0 beeps, gap_s [5, 2], an unknown beep_label, or a missing beep_label give clear errors | Typos in protocol files fail early |
| `test_blink_yaml_loads` | `blink.yaml`: grace 0.8 s, one beep step with 30 `blink` beeps at 2–5 s gaps | The protocol CLAUDE.md describes |
| `test_cue_step_has_every_hold_in_random_order_with_gaps_in_range` | Every hold of every cue becomes one action; gaps are 6–9 s; another seed gives another order | Closures and look-downs can't be anticipated |
| `test_cue_step_warns_beeps_and_writes_an_interval_label_per_action` | Each action is announced ("next: CLOSE your eyes"), starts with one beep and stops with two (0.3 s apart), and writes an interval label exactly from start to stop | Exact ground truth even with eyes shut |
| `test_bad_cue_steps_give_clear_errors` (×5) | Empty cues, a gap shorter than the warning, an unknown cue label, hold 0 and a cue without `say` are refused with a clear message | Protocol mistakes fail at load time |
| `test_perclos_yaml_loads` | `perclos.yaml`: closures of 2, 3, 4 s three times each, three 3 s look-downs, 30 s heavy blinks, 60 s normal blinks, 4–7 min in all | The protocol CLAUDE.md describes, plus the look-down controls |
| `test_pipeline_yaml_loads` | The pipeline protocol: grace 0.8 s, 50 s of natural blinking first (~25 blinks, as many as cued), then 20 s still, look left and right, and 25 beeps labelled `blink` in under 105 s, without "keep your eyes open"; 2.5–3.5 min in total | One ~3.1 min run per Taguchi setting carries every response the study scores, without holding blinks back |
| `test_speaker_runs_espeak_with_the_text_and_cuts_off_the_previous_cue` | espeak-ng gets the text as an argument (no shell); a new cue stops one still being spoken | Spoken cues for a sitting without glasses; the newest cue matters |
| `test_speaker_without_espeak_does_nothing` | Without espeak nothing is started | Works on machines without a speaker |
| `test_runner_speaks_each_step_short_cue_or_its_text` | "Get ready", each step's short `speak` text (or its `say`), then "Done" | Every action is heard, not only beeped |
| `test_pipeline_yaml_has_short_spoken_cues` | The pipeline protocol's spoken cues: Blink normally, Hold still, Turn left, Back, Turn right, Back, Blink once at each beep | Short words, so the cue ends before the action matters |

### `test_labels.py`: `analytics/labels.py` (optional hotkey labeller)
Only the key logic (`LabelRecorder`), with fake timestamps; no keyboard needed.

| Test | What it checks | Why it matters |
|---|---|---|
| `test_toggle_keys_make_intervals` | `a` twice gives one `absent` interval with its length | Away/back with one key |
| `test_blink_is_instant` | `b` gives an instant `blink` label | Blinks have no duration to press |
| `test_overlapping_labels_are_independent` | `look_away` and `drowsy` can overlap | Real situations overlap |
| `test_quit_closes_open_intervals` | `q` closes every open interval at the quit time | No half-open labels |
| `test_unknown_keys_and_help` | Unknown keys and Enter are ignored; `?` shows the key list | Typos don't create labels |
| `test_cli_needs_an_open_session` | Without an open session it exits with 1 and says how to start one | Hotkey labels always belong to a session |

### `test_summaries.py`: `analytics/summaries.py` (minute summaries, kept forever)
Synthetic signals and events in a temporary database (presence and head pose at 10 fps, EAR at 15 fps).

| Test | What it checks | Why it matters |
|---|---|---|
| `test_one_minute_of_head_pose_blinks_and_perclos` | One minute: session id, 60 face and eye seconds, yaw median and percentiles, head speed 1/6 deg/s for 10 deg in 60 s, 3 blinks with median duration, PERCLOS mean/max, 1 closure | Each column is computed from the right rows |
| `test_minutes_without_a_face_get_no_row_and_old_perclos_name_is_read` | A minute without face rows gets no row; PERCLOS logged as `drowsy` (before the rename) is still read | No empty rows; older data still counts |
| `test_look_away_seconds_are_split_across_minutes_and_an_open_one_runs_until_now` | A 20 s look_away over a minute boundary gives 10 s + 10 s; an open one counts until now and is replaced by its final length on the next pass | look_away time per minute is exact |
| `test_a_look_away_never_closed_ends_where_the_face_frames_stop` | A look_away left open because the tracker stopped ends at the last face frame, not now | One stale event can't fill every later minute (it did in the first backfill) |
| `test_head_speed_skips_gaps_and_ignores_frame_jitter` | A 30 deg jump across a 10 s gap isn't speed; ±2 deg jitter every frame averages out to < 0.5 deg/s | Head speed measures movement, not noise |
| `test_summarizer_writes_finished_minutes_once_a_minute` | Only finished minutes, at most once per 60 s; at shutdown (`force`) the unfinished minute too | Live rows appear without losing the last minute |
| `test_backfill_covers_every_day_still_in_signals` | Backfill over three days returns minutes per session and prints them | Saves the data before signals expire |
| `test_signal_logger_runs_the_summarizer_on_stop` | `SignalLogger.stop()` calls the summarizer with `force` | The last minute is written at shutdown |
| `test_from_config_adds_the_summarizer_only_when_enabled` | `analytics.summaries.enabled` switches it on and off | Config controls it |

### `test_signals.py`: `analytics/signals.py` (per-frame signals and health)
A temporary database, a fake clock (`wall = 1,000,000 + mono`) and fake presence results. The last test runs the real `Tracker` and `Pipeline` with a fake camera.

| Test | What it checks | Why it matters |
|---|---|---|
| `test_two_rows_per_frame_with_wall_time_and_latency` | One frame gives `confidence` and `face_h_px` rows with the capture time in wall clock, a 50 ms latency and the session id; nothing reaches the disk before a flush | The raw numbers `tune.py` and `metrics.py` will replay |
| `test_no_face_logs_nothing_but_counts_the_frame` | A frame without a face writes no rows but counts for fps | Decided 2026-12-01: signals only while a face is present |
| `test_headpose_angles_logged_raw_and_smoothed` | Headpose adds 6 rows (raw and smoothed yaw/pitch/roll); `ok: False` adds none | Raw for analysis, smoothed for events |
| `test_both_method_logs_each_methods_angles` | In `both` mode 18 angle rows per frame: plain, `*_baseline` and `*_full` | Both methods are replayable from one run |
| `test_unknown_detectors_are_ignored` | A detector without an extractor counts as a frame but writes nothing | New detectors can be added before their signals are defined |
| `test_batch_is_one_transaction` | 5 s of frames (100 rows) are written with one `executemany` | One disk write per 5 s, never per frame |
| `test_buffer_cap_drops_oldest_and_counts` | 16 rows into a 10-row buffer keep the newest 10 and count 6 as dropped | RAM can't grow if the database is stuck |
| `test_health_row` | 100 frames in 10 s give `fps_face` 10.0; dropped frames, session id, RSS and CPU are recorded; `fps_eye` is NULL without an eye path; an idle interval gives 0 | The 10 s health stats from CLAUDE.md |
| `test_rows_older_than_14_days_are_deleted` | Signals and health rows 15 and 20 days old are deleted; 13 and 1 days old are kept | 14-day retention |
| `test_background_thread_flushes_and_stop_writes_the_rest` | The thread writes signals and health on its own; `stop()` writes the last buffered rows | Nothing is lost on Ctrl+C |
| `test_from_config_disabled_and_enabled` | Disabled or missing config gives no logger; enabled uses the config's intervals and cap | Logging can be switched off |
| `test_config_matches_claude_md` | `config.yaml`: enabled, flush every 5 s, health every 10 s, 14 days | Config and CLAUDE.md can't drift apart |
| `test_tracker_feeds_the_logger` | Frames through the real `Tracker` and `Pipeline` end up as `confidence`/`face_h_px` rows | The wiring in `tracker/main.py` works |
| `test_eye_path_logs_ear_per_eye_and_baseline_once` | Eye frames give `ear_right` and `ear_left` rows; `ear_baseline` once when it is set; a failed fit or no face gives nothing; eye points are never stored; eye frames don't count as face frames | The EAR stream blink.py and tune.py will replay |
| `test_health_has_fps_eye_when_the_eye_path_runs` | 15 fps eye frames next to 10 fps face frames give `fps_eye` 15.0 and `fps_face` 10.0 | Both rates are visible in the health table |
| `test_blink_logs_its_duration_once` | A blink adds one `blink_ms` row; frames without a blink add none | Blink durations next to the EAR rows |
| `test_perclos_logs_perclos_once_a_second_and_each_long_closure` | `perclos` only on frames flagged for logging (and not while it is `None`); one `closure_ms` row per long closure | PERCLOS trend without 15 rows a second |
| `test_eye_path_logs_lid_gap_when_present` | `lid_gap_*` rows are logged next to EAR; an unmeasurable value adds no row; the removed `lower_lid` is not logged | The data `tune.py measures` compares |
| `test_health_rows_carry_the_config_hash` | A health row stores the logger's `config_hash` | Each Taguchi run's health rows can be matched to its settings |
| `test_config_hash_ignores_key_order_and_sees_changes` | The same settings in another key order give the same 10-character hash; a changed `eye_fps` gives another | The hash names settings, not file layout |
| `test_old_health_table_gets_the_config_hash_column` | An existing database's `health` table without `config_hash` gets the column added | Old databases keep working after step 18 |

### `test_headpose.py`: `tracker/detectors/headpose.py` (baseline: angles from YuNet's 5 points)
`face()` builds the 5 points of a model face (eye distance 1, nose depth `k_yaw`, eye-to-mouth height `k_yaw/k_pitch`), rotates it by known angles and projects it, so the right answer is known.

| Test | What it checks | Why it matters |
|---|---|---|
| `test_single_axis_is_recovered_exactly` (6 cases) | Yaw ±30/−45°, pitch 20/−25°, roll 15/−10° come back exactly, and the other two angles stay 0 | The geometry is right |
| `test_roll_is_removed_before_yaw` | Yaw 25° with roll 10° still reads 25° | A tilted head isn't read as a turn |
| `test_distance_and_position_do_not_matter` | The same pose at 3× the size and elsewhere in the image gives identical angles | Sitting closer doesn't change the angles |
| `test_combined_yaw_and_pitch_is_only_approximate` | Yaw + pitch together: signs and pitch right, yaw off by less than 10° (measured 13.9 for 20, 47.9 for 40) | Documents the baseline's known limit |
| `test_unusable_points_give_none` | Eye distance 0 or the mouth above the eyes gives `None` | Garbage points don't become angles |
| `test_detector_reads_presence_points_from_ctx_and_smooths` | No presence or no face gives `ok: False`; the first sample passes the filter unchanged; with noisy points the smoothed yaw varies less than the raw one | Wiring and smoothing |
| `test_pipeline_gives_headpose_the_presence_result` | Headpose without presence is a config error; with both, presence always runs first | `ctx` order |
| `test_outside_screen` | The calibrated range's edges count as on screen; 25° yaw, 30° pitch and −21° yaw are outside | The look_away condition |
| `test_screen_range_uses_corner_medians_plus_margin` | Per-corner medians (a stray 80° frame is ignored), then min/max ± 5° margin | Calibration maths |
| `test_screen_range_needs_samples_per_corner` | Fewer than 5 samples at a corner is an error naming that corner | Face lost during calibration |
| `test_calibration_refuses_when_the_head_hardly_moved` | Corners within 3.5° × 1.3° (the numbers from a first real run nobody followed) are refused; a wide-but-flat screen is fine | Regression: a useless range would make look_away fire constantly |
| `test_save_and_latest_screen_per_method` | Without a table, `latest_screen` gives None (config fallback); saved ranges come back newest first, per method; every calibration is kept with its session id | The camera isn't fixed: the range lives in the database, with its history |
| `test_read_angles_pairs_yaw_and_pitch` | Logged smoothed yaw and pitch of the same frame are paired; raw values and other times are ignored | Calibration reads what the tracker logged |
| `test_calibrate_end_to_end_with_fake_tracker_signals` | A fake head turning to each corner (fake clock, fake signals) gives the expected range, saved to the database (config.yaml untouched); the 0.4 s head travel is skipped; 5 beeps | The whole command without camera or user |
| `test_calibrate_refuses_without_running_tracker` | No angles in the last 10 s gives a clear error | You need the tracker running and to be in view |
| `test_detector_marks_away_only_when_calibrated` | Without a screen range `away` is `None`; with one, 40° is away and 0° isn't | The stream turns red only when it means something |
| `test_solvepnp_recovers_known_poses_including_combined` (8 cases) | The 3D face model projected at known yaw/pitch/roll comes back within 0.1°, also for combined turns (20/15, 40/−20/8, −30/10/−5) | The full method fixes the baseline's combined-turn error |
| `test_full_and_baseline_agree_on_signs` | Positive yaw = nose towards image right in both methods | The two methods can be compared and share one calibration convention |
| `test_distance_and_position_do_not_change_the_angles` | Twice the distance and an off-centre face give the same angles within 0.5° | Sitting further back or to the side doesn't change the angles much |
| `test_previous_pose_as_starting_point_gives_same_answer` | Starting `solvePnP` from the last pose gives the same result | The speed-up doesn't change the answer |
| `test_full_method_runs_lbf_on_the_640x480_frame_every_n_face_frames` | With a fake LBF: called on frames 0, 2, 4 of 6; on the 640x480 gray frame; with the 320x240 box scaled ×2; the pose is reused in between | Cost control and the right resolution |
| `test_full_method_without_face_or_failed_fit` | No face: LBF isn't called; a failed fit gives `ok: False` | No wasted 11 ms, no garbage angles |
| `test_both_method_returns_both_sets_and_events_follow_events_from` | `both` returns `*_baseline` and `*_full`; the plain angles follow `events_from` | One recording compares both methods |
| `test_bad_method_and_missing_lbf_model` | An unknown method is a config error; a missing LBF file names `get_models.sh` | Clear errors |
| `test_calibrate_both_methods_from_the_same_head_movements` | With `both`, one calibration gives each method its own range from its own angles (full measuring 1.5× → wider range), both saved to the database | Each method is judged against its own units |
| `test_calibration_speaks_each_corner` | The calibration says "top left", "top right", "bottom right", "bottom left", then "Done" | Calibrating without reading the screen |
| `test_screen_for_and_calibrated_methods` | `screen_for` picks `screen`/`screen_full`; `both` calibrates both methods | Per-method ranges |
| `test_detector_away_uses_its_own_methods_range` | With `events_from: full`, 25° is "away" by full's range even though baseline's range would allow it | `/stream` uses the right range |

### `test_eyes.py`: `tracker/detectors/eyes.py` (EAR per eye from Face Mesh + open-eye baseline)
`eye()` builds the 6 EAR points of an eye with a known width and opening, so the right EAR is known. `FakeMesh` stands in for the `cv2.dnn` Face Mesh net: it returns 468 points (both eyes set) and a face-score logit, and records the input it got.

| Test | What it checks | Why it matters |
|---|---|---|
| `test_ear_is_opening_over_width` | Opening 9 / width 30 gives EAR 0.3; opening 3 gives 0.1 | The EAR formula (Soukupová & Čech 2016) |
| `test_ear_does_not_depend_on_distance_or_position` | A big near eye and a small far eye with the same shape give the same EAR | Sitting closer or further doesn't look like a blink |
| `test_ear_of_degenerate_eye_is_none` | 6 identical points give `None` | Garbage landmarks don't become a number |
| `test_baseline_is_median_and_ignores_blinks` | 120 s at 15 fps with a closed-eye frame every ~1.7 s: baseline 0.3, ready at 120 s | Blinks don't pull the open-eye baseline down |
| `test_baseline_does_not_count_time_without_face_or_off_screen` | Off-screen samples are skipped and a 40 s gap isn't counted as face time; the 0.15 samples never reach the median | Looking at the lap (narrower eyes) can't lower the baseline |
| `test_baseline_reset_starts_over` | `reset()` clears the value and the progress | Each session calibrates again |
| `test_detector_crops_face_into_model_input_and_maps_points_back` | A red frame becomes a (1, 3, 192, 192) float input with R first, scaled 0..1; EAR per eye 0.3; the eye points are mapped from crop pixels back to frame pixels | The crop, colour order and scaling the model expects |
| `test_detector_reuses_its_buffers` | The crop and input buffers are the same arrays after 3 frames | No allocation per frame on the 15 fps path |
| `test_detector_skips_without_face_box_and_when_model_sees_no_face` | No face box: the model isn't run; a face score of 0.05 gives `ok: False` | No CPU without a face; no EAR from a non-face |
| `test_detector_baseline_ready_once_then_reset` | `baseline_new` is True on exactly one frame; `reset_baseline()` clears it | The baseline is logged once per calibration |
| `test_off_screen_frames_do_not_feed_the_baseline` | With `away: True`, EAR is still measured but the baseline makes no progress | Same rule inside the detector |
| `test_real_model_runs_if_downloaded` | The real `face_landmark.tflite` loads in `cv2.dnn` and runs on a blank frame (skipped if not downloaded) | The model file and OpenCV's TFLite reader work together |
| `test_missing_model_file_gives_a_clear_error` | A missing model file names `get_models` | Easy fix on a fresh checkout |
| `test_lid_gap_is_middle_opening_over_width` | Middle-lid distance 9 / eye width 30 gives 0.3; zero width gives `None` | The `lid_gap` measure |
| `test_crop_matrix_levels_the_eye_line_and_centres_the_face` | A tilted eye line comes out level, at scale 0.8, with the face centre at (96, 96); without an eye line it is the old plain crop | The level crop the model expects |
| `test_detector_returns_lid_gap_and_maps_points_back_when_tilted` | With a tilted crop: lid_gap 0.3 per eye, no `eye_dark` or `lower_lid` any more, and eye points map back to the frame exactly | Overlay points stay right after rotating |

### `test_blink.py`: `tracker/detectors/blink.py` (blinks from EAR dips)
`series()` builds an EAR series at 15 fps with a known open level, optional drift and noise, and closed frames at known times, so the right blinks are known.

| Test | What it checks | Why it matters |
|---|---|---|
| `test_one_blink_with_start_time_and_duration` | A 4-frame dip at 3.0 s gives one blink starting at 2.9–3.1 s, lasting 130–400 ms | The basic rule; the event is timed when the eyes closed |
| `test_single_noisy_frame_is_too_short_and_long_closure_is_not_a_blink` | A 1-frame dip (67 ms) and a 2 s closure give no blink | Blinks are 100–500 ms; longer closures belong to perclos |
| `test_every_blink_found_while_the_open_level_drifts` | Open level drifting 0.27 → 0.19 over 60 s with noise: all 13 blinks found, each within 0.15 s | Why the reference is a rolling median, not a fixed baseline |
| `test_noise_alone_gives_no_blinks` | 120 s of open eyes with noise like the real Face Mesh EAR gives no blinks | No false blinks from landmark noise |
| `test_reference_ignores_dips_and_needs_one_second_of_history` | No reference before 1 s; after a dip the reference is still the open level | Dips don't pull the reference down |
| `test_session_baseline_is_the_fallback_before_history` | With the session baseline as fallback, a blink 0.3 s after start is found | Works from the first second |
| `test_face_gap_cancels_a_dip_in_progress` | A 0.5 s face gap inside a dip gives no blink | No guessing across missing frames |
| `test_hysteresis_one_dip_one_blink` | EAR wobbling just above and below k inside one dip gives one blink, not two | The k + 0.05 release level |
| `test_count_and_process_with_eye_results` | `process()` reads `ctx["eyes"]`, counts blinks; a failed eye frame gives `ok: False` and keeps the count | The detector interface on the eye path |
| `test_invalid_k_is_rejected` | k = 1.2 raises `ValueError` | Config mistakes fail at start-up |
| `test_otsu_cut_splits_two_groups_and_refuses_one` | Shallow (0.03–0.06) and deep (0.20–0.30) trough depths are cut between the groups; one group only, or fewer than 20 troughs, gives `None` | Otsu only sets k when there are clear blinks |
| `test_adaptive_k_finds_each_persons_blinks` (×2) | A person with deep blinks (0.67 × open) and one with shallow blinks (0.82 × open): after warm-up every blink is found, k is learned within 0.6–0.92, `blink_depth` lies between the cut and the real blink depth, no extra blinks | One detector for different eyes, without a hand-set k |
| `test_shallow_blinks_are_missed_with_adaptive_off` | With `adaptive: false` the fixed k 0.8 misses most shallow blinks | Why k is learned |
| `test_blink_depth_is_learned_with_adaptive_off_and_k_stays_fixed` (×2) | With `adaptive: false` k never moves (0.8 and 0.88), but `blink_depth` is learned as with learning on | PERCLOS needs the depth to say what "closed" means |
| `test_fixed_k_until_enough_troughs` | 10 s of open eyes: k stays at the fixed 0.8 and `blink_depth` is `None` | Fallback before there is enough data |

### `test_perclos.py`: `tracker/detectors/perclos.py` (PERCLOS and long closures, data only)
Smoothed EAR at 15 fps with open level 0.25 and blink depth 0.32 given directly, so the closed line (0.186) and every closure are known.

| Test | What it checks | Why it matters |
|---|---|---|
| `test_normal_blinking_gives_low_perclos_and_no_closure` | A 200 ms blink every 5 s for 90 s: PERCLOS ~0.04, no closure | Normal blinking stays low |
| `test_perclos_needs_30_s_of_face_time_and_skips_gaps` | No PERCLOS before 30 s of face time; an 11 s gap without a face isn't counted | PERCLOS is a share of face time, not wall time |
| `test_long_closure_is_reported_with_its_length_and_raises_perclos` | A 12 s closure: one 12000 ms closure, PERCLOS above 0.15, and no event in the result | Data only: closures and PERCLOS are logged, nothing fires |
| `test_short_closure_is_logged_but_a_blink_is_not` | 0.7 s: logged as a 700 ms closure; 0.3 s (a blink): nothing | `closure_ms` only above 500 ms |
| `test_closed_line_follows_my_blink_depth_or_k` | Closed line = open × (1 − 0.8 × blink depth), or open × k before the depth is learned; 0.9 × open is not closed | "80% closed" relative to my own blinks |
| `test_reference_is_held_through_a_long_closure_then_expires` | When blink loses its open level mid-closure, the last one is used for up to 10 s | Long closures are still measured |
| `test_process_reads_blink_results_and_logs_perclos_once_a_second` | `process()` reads `ctx["blink"]`; PERCLOS is flagged for logging about once a second; a failed blink frame or a head off screen gives `ok: False` | The detector interface on the eye path; looking down isn't judged |
| `test_old_event_settings_in_config_are_ignored_and_bad_fraction_rejected` | Old drowsy event keys don't break start-up; `closed_fraction` 0 raises `ValueError` | Config mistakes fail at start-up, stale keys don't |

### `test_filters.py`: `tracker/filters.py` (One-Euro filter)

| Test | What it checks | Why it matters |
|---|---|---|
| `test_still_noise_is_reduced` | Noise with std 2 drops to under 70% (measured 1.25) without bias | Less jitter while still |
| `test_follows_a_fast_turn_faster_than_a_fixed_low_pass` | A 30° step reaches 90% within 0.15 s (measured 0.1 s); the same filter without `beta` needs 0.3 s or more (0.4 s) | Smoothing doesn't make real turns lag |
| `test_first_sample_passes_through_and_gap_restarts` | The first value passes unchanged; after a 2.9 s gap it starts over | No smoothing across a lost face |
| `test_same_or_older_timestamp_returns_last_value` | A repeated or older timestamp returns the last value | No division by zero |

### `test_image_quality.py`: `analytics/image_quality.py` (light meter)
Synthetic frames and a fake camera. No camera, no images saved.

| Test | What it checks | Why it matters |
|---|---|---|
| `test_level_is_the_centre_mean_not_the_border` | The level is the mean of the frame's middle half; the border (dark or bright) doesn't count | The face area decides, not a window or wall at the edge |
| `test_clipped_share_and_grey_frames` | Grey frames work; the share of pixels ≥ 250 is reported | Clipping means the level reads too low |
| `test_no_frames_is_an_error` | No frames raises an error | A dead camera isn't read as a dark room |
| `test_classify_by_boundary_and_clipping` | No boundary → no verdict; above/below the boundary → bright/dim; > 20% clipped → bright | bright/dim comes from my own two setups |
| `test_measure_settles_reads_30_frames_and_restores_the_camera` | ~1 s of frames is discarded, 30 are read, the camera is released and put back to the config's controls | The level is read after the exposure settled; the camera ends on auto |
| `test_camera_is_restored_after_an_error` | A camera error still restores the controls and releases the camera | The camera is never left on the meter's manual exposure |
| `test_meter_uses_a_fixed_exposure_set_in_a_safe_order` | Manual exposure 30 ms, gain 0, `auto_exposure` set first | On auto the camera compensates and the level would say nothing |

### `test_main.py`: `tracker/main.py` (`Tracker` wiring)
A fake clock (`wall = 1,000,000 + mono`) makes the monotonic-to-wall conversion easy to check. Results are fed straight into `handle_result`; the last test runs the real pipeline thread with a fake camera.

| Test | What it checks | Why it matters |
|---|---|---|
| `test_present_event_stored_with_wall_clock_time` | 4 s of face give one `present` row with wall-clock `ts`, source `camera`; 40 frames counted; a log line says "no session" | camera → presence → events → store works end to end |
| `test_backdated_event_converted_with_current_offset` | A `present` that started at monotonic 100 is stored at wall time 1,000,100 | Events keep the real start time, not the confirmation time |
| `test_events_get_the_open_manual_session` | With a session started from the CLI, `present` and `absent` both carry its id | Manual sessions get their events |
| `test_session_change_from_cli_noticed_within_2_s` | A session started in another process is picked up at the next 2 s refresh, with a `present` snapshot, then the real `absent` | The CLI and the tracker are separate processes |
| `test_snapshot_records_camera_state_at_session_start` | A session started while `present` is confirmed gets a `present` camera event at the session's start time, right after `session_start`; only once per session | Every session's timeline starts with the camera's state |
| `test_frames_without_presence_are_counted_but_ignored` | A frame without a presence result counts as a frame and writes nothing | Works with presence disabled |
| `test_look_away_written_at_5_s_and_duration_filled_on_return` | Turning away at 10 s writes nothing for 4.9 s, then `look_away` timed at 10 s with no value; back on screen, its value becomes 12.0 s | Live event first, duration later |
| `test_short_glance_is_not_a_look_away` | 4 s away writes nothing | The 5 s rule |
| `test_look_away_closed_when_face_disappears` | Away at 5 s, face gone at 12 s: the look_away ends at 12 s (7.0 s) when `absent` fires | No look_away left open forever |
| `test_no_look_away_without_calibration` | Without a screen range there's no look_away debouncer and no events, even at 60° | Off until calibrated |
| `test_look_away_uses_the_events_methods_own_range` | With `both` and `events_from: full`, the tracker uses `screen_full` for look_away | Live events use the right range |
| `test_start_runs_pipeline_thread_and_stop_releases_camera` | `start()` runs the pipeline thread with a fake camera and detector; `stop()` stops the thread and the camera | No leaked threads or camera handles |
| `test_eyes_run_on_their_own_thread_and_stop_cleanly` | With an eyes detector, it runs on the eye-path thread with the full frame and a face box, not on the face path; `stop()` ends that thread; `stats()` reports eye frames | The two-rate pipeline is wired up |
| `test_new_session_resets_the_open_eye_baseline` | A new session resets the eye baseline once; frames in the same session don't | Each session calibrates its own open-eye EAR |
| `test_blink_events_written_with_duration_and_cached_session` | A blink result becomes a `blink` event (source camera, value 200 ms, wall-clock start time) in the open session; frames without a blink write nothing | Blinks reach the store; the eye path never refreshes the session itself |
| `test_perclos_results_write_no_event` | A perclos result with a long closure adds no event to the store | PERCLOS is data only (signals table) |
| `test_overrides_set_nested_keys_with_yaml_types` | `--set` values reach nested keys (`camera.controls.auto_exposure`), add new keys, and are typed by YAML (int, float, string, bool); the original config is untouched | Taguchi runs change settings per run |
| `test_bad_overrides_are_refused` | A misspelt section, no `=`, an empty key part, or a key under a plain value raise `ValueError` | A typo fails instead of silently running the wrong settings |
| `test_set_never_writes_config_yaml` | `main(["--set", "pipeline.eye_fps=28"])` hands the override to the `Tracker`; `config.yaml` is byte-for-byte unchanged | Overrides last for one run only |
| `test_unknown_section_exits_with_a_usage_error` | `--set pipline.fps=5` exits with code 2 (argparse usage error) | Clear message on the command line |
| `test_newest_calibration_overrides_config_and_reloads_at_session_start` | A stored calibration beats config.yaml's range; a newer calibration is picked up when the next session starts, not before | Calibrate, start the session, no restart |
| `test_without_a_stored_calibration_config_range_is_used` | With no calibration in the database, config.yaml's range is used and look_away is on | Works before the first calibration |
| `test_reload_updates_the_headpose_detectors_away_flag` | Loading a stored range also sets it in the headpose detector | Its `away` flag (perclos skips those frames) uses the same range as look_away |

### `test_taguchi.py`: `analytics/studies/pipeline/taguchi.py` (Taguchi study runner)
The real `l9.yaml`, temporary results and order files, and fakes for the tracker, protocol, calibration and camera. No camera, no images.

| Test | What it checks | Why it matters |
|---|---|---|
| `test_l9_is_orthogonal` | Each level appears 3 times per column, and every pair of levels of two columns exactly once | That balance is what lets 9 runs estimate each factor's effect |
| `test_design_levels_match_the_plan` | 1920x1080 MJPG fixed; eye 10/15/28, face 5/8/12, downsample 3/6/9, exposure auto/auto/manual; N1–N4 = all 4 combinations of light × glasses, glasses as "on"/"off" text | The design is the one agreed (YAML would read a bare on/off as true/false) |
| `test_unbalanced_array_is_refused` | An array that isn't balanced raises `DesignError` | A typo in the array can't silently bias the study |
| `test_set_args_reach_the_config_with_controls_in_order` | A run's `--set` strings give the expected config; the exposure controls replace the config's whole mapping, `auto_exposure` first | Manual exposure time is refused while auto is on; no control leaks from config into a run |
| `test_order_is_random_and_saved` | The run order is a shuffle of 1–9, the same when read again, different per sitting | Tiredness or daylight can't always hit the same settings; resume keeps the order |
| `test_full_sitting_runs_all_nine_in_order_with_one_calibration` | All 9 runs in the saved order; one calibration before the first protocol; camera restored at the end; 9 result rows; face height = median × downsample | The whole sitting without camera or user |
| `test_aborted_protocol_stops_the_sitting_and_resume_skips_done_runs` | Ctrl+C in run 3 stops the sitting (camera restored); the next start does only the remaining 7, redoing run 3 | A 40 min sitting can be interrupted |
| `test_ctrl_c_at_the_prompt_stops_tracker_and_restores_camera` | Ctrl+C at the "press Enter" prompt ends the sitting and restores the camera | The camera is never left on manual exposure |
| `test_tracker_that_does_not_come_up_is_an_error_and_restores` | If no health row with the run's config hash appears, the tracker is stopped, the camera restored and nothing recorded | A failed start isn't scored as a run |
| `test_unknown_sitting_is_refused` | `N5` raises `DesignError` | Only the four noise conditions exist |
| `test_config_starts_the_camera_on_auto_exposure` | config.yaml's controls start with `auto_exposure: 3`, dynamic framerate 0, gain 0 | The daily tracker always starts on auto, whatever state the camera was left in |
| `test_cli_refuses_while_a_session_is_open` | With a session open, `run` exits with 1 and says so | Each run's protocol needs to start its own session |
| `test_light_is_measured_after_enter_and_before_the_tracker` | The light is measured after the Enter prompt and before the tracker starts, once per run when it matches, and saved as `light_level` | I'm seated facing the camera (the meter reads the middle of the picture) and the camera is still free |
| `test_light_mismatch_is_measured_again_and_the_second_reading_saved` | A dark first reading is measured again after 2 s; a matching second reading runs without a warning or extra question and is the one saved | One moment in front of the camera doesn't stop or mislabel a run |
| `test_persistent_light_mismatch_warns_and_asks_before_running` | Two mismatching readings: one warning (printed and spoken) and a "run anyway" question before the tracker starts | A real light change is caught before the run, not after |
| `test_ctrl_c_at_the_light_question_starts_no_tracker` | Ctrl+C at that question ends the sitting without starting a tracker; camera restored | A wrong light can be fixed before anything is recorded |
| `test_sitting_speaks_run_prompts` | "Run 1 of 9. Press Enter when ready", then "Light bright", and the end of the sitting are spoken | The sitting can be followed by ear |
| `test_redo_runs_only_that_run_and_replaces_the_old_row_after_it_completes` | `run(redo=5)` starts only run 5's settings; the old row becomes `replaced`, the new one counts; status shows 9/9 and "redone [5]" | A bad run can be repeated without losing its record |
| `test_aborted_redo_keeps_the_old_row` | A redo stopped by Ctrl+C leaves the old row completed | An interrupted redo never leaves the run missing |
| `test_redo_of_a_run_not_done_is_refused` | Redoing a run that wasn't done raises an error before any tracker starts | `--redo` can't be used to skip the sitting's order |

### `test_responses.py`: `analytics/studies/pipeline/responses.py` (Taguchi study responses)
A temporary database with the real schemas and one synthetic pipeline-protocol run: 10 beeps (the first 5 and the 8th answered by a blink, two extra blinks), a natural part, a still window with yaw ±1°, two look-aways, presence at the face fps with a 10 s gap, EAR at the eye fps that dips at each answered beep, and health rows. No camera, no images.

| Test | What it checks | Why it matters |
|---|---|---|
| `test_cued_recall_precision_halves_and_extras` | Recall 0.6, first half 1.0, second half 0.2, 2 extras, precision 0.75, cue dip 0.6 | The blink responses match a known answer |
| `test_natural_rate_counts_only_the_natural_part_after_its_warm_up` | 3 blinks in 10–50 s = 4.5/min; the blink at 5 s is left out | The over-counting guard isn't skewed by the threshold's warm-up |
| `test_detection_rate_uses_the_achieved_face_fps` | 190 of 200 s with a face = 0.95 | A setting that can't reach its face fps isn't scored as missing faces |
| `test_reaches_fps_is_false_when_the_eye_path_is_below_90_percent` | 10 of 10 eye fps reaches; 8.5 of 10 doesn't; targets come from the L9 row | The decision rule's hard limit is computed, not guessed |
| `test_eye_gap_p95_and_cost_and_head` | Eye gap p95 100 ms at 10 fps; CPU, temperature, RSS growth; yaw jitter 1°; look-away F1 1.0 | Cost and head-pose columns are the metrics' own numbers |
| `test_dip_separation_clear_dips_vs_none` | Clear wobble and blink groups give 20·log10(gap / std of wobble); one group or too few troughs give none | The tie-breaker follows the CLAUDE.md formula |
| `test_trough_depths_come_from_blink_py` | Three dips give three troughs of depth ~0.2–0.45; a flat signal gives none | The troughs are found by blink.py's own code, as in the tracker |
| `test_reaction_recall_counts_only_blinks_in_the_reaction_window` | Blinks 0.5 s after a beep count; blinks at −0.2, +0.1 or +1.0 s don't | Only answers to a beep are hits |
| `test_reaction_recall_is_zero_for_unrelated_blinks_and_true_for_mixed_ones` | Random blinks score ~0 at a low and a high rate; with 70% real answers added it gives ~0.7 | Firing more often can't raise the score |
| `test_run_row_has_the_corrected_recall` | A scored run has both recalls; blinks at +0.2 s give 0.6 wide and nothing corrected | The old and new columns stay separate |
| `test_parse_confirm` | `N3:2:64,65` gives one row per session; a wrong format is refused | Confirmation runs get the right condition and settings |
| `test_replaced_rows_are_skipped_and_the_file_is_stable` | `replaced` rows are left out; the header is the column list; writing twice gives the same file | A redone run is scored once; reruns are reproducible |

### `test_responses_analysis.py`: `analytics/studies/pipeline/analysis.py` (Taguchi study analysis)
Synthetic `responses.csv` rows over the real L9 design (`l9.yaml`), with effects put in on purpose (e.g. exposure strong, eye fps weak). No database, no camera.

| Test | What it checks | Why it matters |
|---|---|---|
| `test_sn_formulas_and_the_floor` | Larger-is-better and nominal-is-best S/N match their formulas; recall 0 counts as 0.04 | A run with no hit doesn't make S/N infinite |
| `test_main_effects_find_the_strong_factor` | The factor given the strongest effect ranks first, its levels in the right order; a factor with no effect has zero range in recall | The main-effects table points at the right factor |
| `test_anova_sums_add_up_and_the_weakest_is_pooled` | Factor sums of squares add up to the total (orthogonal L9); the weakest is pooled; contributions add to 100% | The ANOVA is computed correctly for a saturated L9 |
| `test_noise_effects_light_and_glasses` | Mean recall by light and by glasses, and their interaction, from N1–N4 | The noise table uses the right sitting for each condition |
| `test_a_row_that_misses_its_fps_is_dropped_even_with_the_best_recall` | Rows that miss their fps are out of the decision, with the reason | The hard limit beats a good-looking recall |
| `test_within_1_db_the_lower_cpu_wins_and_none_passing_is_reported` | S/N within 1 dB: the lower CPU is chosen; with no row ≥ 0.9 the most robust row is reported as a fallback, not as chosen | The decision rule as written in CLAUDE.md |
| `test_cpu_tie_goes_to_dip_separation` | Equal S/N and CPU: the higher dip separation wins | The tie-breaker |
| `test_prediction_combines_best_levels_and_skips_unreachable_ones` | The prediction takes each factor's best level, never a level that mostly missed its fps; the "cheapest" version takes the cheapest level of non-significant factors | The predicted setting can actually run |
| `test_report_and_cli` | The report has all seven parts; the CLI prints it and exits 1 when `responses.csv` is missing | The command works end to end |
| `test_the_corrected_recall_is_the_default_and_the_old_one_is_optional` | The corrected recall is analysed unless the old one is asked for; a value below 0 counts as the floor in S/N | Settings aren't ranked on chance hits |
| `test_level_means_of_another_response` | An effect put on face fps shows there and not on downsample | The face and blink-rate table points at the right factor |

### `test_blink_replay.py`: `analytics/studies/pipeline/blink_replay.py` (blink-detector replay, step 21b)
Synthetic sessions (`SessionData`, no database): open eyes 0.25 with a slow ±1% wobble, deep natural blinks, shallow cued blinks 0.5 s after each beep. No camera, no images.

| Test | What it checks | Why it matters |
|---|---|---|
| `test_study_rows_leave_out_sharp_exposure_and_the_split_is_disjoint` | Rows 2, 3, 4, 6, 7, 8 are used; train and test rows don't overlap and cover them | Sharp runs (no dips in dim light) can't skew the ranking; the check rows are really held out |
| `test_replay_starts_fresh_per_run_and_current_config_reproduces_live` | Replaying the settings that produced the "live" events gives the same score, twice | The replay is faithful and keeps no state between runs |
| `test_a_shallower_fixed_k_catches_shallow_blinks` | Cued dips to 0.84 of open: fixed k 0.75 misses them, k 0.88 finds ≥ 23 of 25; the natural rate stays right | The kind of setting the replay suggests does what it should |
| `test_guard_rejects_unstable_natural_rate_and_too_many_extras` | Spread 2.0 or extras 2× the natural rate fail; exactly 1.5 passes | The over-counting guard as agreed (1.5×) |
| `test_aggregate_per_condition_and_a_setting_that_counts_wobble_fails` | Recall per condition and worst; many extras in one condition fail the guard | A setting can't pass by firing all the time |
| `test_evaluate_ranks_and_suggests_without_writing_config` | A small grid: live, study and current config first, the fixed k 0.88 suggested, the CSV has every setting × part, config untouched | The command end to end; it only suggests (CLAUDE.md) |
| `test_blinks_away_from_the_reaction_window_give_wide_recall_but_no_corrected_recall` | Blinks 0.05 s after each beep: wide recall 1.0, corrected below 0; at 0.5 s both are 1.0 | Settings are ranked on real answers |
| `test_config_diff_names_only_what_changes` | Only changed `config.yaml` keys are suggested; k_range only with learning on, k only with it off | The suggestion is a minimal, readable config change |

### `test_store.py`: `tracker/store.py` (SQLite sessions and events)
Each test gets its own temporary database file (`tmp_path`), so nothing touches `data/seeker.db`.

| Test | What it checks | Why it matters |
|---|---|---|
| `test_creates_schema_with_wal_and_version` | Missing folders are created; the tables exist; WAL mode and `user_version = 1` are set; opening again is harmless | The tracker, API and CLI can share the file, and future schema changes can be detected |
| `test_start_and_stop_session` | Start stores topic, time and `manual`; stop sets end time, `ended_by` and duration | The basic session lifecycle |
| `test_only_one_open_session` | A second start while one is open raises `SessionError` naming the open session; after stop it works | No overlapping sessions |
| `test_two_processes_starting_at_once_only_one_wins` | 8 threads with their own `Store` start at the same time: exactly one succeeds | The database itself enforces it, not just a check in Python |
| `test_stop_without_open_session` | Stop with nothing open raises a clear `SessionError` | Friendly CLI error |
| `test_stop_never_ends_before_start` | A stop time before the start (clock jumped back) is clamped to the start | No negative durations |
| `test_auto_session_without_topic_and_trigger_names` | A session without a topic and the `camera`/`mac` trigger values still work; unknown triggers are rejected | Schema stays valid even though sessions are now manual only |
| `test_events_stored_in_time_order_per_session` | Events come back sorted by `ts` per session; events outside a session are kept with `session_id` NULL; `event_count` is right (including `session_start`) | The timeline for `/sessions/{id}/events` |
| `test_value_keeps_numbers_and_text` | `value` keeps `7.5` as a float and `"distraction"` as text | One column for durations, EAR values and categories |
| `test_event_for_unknown_session_is_rejected` | An event pointing at a session that doesn't exist raises `IntegrityError` | Foreign keys are on |
| `test_list_sessions_newest_first` | Sessions are listed newest first; an unknown id gives `None` | For `GET /sessions` |
| `test_start_and_stop_write_session_events` | `start` writes `session_start` at the start time; `stop` writes `session_end` with value = duration in s | The session events from the CLAUDE.md Events table |
| `test_refused_start_writes_no_event` | A refused second start leaves no `session_start` behind | Session row and its event are one transaction |
| `test_set_event_value_fills_in_later` | An event's value can be filled in after it was written | look_away's duration |

### `test_sessions.py`: `python -m tracker.sessions` (CLI)

| Test | What it checks | Why it matters |
|---|---|---|
| `test_start_then_stop` | `start linear algebra` prints `Started session 1: "linear algebra"`; `stop` prints the topic and the camera event count (session markers not counted); the store has `session_start` and `session_end` | Multi-word topics work |
| `test_second_start_is_refused_with_hint` | A second start exits with 1 and tells you to run `python -m tracker.sessions stop` | Clear next step |
| `test_stop_with_nothing_open` | Exits with 1 and says no session is open | No silent failure |
| `test_start_needs_a_topic` | `start` without a topic is an argument error | Manual sessions always have a name |
| `test_fmt_duration` | 65 s gives `1 min 05 s`; 3 h 7 min gives `3 h 07 min` | Readable output |

### `test_events.py`: `tracker/events.py` (debouncing presence into events)
Only fake timestamps and `True`/`False` readings, mostly at an exact 10 fps (`ts = start + i/10`). Thresholds come from `config.yaml` (`events.presence`): present after 3 s, absent after 10 s, flicker tolerance 0.5 s, gap reset 2 s.

| Test | What it checks | Why it matters |
|---|---|---|
| `test_present_after_3_s_not_before` | 2.9 s of face gives nothing; at 3.0 s exactly one `present`, timed at the first face frame (0.0) | The CLAUDE.md threshold, to the frame |
| `test_no_repeated_events_while_state_holds` | 2 minutes at the desk give a single `present` | Events only on change |
| `test_absent_after_10_s_but_not_after_9_9_s` | Gone 9.9 s then back: no `absent`. Gone 10.1 s: `absent` timed when the face disappeared | The 10 s threshold both ways |
| `test_single_missed_frame_does_not_reset_present_count` | One missed frame inside the first 3 s doesn't restart the count; confidence becomes 30/31 | The detector misses about 0–3% of frames |
| `test_miss_of_half_a_second_does_reset_present_count` | A 0.5 s gap of no face restarts the count from the face's return | The flicker tolerance has a limit |
| `test_single_false_face_frame_does_not_reset_absent_count` | One false face frame while away doesn't delay `absent` | A poster or a reflection can't keep you "present" |
| `test_gap_restarts_the_count_and_does_not_duplicate_events` | A 3 s gap in the data means 1.9 s + 1.9 s never adds up to 3 s; after a long gap with no change, no duplicate `present` | Missing data isn't evidence |
| `test_gap_is_not_counted_as_absence` | 1 s gone, a camera stall, then 5 s gone: no `absent` | A pipeline stall must not look like leaving the desk |
| `test_protocol_timeline_sit_leave_return` | Sit 60 s, leave 30 s, return gives `present` 0 s, `absent` 60 s, `present` 90 s, all with confidence 1.0 | The scripted test that `protocol.py` will run |
| `test_irregular_frame_rate_gives_same_events` | The same timeline at ~5 fps with random jitter gives the same three events, within one frame | Works when the Pi is busy and frames are uneven |
| `test_first_event_can_be_absent` | Starting with nobody there gives `absent` after 10 s | No assumption that you're at the desk when it starts |
| `test_timestamps_must_not_go_backwards` | A repeated timestamp is fine; a backwards one raises `ValueError` | Catches clock or ordering bugs early |
| `test_invalid_thresholds_are_rejected` | A threshold of 0 raises `ValueError` | A bad config fails loudly |
| `test_config_matches_claude_md_thresholds` | `config.yaml` has 3 s and 10 s, the tolerance is between 0 and 3 s, and the gap is positive | Config and CLAUDE.md can't drift apart |
| `test_look_away_debouncer_thresholds_from_config` | `events.look_away`: 5 s away, 1 s back; a 5 s turn gives `look_away` timed at the turn and `look_back` at the return | The CLAUDE.md rule |
| `test_returning_during_threshold_window_never_fires_late_event` | Gone 9.5, 9.7 or 9.9 s then back: no `absent` | Regression: the first version fired `absent` while the face was already back, because the flicker window stretched the run past 10 s |

### `test_api.py`: `tracker/api.py` (`/stream` MJPEG endpoint)
No camera and no web server: the stream generator gets a `FakePipe` (a new synthetic 320x240 frame on every call) and a `FakeRequest` that can simulate the browser closing. The endpoint tests send requests straight into the ASGI app with the `call()` helper (no `httpx` needed), using a temporary store so your real `data/seeker.db` is never touched.

| Test | What it checks | Why it matters |
|---|---|---|
| `test_parts_are_valid_320x240_jpegs` | Each part has the `--frame` boundary, a correct `Content-Length`, a JPEG start marker, and decodes back to 320x240 | Browsers only show MJPEG if this format is exact |
| `test_stops_when_client_disconnects_and_counts_clients` | Encoding stops when the client leaves, and the client count goes back to 0 | "Encode only while a client is connected" |
| `test_no_new_frame_means_nothing_is_encoded` | The same frame number is encoded only once | No CPU spent re-encoding an unchanged frame |
| `test_stream_ends_when_server_shuts_down` | When the shutdown flag is set, the stream ends by itself even though the client is still connected | Ctrl+C on uvicorn used to hang forever while a browser tab was open |
| `test_shutdown_hook_sets_flag_and_calls_previous_handler` | The signal hook sets the flag **and** still calls uvicorn's own handler | uvicorn still shuts down normally; we only add the flag |
| `test_stream_refuses_other_devices_on_the_network` | A request from `192.168.1.42` gets HTTP 403 | The camera view isn't open to the whole Wi-Fi |
| `test_sessions_list_newest_first_with_readable_times` | `GET /sessions` lists the open session first; times come as Unix seconds and as readable local time; `camera_events` doesn't count the `session_start`/`session_end` markers; an open session has `open: true` and no end | What you see at `http://localhost:8000/sessions` |
| `test_sessions_limit` | `?limit=1` returns only the newest session | Keeps the list short once there are months of sessions |
| `test_session_events_in_time_order` | `GET /sessions/{id}/events` returns the session and its events in order: `session_start`, camera events, `session_end` with the duration; each with an `HH:MM:SS` time | The timeline of one session |
| `test_unknown_or_invalid_session_id` | An unknown id gives 404 "session 99 not found"; `/sessions/abc/events` gives 422 | Clear errors instead of empty answers |
| `test_session_data_is_private_to_the_pi` | `/sessions`, `/sessions/{id}/events` and `/stream` all give 403 to `192.168.1.42`; IPv6 localhost (`::1`) is allowed | Session data stays on the Pi |
| `test_overlay_draws_box_on_client_copy_only` | A face result draws a green box in the streamed JPEG, while the pipeline's own frame stays black | Drawing never leaks into what the detectors see |
| `test_overlay_without_face_writes_label_and_no_box` | With no face, only a small "no face" label is drawn; with no presence detector, nothing is drawn | The debug view is honest when nobody is there |
| `test_overlay_draws_head_direction_and_angles` | With headpose, an orange line points from the nose in the turn direction, and the angles are printed at the bottom | See the angles live in `/stream` |
| `test_overlay_draws_eye_points_scaled_and_ear_text` | The 12 eye points (full-frame pixels) are drawn at half scale, with an EAR line above the angles; a failed fit draws nothing | See EAR and the landmarks live in `/stream` |
| `test_overlay_shows_blink_count_top_right` | With blink on, a counter is drawn top right; with blink off, nothing | Count your blinks live in `/stream` |
| `test_overlay_shows_lid_gap_and_the_blink_k` | A `gap …` line, and `k 0.87 learned` when blink reports its k, appear above the EAR line; with nothing to show, no line | See which threshold blink uses right now |
| `test_overlay_shows_perclos_and_turns_red_on_a_long_closure` | "PERCLOS 4%" in cyan under the blink counter; red with "closed 1.2s" during a closure > 500 ms; nothing with perclos off | Watch PERCLOS and closures live |

### `test_capture.py`: `tracker/capture.py` (single-slot `Camera`)
Uses `FakeCapture`, a stand-in for `cv2.VideoCapture` whose frames are tiny 8x6 arrays filled with the frame number. Most tests drive the capture by hand (`_capture_once()`) instead of starting the thread, so the results don't depend on timing.

| Test | What it checks | Why it matters |
|---|---|---|
| `test_no_frame_before_first_capture` | `get_latest()` returns `None` before any frame arrives | Callers must handle "no frame yet" instead of reading an empty buffer |
| `test_slot_keeps_only_newest_and_counts_dropped` | After 3 captures, only frame 3 is returned, and 2 frames count as dropped | The core single-slot rule: old frames are overwritten, never queued |
| `test_reading_twice_does_not_count_as_dropped` | Reading the same frame twice isn't a drop; `stats()` is exact | Keeps the dropped-frame number honest |
| `test_get_latest_copies_into_callers_buffer` | Returns the caller's own `out` array, not the internal slot, and the copy survives the next capture | The capture thread can't change a frame while the pipeline is using it |
| `test_buffers_are_reused_not_reallocated` | The same two buffers are used across 20 captures | No allocation per frame, so memory stays flat |
| `test_thread_runs_and_stops_cleanly` | The real background thread delivers a frame, then `stop()` joins it and releases the camera | No leaked threads or camera handles |
| `test_camera_settings_merge_config_over_defaults_and_check_values` | config.yaml `camera:` over the defaults (640x480 YUYV, 30 fps, 2 buffers); a bad fourcc or fps 0 raises `ValueError` | Settings come from config, mistakes fail at start-up |
| `test_open_camera_applies_format_size_fps_then_controls_in_order` | fourcc, size, fps and 2 driver buffers are set; V4L2 controls go to `v4l2-ctl` one at a time, in the given order | Controls depend on each other (exposure time is refused while auto-exposure is on) |
| `test_open_camera_refuses_a_size_the_camera_does_not_give` | Asking for 1920x1080 when the camera gives 640x480 raises and releases the camera | No silent fallback to another size |
| `test_a_refused_control_is_reported_but_does_not_stop_the_camera` | A control `v4l2-ctl` refuses is printed and returned, the camera still opens | A camera without a control still works |
| `test_camera_from_config_has_the_capture_shape` | `Camera.from_config` takes size, fourcc, fps and buffers; `shape` is (1080, 1920, 3) | The paths size their buffers to the capture |

### `test_pipeline.py`: `tracker/pipeline.py` (downscale + grayscale, eye path)
Uses `FakeCamera`, a stand-in for `Camera.get_latest(out)` that returns a 64x48 random frame whose values change with each frame number.

| Test | What it checks | Why it matters |
|---|---|---|
| `test_no_frame_returns_none` | `step()` returns `None` when the camera has no frame yet | The loop must cope with start-up |
| `test_output_shapes_and_values` | `small` is (h, w, 3) and `gray` is (h, w), both `uint8`, and both match OpenCV's own `resize(INTER_AREA)` and `cvtColor` exactly | Writing into `dst=` buffers gives the same result as the normal calls |
| `test_same_frame_is_not_processed_twice` | Calling `step()` again without a new frame returns `None` | No CPU wasted on repeated frames |
| `test_reuse_writes_into_the_same_buffers` | After 5 frames, `frame`, `small` and `gray` are the same array objects and hold the newest result | `dst=` really writes in place; nothing is allocated per frame |
| `test_alloc_mode_makes_new_arrays_each_frame` | Alloc mode gets a new array every frame | Proves the comparison mode really allocates, so the comparison is fair |
| `test_config_has_pipeline_settings` | fps within 5–10, processing size 320x240 = 640x480 / downsample 2 | The CLAUDE.md budget and today's size |
| `test_processing_size_is_capture_size_over_downsample` | 1920x1080 / 3, 6, 12 = 640x360, 320x180, 160x90; without `downsample` the older width/height; a ratio below 1 is refused | The Taguchi study's downsampling factor |
| `test_copy_small_returns_a_copy_and_seq` | `copy_small(out)` returns `(0, {})` before the first frame, then `(seq, results)`, and fills the caller's own array | The stream reads a consistent copy, never the live array |
| `test_background_thread_processes_and_stops` | `start(fps)` processes frames in a thread, and `stop()` ends it | The API can run the pipeline and shut it down cleanly |
| `test_detectors_run_on_small_frame_and_results_match_published_frame` | A fake detector gets every 320x240 frame with its timestamp, and `copy_small` returns results computed from exactly the frame it returns | The face box in the stream always belongs to the frame it's drawn on |
| `test_load_detectors_only_loads_enabled_ones` | Disabled or missing config loads nothing; an unknown detector name is an error | "Load only the detectors enabled in config.yaml" (CLAUDE.md) |
| `test_config_enables_presence_with_a_model` | `config.yaml` enables presence with an `.onnx` model and a threshold between 0 and 1 | Guards the config |
| `test_opencv_threads_option` | `config.yaml` sets `pipeline.opencv_threads` to 1–4, and `apply_opencv_threads` sets OpenCV's thread count (`None` leaves it unchanged) | Keeps the measured CPU saving from silently disappearing |
| `test_full_frame_reaches_detectors_but_is_not_published` | Detectors get the 640x480 frame in `ctx["_frame"]`; it isn't in the published results | LBF gets enough pixels; the frame never reaches the stream or logger |
| `test_on_result_callbacks_get_each_result_and_errors_dont_stop_the_pipeline` | Every `on_result` callback gets each frame's result; one that raises is printed and the others still run | A bug in events or sessions can't stop frame processing |
| `test_eye_path_uses_face_box_scaled_to_full_frame` | `EyePath` gives the eye detector the full frame and the face path's box scaled x2, plus the head's `away`; a repeated camera frame isn't processed; the eye result reaches `copy_small` | The fast path uses the slow path's face box |
| `test_eye_path_runs_faster_than_face_path_on_the_latest_box` | One face-path frame, three eye-path frames: the eye detector runs on all three; stats count them | Two rates on one camera slot |
| `test_eye_path_skips_without_a_recent_face` | No face, or a box 4 s older than the frame: the eye detector doesn't run; ms stats stay empty | No landmarks on a stale or missing box |
| `test_split_detectors_and_eyes_need_presence` | `split_detectors` separates face and eye detectors; eyes without presence is an error | Config mistakes fail at start-up |
| `test_eye_path_passes_the_eye_line_scaled_to_the_full_frame` | The eye detector gets YuNet's two eye centres scaled to the full frame as `eye_line` | Needed to level the eye crop |
| `test_blink_runs_on_the_eye_path_after_eyes_and_needs_eyes` | `blink` is loaded after `eyes` on the eye path; blink without eyes is an error | Blink reads the EAR that eyes produced in the same frame |
| `test_perclos_runs_last_on_the_eye_path_and_needs_blink` | `perclos` is loaded after `blink` on the eye path; perclos without blink is an error | Perclos reads blink's open level and blink depth from the same frame |

## Latest results

**2026-12-20**: Raspberry Pi 4, Python 3.13.5, pytest 9.2.0, YuNet and Face Mesh models present: **383 passed in 14.74 s**

```
tests/test_api.py::test_parts_are_valid_320x240_jpegs PASSED             [  0%]
tests/test_api.py::test_stops_when_client_disconnects_and_counts_clients PASSED [  0%]
tests/test_api.py::test_no_new_frame_means_nothing_is_encoded PASSED     [  0%]
tests/test_api.py::test_stream_ends_when_server_shuts_down PASSED        [  1%]
tests/test_api.py::test_shutdown_hook_sets_flag_and_calls_previous_handler PASSED [  1%]
tests/test_api.py::test_stream_refuses_other_devices_on_the_network PASSED [  1%]
tests/test_api.py::test_overlay_draws_box_on_client_copy_only PASSED     [  1%]
tests/test_api.py::test_overlay_without_face_writes_label_and_no_box PASSED [  2%]
tests/test_api.py::test_sessions_list_newest_first_with_readable_times PASSED [  2%]
tests/test_api.py::test_sessions_limit PASSED                            [  2%]
tests/test_api.py::test_session_events_in_time_order PASSED              [  2%]
tests/test_api.py::test_unknown_or_invalid_session_id PASSED             [  3%]
tests/test_api.py::test_session_data_is_private_to_the_pi PASSED         [  3%]
tests/test_api.py::test_overlay_draws_head_direction_and_angles PASSED   [  3%]
tests/test_api.py::test_overlay_draws_eye_points_scaled_and_ear_text PASSED [  3%]
tests/test_api.py::test_overlay_shows_blink_count_top_right PASSED       [  4%]
tests/test_api.py::test_overlay_shows_lid_gap_and_the_blink_k PASSED     [  4%]
tests/test_api.py::test_overlay_shows_perclos_and_turns_red_on_a_long_closure PASSED [  4%]
tests/test_blink.py::test_one_blink_with_start_time_and_duration PASSED  [  4%]
tests/test_blink.py::test_single_noisy_frame_is_too_short_and_long_closure_is_not_a_blink PASSED [  5%]
tests/test_blink.py::test_every_blink_found_while_the_open_level_drifts PASSED [  5%]
tests/test_blink.py::test_noise_alone_gives_no_blinks PASSED             [  5%]
tests/test_blink.py::test_reference_ignores_dips_and_needs_one_second_of_history PASSED [  6%]
tests/test_blink.py::test_session_baseline_is_the_fallback_before_history PASSED [  6%]
tests/test_blink.py::test_face_gap_cancels_a_dip_in_progress PASSED      [  6%]
tests/test_blink.py::test_hysteresis_one_dip_one_blink PASSED            [  6%]
tests/test_blink.py::test_count_and_process_with_eye_results PASSED      [  7%]
tests/test_blink.py::test_invalid_k_is_rejected PASSED                   [  7%]
tests/test_blink.py::test_otsu_cut_splits_two_groups_and_refuses_one PASSED [  7%]
tests/test_blink.py::test_adaptive_k_finds_each_persons_blinks[0.3-0.2] PASSED [  7%]
tests/test_blink.py::test_adaptive_k_finds_each_persons_blinks[0.2-0.165] PASSED [  8%]
tests/test_blink.py::test_shallow_blinks_are_missed_with_adaptive_off PASSED [  8%]
tests/test_blink.py::test_blink_depth_is_learned_with_adaptive_off_and_k_stays_fixed[0.8] PASSED [  8%]
tests/test_blink.py::test_blink_depth_is_learned_with_adaptive_off_and_k_stays_fixed[0.88] PASSED [  8%]
tests/test_blink.py::test_fixed_k_until_enough_troughs PASSED            [  9%]
tests/test_blink_replay.py::test_study_rows_leave_out_sharp_exposure_and_the_split_is_disjoint PASSED [  9%]
tests/test_blink_replay.py::test_replay_starts_fresh_per_run_and_current_config_reproduces_live PASSED [  9%]
tests/test_blink_replay.py::test_a_shallower_fixed_k_catches_shallow_blinks PASSED [  9%]
tests/test_blink_replay.py::test_guard_rejects_unstable_natural_rate_and_too_many_extras PASSED [ 10%]
tests/test_blink_replay.py::test_aggregate_per_condition_and_a_setting_that_counts_wobble_fails PASSED [ 10%]
tests/test_blink_replay.py::test_evaluate_ranks_and_suggests_without_writing_config PASSED [ 10%]
tests/test_blink_replay.py::test_config_diff_names_only_what_changes PASSED [ 10%]
tests/test_blink_replay.py::test_blinks_away_from_the_reaction_window_give_wide_recall_but_no_corrected_recall PASSED [ 11%]
tests/test_capture.py::test_no_frame_before_first_capture PASSED         [ 11%]
tests/test_capture.py::test_slot_keeps_only_newest_and_counts_dropped PASSED [ 11%]
tests/test_capture.py::test_reading_twice_does_not_count_as_dropped PASSED [ 12%]
tests/test_capture.py::test_get_latest_copies_into_callers_buffer PASSED [ 12%]
tests/test_capture.py::test_buffers_are_reused_not_reallocated PASSED    [ 12%]
tests/test_capture.py::test_thread_runs_and_stops_cleanly PASSED         [ 12%]
tests/test_capture.py::test_camera_settings_merge_config_over_defaults_and_check_values PASSED [ 13%]
tests/test_capture.py::test_open_camera_applies_format_size_fps_then_controls_in_order PASSED [ 13%]
tests/test_capture.py::test_open_camera_refuses_a_size_the_camera_does_not_give PASSED [ 13%]
tests/test_capture.py::test_a_refused_control_is_reported_but_does_not_stop_the_camera PASSED [ 13%]
tests/test_capture.py::test_camera_from_config_has_the_capture_shape PASSED [ 14%]
tests/test_events.py::test_present_after_3_s_not_before PASSED           [ 14%]
tests/test_events.py::test_no_repeated_events_while_state_holds PASSED   [ 14%]
tests/test_events.py::test_absent_after_10_s_but_not_after_9_9_s PASSED  [ 14%]
tests/test_events.py::test_single_missed_frame_does_not_reset_present_count PASSED [ 15%]
tests/test_events.py::test_miss_of_half_a_second_does_reset_present_count PASSED [ 15%]
tests/test_events.py::test_single_false_face_frame_does_not_reset_absent_count PASSED [ 15%]
tests/test_events.py::test_gap_restarts_the_count_and_does_not_duplicate_events PASSED [ 15%]
tests/test_events.py::test_gap_is_not_counted_as_absence PASSED          [ 16%]
tests/test_events.py::test_protocol_timeline_sit_leave_return PASSED     [ 16%]
tests/test_events.py::test_irregular_frame_rate_gives_same_events PASSED [ 16%]
tests/test_events.py::test_first_event_can_be_absent PASSED              [ 16%]
tests/test_events.py::test_timestamps_must_not_go_backwards PASSED       [ 17%]
tests/test_events.py::test_invalid_thresholds_are_rejected PASSED        [ 17%]
tests/test_events.py::test_config_matches_claude_md_thresholds PASSED    [ 17%]
tests/test_events.py::test_returning_during_threshold_window_never_fires_late_event PASSED [ 18%]
tests/test_events.py::test_look_away_debouncer_thresholds_from_config PASSED [ 18%]
tests/test_eyes.py::test_ear_is_opening_over_width PASSED                [ 18%]
tests/test_eyes.py::test_ear_does_not_depend_on_distance_or_position PASSED [ 18%]
tests/test_eyes.py::test_ear_of_degenerate_eye_is_none PASSED            [ 19%]
tests/test_eyes.py::test_baseline_is_median_and_ignores_blinks PASSED    [ 19%]
tests/test_eyes.py::test_baseline_does_not_count_time_without_face_or_off_screen PASSED [ 19%]
tests/test_eyes.py::test_baseline_reset_starts_over PASSED               [ 19%]
tests/test_eyes.py::test_detector_crops_face_into_model_input_and_maps_points_back PASSED [ 20%]
tests/test_eyes.py::test_detector_reuses_its_buffers PASSED              [ 20%]
tests/test_eyes.py::test_detector_skips_without_face_box_and_when_model_sees_no_face PASSED [ 20%]
tests/test_eyes.py::test_detector_baseline_ready_once_then_reset PASSED  [ 20%]
tests/test_eyes.py::test_off_screen_frames_do_not_feed_the_baseline PASSED [ 21%]
tests/test_eyes.py::test_real_model_runs_if_downloaded PASSED            [ 21%]
tests/test_eyes.py::test_missing_model_file_gives_a_clear_error PASSED   [ 21%]
tests/test_eyes.py::test_lid_gap_is_middle_opening_over_width PASSED     [ 21%]
tests/test_eyes.py::test_crop_matrix_levels_the_eye_line_and_centres_the_face PASSED [ 22%]
tests/test_eyes.py::test_detector_returns_lid_gap_and_maps_points_back_when_tilted PASSED [ 22%]
tests/test_filters.py::test_still_noise_is_reduced PASSED                [ 22%]
tests/test_filters.py::test_follows_a_fast_turn_faster_than_a_fixed_low_pass PASSED [ 22%]
tests/test_filters.py::test_first_sample_passes_through_and_gap_restarts PASSED [ 23%]
tests/test_filters.py::test_same_or_older_timestamp_returns_last_value PASSED [ 23%]
tests/test_headpose.py::test_single_axis_is_recovered_exactly[yaw-30] PASSED [ 23%]
tests/test_headpose.py::test_single_axis_is_recovered_exactly[yaw--45] PASSED [ 24%]
tests/test_headpose.py::test_single_axis_is_recovered_exactly[pitch-20] PASSED [ 24%]
tests/test_headpose.py::test_single_axis_is_recovered_exactly[pitch--25] PASSED [ 24%]
tests/test_headpose.py::test_single_axis_is_recovered_exactly[roll-15] PASSED [ 24%]
tests/test_headpose.py::test_single_axis_is_recovered_exactly[roll--10] PASSED [ 25%]
tests/test_headpose.py::test_roll_is_removed_before_yaw PASSED           [ 25%]
tests/test_headpose.py::test_distance_and_position_do_not_matter PASSED  [ 25%]
tests/test_headpose.py::test_combined_yaw_and_pitch_is_only_approximate PASSED [ 25%]
tests/test_headpose.py::test_unusable_points_give_none PASSED            [ 26%]
tests/test_headpose.py::test_detector_reads_presence_points_from_ctx_and_smooths PASSED [ 26%]
tests/test_headpose.py::test_pipeline_gives_headpose_the_presence_result PASSED [ 26%]
tests/test_headpose.py::test_outside_screen PASSED                       [ 26%]
tests/test_headpose.py::test_screen_range_uses_corner_medians_plus_margin PASSED [ 27%]
tests/test_headpose.py::test_screen_range_needs_samples_per_corner PASSED [ 27%]
tests/test_headpose.py::test_save_and_latest_screen_per_method PASSED    [ 27%]
tests/test_headpose.py::test_read_angles_pairs_yaw_and_pitch PASSED      [ 27%]
tests/test_headpose.py::test_calibrate_end_to_end_with_fake_tracker_signals PASSED [ 28%]
tests/test_headpose.py::test_calibrate_refuses_without_running_tracker PASSED [ 28%]
tests/test_headpose.py::test_detector_marks_away_only_when_calibrated PASSED [ 28%]
tests/test_headpose.py::test_calibration_refuses_when_the_head_hardly_moved PASSED [ 28%]
tests/test_headpose.py::test_solvepnp_recovers_known_poses_including_combined[30-0-0] PASSED [ 29%]
tests/test_headpose.py::test_solvepnp_recovers_known_poses_including_combined[-45-0-0] PASSED [ 29%]
tests/test_headpose.py::test_solvepnp_recovers_known_poses_including_combined[0-20-0] PASSED [ 29%]
tests/test_headpose.py::test_solvepnp_recovers_known_poses_including_combined[0--25-0] PASSED [ 30%]
tests/test_headpose.py::test_solvepnp_recovers_known_poses_including_combined[0-0-15] PASSED [ 30%]
tests/test_headpose.py::test_solvepnp_recovers_known_poses_including_combined[20-15-0] PASSED [ 30%]
tests/test_headpose.py::test_solvepnp_recovers_known_poses_including_combined[40--20-8] PASSED [ 30%]
tests/test_headpose.py::test_solvepnp_recovers_known_poses_including_combined[-30-10--5] PASSED [ 31%]
tests/test_headpose.py::test_full_and_baseline_agree_on_signs PASSED     [ 31%]
tests/test_headpose.py::test_distance_and_position_do_not_change_the_angles PASSED [ 31%]
tests/test_headpose.py::test_previous_pose_as_starting_point_gives_same_answer PASSED [ 31%]
tests/test_headpose.py::test_full_method_runs_lbf_on_the_640x480_frame_every_n_face_frames PASSED [ 32%]
tests/test_headpose.py::test_full_method_without_face_or_failed_fit PASSED [ 32%]
tests/test_headpose.py::test_both_method_returns_both_sets_and_events_follow_events_from PASSED [ 32%]
tests/test_headpose.py::test_bad_method_and_missing_lbf_model PASSED     [ 32%]
tests/test_headpose.py::test_calibrate_both_methods_from_the_same_head_movements PASSED [ 33%]
tests/test_headpose.py::test_screen_for_and_calibrated_methods PASSED    [ 33%]
tests/test_headpose.py::test_detector_away_uses_its_own_methods_range PASSED [ 33%]
tests/test_headpose.py::test_calibration_speaks_each_corner PASSED       [ 33%]
tests/test_image_quality.py::test_level_is_the_centre_mean_not_the_border PASSED [ 34%]
tests/test_image_quality.py::test_clipped_share_and_grey_frames PASSED   [ 34%]
tests/test_image_quality.py::test_no_frames_is_an_error PASSED           [ 34%]
tests/test_image_quality.py::test_classify_by_boundary_and_clipping PASSED [ 34%]
tests/test_image_quality.py::test_measure_settles_reads_30_frames_and_restores_the_camera PASSED [ 35%]
tests/test_image_quality.py::test_camera_is_restored_after_an_error PASSED [ 35%]
tests/test_image_quality.py::test_meter_uses_a_fixed_exposure_set_in_a_safe_order PASSED [ 35%]
tests/test_labels.py::test_toggle_keys_make_intervals PASSED             [ 36%]
tests/test_labels.py::test_blink_is_instant PASSED                       [ 36%]
tests/test_labels.py::test_overlapping_labels_are_independent PASSED     [ 36%]
tests/test_labels.py::test_quit_closes_open_intervals PASSED             [ 36%]
tests/test_labels.py::test_unknown_keys_and_help PASSED                  [ 37%]
tests/test_labels.py::test_cli_needs_an_open_session PASSED              [ 37%]
tests/test_main.py::test_present_event_stored_with_wall_clock_time PASSED [ 37%]
tests/test_main.py::test_backdated_event_converted_with_current_offset PASSED [ 37%]
tests/test_main.py::test_events_get_the_open_manual_session PASSED       [ 38%]
tests/test_main.py::test_session_change_from_cli_noticed_within_2_s PASSED [ 38%]
tests/test_main.py::test_snapshot_records_camera_state_at_session_start PASSED [ 38%]
tests/test_main.py::test_frames_without_presence_are_counted_but_ignored PASSED [ 38%]
tests/test_main.py::test_start_runs_pipeline_thread_and_stop_releases_camera PASSED [ 39%]
tests/test_main.py::test_look_away_written_at_5_s_and_duration_filled_on_return PASSED [ 39%]
tests/test_main.py::test_short_glance_is_not_a_look_away PASSED          [ 39%]
tests/test_main.py::test_look_away_closed_when_face_disappears PASSED    [ 39%]
tests/test_main.py::test_no_look_away_without_calibration PASSED         [ 40%]
tests/test_main.py::test_look_away_uses_the_events_methods_own_range PASSED [ 40%]
tests/test_main.py::test_eyes_run_on_their_own_thread_and_stop_cleanly PASSED [ 40%]
tests/test_main.py::test_new_session_resets_the_open_eye_baseline PASSED [ 40%]
tests/test_main.py::test_blink_events_written_with_duration_and_cached_session PASSED [ 41%]
tests/test_main.py::test_perclos_results_write_no_event PASSED           [ 41%]
tests/test_main.py::test_overrides_set_nested_keys_with_yaml_types PASSED [ 41%]
tests/test_main.py::test_bad_overrides_are_refused[pipline.fps=5] PASSED [ 42%]
tests/test_main.py::test_bad_overrides_are_refused[pipeline.fps] PASSED  [ 42%]
tests/test_main.py::test_bad_overrides_are_refused[pipeline..fps=5] PASSED [ 42%]
tests/test_main.py::test_bad_overrides_are_refused[pipeline.fps.x=5] PASSED [ 42%]
tests/test_main.py::test_set_never_writes_config_yaml PASSED             [ 43%]
tests/test_main.py::test_unknown_section_exits_with_a_usage_error PASSED [ 43%]
tests/test_main.py::test_newest_calibration_overrides_config_and_reloads_at_session_start PASSED [ 43%]
tests/test_main.py::test_without_a_stored_calibration_config_range_is_used PASSED [ 43%]
tests/test_main.py::test_reload_updates_the_headpose_detectors_away_flag PASSED [ 44%]
tests/test_metrics.py::test_prf_known_values PASSED                      [ 44%]
tests/test_metrics.py::test_percentile_known_values PASSED               [ 44%]
tests/test_metrics.py::test_perfect_match PASSED                         [ 44%]
tests/test_metrics.py::test_window_edges_with_grace PASSED               [ 45%]
tests/test_metrics.py::test_two_detections_near_one_expected_give_one_match_one_false_alarm PASSED [ 45%]
tests/test_metrics.py::test_wrong_type_does_not_match PASSED             [ 45%]
tests/test_metrics.py::test_pairs_keep_time_order_and_minimise_total_offset PASSED [ 45%]
tests/test_metrics.py::test_expected_events_from_the_presence_protocol PASSED [ 46%]
tests/test_metrics.py::test_first_label_and_short_states_expect_nothing PASSED [ 46%]
tests/test_metrics.py::test_adjacent_same_labels_merge_for_duration PASSED [ 46%]
tests/test_metrics.py::test_score_latency_and_false_alarms_per_hour PASSED [ 46%]
tests/test_metrics.py::test_cost_from_health_rows PASSED                 [ 47%]
tests/test_metrics.py::test_score_presence_ignores_snapshot_and_events_outside_labels PASSED [ 47%]
tests/test_metrics.py::test_more_matches_beat_smaller_offsets PASSED     [ 47%]
tests/test_metrics.py::test_look_away_expected_events_from_the_protocol PASSED [ 48%]
tests/test_metrics.py::test_still_and_present_both_count_as_on_screen PASSED [ 48%]
tests/test_metrics.py::test_label_durations_merge_adjacent_runs PASSED   [ 48%]
tests/test_metrics.py::test_jitter_known_values PASSED                   [ 48%]
tests/test_metrics.py::test_score_look_away_with_durations_and_presence_events_ignored PASSED [ 49%]
tests/test_metrics.py::test_score_all_scores_only_labelled_detectors PASSED [ 49%]
tests/test_metrics.py::test_replay_finds_look_aways_with_durations PASSED [ 49%]
tests/test_metrics.py::test_replay_short_glance_and_face_loss PASSED     [ 49%]
tests/test_metrics.py::test_compare_uses_each_methods_own_angles_and_range PASSED [ 50%]
tests/test_metrics.py::test_blink_window_is_the_beep_step PASSED         [ 50%]
tests/test_metrics.py::test_blink_score_with_reaction_time_tolerance_and_rate_error PASSED [ 50%]
tests/test_metrics.py::test_blink_slightly_before_the_beep_counts PASSED [ 50%]
tests/test_metrics.py::test_score_all_adds_blink_when_there_are_blink_beeps PASSED [ 51%]
tests/test_metrics.py::test_load_session_reads_instant_labels_and_ear PASSED [ 51%]
tests/test_perclos.py::test_normal_blinking_gives_low_perclos_and_no_closure PASSED [ 51%]
tests/test_perclos.py::test_perclos_needs_30_s_of_face_time_and_skips_gaps PASSED [ 51%]
tests/test_perclos.py::test_long_closure_is_reported_with_its_length_and_raises_perclos PASSED [ 52%]
tests/test_perclos.py::test_short_closure_is_logged_but_a_blink_is_not PASSED [ 52%]
tests/test_perclos.py::test_closed_line_follows_my_blink_depth_or_k PASSED [ 52%]
tests/test_perclos.py::test_reference_is_held_through_a_long_closure_then_expires PASSED [ 53%]
tests/test_perclos.py::test_process_reads_blink_results_and_logs_perclos_once_a_second PASSED [ 53%]
tests/test_perclos.py::test_old_event_settings_in_config_are_ignored_and_bad_fraction_rejected PASSED [ 53%]
tests/test_pipeline.py::test_no_frame_returns_none PASSED                [ 53%]
tests/test_pipeline.py::test_output_shapes_and_values PASSED             [ 54%]
tests/test_pipeline.py::test_same_frame_is_not_processed_twice PASSED    [ 54%]
tests/test_pipeline.py::test_reuse_writes_into_the_same_buffers PASSED   [ 54%]
tests/test_pipeline.py::test_alloc_mode_makes_new_arrays_each_frame PASSED [ 54%]
tests/test_pipeline.py::test_config_has_pipeline_settings PASSED         [ 55%]
tests/test_pipeline.py::test_processing_size_is_capture_size_over_downsample PASSED [ 55%]
tests/test_pipeline.py::test_copy_small_returns_a_copy_and_seq PASSED    [ 55%]
tests/test_pipeline.py::test_background_thread_processes_and_stops PASSED [ 55%]
tests/test_pipeline.py::test_detectors_run_on_small_frame_and_results_match_published_frame PASSED [ 56%]
tests/test_pipeline.py::test_load_detectors_only_loads_enabled_ones PASSED [ 56%]
tests/test_pipeline.py::test_config_enables_presence_with_a_model PASSED [ 56%]
tests/test_pipeline.py::test_opencv_threads_option PASSED                [ 56%]
tests/test_pipeline.py::test_on_result_callbacks_get_each_result_and_errors_dont_stop_the_pipeline PASSED [ 57%]
tests/test_pipeline.py::test_full_frame_reaches_detectors_but_is_not_published PASSED [ 57%]
tests/test_pipeline.py::test_eye_path_uses_face_box_scaled_to_full_frame PASSED [ 57%]
tests/test_pipeline.py::test_eye_path_runs_faster_than_face_path_on_the_latest_box PASSED [ 57%]
tests/test_pipeline.py::test_eye_path_skips_without_a_recent_face PASSED [ 58%]
tests/test_pipeline.py::test_split_detectors_and_eyes_need_presence PASSED [ 58%]
tests/test_pipeline.py::test_blink_runs_on_the_eye_path_after_eyes_and_needs_eyes PASSED [ 58%]
tests/test_pipeline.py::test_perclos_runs_last_on_the_eye_path_and_needs_blink PASSED [ 59%]
tests/test_pipeline.py::test_eye_path_passes_the_eye_line_scaled_to_the_full_frame PASSED [ 59%]
tests/test_presence.py::test_summarize_no_faces PASSED                   [ 59%]
tests/test_presence.py::test_summarize_picks_largest_face PASSED         [ 59%]
tests/test_presence.py::test_summarize_clips_box_to_frame PASSED         [ 60%]
tests/test_presence.py::test_missing_model_gives_clear_error PASSED      [ 60%]
tests/test_presence.py::test_blank_frame_has_no_face PASSED              [ 60%]
tests/test_presence.py::test_noise_frame_gives_valid_result_and_handles_other_sizes PASSED [ 60%]
tests/test_protocol.py::test_presence_yaml_loads PASSED                  [ 61%]
tests/test_protocol.py::test_bad_protocol_files_give_clear_errors[steps: []-non-empty list] PASSED [ 61%]
tests/test_protocol.py::test_bad_protocol_files_give_clear_errors[steps:\n  - {say: x, duration_s: 5}-missing label] PASSED [ 61%]
tests/test_protocol.py::test_bad_protocol_files_give_clear_errors[steps:\n  - {say: x, label: teleport, duration_s: 5}-unknown label 'teleport'] PASSED [ 61%]
tests/test_protocol.py::test_bad_protocol_files_give_clear_errors[steps:\n  - {say: x, label: present, duration_s: 0}-duration_s must be a number > 0] PASSED [ 62%]
tests/test_protocol.py::test_bad_protocol_files_give_clear_errors[prepare_s: -1\nsteps:\n  - {say: x, label: present, duration_s: 5}-prepare_s must be >= 0] PASSED [ 62%]
tests/test_protocol.py::test_unknown_protocol_lists_available PASSED     [ 62%]
tests/test_protocol.py::test_full_run_writes_exact_planned_labels PASSED [ 62%]
tests/test_protocol.py::test_slow_announcements_dont_shift_later_steps PASSED [ 63%]
tests/test_protocol.py::test_session_and_run_rows PASSED                 [ 63%]
tests/test_protocol.py::test_ctrl_c_saves_partial_step_and_marks_aborted PASSED [ 63%]
tests/test_protocol.py::test_ctrl_c_during_countdown_saves_no_labels PASSED [ 63%]
tests/test_protocol.py::test_refuses_when_a_session_is_open PASSED       [ 64%]
tests/test_protocol.py::test_tracker_running_uses_health_rows PASSED     [ 64%]
tests/test_protocol.py::test_cli_refuses_without_tracker PASSED          [ 64%]
tests/test_protocol.py::test_beep_rings_bell_and_survives_without_aplay PASSED [ 65%]
tests/test_protocol.py::test_add_label_instant PASSED                    [ 65%]
tests/test_protocol.py::test_look_away_yaml_loads PASSED                 [ 65%]
tests/test_protocol.py::test_beep_step_gaps_are_random_within_range_and_set_the_duration PASSED [ 65%]
tests/test_protocol.py::test_beep_step_writes_an_instant_label_at_each_beep PASSED [ 66%]
tests/test_protocol.py::test_bad_beep_steps_give_clear_errors[{say: x, label: present, beeps: 0, gap_s: [2, 5], beep_label: blink}-beeps] PASSED [ 66%]
tests/test_protocol.py::test_bad_beep_steps_give_clear_errors[{say: x, label: present, beeps: 3, gap_s: [5, 2], beep_label: blink}-gap_s] PASSED [ 66%]
tests/test_protocol.py::test_bad_beep_steps_give_clear_errors[{say: x, label: present, beeps: 3, gap_s: [2, 5], beep_label: wink}-beep_label] PASSED [ 66%]
tests/test_protocol.py::test_bad_beep_steps_give_clear_errors[{say: x, label: present, beeps: 3, gap_s: [2, 5]}-missing beep_label] PASSED [ 67%]
tests/test_protocol.py::test_blink_yaml_loads PASSED                     [ 67%]
tests/test_protocol.py::test_cue_step_has_every_hold_in_random_order_with_gaps_in_range PASSED [ 67%]
tests/test_protocol.py::test_cue_step_warns_beeps_and_writes_an_interval_label_per_action PASSED [ 67%]
tests/test_protocol.py::test_bad_cue_steps_give_clear_errors[{say: x, label: present, gap_s: [6, 9], cues: []}-non-empty] PASSED [ 68%]
tests/test_protocol.py::test_bad_cue_steps_give_clear_errors[{say: x, label: present, gap_s: [1, 9], warn_s: 2, cues: [{label: look_down, say: y, hold_s: [3]}]}-warn_s] PASSED [ 68%]
tests/test_protocol.py::test_bad_cue_steps_give_clear_errors[{say: x, label: present, gap_s: [6, 9], cues: [{label: nap, say: y, hold_s: [3]}]}-cue label] PASSED [ 68%]
tests/test_protocol.py::test_bad_cue_steps_give_clear_errors[{say: x, label: present, gap_s: [6, 9], cues: [{label: look_down, say: y, hold_s: [0]}]}-hold_s] PASSED [ 68%]
tests/test_protocol.py::test_bad_cue_steps_give_clear_errors[{say: x, label: present, gap_s: [6, 9], cues: [{label: look_down, hold_s: [3]}]}-label, say and hold_s] PASSED [ 69%]
tests/test_protocol.py::test_perclos_yaml_loads PASSED                   [ 69%]
tests/test_protocol.py::test_pipeline_yaml_loads PASSED                  [ 69%]
tests/test_protocol.py::test_speaker_runs_espeak_with_the_text_and_cuts_off_the_previous_cue PASSED [ 69%]
tests/test_protocol.py::test_speaker_without_espeak_does_nothing PASSED  [ 70%]
tests/test_protocol.py::test_runner_speaks_each_step_short_cue_or_its_text PASSED [ 70%]
tests/test_protocol.py::test_pipeline_yaml_has_short_spoken_cues PASSED  [ 70%]
tests/test_report.py::test_thin_keeps_minimum_of_each_bucket PASSED      [ 71%]
tests/test_report.py::test_svg_has_labels_signal_and_markers PASSED      [ 71%]
tests/test_report.py::test_svg_signal_is_thinned PASSED                  [ 71%]
tests/test_report.py::test_html_is_self_contained PASSED                 [ 71%]
tests/test_report.py::test_write_report_and_history PASSED               [ 72%]
tests/test_report.py::test_signal_line_breaks_where_no_face_was_logged PASSED [ 72%]
tests/test_report.py::test_angle_lane_with_screen_range_and_look_away_section PASSED [ 72%]
tests/test_report.py::test_history_header_is_migrated_once PASSED        [ 72%]
tests/test_report.py::test_comparison_section_for_replayed_scores PASSED [ 73%]
tests/test_report.py::test_blink_report_has_ear_lane_beeps_and_rate PASSED [ 73%]
tests/test_responses.py::test_cued_recall_precision_halves_and_extras PASSED [ 73%]
tests/test_responses.py::test_natural_rate_counts_only_the_natural_part_after_its_warm_up PASSED [ 73%]
tests/test_responses.py::test_detection_rate_uses_the_achieved_face_fps PASSED [ 74%]
tests/test_responses.py::test_reaches_fps_is_false_when_the_eye_path_is_below_90_percent PASSED [ 74%]
tests/test_responses.py::test_eye_gap_p95_and_cost_and_head PASSED       [ 74%]
tests/test_responses.py::test_dip_separation_clear_dips_vs_none PASSED   [ 74%]
tests/test_responses.py::test_trough_depths_come_from_blink_py PASSED    [ 75%]
tests/test_responses.py::test_replaced_rows_are_skipped_and_the_file_is_stable PASSED [ 75%]
tests/test_responses.py::test_reaction_recall_counts_only_blinks_in_the_reaction_window PASSED [ 75%]
tests/test_responses.py::test_reaction_recall_is_zero_for_unrelated_blinks_and_true_for_mixed_ones PASSED [ 75%]
tests/test_responses.py::test_run_row_has_the_corrected_recall PASSED    [ 76%]
tests/test_responses.py::test_parse_confirm PASSED                       [ 76%]
tests/test_responses_analysis.py::test_sn_formulas_and_the_floor PASSED  [ 76%]
tests/test_responses_analysis.py::test_main_effects_find_the_strong_factor PASSED [ 77%]
tests/test_responses_analysis.py::test_anova_sums_add_up_and_the_weakest_is_pooled PASSED [ 77%]
tests/test_responses_analysis.py::test_noise_effects_light_and_glasses PASSED [ 77%]
tests/test_responses_analysis.py::test_a_row_that_misses_its_fps_is_dropped_even_with_the_best_recall PASSED [ 77%]
tests/test_responses_analysis.py::test_within_1_db_the_lower_cpu_wins_and_none_passing_is_reported PASSED [ 78%]
tests/test_responses_analysis.py::test_cpu_tie_goes_to_dip_separation PASSED [ 78%]
tests/test_responses_analysis.py::test_prediction_combines_best_levels_and_skips_unreachable_ones PASSED [ 78%]
tests/test_responses_analysis.py::test_report_and_cli PASSED             [ 78%]
tests/test_responses_analysis.py::test_the_corrected_recall_is_the_default_and_the_old_one_is_optional PASSED [ 79%]
tests/test_responses_analysis.py::test_level_means_of_another_response PASSED [ 79%]
tests/test_sessions.py::test_start_then_stop PASSED                      [ 79%]
tests/test_sessions.py::test_second_start_is_refused_with_hint PASSED    [ 79%]
tests/test_sessions.py::test_stop_with_nothing_open PASSED               [ 80%]
tests/test_sessions.py::test_start_needs_a_topic PASSED                  [ 80%]
tests/test_sessions.py::test_fmt_duration PASSED                         [ 80%]
tests/test_signals.py::test_two_rows_per_frame_with_wall_time_and_latency PASSED [ 80%]
tests/test_signals.py::test_no_face_logs_nothing_but_counts_the_frame PASSED [ 81%]
tests/test_signals.py::test_headpose_angles_logged_raw_and_smoothed PASSED [ 81%]
tests/test_signals.py::test_unknown_detectors_are_ignored PASSED         [ 81%]
tests/test_signals.py::test_batch_is_one_transaction PASSED              [ 81%]
tests/test_signals.py::test_buffer_cap_drops_oldest_and_counts PASSED    [ 82%]
tests/test_signals.py::test_health_row PASSED                            [ 82%]
tests/test_signals.py::test_rows_older_than_14_days_are_deleted PASSED   [ 82%]
tests/test_signals.py::test_background_thread_flushes_and_stop_writes_the_rest PASSED [ 83%]
tests/test_signals.py::test_from_config_disabled_and_enabled PASSED      [ 83%]
tests/test_signals.py::test_config_matches_claude_md PASSED              [ 83%]
tests/test_signals.py::test_tracker_feeds_the_logger PASSED              [ 83%]
tests/test_signals.py::test_both_method_logs_each_methods_angles PASSED  [ 84%]
tests/test_signals.py::test_eye_path_logs_ear_per_eye_and_baseline_once PASSED [ 84%]
tests/test_signals.py::test_health_has_fps_eye_when_the_eye_path_runs PASSED [ 84%]
tests/test_signals.py::test_blink_logs_its_duration_once PASSED          [ 84%]
tests/test_signals.py::test_eye_path_logs_lid_gap_when_present PASSED    [ 85%]
tests/test_signals.py::test_perclos_logs_perclos_once_a_second_and_each_long_closure PASSED [ 85%]
tests/test_signals.py::test_health_rows_carry_the_config_hash PASSED     [ 85%]
tests/test_signals.py::test_config_hash_ignores_key_order_and_sees_changes PASSED [ 85%]
tests/test_signals.py::test_old_health_table_gets_the_config_hash_column PASSED [ 86%]
tests/test_store.py::test_creates_schema_with_wal_and_version PASSED     [ 86%]
tests/test_store.py::test_start_and_stop_session PASSED                  [ 86%]
tests/test_store.py::test_only_one_open_session PASSED                   [ 86%]
tests/test_store.py::test_two_processes_starting_at_once_only_one_wins PASSED [ 87%]
tests/test_store.py::test_stop_without_open_session PASSED               [ 87%]
tests/test_store.py::test_stop_never_ends_before_start PASSED            [ 87%]
tests/test_store.py::test_auto_session_without_topic_and_trigger_names PASSED [ 87%]
tests/test_store.py::test_events_stored_in_time_order_per_session PASSED [ 88%]
tests/test_store.py::test_start_and_stop_write_session_events PASSED     [ 88%]
tests/test_store.py::test_refused_start_writes_no_event PASSED           [ 88%]
tests/test_store.py::test_value_keeps_numbers_and_text PASSED            [ 89%]
tests/test_store.py::test_event_for_unknown_session_is_rejected PASSED   [ 89%]
tests/test_store.py::test_list_sessions_newest_first PASSED              [ 89%]
tests/test_store.py::test_set_event_value_fills_in_later PASSED          [ 89%]
tests/test_summaries.py::test_one_minute_of_head_pose_blinks_and_perclos PASSED [ 90%]
tests/test_summaries.py::test_minutes_without_a_face_get_no_row_and_old_perclos_name_is_read PASSED [ 90%]
tests/test_summaries.py::test_look_away_seconds_are_split_across_minutes_and_an_open_one_runs_until_now PASSED [ 90%]
tests/test_summaries.py::test_a_look_away_never_closed_ends_where_the_face_frames_stop PASSED [ 90%]
tests/test_summaries.py::test_head_speed_skips_gaps_and_ignores_frame_jitter PASSED [ 91%]
tests/test_summaries.py::test_summarizer_writes_finished_minutes_once_a_minute PASSED [ 91%]
tests/test_summaries.py::test_backfill_covers_every_day_still_in_signals PASSED [ 91%]
tests/test_summaries.py::test_signal_logger_runs_the_summarizer_on_stop PASSED [ 91%]
tests/test_summaries.py::test_from_config_adds_the_summarizer_only_when_enabled PASSED [ 92%]
tests/test_taguchi.py::test_l9_is_orthogonal PASSED                      [ 92%]
tests/test_taguchi.py::test_design_levels_match_the_plan PASSED          [ 92%]
tests/test_taguchi.py::test_unbalanced_array_is_refused PASSED           [ 92%]
tests/test_taguchi.py::test_set_args_reach_the_config_with_controls_in_order PASSED [ 93%]
tests/test_taguchi.py::test_order_is_random_and_saved PASSED             [ 93%]
tests/test_taguchi.py::test_full_sitting_runs_all_nine_in_order_with_one_calibration PASSED [ 93%]
tests/test_taguchi.py::test_aborted_protocol_stops_the_sitting_and_resume_skips_done_runs PASSED [ 93%]
tests/test_taguchi.py::test_ctrl_c_at_the_prompt_stops_tracker_and_restores_camera PASSED [ 94%]
tests/test_taguchi.py::test_tracker_that_does_not_come_up_is_an_error_and_restores PASSED [ 94%]
tests/test_taguchi.py::test_unknown_sitting_is_refused PASSED            [ 94%]
tests/test_taguchi.py::test_config_starts_the_camera_on_auto_exposure PASSED [ 95%]
tests/test_taguchi.py::test_cli_refuses_while_a_session_is_open PASSED   [ 95%]
tests/test_taguchi.py::test_light_is_measured_after_enter_and_before_the_tracker PASSED [ 95%]
tests/test_taguchi.py::test_light_mismatch_is_measured_again_and_the_second_reading_saved PASSED [ 95%]
tests/test_taguchi.py::test_persistent_light_mismatch_warns_and_asks_before_running PASSED [ 96%]
tests/test_taguchi.py::test_ctrl_c_at_the_light_question_starts_no_tracker PASSED [ 96%]
tests/test_taguchi.py::test_sitting_speaks_run_prompts PASSED            [ 96%]
tests/test_taguchi.py::test_redo_runs_only_that_run_and_replaces_the_old_row_after_it_completes PASSED [ 96%]
tests/test_taguchi.py::test_aborted_redo_keeps_the_old_row PASSED        [ 97%]
tests/test_taguchi.py::test_redo_of_a_run_not_done_is_refused PASSED     [ 97%]
tests/test_tune.py::test_replay_finds_the_deep_blinks_with_their_times PASSED [ 97%]
tests/test_tune.py::test_tune_ranks_a_k_that_also_catches_shallow_blinks_first PASSED [ 97%]
tests/test_tune.py::test_live_row_scores_the_logged_events PASSED        [ 98%]
tests/test_tune.py::test_cli_suggests_but_never_writes_config PASSED     [ 98%]
tests/test_tune.py::test_cli_without_a_blink_run PASSED                  [ 98%]
tests/test_tune.py::test_dip_depth_and_separability_rank_a_clear_measure_above_a_noisy_one PASSED [ 98%]
tests/test_tune.py::test_load_measures_averages_both_eyes PASSED         [ 99%]
tests/test_tune.py::test_blink_rate_per_minute_of_face_time_and_per_block PASSED [ 99%]
tests/test_tune.py::test_cli_rate_on_the_latest_session_with_ear PASSED  [ 99%]
tests/test_tune.py::test_cli_rate_without_ear PASSED                     [100%]
```

### Earlier runs
| Date | Commit | Result |
|---|---|---|
| 2026-12-18 | `07108a7` | 376 passed in 12.50 s (blink depth; before the chance-corrected recall) |
| 2026-12-15 | `5d23cf0` | 374 passed in 12.32 s (blink replay; before the PERCLOS depth fix) |
| 2026-12-14 | `dfaf8a6` | 367 passed in 10.74 s (analysis; before the blink replay) |
| 2026-12-13 | `dc220e3` | 358 passed in 10.42 s (responses; before the analysis) |
| 2026-12-11 | `eb86378` | 350 passed in 9.01 s (light after Enter, redo; before responses) |
| 2026-12-08 | `44d1450` | 298 passed in 7.94 s (minute summaries, before camera settings) |
| 2026-12-08 | `1ed43dc` | 289 passed in 6.07 s (perclos rename, before minute summaries) |
| 2026-12-04 | `ceb7cc5` | 292 passed in 6.30 s (drowsy data only, before the perclos rename) |
| 2026-12-02 | `4982a40` | 292 passed in 6.28 s (drowsy 3b-1, with lower_lid) |
| 2026-12-01 | `b926a9e` | 253 passed in 5.53 s (blink 2b) |
| 2026-12-01 | `a5e89d9` | 235 passed in 4.57 s (blink 2a) |
| 2026-12-01 | `1948bfa` | 221 passed in 4.35 s (eyes with Face Mesh) |
| 2026-12-01 | `8223056` | 219 passed in 4.23 s (eye path with LBF) |
| 2026-12-01 | `fc9c335` | 199 passed in 3.63 s (before the eye path) |
| 2026-12-01 | `9a4a0ce` | 191 passed in 3.52 s (full head-pose method) |
| 2026-12-01 | `5d81308` | 174 passed in 3.41 s (look_away scoring) |
| 2026-12-01 | `5cd52ff` | 165 passed in 3.43 s (headpose 1b) |
| 2026-12-01 | `382c060` | 150 passed in 3.35 s (headpose 1a) |
| 2026-12-01 | `f385de2` | 131 passed in 2.92 s (before headpose) |
| 2026-12-01 | `c7d1b1e` | 112 passed in 2.85 s (before metrics and report) |
| 2026-12-01 | `cd1eb68` | 89 passed in 3.39 s (before protocols) |
| 2026-12-01 | `366227c` | 78 passed in 2.23 s (before signals) |
| 2026-12-01 | `c412662` | 73 passed in 2.01 s (before /sessions) |
| 2026-12-01 | `f0b84ac` | 70 passed in 1.86 s (before session events) |
| 2026-11-30 | `5145bb4` | 63 passed in 1.66 s (before main.py) |
| 2026-11-30 | `b9999d7` | 47 passed in 1.46 s (before store and sessions) |
| 2026-11-30 | `1b9ee15` | 32 passed in 1.53 s (before events) |
| 2026-11-30 | `3e47be5` | 31 passed in 1.56 s (presence, before the threads option) |
| 2026-11-30 | `7e254cc` | 20 passed in 1.29 s (before presence) |
| 2026-11-30 | `23b6303` | 18 passed in 1.34 s (before the shutdown fix) |
| 2026-11-30 | `e548672` | 12 passed in 0.55 s (capture + pipeline) |
| 2026-11-30 | `4d4c6aa` | 6 passed in 0.38 s (capture only) |

## Hardware checks (not pytest)
These need the real camera, so they aren't unit tests. Their results live with the tools:
- `python -m tracker.capture --stats`: fps, RSS and dropped frames over 5 minutes, with a leak check.
- `python -m tracker.pipeline --compare-detectors`: fps, CPU and memory cost of the enabled detectors (off vs on).
- `python -m tracker.pipeline --compare`: buffer reuse against new arrays every frame (memory, processing time, page faults).
- `uvicorn tracker.api:app --host 0.0.0.0 --port 8000`, then open `http://localhost:8000/stream` on the Mac: the live 320x240 view.
- `python -m analytics.camera_warmup`: camera start-up time. Results are in [`../analytics/README.md`](../analytics/README.md).
