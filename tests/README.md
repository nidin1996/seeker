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
| `test_summarize_picks_largest_face` | With two faces, the largest one's box and its own score are reported | The person at the desk is closest to the camera, so the biggest face |
| `test_summarize_clips_box_to_frame` | A box that sticks out of the frame is clipped to 0..320 x 0..240 | Drawing and later crops never go out of bounds |
| `test_missing_model_gives_clear_error` | A missing model raises `FileNotFoundError` that names `python -m models.download` | Easy fix on a fresh checkout |
| `test_blank_frame_has_no_face` | The real model finds no face in a black frame and passes `ts` through | No false face in an empty, dark image |
| `test_noise_frame_gives_valid_result_and_handles_other_sizes` | On random noise at 320x240 and 160x120, the result has the right fields, confidence is between 0 and 1, and any box stays inside the frame | Works on any input; the resize path (`setInputSize`) works |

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

### `test_signals.py`: `analytics/signals.py` (per-frame signals and health)
A temporary database, a fake clock (`wall = 1,000,000 + mono`) and fake presence results. The last test runs the real `Tracker` and `Pipeline` with a fake camera.

| Test | What it checks | Why it matters |
|---|---|---|
| `test_two_rows_per_frame_with_wall_time_and_latency` | One frame gives `confidence` and `face_h_px` rows with the capture time in wall clock, a 50 ms latency and the session id; nothing reaches the disk before a flush | The raw numbers `tune.py` and `metrics.py` will replay |
| `test_no_face_logs_zero_confidence_and_null_height` | No face gives confidence 0 and height NULL | "No face" is still a measurement |
| `test_unknown_detectors_are_ignored` | A detector without an extractor counts as a frame but writes nothing | New detectors can be added before their signals are defined |
| `test_batch_is_one_transaction` | 5 s of frames (100 rows) are written with one `executemany` | One disk write per 5 s, never per frame |
| `test_buffer_cap_drops_oldest_and_counts` | 16 rows into a 10-row buffer keep the newest 10 and count 6 as dropped | RAM can't grow if the database is stuck |
| `test_health_row` | 100 frames in 10 s give `fps_face` 10.0; dropped frames, session id, RSS and CPU are recorded; `fps_eye` is NULL; an idle interval gives 0 | The 10 s health stats from CLAUDE.md |
| `test_rows_older_than_14_days_are_deleted` | Signals and health rows 15 and 20 days old are deleted; 13 and 1 days old are kept | 14-day retention |
| `test_background_thread_flushes_and_stop_writes_the_rest` | The thread writes signals and health on its own; `stop()` writes the last buffered rows | Nothing is lost on Ctrl+C |
| `test_from_config_disabled_and_enabled` | Disabled or missing config gives no logger; enabled uses the config's intervals and cap | Logging can be switched off |
| `test_config_matches_claude_md` | `config.yaml`: enabled, flush every 5 s, health every 10 s, 14 days | Config and CLAUDE.md can't drift apart |
| `test_tracker_feeds_the_logger` | Frames through the real `Tracker` and `Pipeline` end up as `confidence`/`face_h_px` rows | The wiring in `tracker/main.py` works |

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
| `test_start_runs_pipeline_thread_and_stop_releases_camera` | `start()` runs the pipeline thread with a fake camera and detector; `stop()` stops the thread and the camera | No leaked threads or camera handles |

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

### `test_pipeline.py`: `tracker/pipeline.py` (downscale + grayscale)
Uses `FakeCamera`, a stand-in for `Camera.get_latest(out)` that returns a 64x48 random frame whose values change with each frame number.

| Test | What it checks | Why it matters |
|---|---|---|
| `test_no_frame_returns_none` | `step()` returns `None` when the camera has no frame yet | The loop must cope with start-up |
| `test_output_shapes_and_values` | `small` is (h, w, 3) and `gray` is (h, w), both `uint8`, and both match OpenCV's own `resize(INTER_AREA)` and `cvtColor` exactly | Writing into `dst=` buffers gives the same result as the normal calls |
| `test_same_frame_is_not_processed_twice` | Calling `step()` again without a new frame returns `None` | No CPU wasted on repeated frames |
| `test_reuse_writes_into_the_same_buffers` | After 5 frames, `frame`, `small` and `gray` are the same array objects and hold the newest result | `dst=` really writes in place; nothing is allocated per frame |
| `test_alloc_mode_makes_new_arrays_each_frame` | Alloc mode gets a new array every frame | Proves the comparison mode really allocates, so the comparison is fair |
| `test_config_has_pipeline_settings` | `config.yaml` has `pipeline.fps` between 5 and 10 and a 320x240 size | Guards the CLAUDE.md budget |
| `test_copy_small_returns_a_copy_and_seq` | `copy_small(out)` returns `(0, {})` before the first frame, then `(seq, results)`, and fills the caller's own array | The stream reads a consistent copy, never the live array |
| `test_background_thread_processes_and_stops` | `start(fps)` processes frames in a thread, and `stop()` ends it | The API can run the pipeline and shut it down cleanly |
| `test_detectors_run_on_small_frame_and_results_match_published_frame` | A fake detector gets every 320x240 frame with its timestamp, and `copy_small` returns results computed from exactly the frame it returns | The face box in the stream always belongs to the frame it's drawn on |
| `test_load_detectors_only_loads_enabled_ones` | Disabled or missing config loads nothing; an unknown detector name is an error | "Load only the detectors enabled in config.yaml" (CLAUDE.md) |
| `test_config_enables_presence_with_a_model` | `config.yaml` enables presence with an `.onnx` model and a threshold between 0 and 1 | Guards the config |
| `test_opencv_threads_option` | `config.yaml` sets `pipeline.opencv_threads` to 1–4, and `apply_opencv_threads` sets OpenCV's thread count (`None` leaves it unchanged) | Keeps the measured CPU saving from silently disappearing |
| `test_on_result_callbacks_get_each_result_and_errors_dont_stop_the_pipeline` | Every `on_result` callback gets each frame's result; one that raises is printed and the others still run | A bug in events or sessions can't stop frame processing |

## Latest results

**2026-12-01**: Raspberry Pi 4, Python 3.13.5, pytest 9.2.0, YuNet model present: **112 passed in 2.85 s**

```
tests/test_api.py::test_parts_are_valid_320x240_jpegs PASSED                                                  [  1%]
tests/test_api.py::test_stops_when_client_disconnects_and_counts_clients PASSED                               [  2%]
tests/test_api.py::test_no_new_frame_means_nothing_is_encoded PASSED                                          [  3%]
tests/test_api.py::test_stream_ends_when_server_shuts_down PASSED                                             [  4%]
tests/test_api.py::test_shutdown_hook_sets_flag_and_calls_previous_handler PASSED                             [  4%]
tests/test_api.py::test_stream_refuses_other_devices_on_the_network PASSED                                    [  5%]
tests/test_api.py::test_overlay_draws_box_on_client_copy_only PASSED                                          [  6%]
tests/test_api.py::test_overlay_without_face_writes_label_and_no_box PASSED                                   [  7%]
tests/test_api.py::test_sessions_list_newest_first_with_readable_times PASSED                                 [  8%]
tests/test_api.py::test_sessions_limit PASSED                                                                 [  9%]
tests/test_api.py::test_session_events_in_time_order PASSED                                                   [ 10%]
tests/test_api.py::test_unknown_or_invalid_session_id PASSED                                                  [ 11%]
tests/test_api.py::test_session_data_is_private_to_the_pi PASSED                                              [ 12%]
tests/test_capture.py::test_no_frame_before_first_capture PASSED                                              [ 12%]
tests/test_capture.py::test_slot_keeps_only_newest_and_counts_dropped PASSED                                  [ 13%]
tests/test_capture.py::test_reading_twice_does_not_count_as_dropped PASSED                                    [ 14%]
tests/test_capture.py::test_get_latest_copies_into_callers_buffer PASSED                                      [ 15%]
tests/test_capture.py::test_buffers_are_reused_not_reallocated PASSED                                         [ 16%]
tests/test_capture.py::test_thread_runs_and_stops_cleanly PASSED                                              [ 17%]
tests/test_events.py::test_present_after_3_s_not_before PASSED                                                [ 18%]
tests/test_events.py::test_no_repeated_events_while_state_holds PASSED                                        [ 19%]
tests/test_events.py::test_absent_after_10_s_but_not_after_9_9_s PASSED                                       [ 20%]
tests/test_events.py::test_single_missed_frame_does_not_reset_present_count PASSED                            [ 21%]
tests/test_events.py::test_miss_of_half_a_second_does_reset_present_count PASSED                              [ 21%]
tests/test_events.py::test_single_false_face_frame_does_not_reset_absent_count PASSED                         [ 22%]
tests/test_events.py::test_gap_restarts_the_count_and_does_not_duplicate_events PASSED                        [ 23%]
tests/test_events.py::test_gap_is_not_counted_as_absence PASSED                                               [ 24%]
tests/test_events.py::test_protocol_timeline_sit_leave_return PASSED                                          [ 25%]
tests/test_events.py::test_irregular_frame_rate_gives_same_events PASSED                                      [ 26%]
tests/test_events.py::test_first_event_can_be_absent PASSED                                                   [ 27%]
tests/test_events.py::test_timestamps_must_not_go_backwards PASSED                                            [ 28%]
tests/test_events.py::test_invalid_thresholds_are_rejected PASSED                                             [ 29%]
tests/test_events.py::test_config_matches_claude_md_thresholds PASSED                                         [ 29%]
tests/test_events.py::test_returning_during_threshold_window_never_fires_late_event PASSED                    [ 30%]
tests/test_labels.py::test_toggle_keys_make_intervals PASSED                                                  [ 31%]
tests/test_labels.py::test_blink_is_instant PASSED                                                            [ 32%]
tests/test_labels.py::test_overlapping_labels_are_independent PASSED                                          [ 33%]
tests/test_labels.py::test_quit_closes_open_intervals PASSED                                                  [ 34%]
tests/test_labels.py::test_unknown_keys_and_help PASSED                                                       [ 35%]
tests/test_labels.py::test_cli_needs_an_open_session PASSED                                                   [ 36%]
tests/test_main.py::test_present_event_stored_with_wall_clock_time PASSED                                     [ 37%]
tests/test_main.py::test_backdated_event_converted_with_current_offset PASSED                                 [ 38%]
tests/test_main.py::test_events_get_the_open_manual_session PASSED                                            [ 38%]
tests/test_main.py::test_session_change_from_cli_noticed_within_2_s PASSED                                    [ 39%]
tests/test_main.py::test_snapshot_records_camera_state_at_session_start PASSED                                [ 40%]
tests/test_main.py::test_frames_without_presence_are_counted_but_ignored PASSED                               [ 41%]
tests/test_main.py::test_start_runs_pipeline_thread_and_stop_releases_camera PASSED                           [ 42%]
tests/test_pipeline.py::test_no_frame_returns_none PASSED                                                     [ 43%]
tests/test_pipeline.py::test_output_shapes_and_values PASSED                                                  [ 44%]
tests/test_pipeline.py::test_same_frame_is_not_processed_twice PASSED                                         [ 45%]
tests/test_pipeline.py::test_reuse_writes_into_the_same_buffers PASSED                                        [ 46%]
tests/test_pipeline.py::test_alloc_mode_makes_new_arrays_each_frame PASSED                                    [ 46%]
tests/test_pipeline.py::test_config_has_pipeline_settings PASSED                                              [ 47%]
tests/test_pipeline.py::test_copy_small_returns_a_copy_and_seq PASSED                                         [ 48%]
tests/test_pipeline.py::test_background_thread_processes_and_stops PASSED                                     [ 49%]
tests/test_pipeline.py::test_detectors_run_on_small_frame_and_results_match_published_frame PASSED            [ 50%]
tests/test_pipeline.py::test_load_detectors_only_loads_enabled_ones PASSED                                    [ 51%]
tests/test_pipeline.py::test_config_enables_presence_with_a_model PASSED                                      [ 52%]
tests/test_pipeline.py::test_opencv_threads_option PASSED                                                     [ 53%]
tests/test_pipeline.py::test_on_result_callbacks_get_each_result_and_errors_dont_stop_the_pipeline PASSED     [ 54%]
tests/test_presence.py::test_summarize_no_faces PASSED                                                        [ 54%]
tests/test_presence.py::test_summarize_picks_largest_face PASSED                                              [ 55%]
tests/test_presence.py::test_summarize_clips_box_to_frame PASSED                                              [ 56%]
tests/test_presence.py::test_missing_model_gives_clear_error PASSED                                           [ 57%]
tests/test_presence.py::test_blank_frame_has_no_face PASSED                                                   [ 58%]
tests/test_presence.py::test_noise_frame_gives_valid_result_and_handles_other_sizes PASSED                    [ 59%]
tests/test_protocol.py::test_presence_yaml_loads PASSED                                                       [ 60%]
tests/test_protocol.py::test_bad_protocol_files_give_clear_errors[steps: []-non-empty list] PASSED            [ 61%]
tests/test_protocol.py::test_bad_protocol_files_give_clear_errors[steps:\n  - {say: x, duration_s: 5}-missing label] PASSED[ 62%]
tests/test_protocol.py::test_bad_protocol_files_give_clear_errors[steps:\n  - {say: x, label: teleport, duration_s: 5}-unknown label 'teleport'] PASSED[ 62%]
tests/test_protocol.py::test_bad_protocol_files_give_clear_errors[steps:\n  - {say: x, label: present, duration_s: 0}-duration_s must be a number > 0] PASSED[ 63%]
tests/test_protocol.py::test_bad_protocol_files_give_clear_errors[prepare_s: -1\nsteps:\n  - {say: x, label: present, duration_s: 5}-prepare_s must be >= 0] PASSED[ 64%]
tests/test_protocol.py::test_unknown_protocol_lists_available PASSED                                          [ 65%]
tests/test_protocol.py::test_full_run_writes_exact_planned_labels PASSED                                      [ 66%]
tests/test_protocol.py::test_slow_announcements_dont_shift_later_steps PASSED                                 [ 67%]
tests/test_protocol.py::test_session_and_run_rows PASSED                                                      [ 68%]
tests/test_protocol.py::test_ctrl_c_saves_partial_step_and_marks_aborted PASSED                               [ 69%]
tests/test_protocol.py::test_ctrl_c_during_countdown_saves_no_labels PASSED                                   [ 70%]
tests/test_protocol.py::test_refuses_when_a_session_is_open PASSED                                            [ 71%]
tests/test_protocol.py::test_tracker_running_uses_health_rows PASSED                                          [ 71%]
tests/test_protocol.py::test_cli_refuses_without_tracker PASSED                                               [ 72%]
tests/test_protocol.py::test_beep_rings_bell_and_survives_without_aplay PASSED                                [ 73%]
tests/test_protocol.py::test_add_label_instant PASSED                                                         [ 74%]
tests/test_sessions.py::test_start_then_stop PASSED                                                           [ 75%]
tests/test_sessions.py::test_second_start_is_refused_with_hint PASSED                                         [ 76%]
tests/test_sessions.py::test_stop_with_nothing_open PASSED                                                    [ 77%]
tests/test_sessions.py::test_start_needs_a_topic PASSED                                                       [ 78%]
tests/test_sessions.py::test_fmt_duration PASSED                                                              [ 79%]
tests/test_signals.py::test_two_rows_per_frame_with_wall_time_and_latency PASSED                              [ 79%]
tests/test_signals.py::test_no_face_logs_zero_confidence_and_null_height PASSED                               [ 80%]
tests/test_signals.py::test_unknown_detectors_are_ignored PASSED                                              [ 81%]
tests/test_signals.py::test_batch_is_one_transaction PASSED                                                   [ 82%]
tests/test_signals.py::test_buffer_cap_drops_oldest_and_counts PASSED                                         [ 83%]
tests/test_signals.py::test_health_row PASSED                                                                 [ 84%]
tests/test_signals.py::test_rows_older_than_14_days_are_deleted PASSED                                        [ 85%]
tests/test_signals.py::test_background_thread_flushes_and_stop_writes_the_rest PASSED                         [ 86%]
tests/test_signals.py::test_from_config_disabled_and_enabled PASSED                                           [ 87%]
tests/test_signals.py::test_config_matches_claude_md PASSED                                                   [ 88%]
tests/test_signals.py::test_tracker_feeds_the_logger PASSED                                                   [ 88%]
tests/test_store.py::test_creates_schema_with_wal_and_version PASSED                                          [ 89%]
tests/test_store.py::test_start_and_stop_session PASSED                                                       [ 90%]
tests/test_store.py::test_only_one_open_session PASSED                                                        [ 91%]
tests/test_store.py::test_two_processes_starting_at_once_only_one_wins PASSED                                 [ 92%]
tests/test_store.py::test_stop_without_open_session PASSED                                                    [ 93%]
tests/test_store.py::test_stop_never_ends_before_start PASSED                                                 [ 94%]
tests/test_store.py::test_auto_session_without_topic_and_trigger_names PASSED                                 [ 95%]
tests/test_store.py::test_events_stored_in_time_order_per_session PASSED                                      [ 96%]
tests/test_store.py::test_start_and_stop_write_session_events PASSED                                          [ 96%]
tests/test_store.py::test_refused_start_writes_no_event PASSED                                                [ 97%]
tests/test_store.py::test_value_keeps_numbers_and_text PASSED                                                 [ 98%]
tests/test_store.py::test_event_for_unknown_session_is_rejected PASSED                                        [ 99%]
tests/test_store.py::test_list_sessions_newest_first PASSED                                                   [100%]
```

### Earlier runs
| Date | Commit | Result |
|---|---|---|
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
