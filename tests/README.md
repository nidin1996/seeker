# Tests

Unit tests run with **synthetic arrays and fake timestamps only**: no camera, no stored images. They run anywhere, including on the Mac.

```bash
cd ~/seeker && source .seeker/bin/activate
pytest -q          # all tests
pytest -v          # one line per test
```

`pytest.ini` puts the project root on the import path, so tests can `import tracker` and `import analytics`.

## All tests

### `test_api.py`: `tracker/api.py` (`/stream` MJPEG endpoint)
No camera and no web server: the stream generator gets a `FakePipe` (a new synthetic 320x240 frame on every call) and a `FakeRequest` that can simulate the browser closing. The 403 test sends a request straight into the ASGI app, so `httpx` isn't needed.

| Test | What it checks | Why it matters |
|---|---|---|
| `test_parts_are_valid_320x240_jpegs` | Each part has the `--frame` boundary, a correct `Content-Length`, a JPEG start marker, and decodes back to 320x240 | Browsers only show MJPEG if this format is exact |
| `test_stops_when_client_disconnects_and_counts_clients` | Encoding stops when the client leaves, and the client count goes back to 0 | "Encode only while a client is connected" |
| `test_no_new_frame_means_nothing_is_encoded` | The same frame number is encoded only once | No CPU spent re-encoding an unchanged frame |
| `test_stream_ends_when_server_shuts_down` | When the shutdown flag is set, the stream ends by itself even though the client is still connected | Ctrl+C on uvicorn used to hang forever while a browser tab was open |
| `test_shutdown_hook_sets_flag_and_calls_previous_handler` | The signal hook sets the flag **and** still calls uvicorn's own handler | uvicorn still shuts down normally; we only add the flag |
| `test_stream_refuses_other_devices_on_the_network` | A request from `192.168.1.42` gets HTTP 403 | The camera view isn't open to the whole Wi-Fi |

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
| `test_copy_small_returns_a_copy_and_seq` | `copy_small(out)` returns 0 before the first frame, then the frame number, and fills the caller's own array | The stream reads a consistent copy, never the live array |
| `test_background_thread_processes_and_stops` | `start(fps)` processes frames in a thread, and `stop()` ends it | The API can run the pipeline and shut it down cleanly |

## Latest results

**2026-11-30**: Raspberry Pi 4, Python 3.13.5, pytest 9.2.0: **20 passed in 1.29 s**

```
tests/test_api.py::test_parts_are_valid_320x240_jpegs PASSED                          [  5%]
tests/test_api.py::test_stops_when_client_disconnects_and_counts_clients PASSED       [ 10%]
tests/test_api.py::test_no_new_frame_means_nothing_is_encoded PASSED                  [ 15%]
tests/test_api.py::test_stream_ends_when_server_shuts_down PASSED                     [ 20%]
tests/test_api.py::test_shutdown_hook_sets_flag_and_calls_previous_handler PASSED     [ 25%]
tests/test_api.py::test_stream_refuses_other_devices_on_the_network PASSED            [ 30%]
tests/test_capture.py::test_no_frame_before_first_capture PASSED                      [ 35%]
tests/test_capture.py::test_slot_keeps_only_newest_and_counts_dropped PASSED          [ 40%]
tests/test_capture.py::test_reading_twice_does_not_count_as_dropped PASSED            [ 45%]
tests/test_capture.py::test_get_latest_copies_into_callers_buffer PASSED              [ 50%]
tests/test_capture.py::test_buffers_are_reused_not_reallocated PASSED                 [ 55%]
tests/test_capture.py::test_thread_runs_and_stops_cleanly PASSED                      [ 60%]
tests/test_pipeline.py::test_no_frame_returns_none PASSED                             [ 65%]
tests/test_pipeline.py::test_output_shapes_and_values PASSED                          [ 70%]
tests/test_pipeline.py::test_same_frame_is_not_processed_twice PASSED                 [ 75%]
tests/test_pipeline.py::test_reuse_writes_into_the_same_buffers PASSED                [ 80%]
tests/test_pipeline.py::test_alloc_mode_makes_new_arrays_each_frame PASSED            [ 85%]
tests/test_pipeline.py::test_config_has_pipeline_settings PASSED                      [ 90%]
tests/test_pipeline.py::test_copy_small_returns_a_copy_and_seq PASSED                 [ 95%]
tests/test_pipeline.py::test_background_thread_processes_and_stops PASSED             [100%]
```

`test_background_thread_processes_and_stops` and the `/stream` tests start real threads, which is why this run takes about 1 s instead of 0.5 s.

### Earlier runs
| Date | Commit | Result |
|---|---|---|
| 2026-11-30 | `23b6303` | 18 passed in 1.34 s (before the shutdown fix) |
| 2026-11-30 | `e548672` | 12 passed in 0.55 s (capture + pipeline) |
| 2026-11-30 | `4d4c6aa` | 6 passed in 0.38 s (capture only) |

## Hardware checks (not pytest)
These need the real camera, so they aren't unit tests. Their results live with the tools:
- `python -m tracker.capture --stats`: fps, RSS and dropped frames over 5 minutes, with a leak check.
- `python -m tracker.pipeline --compare`: buffer reuse against new arrays every frame (memory, processing time, page faults).
- `uvicorn tracker.api:app --host 0.0.0.0 --port 8000`, then open `http://localhost:8000/stream` on the Mac: the live 320x240 view.
- `python -m analytics.camera_warmup`: camera start-up time. Results are in [`../analytics/README.md`](../analytics/README.md).
