# Tests

Unit tests run with **synthetic arrays and fake timestamps only**: no camera, no stored images. They run anywhere, including on the Mac.

```bash
cd ~/seeker && source .seeker/bin/activate
pytest -q          # all tests
pytest -v          # one line per test
```

`pytest.ini` puts the project root on the import path, so tests can `import tracker` and `import analytics`.

## All tests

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

## Latest results

**2026-11-30**: Raspberry Pi 4, Python 3.13.5, pytest 9.2.0: **12 passed in 0.55 s**

```
tests/test_capture.py::test_no_frame_before_first_capture PASSED              [  8%]
tests/test_capture.py::test_slot_keeps_only_newest_and_counts_dropped PASSED  [ 16%]
tests/test_capture.py::test_reading_twice_does_not_count_as_dropped PASSED    [ 25%]
tests/test_capture.py::test_get_latest_copies_into_callers_buffer PASSED      [ 33%]
tests/test_capture.py::test_buffers_are_reused_not_reallocated PASSED         [ 41%]
tests/test_capture.py::test_thread_runs_and_stops_cleanly PASSED              [ 50%]
tests/test_pipeline.py::test_no_frame_returns_none PASSED                     [ 58%]
tests/test_pipeline.py::test_output_shapes_and_values PASSED                  [ 66%]
tests/test_pipeline.py::test_same_frame_is_not_processed_twice PASSED         [ 75%]
tests/test_pipeline.py::test_reuse_writes_into_the_same_buffers PASSED        [ 83%]
tests/test_pipeline.py::test_alloc_mode_makes_new_arrays_each_frame PASSED    [ 91%]
tests/test_pipeline.py::test_config_has_pipeline_settings PASSED              [100%]
```

The slowest test is `test_thread_runs_and_stops_cleanly` at 0.01 s; every other test takes under 5 ms.

### Earlier runs
| Date | Commit | Result |
|---|---|---|
| 2026-11-30 | `4d4c6aa` | 6 passed in 0.38 s (capture only) |

## Hardware checks (not pytest)
These need the real camera, so they aren't unit tests. Their results live with the tools:
- `python -m tracker.capture --stats`: fps, RSS and dropped frames over 5 minutes, with a leak check.
- `python -m tracker.pipeline --compare`: buffer reuse against new arrays every frame (memory, processing time, page faults).
- `python -m analytics.camera_warmup`: camera start-up time. Results are in [`../analytics/README.md`](../analytics/README.md).
