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

## Latest results

**2026-11-30**: commit `4d4c6aa`, Raspberry Pi 4, Python 3.13.5, pytest 9.2.0: **6 passed in 0.38 s**

```
tests/test_capture.py::test_no_frame_before_first_capture PASSED              [ 16%]
tests/test_capture.py::test_slot_keeps_only_newest_and_counts_dropped PASSED  [ 33%]
tests/test_capture.py::test_reading_twice_does_not_count_as_dropped PASSED    [ 50%]
tests/test_capture.py::test_get_latest_copies_into_callers_buffer PASSED      [ 66%]
tests/test_capture.py::test_buffers_are_reused_not_reallocated PASSED         [ 83%]
tests/test_capture.py::test_thread_runs_and_stops_cleanly PASSED              [100%]
```

The slowest test is `test_thread_runs_and_stops_cleanly` at 0.01 s; every other test takes under 5 ms.

## Hardware checks (not pytest)
These need the real camera, so they aren't unit tests. Their results live with the tools:
- `python -m tracker.capture --stats`: fps, RSS and dropped frames over 5 minutes, with a leak check.
- `python -m analytics.camera_warmup`: camera start-up time. Results are in [`../analytics/README.md`](../analytics/README.md).
