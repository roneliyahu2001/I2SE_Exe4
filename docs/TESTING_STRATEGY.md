# Testing & Verification Strategy

## 1. Idea

A driving stack can fail without an error message: the line is drawn beside the lane, the lock lets go too early, one file is a frame short.
So every layer is tested on its own, then together, and every failure seen on the real car becomes a test with the recorded frames or
signals of that run.

```mermaid
flowchart TB
    L5["5. The car on the mat\n(DEMO_GUIDE: pulses, straight run, E-STOP, one slow lap)"]
    L4["4. Recordings and stress\n(benchmark, real_car_check, live_stress)"]
    L3["3. Closed loop\n(60 s races: at least a lap, never off the lane)"]
    L2["2. Integration\n(pipeline, recording bundle, web API, E-STOP)"]
    L1["1. Units\n(detector, driver, packets)"]
    L1 --> L2 --> L3 --> L4 --> L5
```

---

## 2. What is tested where

| File | Covers |
| :--- | :--- |
| `test_vision.py` | A centred and a shifted car on all three mats, blank frame, full-HD speed; the mat vote on real frames in dim light; the end of the traced path at a real corner; the inner border beside the car |
| `test_controller.py` | Direction and centring, braking before a bend, slow speed-up, lost lane, slew limit, speed dial; **recorded corners of 23 Dec 2026**: approach and exit equal to the version that drove cleanly, no early lock while the inner border runs beside the car, prompt release, lock at a sharp apex, calm straights |
| `test_corridor_racing.py` | Line extraction, tracing, border sweeps, vetoes, corner lock, throttle window, optional reverse recovery (off by default), the emulated car, the CV view |
| `test_real_course.py` | Real camera frames on which the line once sat beside the lane; real-car preset; no outside swing before a corner; both mats with the emulated real car |
| `test_hardware.py` | **`test_starter_repo_protocol_byte_parity`** (packets equal to the starter script's, byte by byte), **`test_strict_forward_only_throttle_clamping`** (no throttle byte below `0x80`), trim, inversion, watchdog, E-STOP |
| `test_recorder.py` | Three files, header `time,frame,wheel,speed`, one row per frame, equal frame counts and FPS, overlay drawing |
| `test_live_latency.py` | Decoder flags and fallback, latest-frame slot, sending before drawing, keep-alive and dead-man stop |
| `test_simulator_e2e.py` | 60 s races on `oval`, `s_curve` and `hairpin`: at least one lap, 0 departures |
| `test_web_api.py` | Modes, calibration and saving, pulses, race start and stop, streams, manual drive, E-STOP latch, ZIP download |

Real frames and signals live in `tests/data/`. They are small on purpose: the full recordings are not in git.

## 3. Checks outside `pytest`

| Check | Pass |
| :--- | :--- |
| `python -m src.cli benchmark` | ≥ 1 lap and 0 departures on all five tracks, ≥ 30 FPS on every video |
| `python -m src.benchmark.real_car_check --delays 0 6 8` | 18 of 18 runs clean |
| `python -m src.benchmark.real_car_check --real-course` | all runs clean |
| `python -m src.benchmark.live_stress --duration 25` | vision ≤ 5 ms on average, 0 skipped frames, equal frame counts |
| Replay of recordings | Changes to the driver are replayed over the recorded runs. That shows the reaction to each picture, not what the car would have done next. |

## 4. Running

```bash
pytest -v                                   # everything
pytest tests/test_vision.py tests/test_controller.py tests/test_hardware.py   # the fast part
```

The latency tests need a machine that is not busy with something else.
