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
| `test_controller.py` | Direction and centring, braking before a bend, slow speed-up, lost lane, slew limit, speed dial; **recorded corners of 23 Dec 2026**: approach and exit equal to the version that drove cleanly, no early lock while the inner border runs beside the car, prompt release, lock at a sharp apex, calm straights; no weaving with the car's delay; the CLI and the web app build the same driver |
| `test_corridor_racing.py` | Line extraction, tracing, border sweeps, vetoes, corner lock, throttle window, optional reverse recovery (off by default), the emulated car, the CV view |
| `test_real_course.py` | Real camera frames on which the line once sat beside the lane; real-car preset; no outside swing before a corner; **the black mark beside a U-turn (28 Dec 2026)** is not taken for a dash; both mats with the emulated real car |
| `test_hardware.py` | **`test_starter_repo_protocol_byte_parity`** (packets equal to the starter script's, byte by byte), **`test_strict_forward_only_throttle_clamping`** (no throttle byte below `0x80`), trim, inversion, watchdog, E-STOP |
| `test_recorder.py` | Three files, header `time,frame,wheel,speed`, one row per frame, equal frame counts and FPS, overlay drawing |
| `test_live_latency.py` | Decoder flags and fallback, latest-frame slot, sending before drawing, keep-alive and dead-man stop |
| `test_simulator_e2e.py` | 60 s races on `oval`, `s_curve` and `hairpin`: at least one lap, 0 departures |
| `test_edge_cases.py` | Extreme situations, see section 3 |
| `test_video_upload.py` | Uploading a video in the web app: listed, replayed and recorded frame by frame; broken, empty, too large and wrongly named files |
| `test_web_api.py` | Modes, calibration and saving, pulses, race start and stop, streams, manual drive, E-STOP latch, ZIP download; QR code after a Wi-Fi change, the laptop's own Wi-Fi for the phone |

Real frames and signals live in `tests/data/`. They are small, so the tests need no recording from `runs/`.

## 3. Extreme situations and edge cases (מקרי קצה)

The rule behind all of them: **whatever happens, the outputs stay valid, the car never drives backwards, and without a lane it stops.**

| Situation | What is tried | Expected |
| :--- | :--- | :--- |
| **No lane in the picture** | black, white, grey, pink without lines, noise, checkerboard, stripes | the car does not start |
| **Unusual pictures** | 160×90 up to 3840×2160, odd sizes, portrait, a size that changes in the middle of a race | accepted, no crash |
| **Bad light, bad camera** | dark, over-exposed, noise, motion blur, low contrast, JPEG artefacts, glare, tilted camera | valid wheel and speed |
| **One broken frame** | black, white or noise in the middle of a good lane | the car does not stop, the wheel does not jump |
| **Camera covered** | hand over the lens during a race, then away | stops after 0.4 s, drives on once the lane is back |
| **Lane that flickers** | missing in every third frame | the car does not start |
| **Impossible values** | random signals; wheel and speed far below 0 and above 100; extreme trim | limited; never a reverse byte |
| **Lost Wi-Fi** | the network fails while sending | no crash |
| **Program hangs** | no command for more than 0.5 s | the watchdog stops the car |
| **E-STOP during driving** | commands arrive at the same moment | E-STOP wins |
| **Damaged videos** | missing, empty, not a video | a clear error message |
| **Very short races, odd frame rates** | 1, 2 and 7 frames at 5, 24.98, 29.97 and 60 FPS | three files with equal length |
| **Bad start in the simulator** | beside the middle, turned, both | returns to the lane |
| **Start off the track** | next to the mat, three positions | never drives off |
| **Buttons at the wrong moment** | stop without a race, start twice, E-STOP before the start | refused politely, no crash |
| **Wrong or hostile requests** | unknown mode, track or mat, speed limits out of range, file names such as `../../config` | refused; no access outside the folder |
| **Senseless race length** | negative, zero, a thousandth of a second | the race ends by itself |
| **Uploads** | not a video, empty, too large, same name twice, Hebrew name, during a race | refused or stored safely |

**Not covered by a test, on purpose:** a flat battery, a slipping wheel or an object on the track. The car has no sensor for them; a person with the E-STOP button is the safeguard.

## 4. Checks outside `pytest`

| Check | Pass |
| :--- | :--- |
| `python -m src.cli benchmark` | ≥ 1 lap and 0 departures on all five tracks, ≥ 30 FPS on every video |
| `python -m src.benchmark.real_car_check --delays 0 6 8` | all runs clean; last result 17 of 18, [explained here](RESULTS.md#emulated-real-car) |
| `python -m src.benchmark.real_car_check --real-course` | all runs clean |
| `python -m src.benchmark.live_stress --duration 25` | 0 skipped frames, equal frame counts, vision ≤ 5 ms on average; last result 5.4-6.3 ms with other programs open (25 Dec: 5.0 and 5.2 ms) |
| `python -m src.benchmark.topdown` | at least one lap of the real car in under 60 s |
| Replay of recordings | Changes to the driver are replayed over the recorded runs. That shows the reaction to each picture, not what the car would have done next. |

## 5. Running

```bash
pytest -v                                   # everything
pytest tests/test_vision.py tests/test_controller.py tests/test_hardware.py   # the fast part
```

The latency tests need a machine that is not busy with something else.
