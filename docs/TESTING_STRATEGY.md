# Testing & Verification Strategy

## 1. Philosophy
Autonomous robotics fails silently when perception, control, recording, or hardware safety drifts out of sync. Our verification strategy follows a **5-layer testing pyramid** that validates every component deterministically in CI/local `pytest` runs as well as empirically on real course FPV videos and live hardware.

```mermaid
flowchart TB
    L5["Layer 5: Live Track & Race-Day Checklist\n(Physical RC Car + Pulse Calibration + E-STOP Verification)"]
    L4["Layer 4: Real-Video Replay Validation\n(Dark Printed Mat + White Marker Board FPV Corpus)"]
    L3["Layer 3: Closed-Loop Simulation Regression\n(1-Min Race: >= 1 Lap, 0 Lane Departures, Multi-Track)"]
    L2["Layer 2: Integration & API Safety Tests\n(Unified Pipeline, Synchronized Bundle, FastAPI & E-STOP)"]
    L1["Layer 1: Fast Unit Tests\n(Vision Polarity/Accuracy, Controller Directionality, UDP Checksum)"]

    L1 --> L2 --> L3 --> L4 --> L5
```

---

## 2. Testing Layers & Concrete Assertions

### Layer 1: Unit Tests (`tests/test_vision.py`, `tests/test_controller.py`, `tests/test_hardware.py`)
- **Vision Centerline Accuracy (`test_vision.py`):**
  - Synthesize calibrated FPV frames for **both** Dark Printed Mat (white dashed centerline) and White Marker Board (black dashed centerline) at known lateral offsets (left, center, right) and headings.
  - Verify polarity auto-detection (`dark_road` vs. `light_road`), centerline tracking RMSE within acceptable pixel tolerance, confidence score > 0.5 on clean frames, and graceful low-confidence reporting on blank/occluded frames.
- **Controller Directionality & Safety (`test_controller.py`):**
  - Lane centered & straight → `wheel ≈ 50.0%` (± 2%).
  - Lane shifted right / curving right → `wheel > 50.0%`.
  - Lane shifted left / curving left → `wheel < 50.0%`.
  - `speed` ALWAYS constrained to `[0.0, 100.0]` (never negative / no reverse).
  - High curvature produces strictly lower `speed` than straightaway.
  - Consecutive lost-lane frames (`>= lost_lane_stop_frames`) force `speed == 0.0%`.
  - Slew-rate limiter prevents sudden step spikes in `wheel`.
- **Hardware Protocol & Safety (`test_hardware.py`):**
  - Verify 16-byte UDP packet structure matches `naomital/my-car-control`: header bytes, `packet[9]` steering, `packet[10]` throttle, and `packet[14] == packet[9] ^ packet[10] ^ packet[11]`.
  - Verify `wheel=50%, speed=0%` produces `(0x80, 0x80)` stop+center.
  - Verify `invert_steering`, `steering_trim`, and `throttle_min_move` calibration mappings.
  - Verify watchdog triggers stop+center after timeout and `emergency_stop()` latches cleanly.

### Layer 2: Integration, Recording & Web API Tests (`tests/test_recorder.py`, `tests/test_web_api.py`)
- **Synchronized Race Bundle (`test_recorder.py`):**
  - Run pipeline on a multi-frame clip; verify all 3 files exist (`original.mp4`, `overlay.mp4`, `telemetry.csv`).
  - Verify `telemetry.csv` exact header is `time,frame,wheel,speed`.
  - Verify `len(csv_rows) == original_frame_count == overlay_frame_count` and FPS matches source.
  - Verify timestamps are monotonically increasing (`t_i = i / fps`) and `wheel, speed ∈ [0, 100]`.
  - Verify both MP4 files reopen cleanly with OpenCV and decode valid frames.
- **Web API & E-STOP (`test_web_api.py`):**
  - Use FastAPI `TestClient` (`httpx`) to verify `/api/status`, mode switching, live calibration parameter updates (`invert_steering`, `steering_trim`, `throttle_min_move`), bounded manual pulse test endpoints, ZIP bundle export, and immediate `/api/estop` latch + recovery.

### Layer 3: Closed-Loop Simulation Regression (`tests/test_simulator_e2e.py`)
- Execute full **60-second autonomous races** in the FPV simulator across multiple track geometries (`oval`, `s_curve`, `hairpin`) and visual themes (`dark_mat`, `white_board`).
- **Hard Pass Assertions:**
  - `completed_laps >= 1` within `60.0s` (target: multiple laps).
  - `lane_departures == 0` (car never leaves lane boundaries).
  - Synchronized bundle integrity passes Layer 2 checks.

### Layer 4: Performance & Real-Video Replay Validation (`src/benchmark/evaluator.py`)
- Batch-run the vision + control + recorder pipeline across real FPV recordings in `data/raw_videos/` spanning both Dark Printed Mat (`20261108112*.mp4`) and White Marker Board (`Ex4_FPV/*.mp4`).
- **Quantitative Gates:**
  - Mean processing speed **≥ 30 FPS** on standard laptop CPU (mean latency ≤ 33.3 ms, P95 latency tracked).
  - High valid-detection rate across both track types.
  - Steering smoothness (mean absolute wheel delta / jerk) stays bounded without high-frequency oscillation.
  - Visual spot-check of rendered `overlay.mp4` frames confirms the yellow centerline locks onto the real dashed centerline and HUD commands match turn direction.

### Layer 5: Live Class Demo & Hardware Pre-Flight (`docs/DEMO_GUIDE.md`)
- Wheels-up bench test using the smartphone Calibration Panel's bounded pulse buttons (`Left`, `Right`, `Forward`) to verify `invert_steering`, `steering_trim`, and `throttle_min_move` in < 30 seconds.
- Live E-STOP response check before placing the car on the track.

---

## 3. Running Tests

```bash
# Run full automated test suite
pytest -v

# Run only fast unit & recording tests
pytest tests/test_vision.py tests/test_controller.py tests/test_recorder.py -v

# Run end-to-end 1-minute simulation race regression
pytest tests/test_simulator_e2e.py -v
```
