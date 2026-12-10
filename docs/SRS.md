# Software Requirements Specification (SRS)
## Ex4: The Amazing Race — Real-Time Autonomous Control of Mini FPV RC Cars

**Version:** 1.0  
**Scope:** End-to-end autonomous driving software stack (Perception, Control, Recording, FPV Simulation, Hardware Driver, Smartphone Web App, Auto-Tuning & Benchmarking).

---

## 1. Introduction

### 1.1 Purpose
This document defines the functional, non-functional, interface, safety, and acceptance requirements for an autonomous real-time lane-following system operating a mini Wi-Fi FPV RC car. The objective is to complete the maximum number of clean racing laps in **60 seconds** with zero human intervention and zero lane departures, while remaining simple enough for a non-CS user to operate from a smartphone.

### 1.2 Operating Modes
The software MUST execute one unified control loop across three interchangeable modes:
1. **Video Replay Mode** (Preliminary Gate 1): Offline/real-time playback of recorded FPV videos from `data/raw_videos/`.
2. **FPV Simulation Mode** (Preliminary Gate 2): Closed-loop autonomous driving inside a low-angle FPV simulator with configurable track layouts and domain randomization.
3. **Live Hardware Mode** (Race Day): Real-time RTSP video ingestion and UDP actuation of the physical Wi-Fi FPV RC car (with a software mock mode for safe desk testing).

---

## 2. Functional Requirements

### 2.1 Vision & Lane Centerline Perception (`FR-VIS`)
- **FR-VIS-01 (Yellow Centerline Detection):** Given an FPV RGB/BGR frame, detect the active lane's center ("middle line") in real time and return centerline pixel coordinates, normalized lateral offset error `e_lat ∈ [-1, 1]`, lookahead heading error `e_head` (radians), estimated curvature, lane width, and detection confidence `c ∈ [0, 1]`.
- **FR-VIS-02 (Dynamic Track & Polarity Robustness):** Automatically adapt to changing track layouts, lighting, and surface polarities—specifically supporting both **dark asphalt mats with bright/white dashed centerlines** and **bright white boards with dark/black dashed centerlines**, without hardcoding a single fixed track.
- **FR-VIS-03 (Clutter & Distractor Rejection):** Restrict processing below the camera horizon (~50% frame height) to ignore background classroom clutter (feet, chairs, tables, lights), reject checkered start/finish lines and adjacent parallel track loops, and anchor tracking to the car's current lane.
- **FR-VIS-04 (Temporal Continuity & Fallback):** Apply exponential moving average (EMA) smoothing and outlier jump rejection; gracefully fall back to lane-boundary midpoints or short-horizon hold when dashes are momentarily occluded.

### 2.2 Autonomous Driving Control (`FR-CTL`)
- **FR-CTL-01 (Steering Convention):** Output `wheel ∈ [0.0, 100.0]` where `50.0%` = straight forward, `< 50.0%` = turn left, and `> 50.0%` = turn right.
- **FR-CTL-02 (Forward-Only Speed Convention):** Output `speed ∈ [0.0, 100.0]` strictly representing forward motion (**no reverse**).
- **FR-CTL-03 (Closed-Loop Steering Law):** Compute steering from lateral offset error and lookahead heading error (PD / Pure-Pursuit law) with slew-rate limiting to prevent high-frequency weave/oscillation.
- **FR-CTL-04 (Adaptive Speed Control):** Modulate forward speed inversely with upcoming curvature and steering magnitude (fast on straights, controlled on sharp curves) and safely reduce/zero speed when lane confidence falls below threshold.

### 2.3 Visual Overlay & Mandatory Race Recording (`FR-REC`)
- **FR-REC-01 (Real-Time HUD Overlay):** Render the detected centerline clearly in **bright yellow** (`BGR=(0,255,255)`), subtle lane boundary markers, lookahead target indicator, `Wheel (%)` steering gauge, `Speed (%)` throttle bar, confidence status, FPS, and race timer/lap count.
- **FR-REC-02 (Synchronized Race Bundle):** Every run in Video, Simulation, or Live mode MUST save three synchronized artifacts in a timestamped folder under `runs/`:
  1. `original.mp4` — Raw input frames encoded in QuickTime/browser-playable MP4 (H.264 `avc1` preferred, clean fallback).
  2. `overlay.mp4` — Annotated frames with identical resolution, FPS, and frame count.
  3. `telemetry.csv` — Exact header `time,frame,wheel,speed` with **exactly 1 row per video frame** at the source frame rate (zero dropped or misaligned frames).

### 2.4 FPV Car Simulation (`FR-SIM`)
- **FR-SIM-01 (FPV Visual & Kinematic Fidelity):** Render a low-mounted wide-FOV perspective camera matching the physical mini RC car (horizon ~50–55%), driven by a kinematic bicycle model with steering limits and configurable actuation latency.
- **FR-SIM-02 (Configurable Tracks & Themes):** Load multiple closed-loop track layouts (`oval`, `s_curve`, `hairpin`) from YAML/JSON configs and render both dark-printed-mat and white-marker-board styles with optional lighting/noise domain randomization.
- **FR-SIM-03 (1-Minute Race Scoring):** Accurately count completed laps and track lane boundary departures over a 60-second autonomous run using the exact same `LaneDetector` and `Controller`.

### 2.5 Physical RC Car Integration (`FR-HW`)
- **FR-HW-01 (Protocol Integration):** Integrate the `naomital/my-car-control` Wi-Fi interface: RTSP video capture (`CAP_PROP_BUFFERSIZE=1`) and 16-byte XOR-checksummed UDP packets (`172.16.11.1:23458`, 20 Hz heartbeat).
- **FR-HW-02 (Calibration & Mapping):** Map `wheel` (`0–100%`) and `speed` (`0–100%`) cleanly to protocol bytes with configurable `invert_steering`, `steering_trim`, `throttle_min_move`, and `throttle_max`.
- **FR-HW-03 (Mock Mode):** Support full execution and automated testing without physical hardware connected.

### 2.6 KISS Smartphone Web Application (`FR-WEB`)
- **FR-WEB-01 (Mobile-First Control):** Serve a zero-build mobile-friendly web UI on local Wi-Fi with a terminal QR code at startup.
- **FR-WEB-02 (Live Monitoring & Mode Control):** Display live MJPEG FPV+Overlay stream, live Wheel/Speed gauges, lap timer, mode switcher (`Video` / `Simulation` / `Live RC Car`), Start/Stop controls, and one-tap ZIP download of race bundles.
- **FR-WEB-03 (Race-Day Calibration Panel):** Expose live sliders/toggles for vision polarity/thresholds, `invert_steering`, `steering_trim`, `throttle_min_move`, and safe short manual pulse-test buttons (pulse left / pulse right / gentle forward) for rapid 30-second trackside calibration.

---

## 3. Non-Functional Requirements

| ID | Category | Requirement | Target |
| :--- | :--- | :--- | :--- |
| **NFR-01** | Throughput | Real-time perception + control loop rate on standard laptop CPU | **≥ 30 FPS** (≤ 33.3 ms/frame mean; P95 ≤ 40 ms) |
| **NFR-02** | End-to-End Latency | Camera capture → control command emission (Live mode) | ≤ 60 ms (including `BUFFERSIZE=1` RTSP grab) |
| **NFR-03** | Portability | Cross-platform Python 3.10+ execution | macOS (Intel/Apple Silicon), Linux, Windows |
| **NFR-04** | Configurability | Zero hardcoded absolute paths or magic constants | All parameters externalized in `config/default.yaml` |
| **NFR-05** | Playability | Recorded MP4 playback in macOS QuickTime & mobile browsers | H.264 (`avc1`) codec with verified decode check |
| **NFR-06** | Usability (KISS) | Setup and launch by a non-CS student | ≤ 5 minutes from clone to smartphone UI |

---

## 4. Safety & Fail-Safe Requirements (`SR`)

- **SR-01 (Instant E-STOP):** Pressing the giant red **E-STOP** button in the smartphone UI (or `Ctrl+C` / Stop API) MUST immediately latch autonomous driving off, zero throttle (`speed = 0%`), center steering (`wheel = 50%`), and transmit 10 repeated UDP stop packets (`0x80, 0x80`) to defeat UDP packet loss.
- **SR-02 (Watchdog / Dead-Man's Switch):** If video frames stall or control updates cease for `> watchdog_timeout_sec` (default `0.6s`), the hardware adapter MUST automatically issue repeated stop+center commands.
- **SR-03 (Lost-Lane Fail-Safe):** If lane detection confidence drops below `min_confidence_to_drive` for `lost_lane_stop_frames` consecutive frames, the controller MUST command `speed = 0%` to prevent driving blindly off the track.
- **SR-04 (Pulse-Test Bounded Safety):** Manual race-day calibration pulses MUST be strictly time-bounded (`≤ 0.35s`), low-throttle, and automatically followed by a stop+center command; disabled while E-STOP is latched.

---

## 5. Acceptance Criteria

1. **Preliminary Gate 1 (Real FPV Videos):** Processing both Dark Printed Mat (`20261108112*.mp4`) and White Marker Board (`Ex4_FPV/*.mp4`) videos achieves ≥ 30 FPS on CPU, visibly tracks the lane centerline in yellow, produces sane steering/speed HUD commands, and exports synchronized `original.mp4`, `overlay.mp4`, and `telemetry.csv` with exact frame-count and FPS equality.
2. **Preliminary Gate 2 (Simulation Race):** Autonomous 60-second race in the FPV simulator completes **≥ 1 full lap** (target: multiple laps) with **0 lane departures** across multiple track shapes using the unmodified core pipeline.
3. **Automated Verification:** Full `pytest` suite passes 100% (vision, controller directionality, CSV integrity, end-to-end 1-minute sim race, hardware packet/watchdog, and web API/E-STOP tests).
4. **Live Demo Readiness:** Smartphone app streams live overlay over Wi-Fi, supports live calibration and instant E-STOP, and downloads playable race bundles.
