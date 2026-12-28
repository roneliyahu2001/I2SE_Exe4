# Software Requirements Specification (SRS)
## Ex4: The Amazing Race — Real-Time Autonomous Control of Mini FPV RC Cars

**Version:** 2.0 (one detector, one driver)  
**Scope:** End-to-end autonomous driving software stack (Perception, Control, Recording, FPV Simulation, Hardware Driver, Smartphone Web App, Auto-Tuning & Benchmarking).

---

## 1. Introduction

### 1.1 Purpose
This document defines the functional, non-functional, interface, safety, and acceptance requirements for an autonomous real-time lane-following system operating a mini Wi-Fi FPV RC car. The objective is to complete the maximum number of clean racing laps in **60 seconds** with zero human intervention and zero lane departures, while remaining simple enough for a non-CS user to operate from a smartphone.

### 1.2 Operating Modes
The software MUST execute one unified control loop across three interchangeable modes:
1. **Video Replay Mode** (Preliminary Gate 1): Playback of FPV videos from `data/raw_videos/`, of recorded races and of videos uploaded by the user.
2. **FPV Simulation Mode** (Preliminary Gate 2): Closed-loop autonomous driving inside a low-angle FPV simulator with configurable track layouts and domain randomization.
3. **Live Hardware Mode** (Race Day): Real-time RTSP video ingestion and UDP actuation of the physical Wi-Fi FPV RC car (with a software mock mode for safe desk testing).

---

## 2. Functional Requirements

### 2.1 Vision & Lane Centerline Perception (`FR-VIS`)
- **FR-VIS-01 (Yellow Centerline Detection):** Given an FPV BGR frame, detect the car's lane in real time and return the centerline in pixels, the lane centre beside the car and at a fixed distance ahead (image half-widths, + = right), where the traced path ends, a corner cue in `[-1, 1]`, and a confidence in `[0, 1]`.
- **FR-VIS-02 (Any Mat and Layout):** Work on dark mats with light lines and on white boards and pink mats with dark lines. Choose the mat from the first frames by the contrast of its lines, keep the choice only once a lane has been traced, and allow the operator to set it. No track layout is stored anywhere.
- **FR-VIS-03 (Clutter & Distractor Rejection):** Read only the road band below the horizon. Never take a solid border, the edge of the mat or a neighbouring lane's dashes for the car's own centerline; report "no lane" on a bare floor.
- **FR-VIS-04 (Temporal Continuity & Fallback):** Damp single-frame outliers, keep the lane from its borders when the dashes are out of view, and say so when the lane is lost.

### 2.2 Autonomous Driving Control (`FR-CTL`)
- **FR-CTL-01 (Steering Convention):** Output `wheel ∈ [0.0, 100.0]` where `50.0%` = straight forward, `< 50.0%` = turn left, and `> 50.0%` = turn right.
- **FR-CTL-02 (Forward-Only Speed Convention):** Output `speed ∈ [0.0, 100.0]` strictly representing forward motion (**no reverse**).
- **FR-CTL-03 (Closed-Loop Steering Law):** Steer to the middle of the lane from the offsets beside and ahead of the car (progressive P, zoned I, limited D) with a slew limit, and stay calm on straights at a loop delay of 0.25 s.
- **FR-CTL-04 (Corners):** Lock the wheel when the lane ahead reaches the corner, not earlier: a lock based on the end of the traced path is never taken while the inner border still runs beside the car. Release it as soon as the lane ahead is straight again. Never swing to the outside before a corner.
- **FR-CTL-05 (Adaptive Speed Control):** Brake for a bend ahead and in it, speed up gradually after it, and stop when the lane is lost.

### 2.3 Visual Overlay & Mandatory Race Recording (`FR-REC`)
- **FR-REC-01 (Real-Time HUD Overlay):** Render the detected centerline clearly in **bright yellow** (`BGR=(0,255,255)`), subtle lane boundary markers, lookahead target indicator, `Wheel (%)` steering gauge, `Speed (%)` throttle bar, confidence status, FPS, and race timer/lap count.
- **FR-REC-02 (Synchronized Race Bundle):** Every run in Video, Simulation, or Live mode MUST save three synchronized artifacts in a timestamped folder under `runs/`:
  1. `original.mp4` — Input frames without overlay, written as browser-playable H.264 MP4 through an FFmpeg pipe.
  2. `overlay.mp4` — Annotated frames with identical resolution, FPS, and frame count.
  3. `telemetry.csv` — Exact header `time,frame,wheel,speed` with **exactly 1 row per video frame** at the source frame rate (zero dropped or misaligned frames).

### 2.4 FPV Car Simulation (`FR-SIM`)
- **FR-SIM-01 (FPV Visual & Kinematic Fidelity):** Render a low-mounted wide-FOV perspective camera matching the physical mini RC car (horizon ~50–55%), driven by a kinematic bicycle model with steering limits and configurable actuation latency.
- **FR-SIM-02 (Configurable Tracks & Themes):** Load closed-loop track layouts from YAML (`oval`, `s_curve`, `hairpin`, and the three measured pink mats `pink_course`, `pink_loop`, `pink_hairpins`) and render dark-mat, white-board and pink-mat styles with optional lighting/noise domain randomization.
- **FR-SIM-03 (1-Minute Race Scoring):** Accurately count completed laps and track lane boundary departures over a 60-second autonomous run using the exact same `LaneDetector` and `Controller`.

### 2.5 Physical RC Car Integration (`FR-HW`)
- **FR-HW-01 (Protocol Integration):** Integrate the `naomital/my-car-control` Wi-Fi interface: RTSP video through a low-latency FFmpeg pipe that keeps only the newest frame (OpenCV as fallback) and 16-byte XOR-checksummed UDP packets (`172.16.11.1:23458`, 20 Hz heartbeat).
- **FR-HW-02 (Calibration & Mapping):** Map `wheel` (`0–100%`) and `speed` (`0–100%`) cleanly to protocol bytes with configurable `invert_steering`, `steering_trim`, `throttle_min_move`, and `throttle_max`.
- **FR-HW-03 (Mock Mode):** Support full execution and automated testing without physical hardware connected.

### 2.6 KISS Smartphone Web Application (`FR-WEB`)
- **FR-WEB-01 (Mobile-First Control):** Serve a zero-build mobile-friendly web UI on local Wi-Fi with a terminal QR code at startup.
- **FR-WEB-02 (Live Monitoring & Mode Control):** Display the live FPV + overlay stream, live Wheel/Speed gauges, lap timer, mode switcher (`Video` / `Simulation` / `Live RC Car`), Start/Stop controls, and one-tap ZIP download of race bundles.
- **FR-WEB-04 (Own Videos):** In Video Replay the user can upload an FPV video (MP4, MOV, AVI, MKV or WebM, up to 500 MB) and see it with the overlay. Files that cannot be played are refused with a clear message, existing videos are never overwritten, and uploading is blocked while a race runs.
- **FR-WEB-03 (Race-Day Calibration Panel):** Expose the track mat, `invert_steering`, `steering_trim`, the autonomous speed window (throttle bytes) and short safe pulse-test buttons (pulse left / pulse right / gentle forward) for rapid 30-second trackside calibration.
- **FR-WEB-05 (Phone Beside the Car's Wi-Fi):** The car's Wi-Fi accepts one device only. With `--hotspot` the laptop stays on it and opens its own Wi-Fi for the phone, with one QR code to join and one to open the app (Windows). Without Wi-Fi at the start, or after a change, the QR code is printed again.

---

## 3. Non-Functional Requirements

| ID | Category | Requirement | Target |
| :--- | :--- | :--- | :--- |
| **NFR-01** | Throughput | Perception + control on a standard laptop CPU, mains power | **≥ 30 FPS**; live vision **≤ 5 ms** mean, **0** skipped camera frames |
| **NFR-02** | End-to-End Latency | Decoded camera frame → control packet sent (live mode); the camera, Wi-Fi and servo add about 0.25 s that software cannot remove | ≤ 60 ms; only the newest frame is used |
| **NFR-03** | Portability | Cross-platform Python 3.10+ execution | macOS (Intel/Apple Silicon), Linux, Windows |
| **NFR-04** | Configurability | Zero hardcoded absolute paths or magic constants | All parameters externalized in `config/default.yaml` |
| **NFR-05** | Playability | Recorded MP4 playback in macOS QuickTime & mobile browsers | H.264; frame counts checked by decoding the files |
| **NFR-06** | Usability (KISS) | Setup and launch by a non-CS student | ≤ 5 minutes from clone to smartphone UI |

---

## 4. Safety & Fail-Safe Requirements (`SR`)

- **SR-01 (Instant E-STOP):** Pressing the giant red **E-STOP** button in the smartphone UI (or `Ctrl+C` / Stop API) MUST immediately latch autonomous driving off, zero throttle (`speed = 0%`), center steering (`wheel = 50%`), and transmit 10 repeated UDP stop packets (`0x80, 0x80`) to defeat UDP packet loss.
- **SR-02 (Watchdog / Dead-Man's Switch):** If video frames stall or control updates cease for `> watchdog_timeout_sec` (default `0.5s`), the hardware adapter MUST automatically issue repeated stop+center commands.
- **SR-03 (Lost-Lane Fail-Safe):** If no lane is found (or its confidence is below `r_min_conf`) for longer than `r_lost_hold_s` (0.4 s, driven at the slowest speed), the controller MUST command `speed = 0%`.
- **SR-05 (Forward Only):** With `reverse_recovery_enabled: false` (the default, never saved as true by the app) no autonomous packet may carry a throttle byte below `0x80`.
- **SR-04 (Pulse-Test Bounded Safety):** Manual race-day calibration pulses MUST be strictly time-bounded (`≤ 1.0s`), low-throttle, and automatically followed by a stop+center command; disabled while E-STOP is latched.

---

## 5. Acceptance Criteria

1. **Preliminary Gate 1 (Real FPV Videos):** Processing the FPV videos in `data/raw_videos/` and the recordings of the physical car achieves ≥ 30 FPS on CPU, visibly tracks the lane centerline in yellow, produces sane steering/speed HUD commands, and exports synchronized `original.mp4`, `overlay.mp4`, and `telemetry.csv` with exact frame-count and FPS equality.
2. **Preliminary Gate 2 (Simulation Race):** A 60-second autonomous race in the FPV simulator completes **≥ 1 full lap** with **0 lane departures** on every track shape using the unmodified core pipeline.
3. **Automated Verification:** Full `pytest` suite passes 100% (vision, controller directionality, CSV integrity, end-to-end 1-minute sim race, hardware packet/watchdog, and web API/E-STOP tests).
4. **Live Demo Readiness:** Smartphone app streams live overlay over Wi-Fi, supports live calibration and instant E-STOP, and downloads playable race bundles.
