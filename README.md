# Ex4: The Amazing Race — Real-Time Autonomous Mini FPV RC Car Framework

A production-clean, real-time autonomous driving framework for mini Wi-Fi FPV RC cars built for **Ex4: The Amazing Race**. Designed around a single decoupled perception-and-control pipeline shared identically across **FPV Video Replay**, **FPV 3D Simulation**, and the **Physical Wi-Fi RC Car**—paired with a **KISS smartphone web app** so any student (CS or non-CS) can launch, calibrate, monitor, and record autonomous races in under 5 minutes.

---

## Table of Contents
1. [Headline Results & Visual Proof](#headline-results--visual-proof)
2. [Problem Definition & Scope](#problem-definition--scope)
3. [System Architecture](#system-architecture)
4. [5-Minute KISS Quick-Start](#5-minute-kiss-quick-start)
5. [Usage Modes (Video / Sim / Live Car / Web App / Tune / Benchmark)](#usage-modes)
6. [Mandatory Race Recording Bundle](#mandatory-race-recording-bundle)
7. [Engineering Documentation](#engineering-documentation)

---

## Headline Results & Visual Proof

| What | Measured | Assignment target |
| :--- | :--- | :--- |
| **Real FPV videos** (car's own camera, white and pink mats) | ≥ 70 FPS with six videos at once, laptop on battery; a usable lane in 98.0-100 % of the frames | ≥ 30 FPS, yellow centreline |
| **60 s simulator races** (5 tracks, camera only) | 2-4 laps on every track | ≥ 1 lap in < 60 s |
| **Lane departures in those races** | **0** | 0 |
| **Live loop, 25 s stress run** (720p camera, recording, phone view) | on mains power 4.95 ms vision on average (23 Dec, three runs: 4.75-5.28), 0 skipped frames; on battery 6.0-7.1 ms, 1 skipped frame in five runs; 3 files in sync | real time |
| **Physical car** | full 60 s autonomous runs on 23 Dec 2026 (see [results](docs/RESULTS.md#the-physical-car)) | ≥ 1 lap |
| **Test suite** (`pytest -v`) | 178 passed, 0 skipped | — |

**The physical car on the white mat** (12 evenly spaced overlay frames of one 60 s autonomous run):

![Overlay frames, physical car](docs/assets/contact_sheet_real_car.jpg)

**An FPV video of the course** (`data/raw_videos/8.mp4`):

![Overlay frames, FPV video](docs/assets/contact_sheet_fpv_video.jpg)

*(Per-video tables, simulator charts, the tuner's results and the limits of the real car are in [`docs/RESULTS.md`](docs/RESULTS.md).)*

---

## Problem Definition & Scope

Given a live first-person-view (FPV) camera stream from a mini roof-mounted Wi-Fi RC car, drive **fully autonomously** (zero human-in-the-loop) to complete as many racing laps as possible in **60 seconds** without leaving the lane.

- **Minimum Pass Gate:** Complete **≥ 1 full lap in < 60 seconds** with **0 lane departures**.
- **Any mat:** the detector votes on the mat from the first frames (**dark printed mat** with light lines, **white marker board** or **pink foam mat** with dark lines) and locks the vote once it has traced a lane. No retuning; the mat can also be set by hand.
- **Control Convention (Hard Constraint):**
  - `wheel` ∈ `[0, 100]` (`50%` = straight forward, `< 50%` = steer left, `> 50%` = steer right; e.g., `55%` = slightly right).
  - `speed` ∈ `[0, 100]` (forward throttle only — **strictly no reverse**).
- **Hardware Compatibility:** Directly integrates the Wi-Fi RTSP video stream (`rtsp://172.16.11.1/live/ch00_1` with threaded latest-frame dropping) and 16-byte XOR-checksummed UDP drive protocol (`172.16.11.1:23458`, 20 Hz heartbeat, 0.5 s frame-stall watchdog, and 10× E-STOP burst) from [`naomital/my-car-control`](https://github.com/naomital/my-car-control).

---

## System Architecture

All modes run the **same** detector, driver, pipeline and recorder behind small abstract interfaces (`src/interfaces.py`). There is no second driver to choose.

- **`CorridorLaneDetector`** (`src/vision/corridor_tracker.py`): works in the camera image, on a 320 px wide band below the horizon. It extracts thin lines, classifies them as dashes or solid borders, and traces left border, dashes and right border together from the bumper upwards. It reports the lane centre beside the car and further ahead, where the traced path ends, and an early corner cue from a border that turns sideways.
- **`RacingController`** (`src/control/controller.py`): steers to the middle of the lane (progressive P, zoned I, limited D), brakes before a bend and holds full lock through a corner. Built for a loop delay of about 0.25 s.
- The physical car has its own preset (`live_*` values in `src/config.py`), because its camera, delay and turning circle differ from the simulator's car.

```mermaid
flowchart LR
    subgraph Sources["FrameSource (Pluggable Input)"]
        V["Video Replay\n(data/raw_videos/*.mp4)"]
        S["FPV 3D Simulator\n(Bicycle Model + Raycast Camera)"]
        L["Live RC Car\n(Threaded Latest-Frame RTSP)"]
    end

    subgraph Core["One autonomy core (vision < 5 ms)"]
        LD["CorridorLaneDetector\n(left border + dashes + right border,\nmat vote, corner cue)"]
        CT["RacingController\n(wheel 0-100%, corner lock,\nforward-only speed 0-100%)"]
        OV["Overlay & RaceRecorder\n(Yellow Centerline + Live HUD)"]
    end

    subgraph Actuators["CarActuator (Pluggable Output)"]
        N["No-Op Actuator\n(Video Replay)"]
        SA["Sim Physics Step"]
        HW["UDP 16-Byte Adapter\n+ 20Hz Heartbeat\n+ 0.5s Watchdog & E-STOP"]
    end

    subgraph Outputs["Outputs & KISS UI"]
        B["Race Bundle\noriginal.mp4 | overlay.mp4 | telemetry.csv"]
        W["Smartphone Web App\n(FastAPI + MJPEG + Calibration + ZIP)"]
    end

    V & S & L --> LD --> CT
    LD --> OV
    CT --> OV
    CT --> N & SA & HW
    OV --> B
    OV --> W
    W -. "E-STOP / Pulse Tests" .-> HW
    W -. "Live Calibration" .-> LD & CT
```

---

## 5-Minute KISS Quick-Start

Designed so anyone can run it on macOS, Linux, or Windows in minutes:

### 1. Setup (One-Time)
```bash
python3 -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Preliminary Requirement 1 — Process a Real FPV Video
Run the autonomous vision, yellow centerline overlay, and telemetry CSV recorder on any video in `data/raw_videos/`:
```bash
python3 -m src.cli video --input data/raw_videos/8.mp4
# The mat is detected; it can also be given:
python3 -m src.cli video --input data/raw_videos/8.mp4 --mat light
```
Outputs are automatically saved to `runs/<timestamp>_video_<name>/` containing `original.mp4`, `overlay.mp4`, and `telemetry.csv`.

### 3. Preliminary Requirement 2 — Run a 1-Minute Autonomous Race in Simulation
```bash
python3 -m src.cli sim --track config/tracks/oval.yaml --duration 60
# Or every track in config/tracks/ back-to-back:
python3 -m src.cli sim --all-tracks --duration 60
```

### 4. Unified `MODE` Switching (`SIMULATION` vs `REAL_CAR`)
Copy `.env.example` to `.env` (or pass `--mode` / set `MODE` in your shell) to run the exact same autonomous pipeline against either the 3D simulator or the physical Wi-Fi FPV car:

```bash
cp .env.example .env
```

- **Run in Simulation (`MODE=SIMULATION` — default, no hardware required):**
  ```bash
  # Linux / macOS:
  MODE=SIMULATION python3 -m src.cli run --duration 60

  # Windows (PowerShell):
  $env:MODE="SIMULATION"; python -m src.cli run --duration 60
  ```
- **Run on the Physical Wi-Fi RC Car (`MODE=REAL_CAR`):**
  1. Power on the FPV RC car and connect your computer to the car's Wi-Fi network (e.g. `FPV-XXXX`).
  2. *(Optional sanity check)* Open `rtsp://172.16.11.1/live/ch00_1` in VLC (`Media > Open Network Stream`) or test manual keyboard driving with the official starter script:
     ```bash
     python3 car_control/beginner_car_control.py
     # or: python3 -m src.cli manual
     ```
  3. Launch autonomous driving on the real car:
     ```bash
     # Linux / macOS:
     MODE=REAL_CAR python3 -m src.cli run --duration 60

     # Windows (PowerShell):
     $env:MODE="REAL_CAR"; python -m src.cli run --duration 60
     ```
  *(You can also override `CAR_IP`, `CONTROL_PORT`, and `RTSP_URL` in `.env` or `config/default.yaml`, or use `MODE=MOCK_HARDWARE` to exercise the full 16-byte UDP/XOR packet layer offline against the simulator.)*

<table>
  <tr>
    <td align="center"><strong>Car Box</strong><br><img src="assets/fpv_car_box.jpg" alt="FPV Car packaging" width="260"></td>
    <td align="center"><strong>Physical Wi-Fi FPV Car</strong><br><img src="assets/fpv_car_toy.jpg" alt="FPV Car with roof camera" width="260"></td>
  </tr>
</table>

### 5. Launch the Smartphone App (Local Wi-Fi + ASCII QR Code)
```bash
python3 -m src.cli web
# Starts in Simulation by default; set MODE=REAL_CAR to start directly in Live Car mode
```
Scan the **ASCII QR code** printed in your terminal with any smartphone on the same Wi-Fi network to view the live FPV overlay, switch between `Video Replay` / `FPV Simulator` / `Live RC Car`, run race-day steering/throttle pulse tests, trigger the giant red **E-STOP**, or download recorded race `.zip` bundles in one tap.

**Physical car on the track:** select **Live RC Car** → the app probes the car (`172.16.11.1`) and shows *"Car not reachable … check Wi-Fi connection"* if the laptop is not on the car's Wi-Fi (it never silently swaps in the simulator). **Start Live Feed** shows the real RTSP camera with a **Vision Overlay / Raw Camera** toggle so you can verify the yellow centerline on the actual track, drive manually (WASD / arrows / D-pad, speed slider, E-STOP), then press **Start Autonomous Race**. Manual driving exists only for the physical car; the *Bench options → Mock hardware* checkbox is an explicit, clearly labelled bench-test path.

---

## Usage Modes

| Mode | Command | Description |
| :--- | :--- | :--- |
| **Unified `MODE` Run** | `MODE=SIMULATION\|REAL_CAR python3 -m src.cli run` | Single entry point driven by `MODE` (`.env`, OS env, `config/default.yaml`, or `--mode`), routing the identical autonomy pipeline to either the simulator or the physical car. |
| **Manual Starter Control** | `python3 car_control/beginner_car_control.py` *(or `python3 -m src.cli manual`)* | Official starter keyboard driver from `naomital/my-car-control` (`A/D` steer, `C` center, `W/S` drive, `SPACE` stop, `X` full stop, `Q/ESC` quit) for quick Wi-Fi & hardware verification. |
| **Video Replay** | `python3 -m src.cli video --input <path.mp4>` | Runs real-time lane detection, control calculation, yellow centerline HUD, and synchronized bundle recording on recorded FPV footage. Add `--batch` to process all videos in `data/raw_videos/`. |
| **FPV Simulation** | `python3 -m src.cli sim --track <track.yaml> --duration 60` | Runs the strict vision-only closed-loop controller inside the low-angle FPV 3D simulator, counting completed laps and lane violations. |
| **Live RC Car** | `python3 -m src.cli live --real` *(or `--mock` offline)* | Connects to the physical car's RTSP stream (`172.16.11.1`) and UDP control port (`23458`) with a 20 Hz heartbeat, 0.5 s frame-stall watchdog, and auto-fallback to byte-level mock hardware when offline. |
| **Web App** | `python3 -m src.cli web` | Starts the FastAPI mobile-first controller: autonomous Simulator / Video races, **physical-car live feed + manual drive** (Live RC Car only), race-day calibration, giant red E-STOP, and `.zip` bundle downloader (with terminal LAN URL + ASCII QR code). |
| **Auto-Tuner** | `python3 -m src.cli tune` | Tries a few steps on six `RacingController` gains in short races, then checks the best one against the current gains in full 60 s races; leaving the lane disqualifies. `--apply` writes an improvement to the config. The real car's `live_r_*` values are never touched. |
| **Benchmark** | `python3 -m src.cli benchmark` | Speed, detection quality, laps and lane departures on the real FPV videos and all 5 simulator tracks. Writes the charts in `docs/assets/` and the tables in [`docs/RESULTS.md`](docs/RESULTS.md). |
| **Real-Car Check** | `python3 -m src.benchmark.real_car_check [--real-course]` | The same driver against an emulated car with the real one's delay, turning circle, camera and throttle bytes. |
| **Live Stress** | `python3 -m src.benchmark.live_stress --duration 25` | The whole live path with a 720p RTSP camera, recording and a phone watching: latency, skipped frames, file sync. |

---

## Mandatory Race Recording Bundle

Every recorded run (Video, Simulation, Live Car, or Web App) creates a directory under `runs/` with three strictly frame-synchronized files:

1. **`original.mp4`** — The camera frames without any overlay, H.264 (plays in phones and browsers).
2. **`overlay.mp4`** — Annotated FPV video with the **yellow centerline**, cyan lane borders, orange look-ahead point, confidence gauge, `Wheel: XX%` steering gauge, `Speed: XX%` bar, FPS, and lap/timer HUD.
3. **`telemetry.csv`** — Exact schema `time,frame,wheel,speed`, containing **1 row per video frame** at the exact source frame rate (zero dropped or misaligned frames).

---

## Assignment Checklist

| # | Assignment item | Where |
| ---: | :--- | :--- |
| 1 | Repository, problem and scope | this file |
| 2 | Requirements | [`docs/SRS.md`](docs/SRS.md) |
| 3 | Review of simulators | [`docs/SIMULATION_REVIEW.md`](docs/SIMULATION_REVIEW.md) |
| 4, 5 | FPV simulation and one control loop | `src/sim/`, `src/pipeline.py`, `python3 -m src.cli sim --all-tracks` |
| 6 | Real FPV video with yellow centreline, wheel and speed | `python3 -m src.cli video --input data/raw_videos/8.mp4` |
| 7 | Tuning and benchmark | [`docs/BENCHMARK.md`](docs/BENCHMARK.md) |
| 8 | Testing strategy | [`docs/TESTING_STRATEGY.md`](docs/TESTING_STRATEGY.md) |
| 9 | Recorded races (three files, original FPS) | [Mandatory Race Recording Bundle](#mandatory-race-recording-bundle) |
| 10 | Class demo and phone app | [`docs/DEMO_GUIDE.md`](docs/DEMO_GUIDE.md) |
| 11 | Results and conclusions | [`docs/RESULTS.md`](docs/RESULTS.md) |

---

## Engineering Documentation

- [AI Agent Handoff & Master To-Do Roadmap (`docs/AGENTS.md`)](docs/AGENTS.md)
- [Software Requirements Specification (`docs/SRS.md`)](docs/SRS.md)
- [Technical Review of FPV/RC Simulators (`docs/SIMULATION_REVIEW.md`)](docs/SIMULATION_REVIEW.md)
- [Testing & Verification Strategy (`docs/TESTING_STRATEGY.md`)](docs/TESTING_STRATEGY.md)
- [Auto-Tuning & Benchmark Methodology (`docs/BENCHMARK.md`)](docs/BENCHMARK.md)
- [Final Quantitative Results & Visual Proof (`docs/RESULTS.md`)](docs/RESULTS.md)
- [Live Class Demo & Race-Day Runbook (`docs/DEMO_GUIDE.md`)](docs/DEMO_GUIDE.md)
