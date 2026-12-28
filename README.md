# Ex4: The Amazing Race — Real-Time Autonomous Mini FPV RC Car Framework

A mini Wi-Fi car with a camera on its roof drives laps on its own: it sees the lane, steers and sets its speed, and nobody touches the controls. The same program analyses FPV videos,
drives a simulated car and drives the real one. It is operated from a phone.

---

## The Race

### White board, easy course: 4 laps in a minute

[![White board race, from above and through the car's camera](docs/assets/preview_white_board.webp)](docs/videos/white_board_race_side_by_side.mp4)

Four full laps in 50.9 s (12.2, 12.5, 13.1 and 13.1 s), inside the lane all the way. **Motor power 14-20 %, steering trim -5.**
Videos: [side by side](docs/videos/white_board_race_side_by_side.mp4) · [from above](docs/videos/white_board_race_topdown.mp4) · [car camera with overlay](docs/videos/white_board_race_overlay.mp4)

### Pink mat, difficult course: 3 laps in a minute

[![Pink mat race, from above and through the car's camera](docs/assets/preview_pink_mat.webp)](docs/videos/pink_mat_race_side_by_side.mp4)

Three full laps in 55.2 s (18.4, 17.9 and 18.9 s) with two tight U-turns. **Motor power 13-15 %, steering trim -5.** In laps 1 and 3 the car touches the outer line in one corner and
returns by itself; lap 2 stays inside the lane.
Videos: [side by side](docs/videos/pink_mat_race_side_by_side.mp4) · [from above](docs/videos/pink_mat_race_topdown.mp4)

*Left half: filmed from above. Right half: the car's own camera with the lane centre in yellow, wheel and speed. Click a picture for the full video. All videos are muted.*

**Update, 28 December: one bug fix.** The videos above are the races of 23 and 24 December. After them we drove another pink mat, in class, and found a bug in its U-turns: a small black mark beside
the lane was taken for a dash of the centre line, and the wheel turned the wrong way half way round. The present version fixes this. The driving logic is the same. [Details](docs/RESULTS.md#u-turns-on-the-class-mat-one-bug-fix-28-december)

**Full analysis:** [`docs/FRAMEWORK_RESULTS.md`](docs/FRAMEWORK_RESULTS.md). **All 183 recorded runs** with original video, overlay and CSV: [`runs/`](runs/README.md).

---

## Table of Contents
1. [Results in Numbers](#results-in-numbers)
2. [Problem Definition & Scope](#problem-definition--scope)
3. [System Architecture](#system-architecture)
4. [5-Minute KISS Quick-Start](#5-minute-kiss-quick-start)
5. [Usage Modes (Video / Sim / Live Car / Web App / Tune / Benchmark)](#usage-modes)
6. [Mandatory Race Recording Bundle](#mandatory-race-recording-bundle)
7. [Assignment Checklist](#assignment-checklist)
8. [Engineering Documentation](#engineering-documentation)

---

## Results in Numbers

| What | Measured | Assignment target |
| :--- | :--- | :--- |
| **Real car, white board** | **4 laps in 50.9 s** | ≥ 1 lap in < 60 s |
| **Real car, pink mat** | **3 laps in 55.2 s** | ≥ 1 lap in < 60 s |
| **Simulator races**, 60 s, 6 tracks, camera only | 2-4 laps on every track, **0** times off the lane | ≥ 1 lap, stay in the lane |
| **Real FPV videos** | a usable lane in 98-100 % of the frames, at least 59 FPS with five videos at once | yellow centre line in real time |
| **During the two races** | 5-6 ms vision per frame, 0 skipped camera frames | real time |
| **Tests** (`pytest`) | 367 passed | — |

The laps were measured in the videos from above ([how](docs/FRAMEWORK_RESULTS.md#3-how-the-laps-were-measured)). More tables and the limits of the car: [`docs/RESULTS.md`](docs/RESULTS.md).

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
The recorded races take about 700 MB. To get the project without them:
```bash
git clone --filter=blob:none --no-checkout https://github.com/roneliyahu2001/I2SE_Exe4.git
cd I2SE_Exe4
git sparse-checkout set --no-cone '*' '!runs/*/*'
git checkout
```
Then:
```bash
python3 -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Preliminary Requirement 1 — Process a Real FPV Video
Run the lane detection, the yellow centreline overlay and the CSV recorder on any FPV video, here on a recorded race:
```bash
python3 -m src.cli video --input runs/20261223_191953_web_live_car/original.mp4
# The mat is detected; it can also be given:
python3 -m src.cli video --input runs/20261223_191953_web_live_car/original.mp4 --mat light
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
  3. Launch autonomous driving on the real car. **The most convenient way is the [web app](#5-use-the-web-app-recommended).** From the terminal:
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

### 5. Use the Web App (Recommended)

**We recommend driving everything from the web app.** It is the most convenient way: every mode, the live picture with the overlay, calibration, the E-STOP and the recordings are on one page, and nothing has to be typed after the start.

**A. Real car, controlled from a phone (Windows)**

The car's Wi-Fi accepts **one device only**, and that is the laptop. With `--hotspot` the laptop stays on the car's Wi-Fi and opens a second Wi-Fi network of its own for the phone.

1. Switch on the car and connect the **laptop** to the car's Wi-Fi (`WL_FPV_CAR_...`). Do not connect the phone to it.
2. Start the app on the laptop:
   ```bash
   python -m src.cli web --hotspot
   ```
3. Scan the **first QR code** with the phone: it joins the laptop's Wi-Fi. If the phone says "no internet", stay connected.
4. Scan the **second QR code**: it opens the app (`http://192.168.137.1:8000`).
5. In the app choose **Live RC Car**, make sure *Mock hardware* is off, tap **Start Live Feed** and check the yellow line, then tap **Start Autonomous Race**. The red **E-STOP** stops the car at any time.
6. To finish, press `Ctrl+C` on the laptop. The car is stopped and the laptop's Wi-Fi network is switched off.

Join within about 5 minutes: Windows may switch off a hotspot that nobody uses. The name and password are those of *Mobile hotspot* in the Windows settings.

**B. Real car, controlled from the laptop (any system)**

Connect the laptop to the car's Wi-Fi, run `python3 -m src.cli web` and open `http://127.0.0.1:8000` in the laptop's browser. Then continue with step 5.

**C. Simulator and videos, without the car**

Connect laptop and phone to the same Wi-Fi, run the command below and scan the QR code. If the Wi-Fi changes, the app prints a new code; always scan the last one.
```bash
python3 -m src.cli web
# Starts in Simulation by default; set MODE=REAL_CAR to start directly in Live Car mode
```

**Your own video:** select **Video Replay** → **⬆ Upload your own video** → **Start Autonomous Race**. Any video from the car's camera works (MP4, MOV, AVI, MKV or WebM, up to 500 MB). The lane centre, wheel and speed are
drawn over it, and with *Record bundle* on, the three files are saved. Three recorded races are in the list too, so this mode works right after cloning.

**Physical car on the track:** select **Live RC Car** → the app probes the car (`172.16.11.1`) and shows *"Car not reachable … check Wi-Fi connection"* if the laptop is not on the car's Wi-Fi (it never silently swaps in the simulator). **Start Live Feed** shows the real RTSP camera with a **Vision Overlay / Raw Camera** toggle so you can verify the yellow centerline on the actual track, drive manually (WASD / arrows / D-pad, speed slider, E-STOP), then press **Start Autonomous Race**. Manual driving exists only for the physical car; the *Bench options → Mock hardware* checkbox is an explicit, clearly labelled bench-test path.

---

## Usage Modes

| Mode | Command | Description |
| :--- | :--- | :--- |
| **Unified `MODE` Run** | `MODE=SIMULATION\|REAL_CAR python3 -m src.cli run` | Single entry point driven by `MODE` (`.env`, OS env, `config/default.yaml`, or `--mode`), routing the identical autonomy pipeline to either the simulator or the physical car. |
| **Manual Starter Control** | `python3 car_control/beginner_car_control.py` *(or `python3 -m src.cli manual`)* | Official starter keyboard driver from `naomital/my-car-control` (`A/D` steer, `C` center, `W/S` drive, `SPACE` stop, `X` full stop, `Q/ESC` quit) for quick Wi-Fi & hardware verification. |
| **Video Replay** | `python3 -m src.cli video --input <path.mp4>` | Runs real-time lane detection, control calculation, yellow centerline HUD, and synchronized bundle recording on recorded FPV footage. Add `--batch` to process all videos in `data/raw_videos/`. In the web app you can also upload a video. |
| **FPV Simulation** | `python3 -m src.cli sim --track <track.yaml> --duration 60` | Runs the strict vision-only closed-loop controller inside the low-angle FPV 3D simulator, counting completed laps and lane violations. |
| **Live RC Car** | `python3 -m src.cli live --real` *(or `--mock` offline)* | Connects to the physical car's RTSP stream (`172.16.11.1`) and UDP control port (`23458`) with a 20 Hz heartbeat, 0.5 s frame-stall watchdog, and auto-fallback to byte-level mock hardware when offline. |
| **Web App (recommended)** | `python3 -m src.cli web` | Starts the FastAPI mobile-first controller: autonomous Simulator / Video races, **physical-car live feed + manual drive** (Live RC Car only), race-day calibration, giant red E-STOP, and `.zip` bundle downloader (with terminal LAN URL + ASCII QR code). [Steps](#5-use-the-web-app-recommended) |
| **Web App: phone + real car** | `python -m src.cli web --hotspot` | The same app when the laptop is on the car's Wi-Fi, which accepts one device only: opens the laptop's own Wi-Fi for the phone and prints two QR codes, first to join it, then to open the app (Windows). |
| **Auto-Tuner** | `python3 -m src.cli tune` | Tries a few steps on six `RacingController` gains in short races, then checks the best one against the current gains in full 60 s races; leaving the lane disqualifies. `--apply` writes an improvement to the config. The real car's `live_r_*` values are never touched. |
| **Benchmark** | `python3 -m src.cli benchmark` | Speed, detection quality, laps and lane departures on the real FPV videos and 5 simulator tracks. Writes the charts in `docs/assets/` and the tables in [`docs/RESULTS.md`](docs/RESULTS.md). |
| **Real-Car Check** | `python3 -m src.benchmark.real_car_check [--real-course]` | The same driver against an emulated car with the real one's delay, turning circle, camera and throttle bytes. |
| **Lap Measurement** | `python3 -m src.benchmark.topdown` | Lap times of the real car, measured in the two videos filmed from above. |
| **Live Stress** | `python3 -m src.benchmark.live_stress --duration 25` | The whole live path with a replayed 720p camera, recording and a phone watching: latency, skipped frames, file sync. |

---

## Mandatory Race Recording Bundle

Every recorded run (Video, Simulation, Live Car, or Web App) creates a directory under `runs/` with three strictly frame-synchronized files:

1. **`original.mp4`** — The camera frames without any overlay, H.264 (plays in phones and browsers).
2. **`overlay.mp4`** — Annotated FPV video with the **yellow centerline**, cyan lane borders, orange look-ahead point, confidence gauge, `Wheel: XX%` steering gauge, `Speed: XX%` bar, FPS, and lap/timer HUD.
3. **`telemetry.csv`** — Exact schema `time,frame,wheel,speed`, containing **1 row per video frame** at the exact source frame rate (zero dropped or misaligned frames).

---

## Assignment Checklist

| # | To-do item | Where |
| ---: | :--- | :--- |
| 1 | Repository, problem and scope | this file, [Problem Definition & Scope](#problem-definition--scope) |
| 2 | Software requirements (SRS) | [`docs/SRS.md`](docs/SRS.md) |
| 3 | Short technical review of simulators | [`docs/SIMULATION_REVIEW.md`](docs/SIMULATION_REVIEW.md) |
| 4 | Simulation close to the real video and control | `src/sim/`, [choice and comparison with the real car](docs/SIMULATION_REVIEW.md#4-architecture-decision) |
| 5 | Control loop framework in the simulation | [`docs/CONTROL_LOOP.md`](docs/CONTROL_LOOP.md) |
| 6 | Overlay on the real video: lane centre, wheel, speed | [`docs/videos/`](docs/videos/), *Video Replay* in the web app, `python3 -m src.cli video` |
| 7 | Training mechanism and benchmark, simulation and real videos | [`docs/BENCHMARK.md`](docs/BENCHMARK.md) |
| 8 | Testing strategy | [`docs/TESTING_STRATEGY.md`](docs/TESTING_STRATEGY.md), `tests/` |
| 9 | Set of recorded races: original, overlay, CSV at the original frame rate | [`runs/`](runs/README.md), [analysis](docs/FRAMEWORK_RESULTS.md#5-all-recorded-races) |
| 10 | Class demo | [script](docs/FRAMEWORK_RESULTS.md#7-class-demo), [setup](docs/DEMO_GUIDE.md) |
| 11 | Conclusions and description of the results | [`docs/FRAMEWORK_RESULTS.md`](docs/FRAMEWORK_RESULTS.md#8-conclusions) |

| Guideline | How it is met |
| :--- | :--- |
| One full loop in under a minute, in the lane | 12-13 s per lap on the white board, 17.9 s for the clean lap on the pink mat |
| No human in the loop | the driver gets the camera image only; a person starts and stops the race |
| Lane centre in yellow, wheel and speed on the FPV video | overlay on every recording |
| An FPV simulation close to the real car | same camera geometry, mats and commands; a second version with the real car's delay and turning circle |
| Start from `naomital/my-car-control` | its script is kept in `car_control/`; a test checks that our packets are equal byte for byte |
| Simple enough for any student | one install, one command, then everything on the phone |

---

## Engineering Documentation

- [Framework Results: races, analysis, conclusions (`docs/FRAMEWORK_RESULTS.md`)](docs/FRAMEWORK_RESULTS.md)
- [Control Loop Framework (`docs/CONTROL_LOOP.md`)](docs/CONTROL_LOOP.md)
- [Software Requirements Specification (`docs/SRS.md`)](docs/SRS.md)
- [Technical Review of FPV/RC Simulators (`docs/SIMULATION_REVIEW.md`)](docs/SIMULATION_REVIEW.md)
- [Training & Benchmark (`docs/BENCHMARK.md`)](docs/BENCHMARK.md)
- [Testing & Verification Strategy (`docs/TESTING_STRATEGY.md`)](docs/TESTING_STRATEGY.md)
- [Tables per video and track, limits of the car (`docs/RESULTS.md`)](docs/RESULTS.md)
- [Class Demo & Race-Day Runbook (`docs/DEMO_GUIDE.md`)](docs/DEMO_GUIDE.md)
- [Development log (`docs/AGENTS.md`)](docs/AGENTS.md)
