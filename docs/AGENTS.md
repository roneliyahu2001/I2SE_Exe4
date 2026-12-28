# AGENTS.md — AI Agent Handoff, Project State & Detailed Roadmap

> **Project:** Ex4 — *The Amazing Race: Real-Time Autonomous Control of Mini FPV RC Cars* (Ariel University, I2SE)
> **Last Updated:** 2026-12-24. This is the development log. **Start with Section 20** (final state), then 19 and 18. Sections 5-17 are the history and name code that no longer exists.
> **Purpose of This Document:** Complete technical handoff for the next AI agent or engineer joining this repository. Summarizes everything built so far, tools/protocols/architecture used, hard assignment constraints, known pitfalls already fixed, and a deeply detailed numbered To-Do roadmap for remaining work.

---

## 1. Mission & Hard Assignment Constraints (From Official Ex4 Brief)

**Goal:** Design an end-to-end, real-time, **fully autonomous** (zero human-in-the-loop during races) driving framework for a mini roof-mounted Wi-Fi FPV RC car that completes **as many laps as possible in 1 minute without leaving the lane**.

### Non-Negotiable Constraints
1. **Pass Gate:** ≥ 1 full lap in < 60 seconds with **0 lane departures**, even if the physical track layout or surface changes on race day.
2. **Preliminary Gate A (Real FPV Video):** Given an FPV video from the car, compute in real time the **middle line** (marked in **yellow**) and overlay required controls (`Wheel` & `Speed`).
3. **Preliminary Gate B (FPV Simulation):** Demonstrate the exact same control solution in a realistic FPV car simulation matching the physical car's low-angle camera and steering/throttle dynamics.
4. **Control Convention:**
   - `wheel` ∈ `[0.0, 100.0]` (`50.0` = straight forward, `< 50.0` = left, `> 50.0` = right; e.g., `55%` = slightly right).
   - `speed` ∈ `[0.0, 100.0]` (**strictly forward-only in autonomous mode** — no reverse needed or emitted by `RCCarAdapter.send()`).
5. **Mandatory Race Recording Bundle:** Every race run must produce 3 strictly frame-synchronized files at the exact original video FPS:
   - `original.mp4`
   - `overlay.mp4`
   - `telemetry.csv` with exact columns: `time,frame,wheel,speed`
6. **KISS Requirement:** Must be usable by non-CS students via a simple **smartphone web-based application** (FastAPI + mobile-first UI + terminal ASCII QR code).
7. **Hardware Compatibility:** Must preserve the physical car communication protocol from the official starter repository (`https://github.com/naomital/my-car-control`).

---

## 2. Tech Stack, Tools & Protocols Used

| Layer | Technology / Library | Details |
| :--- | :--- | :--- |
| **Language & Runtime** | Python 3.12 (`>=3.10`), `.venv` | Managed via `requirements.txt` & `pyproject.toml` (`race-rc` CLI entry point). |
| **Computer Vision** | `opencv-python>=4.9.0`, `numpy>=1.26.0` | `CorridorLaneDetector`: 320 px road band in the camera image, thin-line extraction, dash / solid classification, left border + dashes + right border traced together, border sweeps as corner cue, end of the traced path, mat vote (dark / light / pink). `vision.opencv_threads: 1`. |
| **Control & Tuning** | Pure Python + `numpy` | `RacingController`: progressive P + zoned I + limited D to the middle of the lane, corner lock, vetoes, braking for the bend ahead; bounded 2-stage tuner (`src/benchmark/tuner.py`). The real car uses the `live_*` presets in `src/config.py`. |
| **3D FPV Simulator** | Custom vectorized NumPy + OpenCV raycaster | Bicycle kinematics (`wheelbase_m=0.085`, `max_steer_rad=0.58`, `max_speed_mps=0.95`, 1-frame actuation lag), Catmull-Rom spline tracks (`oval`, `s_curve`, `hairpin`, `pink_course`, `pink_loop`), themes `dark_mat`, `white_board`, `pink_mat`, **2× supersampled textures + per-row trilinear mip-LOD + near-field unsharp mask**, floor-to-horizon rendering (no fog smear), classroom backdrop panorama aligned to the true horizon, cached sensor noise. |
| **Physical Car Protocol** | Raw UDP (`socket`) + RTSP (bundled `ffmpeg` raw pipe via `imageio-ffmpeg`, single-threaded `cv2.VideoCapture` fallback) | Official `naomital/my-car-control` protocol: IP `172.16.11.1`, UDP port `23458`, RTSP `rtsp://172.16.11.1/live/ch00_1`. 16-byte packet `ca 47 d5 00 00 00 00 00 66 [steer] [thr] 80 00 00 [xor] 99`, XOR checksum `pkt[9] ^ pkt[10] ^ pkt[11]`, zero-wait send on byte change + 20 Hz keep-alive heartbeat, 0.5 s dead-man watchdog, 10× E-STOP burst. |
| **Web Application** | `fastapi>=0.115.0`, `uvicorn[standard]>=0.30.0`, `qrcode>=7.4.2` | Zero-build vanilla HTML/CSS/JS mobile-first UI (`web/static/`), MJPEG live streaming, live calibration, E-STOP, ZIP bundle download, and **physical-car-only Live Feed + Manual Drive** (TCP reachability probe, Vision Overlay / Raw toggle, D-Pad + WASD/Arrows). |
| **Config & Env** | `PyYAML>=6.0.1` + stdlib `.env` parser | `config/default.yaml` + `.env.example` supporting `MODE=SIMULATION`, `MODE=REAL_CAR`, `MODE=MOCK_HARDWARE`, plus `CAR_IP`, `CONTROL_PORT`, `RTSP_URL`, `SIM_TRACK`. |
| **Testing & Plotting** | `pytest>=8.0.0`, `httpx>=0.27.0`, `matplotlib>=3.8.0` | See `docs/TESTING_STRATEGY.md`. Real frames and signals in `tests/data/`. |

---

## 3. Repository Architecture & File Map

```text
I2SE_Exe4/
├── .env.example                          # Unified MODE & car network env template
├── config/
│   ├── default.yaml                      # Centralized config (mode, vision, control, recording, hardware, sim, web)
│   └── tracks/{oval,s_curve,hairpin,pink_course,pink_loop,pink_hairpins}.yaml
├── car_control/
│   └── beginner_car_control.py           # Official starter manual keyboard driver (verbatim from naomital/my-car-control)
├── assets/
│   ├── fpv_car_box.jpg                   # Hardware packaging reference photo (starter repo)
│   └── fpv_car_toy.jpg                   # Physical Wi-Fi FPV car photo (starter repo)
├── src/
│   ├── interfaces.py                     # Core ABCs: FrameSource, CarActuator, LaneDetector, Controller
│   ├── config.py                         # Typed YAML + .env/OS env loader & MODE validator
│   ├── pipeline.py                       # Unified AutonomousPipeline (hot path read->detect->compute->send; HUD/encode on worker thread)
│   ├── cli.py                            # CLI: run | manual | video | sim | live | web | tune | benchmark
│   ├── video_source.py                   # VideoFileSource, RealtimePacer, NoOpActuator
│   ├── realtime.py                       # Windows power-throttling opt-out, priorities, battery state
│   ├── vision/
│   │   ├── corridor_tracker.py           # CorridorLaneDetector (the only detector), build_lane_detector()
│   │   ├── corridor_trace.py             # Row-by-row trace of both borders and the dashes, sweeps
│   │   └── cv_debug.py                   # Drawing of the CV view
│   ├── control/controller.py             # RacingController (the only driver), build_controller()
│   ├── sim/
│   │   ├── track.py                      # Catmull-Rom spline track + high-quality procedural textures
│   │   ├── renderer.py                   # Vectorized 3D pinhole FPV renderer with smooth horizon fade
│   │   └── simulator.py                  # Bicycle physics + lap/violation/CTE metrics (FrameSource + CarActuator)
│   ├── hardware/
│   │   ├── live_stream.py                # FFmpegPipeVideoSource (primary), LiveStreamVideoSource (OpenCV, 1 thread), open_live_stream()
│   │   ├── rc_car_adapter.py             # 16-byte UDP protocol, RCCarAdapter (zero-wait send), MockCarSimSource
│   │   └── factory.py                    # Unified CarBackend factory for MODE=SIMULATION | REAL_CAR | MOCK_HARDWARE
│   ├── recording/
│   │   └── overlay_and_recorder.py       # Smooth-curve yellow centerline HUD + synchronized RaceRecorder (mp4v on Windows)
│   └── benchmark/
│       ├── tuner.py                      # Bounded 2-stage coordinate auto-tuner
│       ├── evaluator.py                  # Videos + 5 tracks, charts, generated part of RESULTS.md
│       ├── real_car_check.py             # Emulated real car driven by the 16-byte packets
│       └── live_stress.py                # Whole live path against a local 720p RTSP server
├── web/
│   ├── cv_view.py                        # CV view worker (draws the detector's own snapshot)
│   ├── server.py                         # FastAPI server (auto race, PHYSICAL-car live feed/manual drive, calibration, E-STOP, ZIP)
│   └── static/{index.html,app.js,style.css}
├── tests/                                # see docs/TESTING_STRATEGY.md; real frames and signals in tests/data/
└── docs/
    ├── AGENTS.md                         # THIS FILE — Agent handoff & detailed roadmap
    ├── SRS.md                            # Software Requirements Specification
    ├── SIMULATION_REVIEW.md              # Technical review of related FPV/RC simulators
    ├── TESTING_STRATEGY.md               # Verification & testing strategy
    ├── BENCHMARK.md                      # Auto-tuner & benchmark methodology
    ├── RESULTS.md                        # Quantitative results & visual contact sheets
    └── DEMO_GUIDE.md                     # Race-day runbook & class demo guide
```

---

## 4. Quick Commands for the Next Agent

```powershell
# Activate / run with project venv on Windows:
.venv\Scripts\python.exe -m pytest -v

# Unified MODE execution (SIMULATION vs REAL_CAR vs MOCK_HARDWARE):
$env:MODE="SIMULATION"; .venv\Scripts\python.exe -m src.cli run --duration 60
$env:MODE="REAL_CAR";   .venv\Scripts\python.exe -m src.cli run --duration 60

# Launch Smartphone Web App (includes Live Feed + Manual Control + Auto Race + Calibration + E-STOP):
.venv\Scripts\python.exe -m src.cli web

# Launch official starter manual keyboard script directly:
.venv\Scripts\python.exe -m src.cli manual

# Run video replay, simulation, tuning, or full benchmark:
.venv\Scripts\python.exe -m src.cli video --input data/raw_videos/8.mp4
.venv\Scripts\python.exe -m src.cli sim --all-tracks --duration 60
.venv\Scripts\python.exe -m src.cli tune --max-candidates 12
.venv\Scripts\python.exe -m src.cli benchmark
```

---

## 5. Key Pitfalls Already Solved (Do Not Regress!)

1. **Windows `libopenh264` VideoWriter Crash:** OpenCV's bundled FFmpeg on Windows fails when probing `avc1`/`H264` with `Unspecified error (-1313558101)`. Fixed in `src/recording/overlay_and_recorder.py` by preferring `mp4v` first on `win32` and caching the working codec.
2. **Windows Path Separators in Web API:** `Path.relative_to()` returns backslashes on Windows while YAML/UI use POSIX forward slashes. Fixed in `web/server.py` using `.as_posix()`.
3. **Autonomous Forward-Only vs Manual Reverse:** `RCCarAdapter.send()` and `build_packet()` strictly clamp throttle `>= 0x80` (Ex4 autonomous hard constraint, verified by `test_strict_forward_only_throttle_clamping`). Manual reverse (`0x76`..`0x40`) is isolated exclusively in `RCCarAdapter.send_manual()` for interactive Web App / bench testing.
4. **Starter Protocol Byte Parity:** `test_starter_repo_protocol_byte_parity` imports `car_control/beginner_car_control.py` and asserts byte-for-byte equality on IP, port, RTSP URL, offsets, and `build_packet()` output. Never break this test.
5. **OpenCV thread-pool overhead (dev-ran):** With OpenCV's default pool (one thread per core, 16 here) the tiny 240×240 BEV ops spend more time in fork/join than in compute. `vision.opencv_threads: 1` (applied in the detector constructor via `cv2.setNumThreads`) cut mean vision latency by ~35%. It is process-global, so don't raise it to speed other code without re-benchmarking vision.
6. **White balance must never use dark asphalt (dev-ran):** Gray-world on dark pixels "corrects" the blue-tinted charcoal asphalt and pushes white dashes into high chroma (they then fail the `chroma <= 42` dash test). `_neutralize_color_cast()` only uses BRIGHT near-neutral pixels (relative chroma) and only corrects when they cover ≥ 25% of the near field, i.e. white-board scenes. Guarded by `test_dark_mat_rejects_yellow_tire_barrier_and_curbs` and `test_neutral_white_balance_removes_color_cast`.
7. **No silent simulator fallback in the web app (dev-ran):** In `Live RC Car` mode both the live feed and the autonomous race call `check_car_reachable()` (TCP probe of the RTSP port, ~1 s) and use `build_live_stack(..., allow_fallback=False)`. The web session starts with `mock=False` regardless of `hardware.mock_mode`; mock hardware is only an explicit opt-in (`MODE=MOCK_HARDWARE` or *Bench options → Mock hardware*). Manual driving is refused in `sim`/`video` modes (`400`).
8. **Stale UI on phones (dev-ran):** Browsers heuristically cached `/static/app.js`, so a phone kept running old JS after an update. A middleware sets `Cache-Control: no-cache` on `/` and `/static/*` (ETag revalidation keeps it cheap).
9. **Pipeline recording must stay frame-complete:** the async render worker uses a bounded queue with **backpressure** (never drops), so `original.mp4`/`overlay.mp4`/`telemetry.csv` keep 1 row/frame. Only the actuation is decoupled: `actuator.send()` always fires before any HUD/encoding for that frame (`test_pipeline_async_render_keeps_every_frame_and_actuates_first`).
10. **Colored mats are road, not barriers (dev-ran, real course):** the real course is a **saturated pink foam mat with black borders + black dashes**. The neutral-chroma tests (`chroma <= 50` board / `chroma >= 44` barrier) read the whole mat as a colored barrier wall. `_update_surface_model()` learns the road color on the **raw** BEV (before white balance, which would wash the mat out) over the wide near/mid-field zone `_SURF_ROWS=(150,236)`, `_SURF_COLS=(60,180)` (sub-sampled ×2), **excluding dark pixels** (`L < 0.6·p75(L)`: dashes, borders, out-of-FOV black). The bright pixels are only learned as the road when they are the majority of the zone **and** of the bumper footprint — otherwise the grass/sand/curbs of a dark-mat hairpin were learned as a "colored surface" (hairpin dark_mat seed 7 went off-track before this guard). Lab chroma ≥ `colored_surface_min_chroma` (20) enters, `< 20 − colored_surface_hysteresis` (14) leaves. Measured (EMA): neutral surfaces peak at 17.4 (1080p asphalt clip), real pink on-mat ≥ 29.7 — so **15/−4 would false-trigger on asphalt; keep 20/−6**. While colored: light-road segmentation with a same-chromaticity board mask, 3×3 closing, full-length stroke search, borders extended ≤ 60 px upward, white balance skipped. HUD `COLOR-MAT`.
11. **The dash under the bumper must never become a wall (dev-ran, real run 17:44):** the thick near dash touches the BEV bottom edge (hole-filling never closes it) and is up to ~75 px long, often merged with the next dash into a > 90 px stroke. Classified as a border it split the lane and the car tracked the half-lane right of the dashes, steering right into a left-hand bend at speed 60–73 (the run left the mat in ~1.5 s). Fixes: colored-mat border rule is `max(bw,bh) > 90 or area > 1600 or (diag > 62 and bbox fill < 0.25)` (real borders fill 0.06–0.09, dashes ≥ 0.4); the merged near dash is returned from the borders by `_demote_bumper_chain_stroke()` (see 15; the earlier `_demote_flanked_centerline()` was removed — it demoted real borders); dash candidates are OR-ed into the board so the lane stays one corridor. Guarded by `test_dusky_cool_pink_mat_with_dash_under_bumper` (4 cases).
12. **Polarity on a bright colored mat:** with the colored model off/unsettled, `_determine_polarity()` measured only neutral pixels (= the black dashes, V≈40) and called the mat `dark_road`. When neutral pixels are < 35 % of the FOV patch, the whole patch's V median is used instead (`test_pink_polarity_never_dark_road_without_colored_model`).
13. **Turn memory must still honour the hard stop:** `AutonomousController` latches a turn after `turn_confirm_frames` confident same-direction frames and holds the latched wheel + `turn_hold_speed` through bad frames (conf < `turn_memory_conf`, `bev_hold`, `none`), but `lost_lane_stop_frames` is checked first and clears the latch. The detector keeps curvature intact for the first 3 lost frames (was `*0.90` from frame 1).
14. **Live feed lag lives in three places:** FFmpeg's demux/decode buffers (fixed by UDP low-latency options + `_grab_newest()` drain: a `grab()` faster than `rtsp_drain_fast_grab_ms` (4 ms; buffered 720p grab p50 1.4 / p95 3.4 ms measured) was already queued → skip it, `retrieve()` only the newest), the server (condition wake-ups, one shared JPEG encode per frame, raw frame published before vision/HUD) and the **browser** (MJPEG has no backpressure, so slow phones queue seconds). The UI uses `/ws/stream` with exactly one frame in flight; `/stream.mjpg` stays as fallback.
15. **A solid border is never the centerline (dev-ran, real run 18:36):** on the real course several loops lie side by side, so ≥ 3 border strokes are almost always in view. The old `_demote_flanked_centerline()` ("a long stroke with borders on both sides is the merged centerline") then demoted a **neighbouring loop's / our own solid border** to "dash", the corridor was flooded around it and the yellow line sat on the border for ~70 % of the run (558/795 frames `bev_corridor`). It is replaced by (all colored-mat only, in `_segment_light_road_bev`): `_validate_mat_dashes()` (dash thickness ≤ 24 px and mat on **both** flanks of the stroke on ≥ 50 % of its rows — a border fragment clipped by the BEV/ROI edge or seen in a sharp turn has floor / another border / the FOV edge on one side), `_select_dash_chain()` (the dominant collinear chain `x = a + b·y`, members weighted by mass `min(area,140)/60` so a border broken into 3-px slivers in the far field cannot outvote real dashes, ±9 px residual, distance to the tracked lane as tie-break) and `_demote_bumper_chain_stroke()` (only a stroke that touches the bumper, is ≤ 140 px and runs **along the validated chain** — the thick merged near dash — is returned from the borders). The corridor flood is seeded on the chain (`seed_mask`), a centerline prior (value 128) is drawn along the chain inside the corridor, and `_chain_windows()` samples the centerline from the chain when ≥ 2 dashes are validated (a bottom-up window search started on the border when the car had drifted onto it). **The chain must be reachable:** `_chain_reaches_bumper()` accepts it only if its lane touches the bottom 12 BEV rows near the car/tracked lane without crossing a border wall; otherwise (e.g. the return leg seen straight ahead inside a hairpin — sim hairpin pink_mat went off-track at lag 1/2 before this) the chain is dropped and only dashes inside the bumper-seeded corridor are used. Guarded by `test_neighbour_lane_dashes_beyond_a_border_are_not_followed`, `test_neighbour_loop_solid_borders_are_never_the_centerline`, `test_drift_onto_border_steers_back_to_dashes` (×2), `test_borders_clipped_in_sharp_turn_are_rejected` (×2).
16. **`cv2.VideoCapture` belongs to one thread:** `grab()`/`retrieve()` can raise `cv2.error: Unknown C++ exception` on a corrupt packet or dropped stream; it killed `rtsp-reader`. `_grab_newest()` now catches `cv2.error` (counted in `_grab_errors`, logged sparsely) and returns `(False, None)`; the stall timeout in `read()` still ends a dead stream. `release()` runs **only** in `_reader_loop()`'s `finally`; `close()` joins (2.5 s) and never releases a capture whose reader is still inside `grab()` (`test_rtsp_reader_survives_cv2_error_and_releases_only_in_reader_thread`).
17. **Ctrl+C on Windows needs the streams to end:** uvicorn waits for open connections, and `/stream.mjpg` / `/ws/stream` never close by themselves, so Ctrl+C hung. `RaceSession.shutdown_event` + `request_shutdown()` (wakes `frame_cond`, sets `stop_event`) end both stream loops; `run_server()` subclasses `uvicorn.Server.handle_exit` (uvicorn installs its own SIGINT/SIGTERM/SIGBREAK handlers, so a plain `signal.signal` would be overwritten) and uses `timeout_graceful_shutdown=2`; lifespan teardown calls `session.shutdown()` (stop packet first, bounded 1.5 s race-thread join, adapter close = stop burst). Measured: server with an open MJPEG + WebSocket client exits **0.24 s** after the break signal; WS clients get close code 1001/1012 (`test_shutdown_event_ends_open_streams_promptly`).
18. **Live GUI settings read the shared config every frame:** the speed window (`hardware.throttle_min_move_byte` / `throttle_max_byte`, set by the Autonomous Speed slider) and the ROI frame (`recording.show_roi_frame`) are applied by writing `session.cfg`; `AutonomousController.speed_scale` and the pipeline's renderer read them on every frame, so no race restart is needed. Do not copy these values into the controller/pipeline at construction time.

---

## 6. Master To-Do List — Completed Work (Detailed)

1. **[DONE] Repository Initialization, Problem Definition & Scope (`README.md`)**
   - Created modular repo structure, `requirements.txt`, `pyproject.toml`, `.gitignore`, and comprehensive `README.md` aligned with Ex4.
2. **[DONE] Software Requirements Specification (`docs/SRS.md`)**
   - Documented functional/non-functional requirements, hard constraints, safety layers, interfaces, and acceptance criteria.
3. **[DONE] Technical Review of Related Simulators (`docs/SIMULATION_REVIEW.md`)**
   - Evaluated existing RC/FPV simulators (DonkeyCar, Gazebo, Webots, CARLA, custom 2.5D/3D) and justified the custom lightweight vectorized FPV raycaster.
4. **[DONE] Custom 3D FPV Racing Simulator (`src/sim/`)**
   - Built Catmull-Rom spline track generator (`oval`, `s_curve`, `hairpin`), dual themes (`dark_mat`, `white_board`), bicycle dynamics with actuation lag, lap/violation/CTE tracking, and upgraded visual realism (mowed turf, runoff apron, anti-aliased asphalt & curbs, curved dashes, smooth horizon fog blend).
5. **[DONE] Unified Real-Time Vision & Autonomous Control Pipeline (`src/vision/`, `src/control/`, `src/pipeline.py`)**
   - Implemented `PolarityAdaptiveLaneDetector` (BEV IPM, auto dark/light polarity, barrier-bounded ego-corridor, 10-window search, 3-state Huber-Kalman filter) and `AutonomousController` (Pure-Pursuit + PD + adaptive steering EMA + curvature speed control).
   - Achieved 80–180+ FPS core throughput, 99.7–100% valid detection on real FPV videos, and 0 lane violations across all 3 simulator tracks.
6. **[DONE] Synchronized Overlay & Race Bundle Recorder (`src/recording/overlay_and_recorder.py`)**
   - Upgraded HUD overlay with smooth polynomial curves, glowing perspective-tapered yellow centerline, clean translucent lane corridor, target reticle, and compact telemetry HUD.
   - Outputs frame-exact `original.mp4`, `overlay.mp4`, and `telemetry.csv` (`time,frame,wheel,speed`) with Windows `mp4v` codec fix.
7. **[DONE] Training/Tuning Mechanism & Benchmark Suite (`src/benchmark/`, `docs/BENCHMARK.md`, `docs/RESULTS.md`)**
   - Implemented 2-stage bounded coordinate auto-tuner (`tuner.py`) and automated multi-video + multi-track benchmark evaluator (`evaluator.py`) generating visual contact sheets and charts.
8. **[DONE] Official Starter Repo Merge & Unified `MODE` Abstraction (`car_control/`, `src/hardware/factory.py`, `.env.example`)**
   - Merged `naomital/my-car-control` (`beginner_car_control.py`, hardware photos, sample video) without altering its UDP/RTSP protocol.
   - Built `create_car_backend()` switching cleanly between `MODE=SIMULATION`, `MODE=REAL_CAR`, and `MODE=MOCK_HARDWARE`.
   - Added byte-for-byte protocol parity tests in `tests/test_hardware.py`.
9. **[DONE] KISS Smartphone Web App with Live Feed & Manual Control (`web/`)**
   - Built FastAPI + MJPEG web app with LAN URL + ASCII QR code, mode switching, live race-day calibration, pulse tests, giant red E-STOP, ZIP bundle download, and **Live Camera Feed + Manual Drive** (D-Pad, speed slider, keyboard WASD/Arrows).
10. **[DONE] Testing Strategy & Automated Verification (`docs/TESTING_STRATEGY.md`, `tests/`)**
    - Created 6 pytest suites covering vision, controller, recorder, simulator E2E, hardware protocol/watchdog/E-STOP/parity, and Web API/manual drive.
11. **[DONE — dev-ran] Track-Ready Ultra-Low-Latency Vision (`src/vision/lane_detector.py`, `src/pipeline.py`, `src/hardware/rc_car_adapter.py`)**
    - Early ROI band crop: `_band_mapping()` slices (zero-copy view) only the rows/cols the IPM trapezoid needs, resizes just that band, and warps with `M @ T` (exact pixel-center mapping; `test_early_roi_band_warp_matches_full_frame_warp` checks equality with the full-frame path at 640×360, 848×478 and 1920×1080). Optional `vision.roi_side_margin_frac`.
    - Neutral luminance: bright-neutral white balance (`vision.neutral_white_balance`), `cv2.stackBlur(25)` local background (≈ Gaussian 35×35, 8× faster) for the white top-hat / black-hat, `cv2.threshold`/`bitwise` masks instead of NumPy boolean chains, `cv2.split`/`max`/`min` chroma, LUT-based blob masks (no per-blob full-frame `labels == lbl` scans), vectorized BEV→FPV projection.
    - Pipeline: hot path is `read → detect → compute → actuator.send`; HUD overlay, MP4 encoding and web preview run on a `pipeline-render` worker thread (`async_render=True`). HUD blends only touch bounding boxes (no full-frame copies).
    - RTSP: `LatestFrameRTSPSource` still delivers only the freshest frame and now sets FFmpeg low-latency flags (`fflags;nobuffer|flags;low_delay|max_delay;0|reorder_queue_size;0`) via `OPENCV_FFMPEG_CAPTURE_OPTIONS` unless the user set it.
12. **[DONE — dev-ran] Web App: Physical-Car-Only Live Feed & Manual Drive + UI Polish (`web/`)**
    - Removed simulator manual driving (`_manual_sim`); `/api/manual/start` requires `Live RC Car` mode; `/api/manual/control` requires an active live session.
    - `GET /api/car/check` + automatic probe when switching to Live RC Car: *"Car not reachable at 172.16.11.1 — check Wi-Fi connection"*. Status exposes `car` (ip, rtsp_url, control_port, live_is_mock).
    - New layout: mode tabs → stream (Vision Overlay / Raw Camera) → Physical Car panel (connection line, Start/Stop Live Feed, D-pad, speed slider, kbd hints, Bench options) → E-STOP + Start Autonomous Race → telemetry → source/calibration/recordings. Start Autonomous Race hands the car over from manual automatically.
13. **[DONE — dev-ran] Simulator Visual Realism (`src/sim/track.py`, `src/sim/renderer.py`) & HUD polish**
    - `dark_mat`: mowed turf, sand runoff, yellow/black barrier ribbon, red/white curbs, correlated asphalt grain, anti-aliased 3-row checkered line. `white_board`: laminate wood-plank floor, foam board with contact shadow & paper texture, crisp black tape borders/dashes.
    - Renderer: 2× supersampled texture (`texture_supersample` in track YAML, default 2.0), per-row trilinear mip LOD (kills far-field shimmer), bicubic + magnification-weighted unsharp mask for the near field, floor rendered to 9 m with a short soft horizon blend, classroom panorama (lights, whiteboard, door, boxes, chairs) whose floor line sits on the true horizon, cached noise frames (~20% faster render).
    - Controller: `control.speed_min_cruise` 24 → **20** (earlier hairpin turn-in; 13/13 seed/theme runs at 0 violations).
    - HUD: scale now grows with resolution (crisp on 1080p), lane-corridor tint is built only over the y-span both boundaries share (no ragged wedges on hairpins).

14. **[DONE — dev-ran] Real pink-mat course support (`src/vision/lane_detector.py`, sim theme `pink_mat`)**
    - First real-car session (`runs/20261214_170248_web_live_car`, 373 frames): before, the pink mat was read as `DARK-MAT` and the yellow line followed a black border; after, every on-mat frame is `COLOR-MAT` with the centerline on the dashes and the corridor bounded by the two borders (99.2% valid frames, the rest are lens-covered/off-mat frames).
    - New simulator theme `pink_mat` (`--theme pink_mat`, web Theme selector): the white-board layout with a pink foam surface for closed-loop testing of the real course.

15. **[DONE — dev-ran] Real-track fixes after the first live runs (Section 8 items 1–5)**
    - Vision: wide dark-excluding surface sampler + majority guard, dark-on-bright polarity guard, dash-under-bumper / merged-centerline handling (pitfalls 10–12). Both real runs now track the dashes: run 17:44 frames 0–22 were steering toward the right half-lane at bev_dash; now on the dashes at 99 %. Run 17:02: bev_dash frames 195 → 238.
    - Control (`src/control/controller.py`): `heading_slowdown_gain` (brake on the far-field bearing before turn-in), asymmetric speed filter (`speed_brake_alpha` 0.85 per frame, `speed_accel_per_step` 2.2 %/frame), turn memory (`turn_memory_*`, `turn_confirm_frames`, `turn_threshold_wheel`, `turn_release_*`, `turn_hold_frames`, `turn_hold_speed`). `speed_max_straight` 84 → 72, `hardware.throttle_max_byte` 255 → **154 (0x9A)** (dataclass default 168 → 154).
    - Overlay: edge-pinned boundary points (`x ≤ 4` / `x ≥ W−5`) dropped; low-confidence / hold / turn-memory frames draw a dashed translucent amber centerline + `HOLD` / `TURN MEM` badge (no corridor fill, no boundaries, no target reticle); status line shows `TURN MEM` / `CORNER`.
    - Live feed: `hardware.rtsp_transport` (udp → automatic tcp retry), `rtsp_drain_fast_grab_ms`, `rtsp_max_drain`; `LatestFrameRTSPSource.stats()` (transport, capture_fps, frame_age_ms, drained_packets) shown in `/api/status → car.camera`; `web.jpeg_quality` 80 → 65, new `web.stream_width` 640; `/ws/stream?view=overlay|original` (ACK-per-frame) used by `app.js`, MJPEG fallback after 3 failed WS connects.

16. **[DONE — dev-ran] End-to-end live latency (decode → control → UDP)**
    - Decode (`src/hardware/live_stream.py`): `open_live_stream(url, backend="auto"|"ffmpeg"|"opencv", transport="auto"|"udp"|"tcp")`. Primary = bundled ffmpeg (`imageio-ffmpeg`) → raw `bgr24` on stdout with `-fflags nobuffer -flags low_delay -probesize 32 -analyzeduration 0 -avioflags direct` (no H.264 frame threading), stderr drained by a thread that parses the output size. Fallback = OpenCV with `CAP_PROP_N_THREADS=1` (the default multi-threaded decoder held back cores−1 frames ≈ 500 ms) and a temporary `OPENCV_FFMPEG_CAPTURE_OPTIONS`. Config: `hardware.rtsp_backend`, `hardware.rtsp_transport` (both `auto`); the old grab/drain knobs are gone. `LatestFrameRTSPSource` is now an alias of the OpenCV backend.
    - Both backends overwrite one newest-frame slot (`skipped_frames` counts frames the control loop never saw); `stats()` → `stream_fps` (after a 0.4 s connect burst, 0.8 s windows), `frame_age_ms`, `buffer_lag_ms` (OpenCV, PTS-based), `skipped`. `FramePacket.received` = arrival stamp (`time.perf_counter()` — `time.monotonic()` is 15.6 ms on Windows/Py3.12).
    - Control path (`src/pipeline.py`): live modes use `async_post` → `_PostProcessor` worker with an unbounded queue; under backlog (≥ 3) it reuses the last overlay but still logs every frame (MP4s, `telemetry.csv`, new `diagnostics.csv`), UI redraws ≤ 30 Hz, worker errors re-raised on the next `submit()`/`close()`, shutdown = `actuator.stop()` then drain. `RaceRecorder` encodes on its own writer thread. HUD (live) shows `PC x ms (vision y)`, `Stream fps | Age`, decoder/lag/skip/queue.
    - UDP (`RCCarAdapter`): packet state + socket send under one lock; `send()` transmits immediately when the 16 bytes change (`immediate_sends`), identical bytes are left to the heartbeat, which keeps a 20 Hz keep-alive and the 0.5 s dead-man stop.
    - Web UI: 2-column layout (feed + action bar left, sticky telemetry sidebar right; stacks on phones), SVG steering wheel (±135°) + speed gauge with live steering/throttle hex bytes, race status/laps/best lap/FPS·latency/lane-track grid, Autonomous Speed card (min/max % of motor power, see section 14), keys `+`/`-` move the max, Space/Esc = E-STOP. Telemetry pushed at 15 Hz over `/ws/telemetry` (fallback: poll `/api/telemetry`).

### dev-ran Benchmarks (2026-12-14, Windows, 16-core CPU)

Vision + control latency on real FPV video (same machine, back-to-back, best of 2 × 900 frames; `HEAD` detector vs dev-ran detector):

| Clip | Resolution | mean_vision_ms (before → after) | p95_vision_ms (before → after) | core_fps (before → after) | valid detection |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `data/raw_videos/8.mp4` (white board) | 848×478 | 10.19 → **6.92** | 16.01 → **7.90** | 96 → **138** | 100.0% → 100.0% |
| `data/raw_videos/20260629103348.mp4` | 1920×1080 | 15.49 → **5.74** | 24.69 → **7.32** | 63 → **170** | 100.0% → 100.0% |

(Under heavy parallel load, e.g. 4 simultaneous recorded sims, the same code measures 10–14 ms mean; benchmark on a quiet machine.)

Recorded 60 s simulator races (`python -m src.cli sim --track <t> --duration 60 --output-dir ...`, seed 1234, new renderer), every bundle = `original.mp4` + `overlay.mp4` + `telemetry.csv` with 1800 rows, codec `mp4v`, zero VideoWriter errors:

| Track (theme) | Laps | Violations | Lane stay | CTE RMSE | max\|CTE\| |
| :--- | :--- | :--- | :--- | :--- | :--- |
| oval (dark_mat) | 3 | 0 | 100% | 1.44 cm | 3.50 cm |
| s_curve (white_board) | 2 | 0 | 100% | 1.57 cm | 3.80 cm |
| hairpin (dark_mat) | 2 | 0 | 100% | 2.43 cm | 10.96 cm |
| oval (white_board) | 2 | 0 | 100% | 2.24 cm | 5.69 cm |

**After the Section 8 fixes (2026-12-14 evening)** — quiet machine, 900 frames, vision + control, original `HEAD` detector vs now: `8.mp4` mean **10.96 → 6.94 ms**, p95 13.88 → 8.59 ms, core 91 → 144 FPS, valid 100 → 100 %; 1080p clip mean **14.03 → 7.04 ms**, p95 21.97 → 9.45 ms, core 71 → 142 FPS, valid 100 → 100 %. Colored-surface model costs ≈ 0.2–0.45 ms/frame. Real pink runs: 17:44 mean 6.14 ms (100 % frames with a lane estimate), 17:02 mean 6.75 ms (99.2 %).

Full 3 × 3 matrix after the controller changes (60 s, seed 1234, recorded, 1800 telemetry rows each, `mp4v`, 0 VideoWriter errors) — every run **0 violations / 100 % lane stay**:

| Track | dark_mat | white_board | pink_mat |
| :--- | :--- | :--- | :--- |
| oval | 2 laps, max\|CTE\| 2.97 cm | 2 laps, 4.84 cm | 2 laps, 3.33 cm |
| s_curve | 1 lap, 3.63 cm | 1 lap, 3.79 cm | 1 lap, 3.69 cm |
| hairpin | 1 lap, 7.36 cm | 1 lap, 7.02 cm | 1 lap, 9.88 cm |

Lap counts dropped vs. the earlier table (top speed 84 → 72 and the gradual-acceleration filter) — deliberate: the real car left the mat at speed 60–73. Raise `speed_max_straight` / `speed_accel_per_step` only after clean real laps.

Earlier (before the controller changes) — pink-mat theme (real course look), 60 s, seed 1234, recorded (1800 telemetry rows each, `mp4v`, no VideoWriter errors): oval **3 laps**, s_curve **2 laps**, hairpin **2 laps**, all **0 violations / 100% lane stay**, max|CTE| 7.5 / 6.8 / 7.5 cm. Real videos unchanged by the colored-mat mode (0 colored frames on `8.mp4` and the 1080p clip, still 100% valid).

Robustness sweep (`speed_min_cruise=20`): 3 tracks × seeds {42, 1234, 7} + cross-theme runs (hairpin/oval on white_board, s_curve on dark_mat, hairpin white_board seed 7) → **13/13 runs: ≥ 1 lap, 0 violations, 100% valid detection, max|CTE| ≤ 11 cm** (half-width 14 cm). With `speed_min_cruise=24` hairpin seed 7 grazed the edge (14.03 cm).

---

## 7. Master To-Do List — Future Roadmap (Ordered Execution Plan)

### Phase A — Physical Car Bring-Up & Bench Calibration (Highest Priority)
1. **Verify PC ↔ Car Wi-Fi & RTSP Connectivity:**
   - Connect laptop to the physical car's Wi-Fi AP (`FPV-XXXX`), disconnect competing phones, verify `ping 172.16.11.1`, and confirm live stream in VLC (`rtsp://172.16.11.1/live/ch00_1`).
   - If the assigned car uses a different IP/port/RTSP path, copy `.env.example` → `.env` and update `CAR_IP`, `CONTROL_PORT`, `RTSP_URL`.
2. **Bench-Test Manual Control via Web App & Starter Script:**
   - Elevate the car's wheels off the ground.
   - Run `.venv\Scripts\python.exe -m src.cli web`, select **Live RC Car** (the connection line must turn green — if it says *Car not reachable*, fix Wi-Fi first), click **Start Live Feed**, and verify:
     - Live RTSP video appears smoothly in the browser (`Vision Overlay` and `Raw Camera` views) and the yellow centerline locks onto the real track.
     - `A`/`D` steer left/right in the correct direction (if inverted, toggle **Invert steering** in Calibration and click **Save Config**).
     - `W`/`S` spin the drive wheels forward/backward and **E-STOP** immediately halts motion.
3. **Calibrate Physical Car Trim & Throttle Floor/Ceiling:**
   - `hardware.throttle_max_byte` is now **154 (0x9A)**. A Web UI *Save Config* writes whatever the Calibration panel shows to `config/default.yaml` (that is how 255 got there before) — re-check it after saving, and raise it in small steps only after clean laps.
   - Place the car on a straight floor segment and tune `steering_trim` until `wheel=50%` drives dead straight.
   - Find the exact `throttle_min_move_byte` (lowest byte above `0x80` that reliably overcomes static friction on the actual classroom floor/mat) and a safe `throttle_max_byte` (fast enough for ≥ 2 laps/min without spinning out on hairpins).
   - Click **Save Config** in the Web App to persist calibrated values to `config/default.yaml`.

### Phase B — Real-Track Vision & Sim-to-Real Verification
4. **Capture Real-Car FPV Baseline Footage on the Official Class Track:**
   - Drive 1–2 slow manual laps on the actual classroom track while recording (or via `video` mode on captured clips), then run `python -m src.cli video --input <clip.mp4>` to inspect the yellow centerline overlay.
5. **Audit & Tune Vision for Real-World Edge Cases:**
   - Verify glare/specular reflections on white marker boards or glossy floors do not break `PolarityAdaptiveLaneDetector`.
   - Measure actual RTSP camera latency (glass-to-glass delay) and verify whether `actuation_lag_frames` in `config/default.yaml` (`simulator`) and `lookahead_y_frac` / `kp_heading` (`vision` / `control`) need adjustment for real-world latency.
   - Check camera mounting angle (horizon fraction vs `roi_top_frac: 0.50`) — adjust `roi_top_frac` if the roof camera sits tilted differently on the assigned car.
6. **Close the Sim-to-Real Gap:**
   - Measure the real car's actual top speed (m/s) and minimum turning radius (m) on the classroom surface and update `simulator.max_speed_mps`, `simulator.max_steer_rad`, and `simulator.actuation_lag_frames` in `config/default.yaml` so simulator tuning transfers directly to hardware.
   - Add a track YAML matching the exact physical race track geometry (`config/tracks/class_track.yaml`) if the TA reveals the track layout beforehand.

### Phase C — Autonomous Track Trials & Speed Optimization
7. **Conservative First Autonomous Lap (Pass Gate First!):**
   - Run `MODE=REAL_CAR` with a conservative `throttle_max_byte` (e.g., `150–156`) and verify **≥ 1 full autonomous lap in < 60 seconds with 0 lane departures**, recording the full bundle (`original.mp4`, `overlay.mp4`, `telemetry.csv`).
8. **Iterative Lap-Time Optimization (Maximize Laps in 1 Minute):**
   - Gradually raise `throttle_max_byte` and `control.speed_max_straight` while tuning `curvature_slowdown_gain` and `steering_slowdown_gain` so the car accelerates hard on straights and brakes cleanly before hairpins.
   - Re-run `python -m src.cli tune --apply` in simulation with updated physical car parameters, then validate on the real car.
9. **Optional Enhancements (Only After Pass Gate Is Rock-Solid):**
   - Add an automatic **lap counter / finish-line detector** in live real-car mode (detecting the checkered start/finish strip on dark mats) to display live lap count during real races.
   - Add **one-click recording toggle for Manual Mode** in `web/server.py` so manual exploratory runs on the real track can also save `original.mp4` + `telemetry.csv` (useful both for debugging and for optional behavioral cloning / imitation learning datasets).
   - *(Optional Research Track)* If exploring ML/RL later, restrict it to **offline Imitation Learning (Behavioral Cloning)** from clean autonomous/manual bundles or **RL/CEM hyperparameter optimization** of controller gains in simulation — do **not** replace the deterministic vision+Pure-Pursuit safety backbone with end-to-end pixels-to-PWM RL before race day.

### Phase D — Live Class Demo & Final Submission Polish
10. **Execute Official Recorded Race Set (Assignment To-Do #9):**
    - Perform and archive a clean set of recorded autonomous runs across: (a) real FPV videos, (b) all simulator tracks, and (c) the physical RC car on the class track — verifying every bundle has valid `original.mp4`, `overlay.mp4`, and frame-exact `telemetry.csv`.
11. **Live Class Demo Rehearsal (`docs/DEMO_GUIDE.md` — Assignment To-Do #10):**
    - Rehearse the 5-minute setup: laptop Wi-Fi → car, smartphone QR scan, live E-STOP test, 60-second autonomous race with zero human intervention, and instant `.zip` bundle download.
12. **Final Results Summary & Repo Cleanup (Assignment To-Do #11):**
    - Re-run `python -m src.cli benchmark` and `pytest -v` after final tuning, update `docs/RESULTS.md` and `README.md` with real-car race lap times and screenshots/videos, remove any temporary scratch artifacts, and verify a clean `git status` before final submission.

---

## 8. Live Real-Track Diagnostics & Active Bug List (2026-12-14)

Live testing with the physical Wi-Fi RC car on the real **pink foam mat** (black solid outer lane borders + black dashed centerline, indoor hallway fluorescent lighting) exposed 5 problems. **Status after the evening fixes on `dev-ran`: all 5 addressed in code and verified offline (recorded real runs, synthetic tests, 9-run sim matrix); not yet re-driven on the physical car.**

1. **Pink mat misread / wrong line — RESOLVED (pitfalls 10–12).** The `Conf 47 % | DARK-MAT (bev_corridor)` screenshot was the pre-fix detector (the web server on port 8000 had not been restarted). With the colored model live (run 17:44) the actual failure was different: the near dash under the bumper became a wall and the car tracked the right half-lane. Both are fixed; the dashes are tracked at 99 % on the recorded frames.
2. **Car too fast — RESOLVED.** `throttle_max_byte` 255 → 154, `speed_max_straight` 84 → 72, far-field heading braking, asymmetric brake/accelerate filter. (Run 17:44 launched at speed 72.8 with byte 255.)
3. **No turn memory — RESOLVED.** Controller turn latch + detector keeps curvature for 3 lost frames. Tests: `test_turn_memory_completes_turn_through_bad_frames`, `test_turn_memory_still_honours_lost_lane_safety_stop`, `test_noise_without_confirmed_turn_does_not_latch`.
4. **Overlay artifacts — RESOLVED.** Edge-pinned boundaries dropped, confidence-aware styling + badges (`test_overlay_skips_edge_pinned_boundaries_and_flags_turn_memory`).
5. **Multi-second feed delay — RESOLVED in code, measure on the car.** UDP low-latency FFmpeg options + stale-packet drain + `/ws/stream` backpressure. Check `/api/status → car.camera.frame_age_ms` and `drained_packets` while the live feed runs; if the image smears/tears on the car's Wi-Fi (UDP packet loss), set `hardware.rtsp_transport: "tcp"`.

**Next on the real car:** restart the web server (stale code was the first screenshot's cause), Start Live Feed → HUD must read `COLOR-MAT (bev_dash)` with the yellow line on the dashes → 2–3 slow autonomous laps at `throttle_max_byte` 154 → only then raise speed.

---

## 9. Latest Live-Run Action Items (`runs/20261214_183628_web_live_car`)

From the latest physical-car run (`runs/20261214_183628_web_live_car/original.mp4`, `overlay.mp4`, `telemetry.csv`, plus the user-supplied `.zip` archive), the next agent on `dev-ran` must execute the following items:

1. **Forensic Inspection of the Latest Real-Car Recording (`runs/20261214_183628_web_live_car/` & user `.zip`):**
   - Extract key frames from `original.mp4` and `overlay.mp4` (and analyze `telemetry.csv`) to pinpoint exact failure frames where the detector locked onto a solid black border instead of the dashed centerline.
2. **Fix Solid Black Border vs. Dashed Centerline Confusion (`src/vision/lane_detector.py`):**
   - Strictly separate **continuous solid outer black borders** from **discrete dashed centerline segments** in BEV (`_segment_light_road_bev` / colored-mat path), including borders clipped by ROI edges or viewed at sharp turn angles.
   - Validate centerline dashes by discrete geometry, vertical inter-dash gap structure, and bilateral mat flanks so the yellow centerline reliably locks onto the **real dashed centerline** and never latches onto an outer border.
3. **Add ROI Crop Frame Visualization in the Web GUI (`src/recording/overlay_and_recorder.py`, `web/`):**
   - Draw a clean, toggleable visual **ROI / IPM crop frame** in `Vision Overlay` showing the exact cropped ROI band and IPM trapezoid being analyzed.
4. **Add Live Autonomous Speed Control in the Web GUI (`web/server.py`, `web/static/`, `src/control/controller.py`):**
   - Add an easy **Autonomous Speed** control (`−` / `+` buttons + slider) directly in the main Web App controls so the user can raise/lower autonomous driving speed live (and optionally save to `config/default.yaml`).
5. **Fix `rtsp-reader` Thread Crash (`cv2.error: Unknown C++ exception from OpenCV code` at `src/hardware/rc_car_adapter.py:552`):**
   - `LatestFrameRTSPSource._grab_newest()` calls `cap.grab()` without catching `cv2.error`, and `close()` can race with `cap.release()` while `_reader_loop()` is concurrently inside `cap.grab()`/`retrieve()` (`cv2.VideoCapture` is not thread-safe across threads).
   - Guard `cap.grab()`/`cap.retrieve()` against `cv2.error`, and ensure `cap.release()` is owned exclusively by `_reader_loop()`'s `finally:` block (or only called after `_thread.join()` completes).
6. **Fix `Ctrl+C` Clean Shutdown on Windows in `python -m src.cli web` (`web/server.py`):**
   - Pressing `Ctrl+C` hangs because open `/stream.mjpg` / `/ws/stream` connections keep Uvicorn waiting indefinitely and waiting `Condition`s are not woken on shutdown.
   - Add a `shutdown_event` triggered on `SIGINT`/`SIGTERM` and `lifespan` teardown to immediately terminate all active MJPEG/WebSocket streams, stop the car safely (`stop()` / stop burst), and pass `timeout_graceful_shutdown=2` to `uvicorn.run()` so `Ctrl+C` exits cleanly within ~1–2 seconds on Windows.
7. **High-Speed Stability & Lap-Count Maximization ("Slow In, Fast Out") (`src/control/controller.py`, `src/vision/lane_detector.py`):**
   - At low speed the car already tracks cleanly, but it is too slow to maximize laps in 60 seconds; at higher speed it loses stability/overshoots corners.
   - Implement **speed-adaptive lookahead & latency lead** (look further ahead in BEV as speed increases for earlier corner turn-in), **early far-field corner braking** (brake before reaching the corner using far-field heading/curvature, then accelerate hard on verified straightaways), and **speed-scheduled steering damping** (calm on high-speed straights, crisp turn-in on corners) so the car completes **maximum laps per minute with 0 lane departures**.

---

### Section 9 status (2026-12-14 night, dev-ran) — all 7 items addressed, verified offline, NOT yet re-driven on the car

1. **Forensics:** the `.zip` is byte-identical to `runs/20261214_183628_web_live_car`. Telemetry: speed 20 % (the floor) for most of the run, wheel saturated 65–86 % right from frame ~180 on. Overlay frames 105–737: the yellow line sat on a solid border (558/795 frames `bev_corridor`). Root cause: `_demote_flanked_centerline()` turned a border flanked by other loops' borders into "centerline" (pitfall 15).
2. **Border vs dash — fixed** (pitfall 15): dash validation (thickness + mat on both flanks), mass-weighted collinear dash chain, chain-seeded corridor + centerline prior + chain windows, chain only if reachable from the bumper. Replay of 18:36 with the new detector: the yellow line is on the dashes where the dashes are in the car's lane and centred between the two borders where the car had left its lane; it is on a solid border in none of the inspected frames (16-frame sheets + mask debug). 6 new vision tests.
3. **ROI frame — done:** `render_hud_overlay(show_roi=True, vision_config=...)` draws the exact band/trapezoid from `roi_geometry(VisionConfig)` (shared with the detector) and dims the ignored region ×0.62; *Show ROI Frame* checkbox under the view toggle → `POST /api/view/roi`, persisted as `recording.show_roi_frame` by Save Config (`test_roi_frame_overlay_matches_detector_geometry_and_toggles`).
4. **Autonomous speed dial — done:** −/+ (±5 %) and 20–100 % slider under Start/Stop with live readout (scale, effective top speed, throttle ceiling byte); `GET/POST /api/autonomous/speed` (`scale` or `delta`), stored as `control.autonomous_speed_scale` and read by the controller every frame (scales straight and corner speeds; forward-only unchanged); persisted by Save Config. ⚠ Section 10 now asks for a separate "Drive Speed" slider + presets — merge the two onto `autonomous_speed_scale` instead of adding a second speed control.
5. **rtsp-reader crash — fixed:** `cv2.error` caught in grab/retrieve, `release()` only in the reader thread's `finally` (now carried into `src/hardware/live_stream.py` by the Section 10 work; `test_rtsp_reader_survives_cv2_error_and_releases_only_in_reader_thread`).
6. **Ctrl+C — fixed** (pitfall 17): 0.24 s exit with an MJPEG and a WebSocket client connected (`test_shutdown_event_ends_open_streams_promptly`).
7. **Slow in, fast out — done:** speed-adaptive lookahead (`vision.lookahead_speed_gain` 0.16; the detector gets the last speed via `set_speed_hint()`), `LaneDetection.far_heading`, far-field braking × speed (`far_slowdown_gain` 45), boost top speed `speed_max_boost` 84 only on verified straights (conf ≥ 0.80, |far| < 0.10, no latched turn), 1.8× exit acceleration after 3 confirmed straight frames, `kd_speed_gain` 0.8, and `turn_reversal_conf` 0.75 (a latched turn does not reverse on a medium-confidence frame). Sims (60 s, seed 1234, 3 tracks × 3 themes): **lag 1 / 2 / 3 → 27/27 runs 0 violations, 100 % lane stay, 41 laps, 526.5 m**; vs. the same features switched off at lag 1+3: 351.4 m vs 344.1 m (+2.1 %), same 27 whole laps; e.g. oval pink 25.8 → 27.4 m, hairpin pink lag 3 18.9 → 20.3 m. Tightest margin: hairpin pink_mat max|CTE| 13.4–13.8 cm of 14 cm (it was 11–12.6 cm before), so this is the case to watch. Recorded 3×3 at lag 1: every bundle 1800 telemetry rows + `original.mp4` + `overlay.mp4`, `mp4v`, 0 writer errors. The lap gain is small: the real limit is `speed_max_straight` 72 and the 20 % corner floor; raise them only after clean real laps.
- Vision latency (machine under other load: the HEAD detector measured 13.42 ms on `8.mp4` vs 10.96 ms quiet): now 8.9 ms `8.mp4`, 9.4–10.1 ms 1080p, 10.9–11.2 ms on the 720p 18:36 run (100 % valid).
- ⚠ `hardware.throttle_max_byte` is **255** in `config/default.yaml` (same as HEAD; probably rewritten by Save Config), although pitfall/Section 8 say 154. At 255 the speed dial's 100 % is full throttle.
- ⚠ Off the mat (bare grey floor) the detector still reports `DARK-MAT (bev_corridor)` at conf ≈ 0.6 and the car keeps driving (seen in run 19:12, frames 150–290). Next fix: require mat evidence before driving at speed.

## 10. Next Action Items — Ultra-Low-Latency Live Pipeline & Right-Side Telemetry Cockpit (`web/`, `src/hardware/`, `src/pipeline.py`)

1. **Ultra-Low-Latency RTSP Decoding (`src/hardware/rc_car_adapter.py`):**
   - Add a primary **`FFmpegPipeVideoSource`** backend using `imageio-ffmpeg` piping raw `bgr24` frames (`-fflags nobuffer -flags low_delay -probesize 32 -analyzeduration 0 -avioflags direct -fps_mode passthrough -flush_packets 1`) with dedicated `stderr` (resolution parser + continuous drain) and `stdout` (`readinto` exact frame bytes) daemon threads, detached from `Ctrl+C`.
   - Keep OpenCV FFmpeg as automatic fallback (`backend="auto"`), explicitly passing `[cv2.CAP_PROP_N_THREADS, 1]` to `cv2.VideoCapture` so multi-threaded H.264 decoding never holds back `(CPU_cores - 1)` frames (~500 ms hidden lag), plus `CAP_PROP_BUFFERSIZE = 1` and single-slot latest-frame dropping.
2. **Zero-Wait UDP Send & Per-Stage Latency Instrumentation (`src/hardware/rc_car_adapter.py`, `src/pipeline.py`):**
   - Transmit changed 16-byte UDP packets **immediately** inside `send()` under the actuator lock (~0 ms wait) instead of waiting for the next 20 Hz heartbeat tick; let the 20 Hz heartbeat repeat only when bytes are unchanged and enforce the 0.5 s dead-man stop.
   - Keep the control hot path strictly `read -> detect -> compute -> send` with rendering/encoding/UI on the background worker (reusing the previous overlay under backlog `>= 3` without dropping any recorded CSV/video frame).
   - Expose per-stage timings (`vision_ms`, `control_ms`, `send_ms`, `pc_latency_ms`, `frame_age_ms`, `stream_fps`, `post_backlog`) in `/api/status` and live diagnostics.
3. **Right-Side Live Telemetry & Speed Control Panel Beside the Video Feed (`web/static/index.html`, `web/static/style.css`, `web/static/app.js`, `web/server.py`):**
   - Switch the main live view to a responsive **2-column split layout** on desktop/tablet (falling back cleanly to stacked on narrow phones):
     - **Left (~65–70%):** Live FPV video feed + primary actions (`EMERGENCY STOP (SPACE / ESC)`, Start/Stop, overlay toggles).
     - **Right (~30–35%):** Real-time **Telemetry & Actuator Sidebar** directly beside the feed, updated smoothly in real time from live status/WebSocket telemetry:
       - **Race Status & Telemetry:** live mode badges (`AUTONOMOUS` / `MANUAL` / `E-STOP` / `REC`), `RACE TIMER`, `LAPS / BEST`, `FPS / LATENCY` (`xx.x FPS / xx.x ms`), and lane/surface status (`OFF-TRACK / POL.` / `LANE LOCKED` vs `LOST`).
       - **Actuator Telemetry:**
         - **Animated SVG Steering Wheel** rotating smoothly in real time to match `wheel` (`0%` = full left, `50%` = straight, `100%` = full right) with live `Wheel: XX.X%` readout (and hex byte `0x..` when on live car).
         - **Circular SVG Speed Gauge** showing live `XX% SPEED` and `Speed: XX.X%` (and hex throttle byte `0x..`).
       - **Live Drive Speed Control:** interactive **Drive Speed slider** + `-` / `+` buttons and 1-click speed presets (**Slow 40%**, **Normal 65%**, **Fast 85%**, **Turbo 100%**) that update `control.autonomous_speed_scale` (and/or live throttle cap) immediately on the running controller without restarting the race.

---

## 11. Master Performance & Autonomy Upgrade Plan (Max Laps/Min, Sub-230 ms Latency & Mini CV Debug View)

> **Current Measured Baseline (2026-12-15):** Physical glass-to-glass latency is down to **~250 ms** (Section 10 `FFmpegPipeVideoSource` + immediate UDP + right-side telemetry sidebar implemented). Target is to push glass-to-glass latency **≤ 229 ms**, eliminate off-mat false driving & corner run-outs, maximize clean laps/min on the real car, and add a live **"What the Computer Sees" CV Debug Mini-Screen** on the right sidebar.

### Key Gaps Remaining vs. the Target Architecture
1. **Latency (~250 ms → ≤ 225 ms target):**
   - `src/hardware/live_stream.py`: `_LatestFrameSource.read_frame()` polls with `time.sleep(0.002)` (on Windows default 15.6 ms timer granularity this adds **~8–15 ms average wakeup lag**). Replace polling with a `threading.Condition` notified inside `_publish()` for ~0 ms wakeup.
   - `FFmpegPipeVideoSource.build_command()`: add explicit `-threads 1` and `-flags2 fast` + `-max_delay 0 -reorder_queue_size 0` to eliminate any residual decode buffering; avoid redundant `cv2.resize()` in `read_frame()` when dimensions match.
   - Vision hot path (`640×360` BEV IPM + `stackBlur` + flood-fill takes ~9–11 ms) → moving to a `320 px` perspective ROI corridor detector cuts vision to **~2–3 ms** (saving another **~7–8 ms**).
   - Browser video rendering (`web/static/app.js`): render `/ws/stream` binary JPEG frames onto a `<canvas>` via `createImageBitmap(blob)` (zero `<img>` layout/reflow or `URL.revokeObjectURL` pauses) and ensure the live-feed preview can optionally publish raw/overlay with zero extra buffer hops.
2. **Vision (`src/vision/`): Direct Perspective 3-Line Corridor Tracker & Strict Off-Mat Rejection:**
   - Replace/upgrade BEV on sheet tracks (`white_board`, `pink_mat` / `light` & `pink` themes) with a fast `320 px` perspective **Three-Line Corridor Tracker** (`extract_thin_lines` black-hat `11×11`, `sheet_fraction=0.55`, `corridor_max_line_density=0.15`):
     - **Strict Off-Mat & Hand Rejection:** require minimum sheet coverage (`light >= 0.45`, `pink >= 0.10`), relative brightness floor (`V >= 0.75 * p90` on white mats to reject light-grey floors), and **hue IQR spread `<= 14.0`** on pink mats (immediately rejects hands/skin in front of the lens and bare grey floors—fixes the Section 9 off-mat driving bug).
     - **Pink White/Black Ink Support:** hue-wrapping sheet mask (`H in 140..179 or 0..8, S >= 50, V >= 60`) + line-contrast image `min(brightness, chroma)` where `chroma = S * V / (V + 60)`.
     - **Depth-Scaled Blob Classification:** classify connected components into `DASH` / `SOLID` / `AMBIGUOUS` (`dash_len = 4.0 + 0.0055 * depth^2`), demote edge-cut dashes on pink, and enforce **perpendicular sheet-on-both-sides** for dashes.
     - **Online Linear Half-Width Learning (`hl(y) = pl*y + ql`, `hr(y) = pr*y + qr`):** learned only on straight stretches (`RMSE <= 4.0 px`) with full sheet coverage, plus dash-vs-border bias interpolation in dash gaps.
     - **Early Corner Border Sweeps (`curvature`):** detect when a tracked border turns sideways (`L`-shape blob or faint black-hat ridge traced column-by-column; reject `T`-junctions; require sheet above & below), rate by **inner-apex depth ratio (`apex_ratio`)**, protect straights with an **inner-wall guard** (cap `0.35` while inner wall runs past `q = 0.6`), and release + hold for **180° hairpins** (outer apex `>= 0.7`, inner tip `<= 0.5`, lookahead `>= 0.3`, hold up to 20 frames with early settle exit).
     - **Innovation-Gated `SignalFilter`:** damps 1-frame spikes (`0.2x`) until confirmed within 2 frames; fast attack / slow release on `curvature`.
     - **Dark-Mat Path:** HSV navy mask + `2.3x` relative dash brightness + 28 scanlines + 2D dash chaining + 25-frame on-mat-only `auto` theme voting.
3. **High-Speed Delay-Tolerant Control & Non-Stalling Actuation (`src/control/`, `src/hardware/`):**
   - **Actuator (`src/hardware/rc_car_adapter.py`):**
     - Add **`steer_throttle_boost`** (default `+4` bytes at full lock, scaled by `|wheel - 50| / 50`, clamped `<= 0xFF`) so the 1:64 car never stalls under full-lock steering friction in tight corners.
     - Add **`steer_deadzone`** byte compensation (jump past servo deadband on any `|wheel - 50| >= 0.5%`) and live thread-safe `set_throttle_range(min_byte, max_byte)` from the Web UI without restarting.
   - **Controller (`src/control/controller.py`):**
     - Separate **Simulator** vs **Real-Car Live** (and **Tight-Track / Pink**) presets tuned for 200–250 ms real delay.
     - **Progressive P gain** (`kp * e * (1 + 0.7 * |e|)`), **median-of-3 glitch filter**, low-pass & capped **D term (`±30%`)**, and **zoned integral anti-windup** (`ki` integrates only on straights `|e| <= 0.25` to cancel car pull; bleeds off with `0.5 s` time constant in corners).
     - **Curvature Feed-Forward & Turn Commit:** signals `< 0.4` only slow the car (no inner-wall hugging); `>= 0.4` commits with `1.6×` floor and `2000 %/s` slew rate (full lock in ~50 ms).
     - **Corner Lock (Tight Hairpins):** latch full steering lock when `|lookahead| >= 0.45` for 2 frames + recent curvature cue `>= 0.15` within `0.6 s`; release cleanly when `lookahead * dir < 0.40` (or opposite S-bend) for instant straightaway exit acceleration.
     - **Max-Laps Speed Schedule ("Slow In, Carry Momentum, Fast Out"):** pre-curve braking on `max(|lookahead|, |lookahead - offset|, |curvature|)` (`0.25 -> 0.60`), **no `0x80` entry-coast / no pulse throttle**, continuous powered cornering via `min_throttle + steer_throttle_boost`, fast exit ramp on confirmed straights, `0.4 s` dropout ride-out, and `start_confirm_frames = 3` after stop.
4. **Offline Sim-to-Real Verification (`src/benchmark/real_car_check.py`):**
   - Add a `RealCarEmulator` wrapper around the simulator actuator modelling real-car imperfections (**6–8 frames / 200–260 ms delay**, `±10%` steering pull, `20%` steering deadband, real throttle byte mapping, and `steering_load = 9` bytes of full-lock friction) so speed/gain upgrades are stress-tested for **max laps + 0 violations** before running on the real car.
5. **Mini "What the Computer Sees" CV Debug Screen in Right Sidebar (`src/vision/`, `src/pipeline.py`, `web/`):**
   - Add a compact, toggleable **CV Vision Mini-Screen** (`320×160` aspect-matched ROI/processed frame) in the right-side sidebar (`web/static/index.html` `.col-side`) showing exactly how the algorithm sees the track in real time:
     - Rejected background (dark slate) vs detected road/sheet mask (tinted overlay).
     - Color-coded classified lines: **Yellow** = accepted `DASH` blobs + dash chain, **Cyan** = tracked `LEFT` solid border, **Lime Green** = tracked `RIGHT` solid border, **Grey** = `AMBIGUOUS`/ignored blobs.
     - **Magenta/Red** = active border-sweep (`L`-turn / faint ridge) + inner-apex depth line (`q`) & inner-wall guard line.
     - Fitted centerline trace, near/lookahead target dots, and a 1-line debug header (`THEME | DASHES | CURV [COMMIT/LOCK/GUARD] | HUE-IQR | VIS ms`).
   - **Zero Control-Path Overhead:** generate the debug image ONLY on the async post-processing thread (only when a CV debug viewer is connected / toggled ON, throttled to ~12–15 Hz JPEG Q60) via `/ws/stream?view=cv_debug` using the same single-frame-in-flight ACK protocol.

---

## 12. Section 11 status (2026-12-15, dev-ran): implemented, verified offline only, NOT driven on the car

**Default driver is still the old stack.** `vision.detector: "bev"` + `control.controller: "classic"`. The new stack
(`"corridor"` + `"racing"`) is selectable in the sidebar ("Autonomous driver") or in `config/default.yaml`.
It is not the default because it lost the robustness comparison. 40 s simulator runs; a run is clean with no
violation and no stall:

| Stack | delay 1 frame | delay 7 frames (~230 ms) |
|---|---|---|
| bev + classic | 36/36 (3 tracks x 3 themes x 4 seeds) | 18/18 |
| corridor + classic | 16/18 | 10/18 |
| corridor + racing, Section 11 gains | hairpin 15/24 | 0/18 (speed 75 %) |
| corridor + racing, `live_r_*` gains, 30-50 % speed | - | 17/18 (oval, s_curve; hairpin not run) |

`real_car_check` (deadband, throttle bytes, 30 s): bev + classic 12/18 clean, corridor + racing 14/18. Both fail on the hairpin.
When it stays on track, the new stack is faster in the simulator (3 laps against about 2 in 60 s on oval / s_curve, 1-frame delay).

### Where things are
- `src/vision/corridor_tracker.py`, `src/vision/cv_debug.py`: tracker and mini-screen renderer.
- `RacingController` in `src/control/controller.py`; `live_r_*` config keys override `r_*` on the real car.
- `src/benchmark/real_car_check.py`: `python -m src.benchmark.real_car_check --stack classic|racing --delays 0 6 8`.
  Its car constants (break-away byte 0x8A, top speed at 0xA8) are assumptions. Measure them on the car.
- `web/cv_view.py`: worker thread, alive only while the CV view is open. If the classic stack drives, it runs the corridor
  tracker in SHADOW on the same frames. Use this to judge the new tracker on the real car before letting it drive.
- Adapter: `steer_throttle_boost`, `steer_deadzone`, `set_throttle_range`; API `POST /api/throttle`, `POST /api/autonomy`.

### Deviations from Section 11, with reasons
- Live camera geometry was measured on our recordings: horizon 0.517, width slope 4.0, dash term 0.0095 (plan: 0.555 / 2.4 / 0.0055).
- `-reorder_queue_size 0` is passed for `rtsp://` inputs only; ffmpeg refuses it elsewhere.
- Extra "lane evidence" gate: tracking starts only on dashes or on both borders (a bare floor has edges too).

### Known problems / next steps
1. Hairpin, s = 6.0-6.5 m: the two legs nearly touch and the corridor trace hops to the neighbouring leg (the near offset jumps by
   0.7 in 2 frames while the car is centred). The outcome flips with small speed or seed changes: never judge a fix on one run.
2. Glass-to-glass latency has not been re-measured after the Condition / ffmpeg / canvas changes.
3. The default throttle window is now 0x94..0x98 (5 byte values). Widen it live with the sidebar nudges, then Save Config.

## 13. Forensic fix (2026-12-16, dev-ran): verified offline only, NOT driven on the car

**The default is still bev + classic.** The rule for switching was zero violations in every check; the racing stack has two
left (emulator, dark hairpin, 8-frame delay). Select it in the sidebar ("Autonomous driver") or in `config/default.yaml`.

Replaces the racing numbers and "known problem 1" of section 12. Clean = no violation and no stop.

| Simulator | delay 1 frame | delay 7 frames (~230 ms) |
|---|---|---|
| racing, before | hairpin 15/24 | 0/18 (speed 75 %) |
| racing, now (`r_max_speed: 60`, 4 seeds, 40 s) | 36/36 | 36/36 |
| racing at 75 (3 seeds, 30 s; before the last hairpin fixes) | 27/27 | 26/27 |
| classic (3 seeds, 30 s) | 27/27 | 27/27 |

Distance in the same 30 s runs, racing at 60 and 75 mixed vs classic: 14.1 m vs 8.1 m (7 frames), 16.1 m vs 10.2 m (1 frame).

| `real_car_check`, 40 s, 18 runs per cell | delay 0 | 6 | 8 | total clean | laps |
|---|---|---|---|---|---|
| classic | 16 | 14 | 6 | 36/54 | 40 |
| racing | 18 | 18 | 16 | 52/54 | 54 |

(seeds 42, 1, 2.) The checker now also fails a car that stands still for more than 1.5 s after moving off; before, a permanent
stop counted as clean.

Recordings: run `20261215_205047` has 0 detections on its 56 off-mat frames. Steering there passes 60 % at frame 15 (before: 17),
but it is weaker than the old code on frames 17-18 (69 / 73 % against 73 / 84 %), full lock still comes at frame 19 in both,
and the car leaves the mat at frame 21. The first usable cue is ~280 ms before the edge,
about one loop delay, so at that speed steering alone cannot save the corner: drive slower. Vision: 2.1-4.4 ms mean per recording
on an idle PC at 720p (target was < 4 ms).

### What changed
- Steering math on the signed -100..+100 scale, full-size D term, `_held_curvature`, veto, no crippled `live_r_*` overrides.
- Trace: continues last frame's line per row; first line outward is the border; a lone solid line in a bend is the OUTER border;
  a fork of two borders is not a dash; blurred dashes are added at 10 % contrast.
- Cue: blob and faint sweeps. The inner-wall guard ignores rows where the border must be out of view. The "sheet on both sides"
  test is skipped on the dark mat (a kerb lies outside its border).
- Path: dash-to-dash chain and arc length along it instead of a quadratic fit.
- `control.reverse_recovery_enabled` (default false): one attempt after a lane-lost stop, at most 0.7 s, byte >= 0x6C. The web
  toggle is for the session only; "Save Config" never writes it. With it off, no packet can go below 0x80.

### Known problems
1. `throttle_min_move_byte` / `throttle_max_byte` are both 200 (0xC8) in `config/default.yaml`: every forward command drives at the
   same speed, so slowing for corners has no effect. The emulator results above use 0x94..0x98.
2. Dark hairpin at 8 frames delay: the lock comes slightly late and the car crosses the limit by about 1 mm.
3. A car parked facing the gap between two track sections (no dashes ahead) is now reported as "no lane" and will not start.
4. Reverse recovery is tested at packet level only, never on the car.

---

## 14. Forensic Audit of 2026-12-21 Live-Car Runs (`runs/20261221_*`) & Master Resolution Plan

> **Audit Date:** 2026-12-21  
> **Scope:** Forensic analysis of all 8 physical-car runs recorded today (`runs/20261221_142437_web_live_car` through `runs/20261221_144219_web_live_car`), visual inspection of `overlay.mp4` / `original.mp4`, profiling of `CorridorLaneDetector` & `RacingController`.  
> **Current Git State:** 12 uncommitted modified files in `I2SE_Exe4` (unified throttle-window slider, `Controller.speed_range()` / `RCCarAdapter.speed_span`, `ThrottleWindowSim`, `manual_power_pct`, driver persistence in `Save Config`). Inspect `git diff` before making changes and build cleanly on top of this working tree.

### 14.1 Quantitative Summary of 2026-12-21 Physical-Car Runs

Run `142437` used the default `bev` + `classic` stack; runs `143646`–`144219` used `corridor` + `racing` on the real **pink foam mat** (black solid outer borders + black dashed centerline):

| Run | Frames (Wall s) | Eff. FPS | Skipped | `vision_ms` mean / p95 / max | `pc_lat_ms` mean / p95 / max | `post_ms` mean / max | Zero-speed frames | Primary Observed Failure |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `142437` (`bev`) | 69 (3.2 s) | 21.2 | 38 | 37.0 / 78.2 / 114.7 | 49.6 / 117.0 / 153.9 | 26.1 / 72.7 | 0 | High latency; switched to `racing` |
| `143646` (`corridor`) | 359 (16.1 s) | 22.4 | 68 | 26.6 / 70.1 / 103.1 | 35.5 / 97.0 / 145.4 | 29.0 / 129.4 | 225 (f68–282) | Steered **LEFT (38%)** into sharp **RIGHT** corner (f30–45) at 52–58% speed → off mat at f55 |
| `143720` (`corridor`) | 309 (15.0 s) | 20.5 | 68 | 34.7 / 77.7 / 194.5 | 48.8 / 110.1 / 291.1 | 37.0 / 240.7 | 32 | Steered **LEFT (43%) / STRAIGHT (52%)** at sharp RIGHT corner (f210–225) → caught by foot |
| `143751` (`corridor`) | 336 (16.7 s) | 20.2 | 82 | 40.4 / 77.2 / 207.2 | 57.8 / 113.0 / 264.0 | 41.9 / 189.3 | 2 | Massive vision spikes (207 ms) + 82 skipped frames |
| `143826` (`corridor`) | 781 (34.3 s) | 22.8 | 80 | 27.8 / 60.6 / 223.0 | 37.5 / 94.8 / 242.1 | 33.7 / 204.1 | 219 | Repeatedly steered LEFT (36–40%) into RIGHT corners (f40, f80, f320); 129 reused overlays |
| `143915` (`corridor`) | 1186 (57.7 s) | 20.6 | **257** | 36.9 / 77.9 / 144.0 | 52.3 / 113.5 / 188.6 | 38.9 / 194.2 | 324 (f864–1185) | Ran ~35 s at lower speed; late right turn at f650 (`W=56%`, `vision=60.7 ms`) → ran off outer border at f750–862 |
| `144029` (`corridor`) | 1224 (60.0 s) | 20.4 | **277** | 41.5 / 77.5 / 188.4 | 57.7 / 109.3 / 233.6 | 40.5 / 157.0 | 79 | Longest run (~60 s, low speed), but `vision_ms` hit **188 ms**, 277 skipped frames (~20% dropped!), boundary lock-on at f150/f220, off-mat at f862 |
| `144219` (`corridor`) | 1423 (63.7 s) | 22.3 | 170 | 27.7 / 66.8 / 156.4 | 37.5 / 101.5 / 194.6 | 29.2 / 162.4 | **782** (f643–1422) | Steered **LEFT (36%)** into RIGHT corner (f150) & **STRAIGHT (56%)** at f450 while dash chain hit `x=+0.82..+0.98`; then **false `off_mat` (`no_lane_evidence`)** at f634 on 88% pink mat → permanently stopped for 780 frames |

**Targets for the live path:** `vision_ms` mean below 5 ms, `control_ms` below 0.1 ms, a frame age of about 2 ms and 0 skipped frames.

---

### 14.2 Five Verified Root Causes (Backed by Frame Traces & Profiles)

#### Root Cause 1 — Live PC Latency Explosion & GIL / In-Process Video-Encoder Contention
- **Symptom:** Live `vision_ms` averaged **27–41.5 ms** (spiking to **188–223 ms**), `post_ms` averaged **29–42 ms** (spiking to **240 ms**), effective FPS fell from 25 to **20.2 FPS**, and **~20% of camera frames were skipped**. Adding 50–120+ ms of PC jitter on top of ~200–240 ms Wi-Fi/RTSP/servo delay pushed total loop lag to **300–400+ ms**, making every tight corner uncatchable.
- **Exact Technical Culprits:**
  1. **In-process OpenCV `mp4v` encoding of TWO 1280×720 streams** (`original.mp4` + `overlay.mp4`) inside `RaceRecorder` (`src/recording/overlay_and_recorder.py`) + `cv2.setNumThreads(1)` + FastAPI/WebSocket JPEG encoding + `CvDebugWorker` all competing inside one Python process (CPU/GIL starvation). **Remedy:** pipe the frames to an **out-of-process `ffmpeg` (`libx264 -preset veryfast -crf 28 -fps_mode passthrough`, capped at `960 px` wide)** — zero GIL contention, multi-core isolation, ~10× smaller browser-playable H.264 files, exact frame sync.
  2. **Heavy per-frame operations inside `CorridorLaneDetector` (`src/vision/corridor_tracker.py`):**
     - `apply_live_vision_preset()` sets `live_line_kernel: 21` (21×21 black-hat closing — ~4× slower than a kernel of `11`, and fattens/blurs far 1–2 px sideways corner lines!).
     - `add_faint_dashes()` runs an extra `connectedComponentsWithStats` + full-ROI mask pass every single frame.
     - Per-frame Python/NumPy overhead: `np.percentile` ×3/frame, `np.median` ×4/frame, `np.polyfit` (`linalg.lstsq` SVD) ×4.5/frame, pure-Python loops in `_trace_corridor` / `corridor_trace.py:trace` (~5,030 Python calls/frame).
  3. **Heavy HUD post-processing (`src/recording/overlay_and_recorder.py`):** full 1280×720 `frame.copy()`, `_draw_roi_frame()` running `cv2.convertScaleAbs` over full-res slices, and `_smooth_curve()` running `np.polyfit` multiple times per frame on the same process.

#### Root Cause 2 — Missing minimum lock time (`r_lock_min_s`) in `RacingController`
- **Symptom:** Mid-hairpin, when the outer border sweeps horizontally across the frame, `lookahead` temporarily dips (`0.78 → 0.35` or `0.42 → 0.10`) for 3–11 frames. `RacingController._corner_lock()` (`src/control/controller.py:477-502`) immediately releases full lock, snapping the wheel back toward center so the car understeers off the outer edge of the hairpin.
- **Fix:** Track `_full_time` (continuous duration at `>= 98%` full lock, including pre-lock commit), `_lock_frames`, `_lock_fresh` (no release in same direction within `0.5 s`), and `_release_age`. A fresh, confirmed lock (`_lock_frames > r_lock_frames`) is guarded from "straight again" release until `_full_time >= r_lock_min_s` (`0.48 s` on pink/tight tracks), while still releasing immediately on an armed opposite S-bend (`armed and lead == -d`).

#### Root Cause 3 — Late / Suppressed Corner Entry & Wrong-Way Steering Into Right Turns
- **Symptom (Visually & Numerically Proven Across ALL 6 Runs):**
  - `143646 f30–48`: Sharp right turn clearly ahead (`end = +0.32`), yet `off = -0.28..-0.35`, `look = -0.16..+0.02`, `turn = 0.00..0.14` → controller steers **LEFT (`W = 35.5–44.3%`)** at `50–55%` speed straight toward the outer edge, only locking right at `f54` (2 frames before leaving the mat!).
  - `144219 f140–170`: Sharp right turn ahead → `off = -0.43`, `look = -0.15..-0.19`, `turn = 0.00..0.15` → steers **LEFT (`W = 36.5–41.2%`)** at `50–52%` speed.
  - `144219 f440–510`: Dash chain ALREADY sweeps all the way to the right edge of the frame (`end = +0.82` at f440/450, `+0.94` at f465, `+0.98` at f480!), yet `look` stays stuck at `+0.02..+0.17` and `turn` stays at `+0.02..+0.22` → controller commands only `W = 55–58%` (barely right!) at `55%` speed!
- **Four Compounding Code Bugs Behind This:**
  1. **`_turn_signal()` bug (`src/vision/corridor_tracker.py:612-616`):** Proven on `144219 f495`: `sweeps = [('left', +1, 33.4, faint=False, row=9), ('right', +1, 43.0, faint=True, row=20)]` with `apex = 1.0`. Because `'right'` is an inner sweep (`inner_dirs = {+1}`), line 613 (`if not tracker.is_inner(s) and s.direction in inner_dirs: continue`) **discards the solid outer sweep (`apex = 1.0`)** and keeps only the weak faint inner sweep (`raw = +0.25`, below the `0.40` commit threshold)! Even worse, `inner_wall` guard then caps it. A weak/faint inner sweep must NEVER suppress a stronger solid outer sweep (take the stronger cue or skip outer only when the inner sweep is non-faint / stronger!).
  2. **Lookahead stops BEFORE the curve (`_along_path()` + `far_row = 0.20`, `src/vision/corridor_tracker.py:560-574, 827-829`):** When the path climbs vertically up to `row ~14` and then bends 90° right along rows `8–14` to `x = +0.82..+0.98`, `_along_path()` stops at the straight-lane `y_far = 14.4` distance — right at the corner entrance (`x ≈ 0.02`) — ignoring the strong horizontal bend right beyond it! Evaluate both `far_row` / ground lookahead distance and how the dash chain / curve horizon projects into `lookahead` (and/or early bend cue `(path_end_x - near_x)` / pre-curve braking) so a sharp bend visible across the entire top of the ROI actually drives early turn-in and braking without cutting inner corners on straights.
  3. **Sweeps dropping to `[]` mid-approach (`143646 f45–54`, `144219 f465–480, f510–550`):** `live_line_kernel = 21` (instead of `11`), `live_width_slope = 4.0`, and `live_horizon = 0.517` vs. actual camera geometry cause thin far corner borders to drop out of `sweeps()` right when needed most. Re-verify `live_horizon`, `live_width_slope`, `live_line_kernel`, and `live_dash_len_quad` against ALL 8 `20261221_*` recordings!
  4. **Corrupted online width learning during curves (`fixed_width = False`, `src/vision/corridor_tracker.py:797-798`):** Proven on `144219 f530–550`: mid-hairpin (`off = +0.33, look = +0.78`), `tracker.learn()` STILL updated `CorridorGeometry`, inflating `hw` from `(1.52, 26.9, 1.97, 36.0)` to **`(2.89, 62.45, 2.14, 24.24)`** (`pl + pr = 5.03`, horizon drifted to `-21.6` rows!). `learn()` must be strictly gated off during any bend/yaw (`abs(look - near) > 0.20`, `abs(turn) > 0.15`, `len(sweeps) > 0`, or `abs(near) > 0.35`, plus tight `CorridorGeometry` slope/horizon bounds) — or disabled (`fixed_width = True`) once the camera prior is accurately calibrated.

#### Root Cause 4 — False `off_mat` (`no_lane_evidence`) Permanent Stops Mid-Mat
- **Symptom:** Proven directly on `144219 f634–646` (leading to **780 consecutive zero-speed frames** out of 1423!):
  - At `f634`, `sheet_frac = 0.879` (88% pink mat!) and `hue_iqr = 4.0` (unmistakably on the pink mat).
  - The outer border is in view on all of these frames, so the lane can be followed at full lock through `f634–646`.
  - `I2SE_Exe4` kills tracking with **`reject = "no_lane_evidence"`** (`detection_mode = "off_mat"`) because `src/vision/corridor_tracker.py:750-757` decrements/expires `weak_max_frames = 45` during a long single-border hairpin arc, resets `_acquired = False`, and forces a permanent `STOP`!
  - Even worse, once stopped facing a single-border / apron section without ≥ 2 dashes, `fresh = True` in `_trace_ok()` refuses to re-acquire, bricking the car permanently.
- **Fix:** Do NOT discard a valid pink/light/dark border trace with `reject = "no_lane_evidence"` when the car is unmistakably ON the mat (`pink` with `sheet_frac >= 0.30` and `hue_iqr <= 14.0`, or `light`/`dark` with strong mat coverage and an active tracked corridor). Preserve strict off-mat / ceiling / hand / bare-floor rejection (`sheet_frac`, `hue_iqr`, `line_density`, and fresh-start dash requirement ONLY when actually unacquired/off-mat!).

#### Root Cause 5 — Default Stack, Config & Live Throttle/UI Alignment
- `config/default.yaml` still defaults to `vision.detector: "bev"` and `control.controller: "classic"` (so `142437` ran the legacy BEV stack by default). Once the upgraded `corridor` + `racing` stack passes **100% of simulator, emulator, real-video, and real-recording gates**, promote it to default in `config/default.yaml` (keeping `"bev"` + `"classic"` intact as fallback and keeping all existing tests green!).
- Verify the uncommitted `speed_span` / throttle-window changes (`config/default.yaml`, `rc_car_adapter.py`, `web/server.py`, `web/static/`) so that:
  - Straightaways map cleanly to `throttle_max_byte` (`0x95..0x98` starting default), tight corners map to `throttle_min_move_byte` (`0x94`) + `steer_throttle_boost` (`+4` bytes at full lock → `0x98–0x99`), **never stalling under full-lock steering friction** and **never sending `0x80` entry-coasts or pulse throttle**.
  - `r_max_speed` in `config/default.yaml` (currently `60.0`) works harmoniously with `speed_span` and `real_car_check` without crippling straightaway speed or blowing up delayed hairpins.

---

### 14.3 Problem-Solving Methodology & Lessons

Engineering principles and the verification discipline that goes with them:

1. **Physical Turning-Circle Reality (Pink Mat):** Every 90° and 180° hairpin on the pink mat is tighter than the car's physical full-lock turning circle (`~85–104 px` radius vs. `~67 px` hairpin centerline), and **the turning radius does NOT shrink when you slow down**. Therefore:
   - Any partial lock in a corner runs wide off the mat.
   - Over-braking or coasting at `0x80` stalls the car under full-lock steering friction (`steering_load ≈ 9` bytes).
   - Smooth autonomous laps require **decisive full-lock corner state-machine transitions** (`turn_commit` → `turn_hold_s` → `corner_lock` → `corner_lock_min_s = 0.48 s` → `corner_lock_inside = 0.33` → `corner_lock_clean_exit = True`, protected by `turn_veto_side`/`turn_veto_bend`, `integral_zone = 0.25` / `integral_bleed_s = 0.5`, `derivative_limit = 30`), combined with **continuous powered cornering** (`0x94..0x98` + `steer_throttle_boost = 4`).
2. **Pre-Corner Preparation & Optimal Turn-In Timing:**
   - On the real pink mat, turning in **too early** (hugging the inner border 1.6–2 lane widths ahead) cuts across the inner border AND actually makes 180° hairpins **fail** (hairpins entered centered or slightly toward the **outside**, `offset ∈ [-0.09, +0.37]`, succeeded; hairpins entered hugging the **inside**, `-0.18 / -0.24`, ran off the outer border because the full-lock circle is wider than the hairpin!).
   - Therefore, pre-corner preparation works in **3 coordinated stages**:
     1. **Pre-Curve Setup (Before Commit):** As soon as a corner is seen ahead (`0 < |curvature| < 0.40`, or `|lookahead| >= 0.25`, or `|lookahead - offset| >= 0.25`), immediately brake to corner-entry pace (`curve_slow_from=0.25 -> curve_slow_full=0.60`) while keeping the car centered / NOT cutting inside (`curve_feed_from=0.40` prevents premature inner-wall hugging; optionally allow a subtle outside-entry bias only if verified not to widen 90° entries).
     2. **Latency-Compensated Early Turn Commit:** As the inner apex reaches the optimal turn-in distance (`apex_ratio` ramp `0.40 -> 0.65`, ~2.8 camera heights ahead — or hairpin outer-border release `outer_q >= 0.70`, `tip_q <= 0.50`, `look >= 0.30`), `turn_commit` fires **before** the nose reaches the corner, slewing the servo to full lock at `2000 %/s` (~50 ms) with a `1.6×` floor so near-offset terms cannot fight the turn-in, held across dropped sweep frames by `turn_hold_s = 0.20 s` and `hairpin_hold_frames = 20`.
     3. **Peak-Turn Hold on Lost Yellow Line (Dropout Continuity):** Losing the lane keeps `self._wheel` and `self._lock_dir` alive at crawl speed (`0x94 + boost`) for `lost_timeout_s = 0.4 s` instead of straightening — **upgraded here** so that if the car loses the yellow line while in or entering a confirmed turn, it immediately holds the **most extreme steering angle reached in that active/recent turn** (e.g., full lock `±100%` in the turn's direction if committed/locked, or the turn's peak angle) through the dropout window so it rotates back onto the yellow line instead of drifting straight off the mat — while still honoring the `lost_timeout_s` safety stop and clearing the hold/lock once stopped (so a car lifted off the mat and placed on a straight never launches at full lock).
3. **Forensic Replay-First Workflow (Never Guess):**
   - Before and after every vision/control change, run open-loop forensic replay on **all 8 `20261221_*` real-car recordings** (plus `20261215_205047` and `data/raw_videos/8.mp4`, `20260629103348.mp4`) and verify concrete frame-by-frame metrics: detection rate, early turn-in frame index, steering sign & magnitude on corner entries (`143646 f30–54`, `144219 f140–170`, `144219 f440–550`, `144219 f600–646`), zero false positives on off-mat/hand/ceiling frames, and `vision_ms` p50/p95/max.
   - Lock every real-world bug fix with a permanent **regression test in `tests/`**.
3. **Ruthlessly Lean Hot Path & Process-Isolated Encoding:**
   - Control loop ONLY executes `read_frame → detect (<= 4 ms) → compute (< 0.1 ms) → immediate UDP send`.
   - Move MP4 encoding to **out-of-process FFmpeg H.264 pipes** (`imageio-ffmpeg`, `libx264 -preset veryfast -crf 28 -pix_fmt yuv420p -movflags +faststart -fps_mode passthrough`, capped at ≤ 960 px, with `mp4v` fallback if `imageio-ffmpeg` is unavailable) so recording NEVER contends with Python's GIL or drops live frames, AND recordings play natively in every smartphone/desktop browser.
4. **Closed-Loop Real-Car Emulation Before Touching Hardware:**
   - Never judge a fix on one seed or 1-frame delay. Require **0 violations and 0 stalls** across the full 3×3 simulator matrix (lag 1 & lag 7) AND **54/54 clean** on `python -m src.benchmark.real_car_check --stack racing --delays 0 6 8` (including fixing the remaining 2 dark-hairpin 8-frame delay misses from Section 13!).

---

### 14.4 Ordered Execution Plan & Acceptance Gates (Definition of Done)

Execute in this exact order, verifying each gate quantitatively before moving to the next:

1. **Audit Uncommitted Tree & Baseline Tests:**
   - Review `git status` and `git diff` across the 12 modified files and run `.venv\Scripts\python.exe -m pytest -v` so baseline behavior is clear and nothing already improved is lost.
2. **Eliminate Live PC Latency Explosion (`vision_ms <= 4–5 ms` mean, `<= 10 ms` p95, `0` skipped frames under live recording + Web UI):**
   - Upgrade `RaceRecorder` (`src/recording/overlay_and_recorder.py`) to use **out-of-process FFmpeg H.264 pipes** (`imageio-ffmpeg`, `-preset veryfast -crf 28 -fps_mode passthrough`, capped at `max_width = 960`, detached from Ctrl+C, clean `mp4v` fallback) — verify exact 1-to-1 frame sync between `original.mp4`, `overlay.mp4`, and `telemetry.csv`!
   - Profile & optimize `CorridorLaneDetector` (`src/vision/corridor_tracker.py` + `src/vision/corridor_trace.py`): replace `live_line_kernel: 21` with optimal measured kernel (test `11`–`15` on all `20261221_*` recordings), eliminate redundant `np.percentile`/`np.median`/`np.polyfit` calls (closed-form 2-point / OLS linear fit instead of SVD `polyfit`, fast downsampled quantiles), gate or vectorize `add_faint_dashes` so it adds < 0.3 ms (or drop if `kernel=11` already recovers faint dashes cleanly), and keep `render_hud_overlay` fast (`post_ms < 10 ms`).
   - Verify `CvDebugWorker` and web MJPEG/WS broadcasting cannot starve the control thread's GIL (e.g., throttle `cv_debug` to ≤ 10 Hz, avoid holding locks during JPEG encode).
3. **Fix Vision Corner Detection, Width Stability & False `off_mat` (`src/vision/corridor_tracker.py`, `src/vision/corridor_trace.py`):**
   - Fix `_turn_signal()` so a weak/faint inner sweep NEVER suppresses a stronger solid outer sweep (`144219 f495`).
   - Calibrate & verify live pink-mat camera parameters (`live_horizon`, `live_width_slope`, `live_line_kernel`, `live_dash_len_quad`, `far_row`) on all 8 `20261221_*` clips so `sweeps()` reliably fires on approaching 90° and 180° corners (`143646 f30–50`, `144219 f140–170`, `144219 f440–510`).
   - Fix lookahead / bend responsiveness so when the dash chain clearly sweeps sideways (`end = +0.82..+0.98`) ahead of the car, the controller receives an early bend/lookahead cue and NEVER steers left into a sharp right turn (`143646 f30–48`, `144219 f140–170, f440–480`), without causing inner-wall cutting on straights.
   - Gate `tracker.learn()` strictly to straight, centered, full-sheet frames (never learn during curves/hairpins like `144219 f530–550`) with tight sanity bounds (or `fixed_width=True` in live preset once calibrated).
   - Fix `weak_max_frames` / `no_lane_evidence` so an on-mat pink hairpin (`sheet_frac = 0.88`, `hue_iqr = 4.0`, `144219 f634–646`) is NEVER falsely killed as `off_mat`, while genuine off-mat / ceiling / hand / bare-floor frames (`143646 f62–250`, `20261215_205047` off-mat frames) still reject at 0% false positives!
4. **Upgrade `RacingController`: Optimal Pre-Corner Turn-In + Peak-Turn Lost-Line Hold (`src/control/controller.py`, `src/config.py`, `config/default.yaml`):**
   - Add `r_lock_min_s` (`0.48 s`) with fresh/confirmed lock guard and immediate S-bend opposite-direction override.
   - **Pre-corner preparation & early turn-in:** Ensure the 3-stage corner entry works seamlessly on real ~220 ms delay — early pre-curve braking as soon as a corner or far dash-chain bend appears (without hugging the inner border!), decisive latency-compensated early `turn_commit` (`2000 %/s`, `1.6×` floor) slightly before the corner apex so the wheels are already turned as the car arrives at the corner (never losing the line mid-entry), and clean fast exit unwind (`corner_lock_clean_exit`) so the car lands centered and aligned for the next corner.
   - **Extreme-angle lost-line hold:** Track the most extreme steering angle & direction of the current/recent confirmed turn (cleared on straightaway confirmation or after `lost_timeout_s` safety stop). If the yellow line is lost (`not found` / low confidence) during a turn, immediately command and hold that **most extreme turn angle** (up to full lock `±100%` in the turn direction) at continuous non-stalling crawl throttle during `r_lost_hold_s` so the car finishes rotating back onto the yellow line instead of straightening or holding a weak partial angle — while never yanking to full lock on straight-line dropouts and always clearing the hold on `STOP` (safety stop).
   - Audit all corner-lock, turn-commit, turn-hold, turn-veto, zoned-integral, derivative-cap, and speed-schedule parameters and verify clean behavior on BOTH pink/light tracks AND dark mats (fixing the 2 remaining dark-hairpin 8-frame delay misses from Section 13!).
   - Verify `speed_span` + `[throttle_min_move_byte=0x94, throttle_max_byte=0x98]` + `steer_throttle_boost=4` produces smooth, non-stalling powered cornering and fast straightaways, strictly forward-only (`>= 0x80`) when `reverse_recovery_enabled: false`.
5. **Promote Best Stack & Validate End-to-End (Mandatory Acceptance Gates):**
   - **Real-recording forensic replay (`runs/20261221_143646`, `143720`, `143826`, `143915`, `144029`, `144219`, `20261215_205047`):**
     - `vision_ms` mean **≤ 5 ms**, p95 **≤ 10 ms** (measured both offline AND under a simulated 25 fps live loop with concurrent recording + overlay + web broadcast, with **0 skipped frames**).
     - On `143646 f30–54`, `144219 f140–170`, `144219 f440–510`: decisive early RIGHT turn-in and speed reduction (no wrong-way LEFT steering into right corners).
     - On `144219 f600–646`: continuous tracking & full-lock hold (zero false `off_mat` / `no_lane_evidence` stops).
     - On genuine off-mat / hand / floor frames (`143646 f62–250`, `20261215_205047` off-mat): **0% false detections**.
   - **Real FPV course videos (`data/raw_videos/8.mp4`, `20260629103348.mp4`):** high valid detection rate, yellow centerline locked on dashes, exact 3-file frame-synced recording bundle playable in browsers.
   - **Closed-loop simulator & real-car emulator:**
     - 3×3 simulator matrix (`oval`, `s_curve`, `hairpin` × `dark_mat`, `white_board`, `pink_mat`) across multiple seeds at lag 1 and lag 7: **36/36 clean (0 violations, 0 stalls, ≥ 1–3 laps/min)**.
     - `python -m src.benchmark.real_car_check --stack racing --delays 0 6 8`: **54/54 clean (0 violations, 0 stalls)** — including dark hairpin at 8-frame delay!
   - **Default config & test suite:**
     - Once all gates pass 100%, set `vision.detector: "corridor"` and `control.controller: "racing"` as the defaults in `config/default.yaml`.
     - Add dedicated regression tests in `tests/` covering: `corner_lock_min_s`, `_turn_signal` solid-outer-not-suppressed-by-faint-inner, no-curve-width-learning, no-false-off-mat on pink hairpins, FFmpeg H.264 recorder frame sync, and live latency/zero-skip stress test.
     - Run full `.venv\Scripts\python.exe -m pytest -v` (100% pass, including `test_starter_repo_protocol_byte_parity` and `test_strict_forward_only_throttle_clamping`) and update `docs/AGENTS.md` with the final measured results.

## 14. Speed controls (2026-12-21)

One control per job, all in **% of motor power** (0 % = stop byte 0x80, 100 % = 0xFF):

- **Autonomous Speed** card (sidebar): two sliders, *Max · straights* and *Min · tight corners*. They set
  `hardware.throttle_max_byte` / `throttle_min_move_byte` live through `POST /api/throttle`, also mid-race.
  Every driver reports its own moving range (`Controller.speed_range()`: classic `speed_min_cruise`..`speed_max_straight`,
  racing `r_min_speed`..`r_max_speed`); `span_speed` spreads that range over the whole window, so the slowest corner gets
  the min byte and a straight the max byte. Speeds below the range still move at the min byte; 0 stays a stop.
- **Manual speed** slider (Physical Car card): `hardware.manual_power_pct`, used only by `send_manual`, independent of the
  autonomous window (reverse mirrors it around 0x80, never below 0x40).
- **Race-Day Calibration** opens at start with the values from `config/default.yaml`; *Apply* sets them for this run,
  *💾 Save Config* writes them plus the two speed windows, manual power and the chosen driver for future runs.
  Reverse recovery is never saved.
- The old Drive Speed dial, its presets and `/api/autonomous/speed` are gone; `control.autonomous_speed_scale` stays 100.
- Simulator races go through `ThrottleWindowSim`, so the slider changes the simulated car's speed the same way
  (bytes decoded with the `CarModel` breakaway/full-speed bytes).

## 15. Real-mat fix (2026-12-21, dev-ran): verified offline only, NOT yet driven on the car

### What was wrong (recordings of 21 Dec + the bird's-eye video)
1. **Turning circle.** Full right lock is a radius of about 14 cm, a hairpin's outer border about 14.6 cm; left is about a quarter
   weaker. The car only fits if it enters from the OUTSIDE. The old controller steered to the centre line and ran wide by ~3 cm.
2. **The car pulls right:** it drives straight at 42 % wheel. Now `hardware.steering_trim: -8`; trim moves only straight-ahead,
   both full locks stay.
3. **Late corners:** a faint inner line silenced the solid outer border; lane widths were learned in bends; the lane was given up
   in tight bends where only the outer border is in view.
4. **Slow PC loop:** Windows power throttling and in-process video encoding. Now `src/realtime.py` and ffmpeg pipes.
5. `polarity_mode` was saved as `light_road`, which blinds the *classic* stack on dark mats. Back to `auto`.

### Design rule: the real car has its own rules
All of this is active only with the real-car preset (`live=True`): `vision.real_course` + `vision.live_*`, and
`control.live_r_*` (outside approach, 0.48 s minimum lock, extreme-wheel hold when the lane is lost in a turn, earlier braking).
Tried on the simulator's car (turns 2.5 times tighter) the same rules made it worse, so it keeps the previous ones. Do not merge them
without testing at least 8 unseen seeds: the 4 gate seeds hid the damage.

### Measured
| Check | Before | Now |
|---|---|---|
| Lane found, 144219 / 144029 / 143826 / `8.mp4` | 44 / 91 / 76 / 98.6 % | 99 / 99 / 82 / 99.9 % |
| 143646 f30-54, 144219 f138-172 (right corner ahead) | wheel 38-44 | wheel 0-26: out first, to enter from the outside |
| 144219 f440-512 | wheel 55-64, never turned in | outside line, full right lock from ~f500 |
| 144219 f600-646 | lost at f634 | tracked, full lock held |
| Detections on off-mat frames (143646 f62-249, 205047 f21+) | - | 0 |
| Emulated real car on the real mat, 38 s | failed at the first hairpin | 12/12 seeds finish a lap; 8 with no departure, 4 cross the line by 0.4-3.4 mm (mat scale) |
| Simulator car, 9 track/theme pairs, delay 7 | - | identical to before (differences ~1e-15) |
| 25 fps stress, plugged in | - | vision 4.4 ms mean / 7.1 p95, 0 skipped, no backlog |
| 25 fps stress, on battery | - | **over the limit:** 6.0-6.6 ms mean / 10.8-13.0 p95; still 0 skipped |

The plugged-in stress run predates the last vision edit; compared on the same power source the speed is the same.

### Not met / open
- `real_car_check` 54/54: the dark generic hairpin at delay 0, seed 2 still stops, exactly as before. The full 54 + 72 runs were not
  repeated on the final code; the 9 pairs above and the 9 dark-hairpin emulator runs match the old code exactly.
- `20260629103348.mp4` shows an office floor without a track: there is no lane to detect.
- The margin on the mat is a few mm. A tighter turning circle is the real cure: the steering limits 0x40..0xC0 may be only part of
  the servo's range. Test (driver's decision, defaults stay): widen `hardware.steering_min_byte` / `steering_max_byte` in steps of 8,
  drive a circle at full lock, measure it; stop when it no longer shrinks or the servo buzzes.

### Race day
1. **Plug the laptop in.** Connect to the car's Wi-Fi.
2. `.venv\Scripts\python.exe -m src.cli web`, open the printed address.
3. Mode *Live RC Car*, untick *Mock hardware*, driver *racing*, speed window 148-152 (0x94-0x98), steering trim -8.
4. *Gentle Forward*: it must run straight; else change the trim by 2.
5. Start on a straight, on the dashes, *Record* on. Keep a thumb on E-STOP. Raise the max speed by 2 only after clean laps.

Checks: `python -m src.benchmark.real_car_check --real-course` and `python -m src.benchmark.live_stress --duration 25`.


## 16. Final polish (2026-12-22/23, dev-ran): verified offline only, NOT yet driven on the car

> Replaced by section 17 where they differ: the outside swing, `mat_end` and the clearances were removed. Use the race-day settings there.

### What was wrong (recordings `20261222_2055..2104` + the bird's-eye videos)
After a right turn the car stayed on the left border of the straight and swung further left before the next right turn. The driver
did this on purpose: a permanent outside line (`live_r_loop_outside` 0.28) plus an ungated outside swing, with the near offset
counting only 10 %. All fixes below act only with the real-car preset; the simulator's car drives exactly as before.

### What changed
1. **Straights: the middle of the lane.** `live_r_loop_outside: 0`, `live_r_near_weight: 0.35`, gain reduced with speed on straights.
   After a corner the car first comes back in (`live_r_recenter_*`).
2. **Outside setup only when it is safe:** the outer border must be seen, at least 0.3 half-lanes away; at most 50 % wheel
   (never below 25); not from the outside line outward; at once 0 when the border is lost. Between the left bend and the
   second hairpin there is no room to swing twice: there the line is held (`live_r_approach_keep`).
3. **Corner timing from the mat's end.** Every straight ends 2.5-4.5 lane widths before a hard corner, and the foam/floor edge is
   visible long before the thin line across it (`LaneDetection.mat_end`, `mat_side`). Full lock when the end is 2.2 lane widths away.
4. **No fighting in a turn:** cutting inside with room left does not steer against the turn; no full lock into a border right beside the
   car; a turn seen while still wide is postponed, not forgotten; one noisy frame no longer ends a held turn.
5. **Wall mask** (`_wall_shadow`, `_behind_wall`): the dash chain never crosses a solid border into a neighbour lane. The corner search
   (`sweeps`) does not use the mask. The debug view dims the masked area.
6. **Manual keys** use the physical key (`event.code`): WASD works with a Hebrew layout.

### Measured (offline)
Wheel on recorded frames, before -> now (50 = straight, 100 = full right):

| Situation | Frame | Before | Now |
|---|---|---|---|
| After a corner, on the left border | 205534 f700 / f1020 | 26 / 52 | 75 / 100 |
| | 205841 f780 | 48 | 83 |
| | 210314 f280 | 55 | 100 |
| | 210400 f800 | 55 | 91 |
| Right corner ahead, already on the left border | 205534 f1380 | 15 | 100 |
| | 210400 f920 | 47 | 100 |
| | 210314 f640 | 24 | 76 |
| Right corner ahead, in the middle | 205534 f40-160, then f200 | 38-51, 0; 100 | 25; 100 |
| | 210400 f160-200, then f220 | 46-59; 100 | 25; 100 |
| | 143646 f30-50, then f54 | 26-0; 40 | 25; 89 |
| | 144219 f440-488, then f504 | 0-36; 100 | 25; 100 |
| Wheel at 0-2 %, all frames | 205534 / 205841 / 210008 | 10.5 / 23.1 / 15.0 % | 7.6 / 19.9 / 11.7 % |
| | 210314 / 210400 | 25.7 / 6.0 % | 21.8 / 0.7 % |
| | 143646 / 144219 | 9.2 / 7.4 % | 0 / 0 % |

`210314 f424-560` steers full left before and now, and that is right: the car's own lane bends left there (checked by eye).

Emulated car on the measured course, 38 s, 148-152 (margin = distance to the lane border at mat scale):

| Car | Seeds | Section 15 code | Now |
|---|---|---|---|
| Measured car, trim -8 | 42, 1-11 (gate) | 8/12 clean | **12/12**, 12 laps, margin 4.3-10.4 mm |
| Measured car, trim -5 (the default) | 42, 1-11 | - | 12/12, margin 0.6-10.9 mm |
| Measured car, trim -8 | 12-25 (unseen) | - | 13/14 |
| Car pulling right less (0.10, not 0.16), trim -5 | 42, 1-11 | **11/12** | **8/12** (seeds 12-25: 10/14) |

| Other checks | Result |
|---|---|
| `live_stress --duration 25`, plugged in, 3 runs | vision 4.65-4.72 ms mean, 0 skipped, 1:1 frames (section 15 code: 4.3-4.5 ms) |
| Simulator 3 x 3, actuation lag 1 and 7 | 18/18: 0 violations, every run finishes at least a lap (16.9-20.5 m in 40 s, so no long stop) |
| `real_car_check` (generic, delays 0 / 6 / 8) | 18/18 clean |
| Simulator car against the code before section 15, 9 pairs, lag 7 | identical (differences below 1e-14) |
| `pytest` | 165 passed |

### Not met / open
- **The outside setup is larger than the 0.22-0.32 half-lanes first asked for.** The car's right circle (about 14 cm) needs an entry
  about 0.65-0.75 half-lanes outside to get round a hairpin. With less it leaves the lane.
- **Sensitive to the turning circle.** With an outer wheel angle only a little smaller (last row above) the car runs wide in the hairpins,
  more often than with the section 15 code, which always kept outside. If the real car runs wide there: set
  `control.live_r_approach_outside: 0.8` and `live_r_approach_counter_outside: 0.9` (that car: 22/26 instead of 18/26; the measured
  car: 10/12 instead of 12/12). The real cure is more servo travel, see section 15.
- One earlier stress run read 5.03 ms: the 5 ms limit holds on mains power with little else running, with 0.3 ms to spare.
- In 1 of 26 runs of the measured car a badly angled corner exit makes the car lock too early and leave the lane at the first hairpin.

### Race-day checklist
1. Laptop on mains power, other programs closed. Fresh car battery. Connect to the car's Wi-Fi.
2. `.venv\Scripts\python.exe -m src.cli web`, open the printed address.
3. *Live RC Car*, *Mock hardware* off, driver *racing*, reverse recovery off, speed window 148-152 (0x94-0x98).
4. *Gentle Forward* on a straight: it must run straight. Else change the steering trim by 1-2 (default -5; more negative = more left).
5. Manual drive: W / A / S / D and Space (stop) must react.
6. Full right lock, one circle: the radius should be about 14 cm. Larger: see "Sensitive to the turning circle".
7. Start in the middle of a straight, *Record* on, a thumb on E-STOP. One slow lap first. Raise the max speed by 1-2 only after clean laps.
8. Keep the bundle in `runs/` of every run, also of the bad ones.

---

## 17. No outside swing, calm steering, no shifted line (2026-12-23, dev-ran): verified offline only, NOT yet driven on the car

This section replaces section 16 where they differ: the outside swing, the mat's end and the border clearances are gone.

### What was wrong (10 recordings `20261223_1509..1536` + the bird's-eye videos)
1. **The outside swing drove the car off the mat.** Before a corner it steered to 25 % or 0 % on purpose; the corner then came 0.25 s late.
2. **Too much gain for the delay.** `kp` 200 / `kd` 50 swings from side to side at the real speed. The emulated car of section 16 was
   too slow (10-13 cm/s) to show it; the real one does 21-25 cm/s on a straight.
3. **The line beside the lane.** Three different faults looked the same in the overlay:
   - *Real:* 153544 f170-215 and 152816 f180-220. The car stood half off the mat; the mat's own edge, broken into pieces, was taken for
     the dashes and the outer border for the right border. The wheel stayed near 50 % while the lane was far to the right.
   - *Only drawn:* 153421 f440 / f460, 153624 f155 / f335, 152816 f60. The line was measured on the dashes, but the yellow line in the
     overlay was smoothed over time and trailed behind the turning car.
   - *Real:* 151059 f248-266 and 151436 f999-1025. In a bend only the outer border was in view, and it was taken for the inner one: the wheel
     went the wrong way (75-96 %) in the left bend and let go of the full lock in the right one.

   In telemetry `dash_kind` 3 means *ambiguous*, 2 means *solid*.

### What changed
1. **Removed, not set to 0:** all `r_/live_r_` `approach_*`, `loop_outside`, `recenter_*`, `lock_edge`, `lock_outside`, `lock_lean`,
   `lock_wall`, `turn_near_*`, `turn_hold_exit_s`, `turn_hold_far`, and `LaneDetection.mat_end / mat_side / *_clearance`. The car steers to
   the middle of the lane, always. A full lock comes from the lane's bend and the corner cue only.
2. **Calm gains.** Real-car overrides left: `kp` 75 (up to 20 % less at speed on a straight), `brake_from` 0.10 / `brake_to` 0.35 (brakes early),
   `lock_min_s` 0.48, `peak_memory_s` 0.5, `int_bend` 0.12. Everything else is the common value: `ki` 29, `kd` 25, D limit 30, near weight
   0.5, commit floor 1.6, turn hold 0.2 s, lost hold 0.4 s, vetoes 0.35 / 0.30.
3. **The mat decides what a dash is.** Within 0.7 of a half lane beside the lane's centre there must be mat on both sides (`_off_mat`). A blob
   without it is never `DASH`, and a trace is cut where it leaves the mat (`_on_mat`).
4. **A solid line in the middle is a mismatch** (`Trace.shifted`): six solid centre rows without enough dashes, or dashes where a border should
   be, make the trace invalid. The dashes are then searched again at once, also while a sideways hop is ruled out.
5. **The outer border of a bend keeps its side** (`_inside_out`): the only line in view, without dashes, that starts on the far side of the
   image is the outer border, never the inner one.
6. **Overlay:** with the real car the yellow line is the measured one, without smoothing.
7. **Emulated car measured again** (`PINK_COURSE_CAR`): right-hand circle 10.5 cm. From above it is 8-13 cm, median 10; the 14 cm of section
   16 were too pessimistic. New second mat `config/tracks/pink_loop.yaml` (loop with an S) at the real pace `REAL_PACE`.

### Recorded frames through the whole chain, before -> now
"Straight" = lane ahead straight and the car near its middle. Big reversal = from >= 80 % to <= 20 % (or back) within 12 frames. A replay
shows the reaction to each picture, not what the car would have done next.

| Run | Straight: wheel >= 20 % off centre | Big reversals | Frames with D over 30 | Wheel at 0 % |
|---|---|---|---|---|
| 150904 | 91 -> 3 | 3 -> 3 | 234 -> 0 | 168 -> 110 |
| 151059 | 98 -> 1 | 15 -> 0 | 299 -> 0 | 305 -> 109 |
| 151219 | 172 -> 4 | 11 -> 0 | 328 -> 0 | 50 -> 0 |
| 151436 | 108 -> 2 | 3 -> 1 | 94 -> 0 | 25 -> 0 |
| 151602 | 47 -> 2 | 2 -> 0 | 264 -> 0 | 195 -> 103 |
| 152816 | 36 -> 4 | 9 -> 4 | 242 -> 0 | 61 -> 16 |
| 153315 | 38 -> 8 | 5 -> 1 | 257 -> 0 | 18 -> 0 |
| 153421 | 39 -> 5 | 4 -> 2 | 233 -> 0 | 29 -> 18 |
| 153544 | 14 -> 1 | 0 -> 0 | 78 -> 0 | 0 -> 0 |
| 153624 | 24 -> 5 | 5 -> 3 | 211 -> 0 | 44 -> 22 |
| **all** | **667 -> 35** | **57 -> 14** | **2240 -> 0** | **895 -> 378** |

| Frame | Situation | Wheel before | Wheel now |
|---|---|---|---|
| 153544 f50 | straight | 46 | 47 |
| 153421 f100 / f460 | straight | 25 / 25 | 41 / 59 |
| 151219 f1100 / f1400 / f1700 | straight | 37 / 25 / 37 | 46 / 54 / 45 |
| 151219 f1110 / f1420 / f1720 | straight | 25 / 26 / 29 | 45 / 59 / 43 |
| 152816 f20 / f40 / f50 / f100 | f20 and f40: car 0.2-0.4 left of the middle, steers back | 35 / 100 / 100 / 37 | 69 / 54 / 47 / 47 |
| 153544 f170 / f195 / f215 | beside the mat, lane to the right | 50 / 55 / 54 | 100 / 100 / 100 |
| 152816 f180 / f200 | the same | 16 / 54 | 88 / 98 |
| 152816 f220 | the same, dashes out of reach | 54 (wrong line) | lost: stop |
| 151059 f260-266 | left bend, only its outer border in view | 75-96 | 0 |
| 151436 f1005-1025 | right bend, only its outer border in view | 47-100 | 100 |
| 151219 f1985-2000, f2010 | corner, then its end | 100, 100 | 100, 64 |

On a straight with the car in the middle, the wheel (5 / 50 / 95 % of the frames) was 25 / 45 / 75 and is 42 / 50 / 60; at 26 % or less:
258 frames before, 0 now.

### Emulated car (both mats, trim -8, 30 s per run)

| Right-hand circle | Delay | Speed window | Clean runs |
|---|---|---|---|
| 10.5 cm (measured car) | 200 and 233 ms | 148-152, 148-158, 148-164 | 20/20 |
| 10.5 cm | 267 ms | 148-152, 148-158 | 4/4 |
| 10.5 cm | 267 ms | 148-164 | loop 3/3, hairpin mat 1/3 |
| 10.9 cm | 233 ms | 148-152, 148-158 | loop 2/2, hairpin mat 1/2 |
| 12.0 cm | 233 ms | 148-152, 148-158 | loop 2/2, hairpin mat 0/2 |

Hard wheel on straights: 0 % in every run. The two misses looked at in detail (10.5 cm / 267 ms and 10.9 cm)
cross the outer border at the last hairpin, with the wheel at full lock round the bend.

### Other checks
| Check | Result |
|---|---|
| `pytest` | 167 passed |
| Simulator 3 x 3, actuation lag 1 and 7 | 18/18: 0 violations, every run at least a lap |
| `real_car_check --stack racing` (generic, delays 0 / 6 / 8) | 18/18 clean, no stall |
| `real_car_check --stack racing --real-course`, 3 seeds, 45 s | 6/6 clean |
| `live_stress --duration 25`, plugged in, 7 runs | vision 4.71-4.98 ms mean, 0 skipped, 1:1:1 frames (section 16 code, alternating: 4.82-5.13) |
| Simulator car against the code before section 15, 9 pairs | identical (differences below 1e-14) |

New tests: `tests/test_real_course.py`, with real camera frames in `tests/data/`.

### Not met / open
- **Hairpins need the full turning circle.** Without the outside swing a car whose right-hand circle is about 11 cm or more brushes the
  outer border at a hairpin's exit (hairpin mat, table above). From above single turns were 8-13 cm, so this can happen. It is not a matter of gains.
- Left turns are wider than right ones (14-21 cm from above).
- **The 5 ms limit is met with 0.1 ms to spare** on mains power. The recorded runs of today had 4.9-6.9 ms mean. On battery
  Windows slows the CPU a lot (not measured with this version).
- 151219 has 4 and 151436 / 152816 have 1 skipped camera frame in the live recording.
- When the car stands half off the mat and the dashes are out of reach, it reports "lost" and stops after 0.4 s. It does not come back alone.
- 14 big reversals are left in the replays. Most are the recorded car coming out of a corner at an angle, so that the lane itself swings
  across the view; three are at frames where the lane is lost.

### Race-day settings
1. Laptop on mains power, other programs closed. Fresh car battery. Connect to the car's Wi-Fi.
2. `.venv\Scripts\python.exe -m src.cli web`, open the printed address.
3. *Live RC Car*, *Mock hardware* off, driver *racing*, reverse recovery off, speed window 148-152 (0x94-0x98).
4. *Gentle Forward* on a straight: it must run straight. Else change the steering trim by 1-2 (default -5; more negative = more left; the
   car of the recordings drives straight at about -8).
5. Leave every `live_r_*` value as it is in `src/config.py`. Do not copy values from an older saved config.
6. Start in the middle of a straight, *Record* on, a thumb on E-STOP. One slow lap first. Then 148-158, later 148-164.
7. Watch the first hairpin exit. Running wide there at full lock is the turning circle, not the driver: slower does not help,
   more servo travel does (section 15).

---

## 18. Final State Before Submission (23 Dec 2026)

**One stack.** `CorridorLaneDetector` + `RacingController` in every mode: video, simulator, car, web app, tuner, benchmark. The old
"classic" driver and its BEV detector are deleted, with their config keys, the web app's driver switch and `--stack`. `--mat auto|dark|light|pink`
replaces `--polarity`.

### 18.1 Corner rules: the lock of commit `8841794` plus one narrow rule
A first version of this section locked as soon as the traced path ended far to one side (`r_path_end` 0.65) and kept the lock while it still
did. **On the car that was worse on every track** (runs `20261223_213640`..`214321`): full lock while the corner was still ahead, and no
release after it (`214321` f478-517; 38 % of that run at the right stop, 23 % with the rules below). It is deleted. **Do not bring it back:** the path
ends at the side of the picture long before the corner and long after it.

What is left on top of `8841794` (`RacingController._sharp_apex`, `_corner_lock`; `live_r_apex_end` 0.85, 0 = off = the old driver, frame by frame):
1. **Sharp apex.** For two frames running the path ends at >= 0.85, the lane ahead is >= 0.45 away from the lane beside the car, *and* it moved that way by >= 0.10 in
   the last two frames (a wide curve: about 0.01). Never while the inner border still runs beside the car (`LaneDetection.inner_wall_left/right`), and not
   within 0.5 s of a lock the other way.
2. Then the wheel does not point away from the corner, and a car on the **inside** (`near` against the turn) may lock when
   `look + 0.33 * inside offset >= 0.45`. In the lane's middle nothing changes.
3. That lock is **provisional**: no 0.48 s minimum until the ordinary `look >= 0.45` confirms it, and it ends at once if the inner border comes back.
4. **Release as in `8841794`:** below 0.40, except in the first 0.48 s of a new corner. No other hold.
5. **False opposite cue** (`_veto`): a border cue against both the lane ahead and the end of the path is ignored (192650 f257).
6. **Mat vote** compares how many thin lines are darker / lighter than the mat, and is locked only once a lane has been traced.

`inner_wall` alone does **not** prevent early locks: in `214223` f181 and f610 the inner border is already out of the picture. The other conditions do.

Unchanged on purpose: `kp 75` with straight-calm, `ki 29`, `kd 25`, `d_limit 30`, `near_weight 0.50`, `lost_hold 0.4 s`, `turn_hold 0.2 s`; no
swing to the outside before a corner; forward only.

### 18.2 Verified
| Check | Result |
| :--- | :--- |
| `pytest` | 173 passed, 0 skipped |
| 13 recordings, 15 873 frames, against `8841794` | wheel differs by more than 3 % on 38 frames; full lock on 4499 frames (`8841794`: 4484, first version: 6366) |
| Simulator 3 x 3, actuation lag 1 and 7 | 18/18, 0 violations |
| `real_car_check --delays 0 6 8` / `--real-course` | 18/18 / 2/2 clean |
| Measured car, 2 pink mats, delay 6 and 8, 5 seeds, 148-153 | 20/20 clean |
| `benchmark` | 5 tracks: 2-4 laps in 60 s, 0 violations; videos >= 70 FPS (on battery) |
| `live_stress --duration 25`, **on battery** (CPU at 58 % clock) | **goal missed:** 6.00-7.05 ms in five runs, 1 skipped frame in one of them, 1:1:1. `8841794` in between: 6.14 / 6.16 ms, 0 skipped. Repeat on mains power |

**Driven on the car on 24 Dec, together with section 19. Still open, as in `8841794`:**
- The sharp corners hardly change: 192342 locks at f293 instead of f294, 192520 at f241 as before. (192650 let go at f277; fixed in section 19.)
- `213640` (f118-130) and `213933` (f385-400) left a sharp corner on the **outside**: the lock came at f119 and f386, too late for the 0.25 s delay. The
  long full lock after it is the car beside the mat with the lane far to one side; the old driver does the same there. Slower corners are the first thing to try.

### 18.3 Pitfalls
- **Bare floor:** a grey floor with specks can pass for a white mat (`data/raw_videos/20260629103348.mp4`, no track: false lane in 50 % of the frames;
  the code before did the same as soon as the mat was "light"). A texture gate would separate them (fine grain 0.006-0.010 on the mats, about 0.02 on that floor)
  but could refuse a dim, noisy real mat, so it was left out.
- Windows slows background Python processes 5-10 times. Pools need `initializer=full_speed` (`src/realtime.py`); measure latency on mains power.
- The tuner must never write `live_r_*`: they come from recordings of the real car.
- `docs/RESULTS.md`: only the part between the two `benchmark:` markers is generated.

### 18.4 Race-day checklist
1. Laptop on mains power, other programs closed, joined to the car's Wi-Fi; car battery full.
2. `config/default.yaml`: `throttle_min_move_byte: 148`, `throttle_max_byte: 153`, `steering_trim: -5.0`, `reverse_recovery_enabled: false`, mat `auto`.
3. Web app -> Live RC Car: Test Left / Test Right, Gentle Forward, then E-STOP once and Clear.
4. The overlay must name the right mat and draw the line in the car's own lane before Start.
5. One lap at 148-151, then 148-153. Raise the max by 1-2 only after clean laps.
6. If the course allows it, run it with the tight corners to the right (the car turns tighter to the right; radius and steering limits: section 19).
7. Download the ZIP: `original.mp4`, `overlay.mp4`, `telemetry.csv`.

---

## 19. Hairpins (24 Dec 2026): driven on the car, see section 20

**Input:** run `20261224_182218` and its video from above; sharp mat, limits 48/208, bytes 0x92-0x93. One clean lap; every lap missed the top-right hairpin or came close.

**Measured from above:** radius at full lock about 12 cm right (10-14), 14 cm left; still in proportion to the steering byte up to 48/208. 12.7 cm/s, lap about 21 s.

**Cause.** Mid-hairpin only the outer border is in view, across the whole picture (182218 f1458-1468, f1836-1846, f2639-2652). It was traced as left *and* right border, with a lane
straight ahead between them, so the lock ended.

**Changes (real camera / `live_*` only):**
1. `CorridorLaneDetector._one_line_trace`: one label on both sides and fewer than 3 dash rows -> follow the part climbing to the bend's side as its outer border.
2. `LaneDetection.outer_ahead_left/right`: a line at least 85 % of the picture wide, less than 1.4 lane widths ahead.
3. `RacingController._corner_lock`: an existing lock is kept while (2) holds, at most `live_r_lock_facing_s` 1.0; a way out without dashes must last `live_r_lock_border_s` 0.24.
   Both only **keep** a lock. Neither can arm one, so the rule about the inner border is untouched.
4. `config/tracks/pink_hairpins.yaml`: the sharp mat with its real borders (`left_border_m`, `right_border_m`, `mat_m`); `TrackModel.in_lane` judges by them.
5. `tests/data/corner_signals.csv` has the columns `mode`, `ahead_left`, `ahead_right`, taken from the same recordings.

**Tried and removed. Do not add again without at least 12 runs per variant:**
- No damping for 0.4 s after a lock: 4/4 clean at first, then 2/12 and 6/12 against 4/12 without. It also changed the stable corner exits.
- Picking up a lost lane from a lone line across the picture: 10/12 against 9/12, and a wrong hard left in 192520 f612.

**Results:** table in `docs/RESULTS.md`. 178 tests pass; `real_car_check` 18/18 and 2/2. Detector time against `8841794`, frame by frame: +0.05 to +0.14 ms.
`live_stress` on mains power with other programs open: 4.81-6.33 ms in six runs, 0 skipped frames, so **the 5 ms goal was met in only one of them**. `8841794` in between: 4.94 / 4.96. Repeat with other programs closed.

**Open:** the last corner at 148-151 (lane lost, 3 of 12); the 12 cm circle is too wide for the top-right hairpin. The config now has limits 40/216 and bytes 146-148 (replaces the 148-153 of 18.4); measure the circle first.

---

## 20. Submission State (24 Dec 2026, evening): driven on the car

**Superseded on 28 Dec by one bug fix, see section 21.** Until then the driver was frozen: commit `ace069b` drove the difficult pink mat; nothing in `src/` that drives, and no value in `config/`, has been changed since. Do not touch it without a new drive.

| Race | Laps (from above) | Lap times (s) | Settings |
| :--- | ---: | :--- | :--- |
| White board, `20261223_191953` | 4 in 50.9 s | 12.2, 12.5, 13.1, 13.1 | motor 14-20 %, trim -5, limits 64/192, commit `8841794` |
| Pink mat, `20261224_210751` | 3 in 55.2 s (7 in a row in the recording) | 18.4, 17.9, 18.9 | motor 13-15 %, trim -5, limits 40/216, commit `ace069b` |

**Open:** the bottom right corner of the pink mat, laps 1 and 3: the car is on the outer line for 0.5-0.75 s.

**Added around the driver:**
1. Video upload in Video Replay (`web/uploads.py`, `POST /api/videos/upload`); three recorded races are always in the list.
2. `src/benchmark/topdown.py`: laps from a video filmed from above.
3. `tests/test_edge_cases.py`, `tests/test_video_upload.py`.
4. `runs/` is part of the repository (about 700 MB, index in `runs/README.md`). Videos of 13-21 Dec were compressed again.
5. New documents: `FRAMEWORK_RESULTS.md`, `CONTROL_LOOP.md`; the training mechanism is defined in `BENCHMARK.md`.

**Verified on 25 Dec:** 355 tests pass. `real_car_check` 17/18 (miss: `hairpin`, dark mat, delay 0; chance, see `RESULTS.md`), `--real-course` 2/2. `live_stress` on mains power 5.04 and 5.19 ms, 0 skipped frames.
Benchmark: 0 times off the lane on 5 tracks. `git diff ace069b -- src config car_control` shows only the tools in `src/benchmark/`.

**Pitfalls:** `FFmpegPipeVideoSource` needs about 9.5 s to open an H.264 *file* (the car's network stream is not affected), so `live_stress` makes its own MPEG-4 camera copy. The telemetry's `speed` is the driver's scale (25 = slowest corner), not motor power. GitHub does not play an MP4 inside a README: the previews are animated WebP files that link to it.

---

## 21. Weaving and Hairpins (28 Dec 2026): bug fix, driven on the car

**Symptom.** Runs `20261228_141833`, `_141958`, `_175434`: the car weaves on straights and meets the hairpins at a random angle; it leaves the mat at the right hairpin.

**Causes.**
1. **Steering limits 0/255 instead of 40/216** made every correction 45 % larger. The correction meant to undo that needed `hardware`, which `src/cli.py` passed to `build_controller` and `web/server.py` did not. With the
   car's 0.25 s delay that loop never settles: on a straight the wheel goes from lock to lock.
2. **Rules added on 27-28 Dec** (path demand from ground coordinates, lock at the end of the inner border, a two second hold without a lane) set off false locks and drove the car over the bare floor. All removed: `src/` starts again from `300a1da`.
3. **An older fault in the detector:** a small mark printed on the mat outside the right hairpin passes for a dash. The outer border, followed as the *left* one, then became the *right* one from one frame to the next, the lane jumped to the
   left and the wheel with it (141833 f457 and f1024, 175434 f369, f828 and f1278, 141958 f179 and f367).

**Changes.**
1. `config/default.yaml` is that of `300a1da`: 40/216, bytes 146-148, trim -5, boost 4.
2. `live_r_kp` 75 -> 58, with `live_r_prog` 0.9 so that a car far off the middle still gets full lock.
3. `CorridorLaneDetector._swaps_border`: in a bend the outer border cannot become the inner one between two frames, unless two dashes show the lane.
4. `live_r_lock_sure` 0.8: a sighting less confident than that neither ends a corner lock nor starts the opposite one, up to 2 s of full lock. A lane that is not found still stops the car after 0.4 s.
5. `live_r_commit_wall_look` 0.15: beside the inner border a corner cue waits until the lane ahead leans into the corner (175434 f985: it steered 84 % right for four frames, then let go).
6. `test_every_mode_builds_the_same_driver`: the CLI and the web app must call `build_controller` alike.

**Recorded frames, wheel on straights in servo bytes (standard deviation) and frames steered the wrong way in mid-hairpin:**

| Recording | As driven | `300a1da` | Now | Wrong way, `300a1da` -> now |
| :--- | ---: | ---: | ---: | ---: |
| 20261228_141833 | 18.8 | 9.5 | 9.2 | 7 -> 0 |
| 20261228_141958 | 6.2 | 4.0 | 3.5 | 5 -> 0 |
| 20261228_175434 | 26.3 | 17.8 | 16.8 | 6 -> 0 |
| 20261224_210751 | 5.2 | 4.8 | 4.4 | 9 -> 10 |

A replay cannot reach zero: the camera itself swings in these pictures. Whether the weaving *stops* only shows in a closed loop (28 mm off the middle, 25 cm/s):

| Driver | 0.24 s delay | 0.28 s | 0.32 s |
| :--- | :--- | :--- | :--- |
| 0/255, kp 75 | lock to lock | lock to lock | lock to lock |
| 40/216, kp 75 | settles | settles | lock to lock |
| 40/216, kp 58 | settles | settles | settles |

**Emulated car on `pink_hairpins`, seeds not used for tuning, 30 runs each:** 0 lost for both; time over a line 0.0-6.0 % now, 0.9-8.5 % with `300a1da`.

**Verified:** 365 tests pass. `real_car_check` 17/18 (miss: `hairpin`, dark mat, delay 0, as in section 20), `--real-course` 4/4 (two seeds). 3 x 3 matrix, lag 1 and 7: 18/18, 0 violations, 2-3 laps each.
Benchmark: 0 violations on 5 tracks. `live_stress`: 0 skipped frames, but **the 5 ms goal is not met**: 5.4-6.3 ms with other programs open. `300a1da` run in turn with it: 5.82 / 5.83 ms against 5.78 / 5.94 ms, so the change itself costs nothing measurable.

**On the car, 28 Dec (class mats):** pink 192341 60 s, 192800 25 s and 200126 90 s without a stop; pink 192847 off once at 13 s, then 74 s; white board 192505 47 s, 192623 off four times, 201615 60 s without a stop.
192847 filmed from above: 18.5, 18.2, 18.5 s; the middle of the car crosses the outer line once per lap (1.8 cm at most). **Open:** the four departures of 192623 have not been analysed.

**Pitfalls.** Do not widen 40/216 without lowering the gain by the same factor. The turning circle is still wider than the hairpins' centre line, so touching the outer line there remains possible.

---

## 22. Phone and Real Car Together (28 Dec 2026): web app only

**Symptom.** The QR code did not open the app on a phone. **Causes:** the address was read once, at the start, even without Wi-Fi; and the car's Wi-Fi accepts one device only, so the phone cannot join the laptop there.

**Changes.** `web/server.py`: `routed_ip`, `watch_phone_link` (prints a new QR code when the address changes), `print_hotspot`. `web/hotspot.py`: switches Windows Mobile Hotspot on and off (`python -m src.cli web --hotspot`), address `192.168.137.1`.
Nothing that sees or drives was changed. The web app is the recommended way to use the project.

**Pitfalls.** The hotspot is stopped in `_Server.shutdown`, after the car; code after `run()` is not reached on every way out. If the hotspot was already on, it is left on. The password is printed in the terminal only: never log or record it.
