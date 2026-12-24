# Technical Review of Related FPV / Mini-RC Car Simulators

## 1. Objective
To satisfy **Preliminary Requirement 2** ("build or integrate an FPV RC car simulation visually and dynamically faithful to the physical FPV mini car and run the exact same autonomous control loop"), we evaluated four candidate simulation platforms against the engineering constraints of **Ex4: The Amazing Race**:

1. **Visual Fidelity to Mini FPV RC Car** (ultra-low ~5 cm roof camera, ~105° FOV, horizon at ~52%, both dark printed race mats and white marker boards).
2. **Setup Friction / KISS Score** (ability for any student—including non-CS users on macOS Apple Silicon, Windows, or Linux—to install and run in < 5 minutes).
3. **Cross-Platform Compatibility** (macOS arm64, Linux, Windows, headless CI testing).
4. **Custom Track Editing** (fast creation of new ovals, S-curves, hairpins, and track surface styles to test dynamic track robustness).
5. **Real-Time Throughput (FPS)** on standard laptop CPU without a dedicated GPU.
6. **Direct Python Control Loop Integration** (zero-serialization sharing of `FrameSource` / `CarActuator` interfaces with Video Replay and Live Car modes).

---

## 2. Candidate Platforms Reviewed

### Option A: DonkeyCar Unity Simulator (`sdsandbox` / `gym-donkeycar`)
- **Overview:** Unity-based 3D RC car simulator communicating over TCP/JSON + base64 images with Python clients.
- **Strengths:** Mature autonomous RC community; realistic 3D shadows and built-in tracks (Generated Road, Warehouse, Mini Monaco); supports behavioral cloning datasets.
- **Weaknesses:** Requires downloading platform-specific multi-hundred-MB Unity binaries; frequent macOS Gatekeeper/arm64 quarantine issues; custom track geometry/appearance editing requires installing Unity Editor (~10+ GB); network serialization introduces variable latency; tracks look like full-scale outdoor roads rather than indoor printed mats or white marker boards.

### Option B: Duckietown (`gym-duckietown` / `DTS`)
- **Overview:** OpenGL/Pyglet miniature self-driving simulator modeling Duckiebots on tiled foam mats with yellow dashed centerlines and white outer borders.
- **Strengths:** Closest scale concept to tabletop miniature robotics; includes domain randomization and lane-following metrics; lightweight Python API.
- **Weaknesses:** Hardcoded around Pyglet + OpenGL context creation, which is notoriously brittle on modern macOS (Apple Silicon / Python 3.12+) and headless CI servers; rigid square-tile map format (`4x4` tiles) makes free-form curved mats and white-board marker tracks awkward; project maintenance has largely shifted to heavy Docker/ROS2 stacks (`Duckiematrix`), hurting KISS accessibility.

### Option C: CARLA / Microsoft AirSim
- **Overview:** Unreal Engine 4/5 photorealistic full-scale autonomous vehicle simulators.
- **Strengths:** High-end sensor suites (LiDAR, depth, RGB), realistic traffic physics, weather, and lighting.
- **Weaknesses:** Completely disproportionate for a 1:64 mini RC car assignment—requires dedicated NVIDIA GPU, 20–50 GB disk space, Linux/Windows workstation (poor/unsupported on macOS), minutes-long startup, and full-scale highway environments visually unrelated to indoor tabletop tracks.

### Option D: Custom Lightweight Projective 3D FPV Simulator (NumPy + OpenCV)
- **Overview:** A dedicated, self-contained Python 3 simulator using a **vectorized 3D pinhole camera ground-plane projection** (`cv2.remap` / ray-plane intersection onto a high-resolution procedural track texture) combined with a **kinematic bicycle physics model**, configurable actuation delay, horizon background rendering, and domain randomization.
- **Strengths:**
  - **Exact visual match:** Directly renders the exact low-mounted ~5.5 cm roof camera geometry (~105° HFOV, horizon ~52%) and **both** real course track styles observed in Phase 0 (**Dark Printed Mat** with white dashes + colorful curbs/checkered finish AND **White Marker Board** with black dashes + solid black borders).
  - **Zero extra dependencies:** Runs purely on `numpy` + `opencv-python` (already required for perception). Zero Unity/Unreal/OpenGL/Docker failures across macOS Apple Silicon, Linux, and Windows.
  - **Ultra-fast:** Vectorized `cv2.remap` ground projection achieves **80–150+ FPS** on laptop CPU, enabling both real-time web streaming and rapid multi-track automated hyperparameter tuning / `pytest` regression runs in seconds.
  - **Trivial track authoring:** Any closed-loop track (oval, S-curve, hairpin) is defined as a 20-line YAML waypoint file smoothed by periodic cubic splines.
  - **Zero-friction interface parity:** Implements `FrameSource` and `CarActuator` directly in-process—guaranteeing the exact same `LaneDetector`, `Controller`, and `RaceRecorder` run without modification.
- **Weaknesses:** Does not simulate 3D vertical obstacles (walls/chairs are rendered as simplified horizon/backdrop bands rather than full 3D meshes) and uses a kinematic rather than full tire-slip dynamic model (mitigated via actuation lag, steering rate dynamics, and camera pitch/brightness/noise randomization).

---

## 3. Comparative Matrix

| Criterion (Weight) | DonkeyCar Unity Sim | Duckietown (`gym-duckietown`) | CARLA / AirSim | **Custom Projective 3D FPV Sim** |
| :--- | :---: | :---: | :---: | :---: |
| **Visual Fidelity to Mini RC FPV** (25%) | Medium (outdoor scale) | Medium-High (fixed yellow/white tiles) | Low (full-size cars/highways) | **Very High** (matches exact dark mat & white board FPV geometry) |
| **Setup Friction / KISS Score** (20%) | Low-Medium (binary + port setup) | Low (OpenGL/macOS/Py3.12+ breakage) | Very Low (GPU + 30GB+) | **Excellent** (0 extra installs; works in 1 command) |
| **Cross-Platform & Headless CI** (15%) | Medium (macOS Gatekeeper issues) | Poor (OpenGL display context issues) | Poor (no Apple Silicon support) | **Excellent** (macOS/Linux/Windows + headless `pytest`) |
| **Custom Track Editing** (15%) | Hard (Unity Editor required) | Medium (rigid grid tiles) | Hard (Unreal/OpenDRIVE) | **Excellent** (simple YAML waypoint splines + themes) |
| **CPU Real-Time FPS** (10%) | 30–60 FPS (GUI) | 30–60 FPS (with GPU/GL) | < 5 FPS without GPU | **80–150+ FPS** on laptop CPU |
| **Python Control Loop Parity** (15%) | Medium (TCP JSON wrapper) | High (Gym API) | Medium (RPC client) | **Native** (direct `FrameSource`/`CarActuator`) |
| **Overall Fit for Ex4** | 6.5 / 10 | 5.5 / 10 | 3.0 / 10 | **9.5 / 10 (Selected)** |

---

## 4. Architecture Decision

We select **Option D: Custom Lightweight Projective 3D FPV Simulator** under `src/sim/`.

### Justification
1. **True Sim-to-Real Alignment:** During Phase 0 inspection of the real course FPV recordings, we discovered two contrasting track domains (Dark Printed Mat and White Marker Board) with an ultra-low wide-angle camera placing the horizon at ~52% height. Neither DonkeyCar nor Duckietown replicates these dual indoor track styles without major external asset work. Our projective 3D ground-plane renderer reproduces the exact pinhole geometry, perspective foreshortening, dashed centerline proportions, checkered start/finish line, and surface colours of both real tracks.
2. **Guaranteed KISS Experience & Fast Iteration:** Non-CS students can run the simulator immediately via CLI or the smartphone web app with zero binary downloads or OpenGL crashes.
3. **Closed-Loop Auto-Tuning & CI Verification:** Because the simulator executes headlessly at > 80 FPS on CPU, the automated gain tuner and `pytest` 1-minute race regression suite can evaluate dozens of track + lighting perturbations in seconds.

## 5. What was added after the first races

The physical course turned out to be a **pink foam mat** with black lines, so the simulator has a third style (`pink_mat`) and three
tracks measured from bird's-eye videos of the course: `pink_course` (two hairpins), `pink_loop` (four bends and an S) and
`pink_hairpins` (the difficult course, with its real borders).

![Simulated camera on three tracks, with overlay](assets/simulator_tracks.jpg)

The simulator's own car turns tighter and reacts faster than the physical one. `src/benchmark/real_car_check.py` therefore wraps the
simulator in a car that is driven by the **real 16-byte packets** and has the measured turning circle (10.5 cm to the right), camera
position, loop delay (0.23 s), steering pull and throttle-byte window. The benchmark races the two pink mats with that car.

What it still leaves out: tyre slip, the battery's voltage drop, light changes on the mat, and the wider turning circle to the left.
Its numbers compare settings and catch regressions; they do not predict lap times.
