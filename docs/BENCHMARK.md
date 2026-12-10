# Auto-Tuning & Benchmark Methodology

This document describes the bounded controller optimization procedure (`python3 -m src.cli tune`) and the full multi-domain evaluation suite (`python3 -m src.cli benchmark`) implemented in [`src/benchmark/`](../src/benchmark/).

---

## 1. Bounded Two-Stage Controller Auto-Tuner (`src/benchmark/tuner.py`)

### Design Principles
1. **Strict Vision-Only Closed Loop:** Every rollout renders synthetic low-angle FPV RGB frames (`640×360` with camera pitch/roll jitter, brightness jitter, sensor noise, and 1-frame Wi-Fi/servo actuation lag) and feeds **only** raw pixels into `PolarityAdaptiveLaneDetector` and `AutonomousController`. Ground-truth pose `(x, y, yaw, CTE)` is used strictly post-step for scoring.
2. **Locked Perception, Tuned Control:** The BEV + barrier-bounded sliding-window + Huber-Kalman perception pipeline (`src/vision/lane_detector.py`) is locked to preserve verified real-video behavior across dark printed mats and white marker boards. Optimization targets the six continuous controller gains in `ControlConfig`:
   - `kp_lateral` — lateral offset gain (`wheel %` per normalized BEV lateral error)
   - `kp_heading` — Pure-Pursuit lookahead bearing gain (`wheel %` per radian)
   - `kd_lateral` — lateral derivative damping (suppresses hairpin overshoot)
   - `speed_max_straight` — straightaway forward speed ceiling (`0..100%`)
   - `curvature_slowdown_gain` — proactive braking proportional to BEV quadratic curvature
   - `speed_min_cruise` — minimum cornering speed on tight 180° hairpins (`0..100%`)
3. **Bounded Compute Budget:** Instead of an unconstrained grid sweep ($k^6$ combinations), the tuner evaluates a deterministic **12-candidate one-at-a-time coordinate neighborhood** around the baseline configuration in parallel worker processes (~1–2 minutes on a laptop).

### Objective & Hard Constraints
We maximize average lap throughput across diverse geometries and visual polarities subject to a **zero-violation hard safety constraint**:

$$\max_{\theta} \; \frac{1}{|T|} \sum_{t \in T} \text{LapsPerMin}(\theta, t) \quad \text{subject to} \quad \sum_{t \in T} \text{Violations}(\theta, t) = 0$$

where $T = \{\texttt{oval (dark\_mat)},\; \texttt{s\_curve (white\_board)},\; \texttt{hairpin (dark\_mat)}\}$, and ties are broken by lower mean cross-track error (`CTE RMSE`).

### Two-Stage Pipeline
1. **Stage 1 — Fast Multi-Track Screening (`--short-sec 20`):**
   - Evaluates all 12 candidates across all 3 tracks (`36` short rollouts, deterministic `seed=42`).
   - Any candidate with `lane_violations > 0` on **any** track is immediately marked `DQ` (disqualified).
   - Surviving candidates are ranked by projected `laps/min` (`60 * total_distance_m / (track_length_m * duration_sec)`).
2. **Stage 2 — Full 60-Second Race Validation (`--full-sec 60`):**
   - Evaluates the top-1 Stage-1 candidate head-to-head against `baseline` on full 60-second races across all 3 tracks.
   - A candidate is recommended (and written to `config/default.yaml` only when `--apply` is passed) **iff** it achieves `0` violations across all 3 full races, completes at least as many total integer laps as `baseline`, and achieves higher mean `laps/min`.

### Running the Auto-Tuner
```bash
# Dry-run bounded auto-tuner (saves JSON + docs/assets/tuning_candidates.png)
python3 -m src.cli tune

# Apply validated improvement directly to config/default.yaml
python3 -m src.cli tune --apply
```

---

## 2. Full Multi-Domain Benchmark (`src/benchmark/evaluator.py`)

Running `python3 -m src.cli benchmark` executes a single reproducible pass across **all 8 real classroom FPV videos** (`data/raw_videos/`) and **all 3 closed-loop simulator tracks** (`config/tracks/*.yaml`).

### Real FPV Video Metrics (8 Videos: Dark Printed Mats & White Marker Boards)
| Metric | Definition | Target / Purpose |
| :--- | :--- | :--- |
| **Detected Polarity** | Dominant auto-detected surface mode (`dark_road` vs. `light_road`) | Matches physical track surface without manual toggle |
| **Core FPS** | `1000 / mean(core_vision_plus_control_ms)` | **≥ 30 FPS** real-time requirement |
| **Vision Latency (Mean / P95)** | Per-frame `LaneDetector.detect()` runtime in milliseconds | Bounding worst-case 95th-percentile frame latency |
| **Valid Detection %** | Percentage of frames with `confidence >= min_confidence_to_drive (0.22)` | Continuous tracking across turns, glare, and clutter |
| **Mean Confidence** | Average detection confidence $\in [0, 1]$ | Signal quality indicator |
| **`\|Δwheel\|` (Mean / Max)** | Frame-to-frame absolute steering change `\|wheel[t] - wheel[t-1]\|` (%) | Smoothness metric (low micro-jitter, bounded slew) |
| **Mean Speed (%)** | Average forward speed command $\in [0, 100]$ | Confirms forward-only adaptive cornering speed |

### Closed-Loop Simulator Metrics (3 Tracks × 60 s Vision-Only Races)
| Metric | Definition | Hard Pass Gate |
| :--- | :--- | :--- |
| **Laps Completed** | Full closed-circuit laps completed within 60.0 s | **≥ 1 lap** on every track |
| **Lane Violations** | Distinct excursions where `\|lateral_error_m\| > lane_half_width_m` | **0 violations** |
| **Lane Stay %** | `100 * (1 - out_of_lane_frames / total_frames)` | **100.0%** |
| **CTE RMSE (cm)** | $\sqrt{\frac{1}{N}\sum_{k=1}^N e_{\text{lat}, k}^2}$ in centimeters | Tight centerline tracking accuracy |
| **Max `\|CTE\|` / Half-Width** | Peak lateral excursion vs. physical lane half-width (`14–16 cm`) | Safety margin to track borders |

### Generated Artifacts
- `runs/benchmark/benchmark_summary.json`, `video_results.csv`, `sim_results.csv` — full numerical results and telemetry traces.
- `docs/assets/benchmark_summary.json` — lightweight tracked summary (without raw per-frame arrays).
- `docs/assets/bench_video_fps.png`, `bench_video_quality.png`, `bench_video_wheel_traces.png`, `bench_sim_traces.png` — publication-ready charts.
- `docs/assets/contact_sheet_dark_mat.png` & `docs/assets/contact_sheet_white_board.png` — 12-frame visual verification sheets.
- [`docs/RESULTS.md`](RESULTS.md) — auto-populated final quantitative report.
