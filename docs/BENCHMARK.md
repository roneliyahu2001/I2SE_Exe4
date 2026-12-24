# Auto-Tuning & Benchmark Methodology

Everything here runs the stack that drives the car: `CorridorLaneDetector` + `RacingController` inside `AutonomousPipeline`.
The tools are in [`src/benchmark/`](../src/benchmark/). The latest numbers are in [`RESULTS.md`](RESULTS.md).

| Tool | Question it answers |
| :--- | :--- |
| `python -m src.cli tune` | Is there a better set of gains for the simulator's car? |
| `python -m src.cli benchmark` | How fast and how reliable is the stack on real video and on every simulator track? |
| `python -m src.benchmark.real_car_check` | Does it still drive cleanly with the real car's delay, turning circle and throttle bytes? |
| `python -m src.benchmark.live_stress` | Does the live path keep up with the camera while recording and streaming? |

---

## 1. Tuner (`tuner.py`)

**What is tuned.** Six gains of the driver, in `config/default.yaml`:

| Key | Meaning |
| :--- | :--- |
| `r_kp` | steering per image half-width of error |
| `r_kd` | damping |
| `r_near_weight` | weight of the offset beside the car against the offset ahead |
| `r_max_speed` | speed on straights |
| `r_min_speed` | speed in corners |
| `r_brake_from` | bend ahead at which braking begins |

Vision is not tuned. The physical car's own values (`live_r_*` in `src/config.py`) are not touched either: they come from recordings of
that car, and the simulator's car says nothing about them.

**How.** One change at a time around the current gains, so the cost is fixed and known in advance:

1. *Screening:* every candidate drives 20 s on `oval`, `s_curve` and `hairpin`. Leaving the lane on any track disqualifies it. The rest are
   ranked by laps per minute, then by cross-track error.
2. *Validation:* the best candidate and the current gains both drive full 60 s races on the three tracks. The candidate is recommended only
   if it never leaves the lane, completes at least as many laps, and is faster.

The first six steps try each gain once, so `--max-candidates 7` covers all of them.

```bash
python -m src.cli tune                       # report only
python -m src.cli tune --max-candidates 6    # shorter
python -m src.cli tune --apply               # write a validated improvement to config/default.yaml
```

Output: `runs/tuning/tuning_results.json`, `docs/assets/tuning_results.json`, `docs/assets/tuning_candidates.png`.

---

## 2. Benchmark (`evaluator.py`)

**Real FPV videos:** every MP4 in `data/raw_videos/` and four full runs of the physical car from `runs/`. Recordings are not in git; on a
fresh clone only the videos that are present are used. A video in which hardly any frame has a lane shows no track. It is listed as
such and left out of the averages.

| Metric | Definition |
| :--- | :--- |
| Vision + control FPS | `1000 / mean(vision + control ms)`; required: ≥ 30 |
| Vision ms (mean / P95) | time of `detect()` per frame |
| Usable lane | share of frames with confidence ≥ `r_min_conf` (0.25), below which the driver does not steer |
| Mean wheel change | mean of `abs(wheel[t] - wheel[t-1])`, in % |

**Simulator:** 60 s races on all five tracks, camera image only. The simulator's true position is used for the score, never by the driver.
`oval`, `s_curve` and `hairpin` use the simulator's own car. The two measured pink mats use the emulated real car (section 3).

| Metric | Required |
| :--- | :--- |
| Laps in 60 s | ≥ 1 |
| Times off the lane (`abs(lateral error)` > half a lane) | 0 |
| CTE RMSE and worst CTE | shown against the half lane width |

Output: `runs/benchmark/` (full traces and CSV), charts, contact sheets and summary JSON in `docs/assets/`, and the generated part of
`docs/RESULTS.md`. Several races run at once, so a single run is faster than the FPS in the tables.

---

## 3. Real-car check (`real_car_check.py`)

An emulated car driven by the **real 16-byte packets**: loop delay, steering pull, servo deadband, throttle window with a break-away byte,
and tyre friction at full lock.

```bash
python -m src.benchmark.real_car_check                 # generic car, 3 tracks x 2 mats, delay 0 / 6 / 8 frames
python -m src.benchmark.real_car_check --real-course   # the two measured mats and the measured car
```

A run is clean when the car never leaves the lane, moves more than 1 m and never stands still for more than 1.5 s.

## 4. Live stress (`live_stress.py`)

A real 720p RTSP stream from a local server goes through the live pipeline while it records and two clients watch.

```bash
python -m src.benchmark.live_stress --duration 25
```

Required: vision ≤ 5 ms on average, no skipped camera frame, the same number of frames in all three files. **Measure on mains power with other
programs closed:** Windows slows a laptop on battery, or a hot one, several times over.
