# Training & Benchmark

How the driver was trained, and how its quality is measured, in the simulation and on the real car.

**There is no neural network.** The driver has a few parameters with a clear meaning (how strongly to steer, how early to brake). "Training" means finding good values and rules for
them from data. That needs no labelled pictures, runs on any laptop, and every decision of the car can be explained.

| | In the simulation | On real videos and the real car |
| :--- | :--- | :--- |
| **Data** | races on generated tracks | recordings of the car (`runs/`) |
| **Training mechanism** | automatic tuner: change one parameter, race, keep what is better (section 1) | record, replay, correct, check on the emulated car, drive again (section 2) |
| **What is learned** | the gains `r_*` in `config/default.yaml` | the real car's values `live_*`: camera geometry, delay, corner rules |
| **Benchmark** | laps in 60 s, times off the lane, distance to the centre | lap times from above; on videos: frames with a lane, FPS, calmness of the wheel |
| **Pass** | at least 1 lap, 0 times off the lane, on every track | at least 1 lap in 60 s; at least 30 FPS |

Everything here runs the stack that drives the car: `CorridorLaneDetector` + `RacingController` inside `AutonomousPipeline`.
The tools are in [`src/benchmark/`](../src/benchmark/). The latest numbers are in [`RESULTS.md`](RESULTS.md).

| Tool | Question it answers |
| :--- | :--- |
| `python -m src.cli tune` | Is there a better set of gains for the simulator's car? |
| `python -m src.cli benchmark` | How fast and how reliable is the stack on real video and on every simulator track? |
| `python -m src.benchmark.real_car_check` | Does it still drive cleanly with the real car's delay, turning circle and throttle bytes? |
| `python -m src.benchmark.topdown` | How many laps does the real car drive, and how fast? |
| `python -m src.benchmark.live_stress` | Does the live path keep up with the camera while recording and streaming? |

---

## 1. Training in the simulation: the tuner (`tuner.py`)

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

**Why its last recommendation was not adopted.** The tuner suggests a higher speed on straights (`r_max_speed` 70 instead of 60). The real car uses the same value, and with
more speed and the real delay some hairpins fail. The driver that completed the filmed races was therefore left as it is.

Output: `runs/tuning/tuning_results.json`, `docs/assets/tuning_results.json`, `docs/assets/tuning_candidates.png`.

---

## 2. Training on real recordings

The simulator's car cannot teach the real car's camera, delay and turning circle. Those came from its own recordings, in this loop:

```mermaid
flowchart LR
    A["1. Drive and record\nvideo + wheel + speed"] --> B["2. Find the frame\nwhere it went wrong"]
    B --> C["3. Correct\none rule or value"]
    C --> D["4. Replay\nall earlier recordings"]
    D --> E["5. Emulated real car\ndelay, turning circle, packets"]
    E --> F["6. Drive on the mat"]
    F --> A
    D -- "something got worse" --> C
    E -- "leaves the lane" --> C
```

- **Step 4 protects what already works.** The new version gets the same pictures as before, and its wheel is compared frame by frame. Good corners must stay the same. The important ones
  are stored as tests (`tests/data/corner_signals.csv`).
- **Step 5 closes the loop.** A replay cannot show where the car would have gone; the emulated car can.
- **Step 6 decides.** Only a drive on the mat proves a change.

| Round | Data | Learned from it |
| :--- | :--- | :--- |
| 21-22 Dec | runs that left the mat at tight corners | camera geometry; read both borders and the dashes together; brake before the corner |
| 23 Dec | white board and pink mat | full lock through corners, at least 0.48 s; steering trim -5 |
| 23 Dec, late | six runs with a new corner rule | locking at the first sight of a corner is too early: rule removed |
| 24 Dec | the difficult pink mat | keep the lock while only the outer border is in view; wider steering limits (40/216) |
| 27-28 Dec | another pink mat, in class | a black mark beside a U-turn was taken for a dash: bug fixed; gentler gain (58 instead of 75) against weaving |

Values set by hand on race day: the motor power window (white board 14-20 %, pink mat 13-15 %) and the steering trim (-5 on both).

---

## 3. Benchmark (`evaluator.py`)

**Real FPV videos:** every MP4 in `data/raw_videos/` and five full runs of the physical car from `runs/`. The videos in
`data/raw_videos/` are not in git; on a fresh clone only the videos that are present are used. A video in which hardly any frame has a lane shows no track. It is listed as
such and left out of the averages.

| Metric | Definition |
| :--- | :--- |
| Vision + control FPS | `1000 / mean(vision + control ms)`; required: ≥ 30 |
| Vision ms (mean / P95) | time of `detect()` per frame |
| Usable lane | share of frames with confidence ≥ `r_min_conf` (0.25), below which the driver does not steer |
| Mean wheel change | mean of `abs(wheel[t] - wheel[t-1])`, in % |

**Simulator:** 60 s races on five tracks, camera image only. The simulator's true position is used for the score, never by the driver.
`oval`, `s_curve` and `hairpin` use the simulator's own car. The two measured pink mats use the emulated real car (section 4).

| Metric | Required |
| :--- | :--- |
| Laps in 60 s | ≥ 1 |
| Times off the lane (`abs(lateral error)` > half a lane) | 0 |
| CTE RMSE and worst CTE | shown against the half lane width |

Output: `runs/benchmark/` (full traces and CSV), charts, contact sheets and summary JSON in `docs/assets/`, and the generated part of
`docs/RESULTS.md`. Several races run at once, so a single run is faster than the FPS in the tables.

---

## 4. The real car: laps from above (`topdown.py`)

The car cannot count its own laps, and a program should not be its own judge. So the races were filmed from above, and the laps are measured in that video.

1. The mat's four corners give a flat view of it. The median of 60 such views is the empty mat.
2. Every frame is aligned to the empty mat by its printed lines, because the phone moves.
3. The car is the largest difference to the empty mat.
4. A lap ends when it drives through a gate across the lane. Three gates are used, and their lap times must agree.

| Race | Laps | Lap times (s) | Largest difference between gates | Frames with the car found |
| :--- | ---: | :--- | ---: | ---: |
| White board | 4 | 12.2, 12.5, 13.1, 13.1 | 0.21 s | 96.3 % |
| Pink mat | 3 | 18.4, 17.9, 18.9 | 0.09 s | 100 % |

```bash
python -m src.benchmark.topdown                                  # the two races in docs/videos
python -m src.benchmark.topdown --video my_video.mp4 --mat pink  # another video from above
```

Output: `docs/assets/topdown_laps.json` and `docs/assets/topdown_paths.jpg`. Whether a wheel touches a line has to be judged by eye.

---

## 5. Real-car check (`real_car_check.py`)

An emulated car driven by the **real 16-byte packets**: loop delay, steering pull, servo deadband, throttle window with a break-away byte,
and tyre friction at full lock.

```bash
python -m src.benchmark.real_car_check                 # generic car, 3 tracks x 2 mats, delay 0 / 6 / 8 frames
python -m src.benchmark.real_car_check --real-course   # the two measured mats and the measured car
```

A run is clean when the car never leaves the lane, moves more than 1 m and never stands still for more than 1.5 s.

## 6. Live stress (`live_stress.py`)

A recorded run, scaled to the camera's 1280×720 and replayed at the camera's speed, goes through the live pipeline while it records and a browser watches.

```bash
python -m src.benchmark.live_stress --duration 25
```

Required: vision ≤ 5 ms on average, no skipped camera frame, the same number of frames in all three files. **Measure on mains power with other
programs closed:** Windows slows a laptop on battery, or a hot one, several times over.
