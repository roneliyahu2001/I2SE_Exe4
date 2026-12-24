# Results

State of 24 December 2026. The simulator and video tables are written by `python -m src.cli benchmark`; everything outside the two
markers is written by hand.

## The physical car

Runs on the real course, printed once on a pink and once on a white mat; 25 FPS camera, autonomous from start to end. The best settings that
evening were a speed window of 148-153 (`0x94`-`0x99`) and a steering trim of -5. The defaults since 24 December are 146-148 and steering limits 40/216, for the sharp mat (not driven yet).

| Recording | Mat | Length | Frames with a lane | Mean vision time | Skipped frames |
| :--- | :--- | ---: | ---: | ---: | ---: |
| 184441 | pink | 60.0 s | 100 % | 5.3 ms | 0 |
| 184814 | pink | 60.0 s | 100 % | 5.1 ms | 0 |
| 191953 | white | 64.8 s | 99.7 % | 4.9 ms | 0 |
| 192821 | white | 64.3 s | 98.1 % | 5.3 ms | 0 |

Each has the three files with the same number of frames at 25 FPS. The software does not count laps on the real car.

On 24 December, with the steering limits widened to 48/208 and speed bytes `0x92`-`0x93`, the car drove the **sharp** pink mat (recording 182218, 110 s): one lap
was clean, the others left the mat at the same hairpin (see below).

These four runs were driven with the version of commit `8841794`. The driver described here behaves almost exactly like it (see below), but **has not
been driven on the car itself yet**.

### Sharp turns: what was tried, and what stayed

Three recordings of that evening (192342, 192520, 192650) ended at a tight right corner. A first fix locked the wheel as soon as the traced path ran out to one side
and held it while it did. It looked right on those recordings and **drove worse on every track** (six runs, 213640-214321): full lock while the corner was still
ahead, and no release after it. It is gone. The driver is back to the lock of `8841794`, plus one narrow rule for the moment a sharp apex is reached.

Frames at full lock when each driver gets the same recorded signals:

| Recording | Frames | `8841794` | First fix | Now |
| :--- | ---: | ---: | ---: | ---: |
| 184441 | 1500 | 449 | 592 | 449 |
| 184814 | 1500 | 520 | 718 | 524 |
| 191953 | 1621 | 362 | 515 | 362 |
| 192821 | 1608 | 456 | 631 | 459 |
| 213640 | 322 | 175 | 181 | 175 |
| 213754 | 814 | 238 | 269 | 237 |
| 213933 | 672 | 306 | 328 | 306 |
| 214016 | 3000 | 645 | 1067 | 650 |
| 214223 | 963 | 86 | 333 | 86 |
| 214321 | 2498 | 794 | 1171 | 798 |

All columns use the present detector, which finds the mat more reliably. Over all 13 recordings (15 873 frames) the wheel differs from `8841794` by more than 3 % on
38 frames.

| Place | `8841794` | First fix | Now |
| :--- | :--- | :--- | :--- |
| 214223, frame 181: corner still ahead | 63 % | 100 % | 63 % |
| 214223, frame 610: corner over | 53 % | 100 % | 53 % |
| 214321, frame 509: corner over | 53 % | 100 % until frame 517 | 53 % |
| 192342, frame 293: sharp apex, car on the inside | 68 %, lock at 294 | 100 % from frame 275 | lock at 293 |
| 192650, frame 257: one false line to the left | 24 % | 100 % | 63 % |
| 192310, 192520, 192759: white board in dim light | taken for the dark mat | right mat | right mat |

**Still open.** 192520 locks at frame 241 as before, and in 192342 the wheel still points left (24-48 %) up to frame 289. In 213640 and 213933 the car left a
sharp corner on the **outside**: the lock came too late for the car's delay. (192650, which let go at frame 277, now keeps its lock.)

### Hairpins: the wheel opened half way round (24 December)

Half way round a hairpin the car looks straight at the corner's outer border: one line across the whole picture, no dashes. The detector took the two halves of that line for the two
borders of a lane straight ahead. The wheel opened to 30-60 %, or even pointed the other way, for up to 14 frames. This happened in the hairpins of recording 182218.

- The line is now followed as the corner's outer border.
- The full lock is kept while that border still crosses the picture close ahead (at most 1 s), and a way out seen without dashes must last 0.24 s.
- In the four runs of the first table the wheel is the same, except on 3 frames of 191953.

**The turning circle decides the rest.** Emulated sharp mat (`config/tracks/pink_hairpins.yaml`), 12 runs of 44-48 s per row, delays of 4, 6 and 7 frames:

| Radius at full lock | Speed bytes | Clean runs | Misses |
| ---: | :--- | ---: | :--- |
| 12 cm (measured at 48/208) | 146-148 | 5 of 12 | one hairpin, almost always by 0.1-1.8 cm |
| 11 cm | 146-148 | **12 of 12** | - |
| 10 cm | 146-148 | 11 of 12 | one run |
| 11 cm | 148-151 | 9 of 12 | the last corner, lane lost |
| 12 cm, easy loop | 146-148 and 148-153 | **12 of 12** | - |

(The 12 cm row was driven with a third rule that was removed afterwards. Without it: 4 of 12 in shorter runs, which is no real difference.) Before the change the 12 cm car made
0 of 8 runs clean and left the mat 1.4 times per lap. At 11 cm the old version was clean in all 4 runs tried too: there the wider lock does most of the work.

### Limits of this car

- **Turning circle.** It depends on the steering limits in `config/default.yaml`. By hand at 64/192: about 27 cm across to the right. From above at 48/208: about 24 cm to the
  right, 27-30 cm to the left. The radius still shrank in proportion up to 48/208, so the servo is probably not at its stop yet; 40/216 should give about 22 cm (**estimate, not
  measured**). The sharp mat's tightest hairpin has room for a radius of about 11.5 cm.
- **Delay.** About 0.25 s from camera to wheels. It limits the speed at which a corner can still be answered in time.
- **Bare floor.** On a grey floor with specks and scratches the detector can see a lane that is not there (half of the frames in the one
  laboratory video without a track). Put the car on the mat before Start, and use E-STOP if it leaves the mat.
- **Power.** The vision time doubles or worse when the laptop runs on battery or is throttled by heat.

## Conclusions

1. **Read the whole lane, not one line.** Tracing both borders and the dashes together keeps the car in its own lane when one of them is missing.
   Most early failures were a line drawn beside the lane, not a badly tuned driver.
2. **The delay decides.** With 0.25 s between picture and wheels, reacting faster made the car weave, and
   locking the wheel on the first sight of a corner made it cut across the inner border.
3. **Recordings were the best tool.** A replay shows what the driver would do on a frame, but not where the car would then
   be: the first sharp-turn fix passed on recordings, in the simulator and on the emulated car, and failed on the mat. Only a drive proves a change.
4. **What is left is mechanical.** The turning circle, above all to the left, sets which corners the car can take.

## Live path under load

`python -m src.benchmark.live_stress --duration 25`: 720p RTSP stream, recording, a phone view and the CV view at the same time.

| Run | Vision mean / P95 (ms) | Camera frame to command, mean (ms) | Skipped | Frames in original / overlay / telemetry |
| :--- | ---: | ---: | ---: | ---: |
| 1 | 4.81 / 8.4 | 5.9 | 0 | 629 / 629 / 629 |
| 2 | 4.75 / 8.4 | 5.8 | 0 | 628 / 628 / 628 |
| 3 | 5.28 / 9.4 | 6.5 | 0 | 627 / 627 / 627 |

Measured on mains power after the laptop had cooled down. **The 5 ms goal is met without much margin:** two of the three runs are below it, the mean is
4.95 ms. The previous version measured 4.83 and 4.85 ms in between, so the new corner rules cost no time. Straight after an hour of heavy
load the same laptop needed 6.6-14 ms and skipped frames in some runs, with the older code as well.

These three runs are from 23 Dec, before the last change to the corner rules. Repeated on 24 Dec **on battery** (CPU at 58 % of its clock) the present version
**missed the goal**: 6.33, 6.21, 6.00, 7.05 and 6.21 ms, one skipped frame in the fourth run, files equal in length. `8841794` measured 6.14 and 6.16 ms in between. The new
border flags cost 0.06 ms per frame. Race on mains power.

## Emulated real car

| Check | Clean runs |
| :--- | ---: |
| Measured car on `pink_course` and `pink_loop`, delay 6 and 8 frames, 5 random seeds, 45 s, bytes 148-153 | **20 of 20** |
| `real_car_check --real-course` | **2 of 2** |
| `real_car_check --delays 0 6 8` (generic car, 3 tracks x 2 mats) | **18 of 18** |
| Simulator car, 3 tracks x 3 mats, delay 1 and 7 frames, 40 s | **18 of 18** |

Clean means: never off the lane and never standing still for more than 1.5 s.

## Benchmark

<!-- benchmark:start -->
_Generated by `python -m src.cli benchmark` on 2026-12-24 00:42 (Windows AMD64, Python 3.12.4), 6
processes at once, so a single run is faster than the FPS shown._

| Metric | Result | Required |
| :--- | ---: | ---: |
| Real FPV videos with a track in view | **5** | — |
| Slowest vision + control rate on them | **70 FPS** | ≥ 30 FPS |
| Mean share of frames with a usable lane | **99.5%** | — |
| Simulator tracks | **5** | — |
| Fewest laps in 60 s | **2** | ≥ 1 |
| Times off the lane, all tracks | **0** | 0 |

### Real FPV videos

| Video | Mat | Frames | Vision + control FPS | Vision ms (mean / P95) | Usable lane | Mean confidence | Mean wheel change per frame (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `8` | light | 1455 | 70 | 13.4 / 21.2 | 99.9% | 0.98 | 2.74 |
| `20261223_184441` | pink | 1500 | 76 | 12.3 / 17.4 | 100.0% | 1.00 | 1.68 |
| `20261223_184814` | pink | 1500 | 75 | 12.5 / 18.4 | 100.0% | 0.99 | 1.67 |
| `20261223_191953` | light | 1621 | 80 | 11.7 / 16.4 | 99.6% | 0.99 | 2.65 |
| `20261223_192821` | light | 1608 | 80 | 11.6 / 16.6 | 98.0% | 0.97 | 2.77 |

`20260629103348` shows a bare floor without a track. The detector falsely reported a lane on 50.2% of its 1505 frames (see the limits above). It is left out of the averages.

Overlay frames (yellow = detected centreline, cyan = lane borders, orange = the point the driver aims at):

![Overlay frames of 8](assets/contact_sheet_fpv_video.jpg)

![Overlay frames of 20261223_192821](assets/contact_sheet_real_car.jpg)

![Throughput](assets/bench_video_fps.png)

![Detection quality](assets/bench_video_quality.png)

![Wheel and speed](assets/bench_video_wheel_traces.png)

### Closed-loop simulator races, camera only

| Track | Mat | Car | Laps | Off the lane | Distance / lap (m) | CTE RMSE (cm) | Worst CTE / half lane (cm) | Vision + control FPS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `oval` | dark_mat | simulator car | **3** | **0** | 30.5 / 8.2 | 1.6 | 3.7 / 14 | 103 |
| `s_curve` | white_board | simulator car | **3** | **0** | 28.8 / 9.0 | 2.2 | 4.7 / 14 | 95 |
| `hairpin` | dark_mat | simulator car | **2** | **0** | 27.8 / 11.6 | 2.7 | 6.9 / 14 | 103 |
| `pink_course` | pink_mat | measured real car | **2** | **0** | 15.1 / 7.3 | 4.7 | 11.8 / 14 | 92 |
| `pink_loop` | pink_mat | measured real car | **4** | **0** | 24.7 / 5.6 | 3.2 | 8.6 / 14 | 94 |

![Simulator races](assets/bench_sim_traces.png)

### Tuner

6 candidates x 3 tracks x 20 s, then the best one against the current gains in full 60 s races (473 s in total). Only the simulator car's gains are tuned, never `live_r_*`.

| Candidate | Status | Laps/min (projected) | CTE RMSE (cm) |
| :--- | ---: | ---: | ---: |
| **r_max_speed +10** | clean | 3.52 | 2.04 |
| r_min_speed +5 | clean | 3.16 | 2.14 |
| r_kp x1.2 | clean | 3.11 | 1.75 |
| r_near_weight -0.1 | clean | 3.07 | 2.17 |
| baseline | clean | 3.07 | 2.17 |
| r_kd x1.5 | clean | 2.78 | 1.98 |

| Full race | Track | Laps | Off the lane | Distance (m) | CTE RMSE (cm) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| r_max_speed +10 | oval | 4 | 0 | 35.22 | 1.63 |
| r_max_speed +10 | s_curve | 3 | 0 | 32.75 | 2.12 |
| r_max_speed +10 | hairpin | 2 | 0 | 30.90 | 2.95 |
| baseline | oval | 3 | 0 | 30.52 | 1.57 |
| baseline | s_curve | 3 | 0 | 28.75 | 2.19 |
| baseline | hairpin | 2 | 0 | 27.77 | 2.70 |

Recommendation: `r_max_speed +10` {'r_max_speed': 70.0}; written to the config: no.

![Tuner screening](assets/tuning_candidates.png)
<!-- benchmark:end -->
