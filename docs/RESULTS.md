# Results

Tables and details. The two races on video, their analysis and the conclusions are in [`FRAMEWORK_RESULTS.md`](FRAMEWORK_RESULTS.md).

State of 28 December 2026. The simulator and video tables are written by `python -m src.cli benchmark`; everything outside the two
markers is written by hand.

## The physical car

**White board: 4 laps in 50.9 s. Difficult pink mat: 3 laps in 55.2 s.** Both measured in videos from above. 25 FPS camera, autonomous from start to end.

| | White board (easy) | Pink mat (difficult) |
| :--- | :--- | :--- |
| Recording | 191953, 23 December | 210751, 24 December |
| Motor power | 14-20 % (bytes 146-153) | 13-15 % (bytes 145-147) |
| Steering trim | -5 | -5 |
| Steering limits | 64/192 | 40/216 |

| Recording | Mat | Length | Frames with a lane | Mean vision time | Skipped frames |
| :--- | :--- | ---: | ---: | ---: | ---: |
| 184441 | pink | 60.0 s | 100 % | 5.3 ms | 0 |
| 184814 | pink | 60.0 s | 100 % | 5.1 ms | 0 |
| 191953 | white | 64.8 s | 99.7 % | 4.9 ms | 0 |
| 192821 | white | 64.3 s | 98.1 % | 5.3 ms | 0 |
| 210751 | pink, difficult | 131.5 s | 98.9 % | 5.6 ms | 0 |

Each has the three files with the same number of frames at 25 FPS. The software does not count laps on the real car; they are
measured [from above](BENCHMARK.md#4-the-real-car-laps-from-above-topdownpy).

Earlier on 24 December (18:22), with the steering limits widened to 48/208 and speed bytes `0x92`-`0x93`, the car drove the **sharp** pink mat (recording 182218, 110 s): one lap
was clean, the others left the mat at the same hairpin. After the change described below the car drove 7 laps in a row (recording 210751).

The four runs of 23 December were driven with the version of commit `8841794`, recording 210751 with that of 24 December (`ace069b`). On 28 December one bug was
fixed; see [below](#u-turns-on-the-class-mat-one-bug-fix-28-december). On easy corners both behave almost
exactly alike (see below).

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

"Now" is the version of 24 December, and all columns use its detector, which finds the mat more reliably. Over all 13 recordings (15 873 frames) the wheel differs from `8841794` by more than 3 % on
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

### U-turns on the class mat: one bug fix (28 December)

On 27 and 28 December the car drove another pink mat, in class, and kept leaving it in the U-turns. The recordings showed a bug: **a small black mark beside the right U-turn passed for a dash
of the centre line.** The detector then took the lane's outer border for the inner one, the lane jumped to the other side, and the wheel turned left in the middle of a right turn.

**The fix:** in a bend the outer border can no longer become the inner one from one frame to the next, unless two dashes confirm it. Three small adjustments came with it: a gentler gain
(58 instead of 75) so that the car does not weave, a corner cue waits while the inner border still runs beside the car, and a doubtful sighting neither ends a corner nor starts the opposite one.
The driving logic, the steering limits (40/216), the speeds and the trim are the same.

| Recording | Frames steered the wrong way in a U-turn, before | After |
| :--- | ---: | ---: |
| 20261228_141833 | 7 | **0** |
| 20261228_141958 | 5 | **0** |
| 20261228_175434 | 6 | **0** |
| 20261224_210751 (filmed race) | 9 | 10 |

(Both versions replayed on the same pictures.)

**On the car, 28 December, with the fix:**

| Recording | Course | Length | Result |
| :--- | :--- | ---: | :--- |
| 192341 | pink mat | 60 s | 4 laps, no stop |
| 192505 | white board | 71 s | 47 s without a stop |
| 192623 | white board | 89 s | **left the board four times** |
| 192800 | pink mat | 25 s | no stop |
| 192847 | pink mat | 90 s | left the mat once after 13 s, then 74 s without a stop |
| 200126 | pink mat | 90 s | 5 laps, no stop; 130 camera frames skipped, most of them within one second |
| 201615 | white board | 60 s | 4 laps, no stop |

Run 192847 was filmed from above: three laps in 18.5, 18.2 and 18.5 s. In each lap the middle of the car crosses the outer line once in a U-turn, by at most 1.8 cm and for at most 1.1 s, and it comes
back by itself. Laps of the other runs are counted from the wheel pattern, which does not show whether the car stayed inside the lane.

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
5. **The steering range belongs to the course.** Few sharp turns: a narrower one such as 64/192 (4 clean laps on the white board). Tight U-turns: 40/216. Wider is not better: at 0/255 the car weaved.
   The two ranges were not compared on the same course with the present version.

## Live path under load

`python -m src.benchmark.live_stress --duration 25`: replayed 720p camera, recording, a phone view and the CV view at the same time.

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

Final version on mains power, 25 December, two runs: **5.04 and 5.19 ms** on average (P95 8.4 and 8.7), 0 skipped frames, three files of equal length. That is just above our own goal of 5 ms;
a camera frame arrives every 40 ms.

With the bug fix, 28 December, other programs open: **5.4-6.3 ms**, 0 skipped frames, files equal in length. The version before it, run in turn with it, needed the same (5.82 and 5.83 ms against 5.78 and
5.94 ms), so the fix costs no time. The goal of 5 ms was not met in these runs.

## Emulated real car

| Check | Clean runs |
| :--- | ---: |
| Measured car on `pink_course` and `pink_loop`, delay 6 and 8 frames, 5 random seeds, 45 s, bytes 148-153 | **20 of 20** |
| `real_car_check --real-course` | **4 of 4** |
| `real_car_check --delays 0 6 8` (generic car, 3 tracks x 2 mats) | **17 of 18** |
| Simulator car, 3 tracks x 3 mats, delay 1 and 7 frames, 40 s | **18 of 18** |

Clean means: never off the lane and never standing still for more than 1.5 s. The two `real_car_check` rows were repeated with the present version (28 December) and the steering limits 40/216,
as was the last row; the first row is from 24 December.

**The one miss** is the `hairpin` track on the dark mat without any delay, which no real car has. The corner is tight enough for chance to matter, so it was driven again with four random starts each:
without delay 3 of 4 runs were clean (2 of 4 with the old limits 64/192), with a delay of 6 frames 4 of 4, with 8 frames 3 of 4.

## Benchmark

<!-- benchmark:start -->
_Generated by `python -m src.cli benchmark` on 2026-12-28 19:04 (Windows AMD64, Python 3.12.4), 6
processes at once, so a single run is faster than the FPS shown._

| Metric | Result | Required |
| :--- | ---: | ---: |
| Real FPV videos with a track in view | **6** | — |
| Slowest vision + control rate on them | **72 FPS** | ≥ 30 FPS |
| Mean share of frames with a usable lane | **99.4%** | — |
| Simulator tracks | **5** | — |
| Fewest laps in 60 s | **2** | ≥ 1 |
| Times off the lane, all tracks | **0** | 0 |

### Real FPV videos

| Video | Mat | Frames | Vision + control FPS | Vision ms (mean / P95) | Usable lane | Mean confidence | Mean wheel change per frame (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `8` | light | 1455 | 72 | 13.0 / 19.6 | 99.9% | 0.98 | 2.47 |
| `20261223_184441` | pink | 1500 | 79 | 11.8 / 17.2 | 100.0% | 1.00 | 1.55 |
| `20261223_184814` | pink | 1500 | 82 | 11.4 / 16.6 | 100.0% | 0.99 | 1.42 |
| `20261223_191953` | light | 1621 | 86 | 10.9 / 15.5 | 99.6% | 0.99 | 2.45 |
| `20261223_192821` | light | 1608 | 86 | 10.9 / 15.9 | 98.0% | 0.97 | 2.72 |
| `20261224_210751` | pink | 3288 | 153 | 6.1 / 10.7 | 98.8% | 0.97 | 2.22 |

`20260629103348` shows a bare floor without a track. The detector falsely reported a lane on 50.0% of its 1505 frames (see the limits above). It is left out of the averages.

Overlay frames (yellow = detected centreline, cyan = lane borders, orange = the point the driver aims at):

![Overlay frames of 8](assets/contact_sheet_fpv_video.jpg)

![Overlay frames of 20261223_191953](assets/contact_sheet_real_car.jpg)

![Overlay frames of 20261224_210751](assets/contact_sheet_pink_mat.jpg)

![Throughput](assets/bench_video_fps.png)

![Detection quality](assets/bench_video_quality.png)

![Wheel and speed](assets/bench_video_wheel_traces.png)

### Closed-loop simulator races, camera only

| Track | Mat | Car | Laps | Off the lane | Distance / lap (m) | CTE RMSE (cm) | Worst CTE / half lane (cm) | Vision + control FPS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `oval` | dark_mat | simulator car | **3** | **0** | 30.5 / 8.2 | 1.6 | 3.7 / 14 | 109 |
| `s_curve` | white_board | simulator car | **3** | **0** | 28.8 / 9.0 | 2.2 | 4.7 / 14 | 99 |
| `hairpin` | dark_mat | simulator car | **2** | **0** | 27.8 / 11.6 | 2.7 | 6.9 / 14 | 109 |
| `pink_course` | pink_mat | measured real car | **2** | **0** | 15.1 / 7.3 | 4.8 | 12.5 / 14 | 98 |
| `pink_loop` | pink_mat | measured real car | **4** | **0** | 24.4 / 5.6 | 3.3 | 8.8 / 14 | 99 |

![Simulator races](assets/bench_sim_traces.png)

### Tuner

12 candidates x 3 tracks x 20 s, then the best one against the current gains in full 60 s races (468 s in total). Only the simulator car's gains are tuned, never `live_r_*`.

| Candidate | Status | Laps/min (projected) | CTE RMSE (cm) |
| :--- | ---: | ---: | ---: |
| **r_max_speed +10** | clean | 3.52 | 2.04 |
| r_min_speed +5 | clean | 3.16 | 2.14 |
| r_kp x1.2 | clean | 3.11 | 1.75 |
| r_near_weight -0.1 | clean | 3.07 | 2.17 |
| baseline | clean | 3.07 | 2.17 |
| r_brake_from +0.1 | clean | 3.07 | 2.38 |
| r_kd x0.5 | clean | 3.06 | 2.19 |
| r_near_weight +0.1 | clean | 3.03 | 2.22 |
| r_brake_from -0.1 | clean | 3.03 | 2.07 |
| r_kp x0.8 | clean | 2.99 | 2.90 |
| r_kd x1.5 | clean | 2.78 | 1.98 |
| r_max_speed -10 | clean | 2.61 | 2.01 |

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
