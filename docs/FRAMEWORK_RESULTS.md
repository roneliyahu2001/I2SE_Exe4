# Framework Results

What the finished framework does on the real car, measured from the recordings. This document covers items 9 (races), 10 (demo) and 11 (conclusions) of the
assignment. Tables per video and per simulator track are in [`RESULTS.md`](RESULTS.md).

- [1. Result in short](#1-result-in-short)
- [2. The two races](#2-the-two-races)
- [3. How the laps were measured](#3-how-the-laps-were-measured)
- [4. Analysis](#4-analysis)
- [5. All recorded races](#5-all-recorded-races)
- [6. Simulator races](#6-simulator-races)
- [7. Class demo](#7-class-demo)
- [8. Conclusions](#8-conclusions)

---

## 1. Result in short

| | White board, easy course | Pink mat, difficult course |
| :--- | ---: | ---: |
| **Full laps in the video** | **4 in 50.9 s** | **3 in 55.2 s** |
| Laps per minute | 4.7 | 3.3 |
| Lap times (s) | 12.2, 12.5, 13.1, 13.1 | 18.4, 17.9, 18.9 |
| Motor power | 14-20 % | 13-15 % |
| Steering trim | -5 | -5 |
| Human help during the laps | none | none |
| Car stayed in its lane | yes, all four laps | lap 2 yes; laps 1 and 3 touch the outer line in one corner |

The assignment asks for one full loop in less than a minute without leaving the lane. **Both courses reach it:** every lap on the white board and lap 2 on the pink mat
are inside the lane, and each takes less than 20 seconds.

## 2. The two races

All videos are muted. In the side-by-side videos, the left half was filmed from above and the right half is the overlay recorded by the program during the same race.

### White board (easy course): 4 laps in a minute

[![White board race](assets/preview_white_board.webp)](videos/white_board_race_side_by_side.mp4)

One long loop with a waist in the middle, drawn on a white board. Motor power 14-20 %, steering trim -5.

| File | Content |
| :--- | :--- |
| [`white_board_race_side_by_side.mp4`](videos/white_board_race_side_by_side.mp4) | from above and through the car's camera, synchronised |
| [`white_board_race_topdown.mp4`](videos/white_board_race_topdown.mp4) | from above |
| [`white_board_race_overlay.mp4`](videos/white_board_race_overlay.mp4) | the car's camera with yellow lane centre, wheel and speed |
| [`runs/20261223_191953_web_live_car/`](../runs/20261223_191953_web_live_car/) | the complete recording: `original.mp4`, `overlay.mp4`, `telemetry.csv` (1621 frames, 64.8 s) |

### Pink mat (difficult course): 3 laps in a minute

[![Pink mat race](assets/preview_pink_mat.webp)](videos/pink_mat_race_side_by_side.mp4)

A 70 × 100 cm foam mat with two tight U-turns and a left bend between them. Motor power 13-15 %, steering trim -5.

| File | Content |
| :--- | :--- |
| [`pink_mat_race_side_by_side.mp4`](videos/pink_mat_race_side_by_side.mp4) | from above and through the car's camera, synchronised |
| [`pink_mat_race_topdown.mp4`](videos/pink_mat_race_topdown.mp4) | from above |
| [`runs/20261224_210751_web_live_car/`](../runs/20261224_210751_web_live_car/) | the complete recording: `original.mp4`, `overlay.mp4`, `telemetry.csv` (3288 frames, 131.5 s) |

The car kept going after the video ended. Its steering pattern repeats for **7 laps in a row** in the 131 seconds of this recording.

### After these races: one bug fix

Both races were driven before 28 December. On that day a bug was fixed that showed up in the U-turns of another pink mat, in class ([section 4.4](#44-from-the-first-run-to-this-one),
[details](RESULTS.md#u-turns-on-the-class-mat-one-bug-fix-28-december)). The driving logic is the same, so the analysis below still describes how the car drives.

## 3. How the laps were measured

The car sees only the lane in front of it, so it cannot count laps; its overlay always says `Laps: 0`. They were measured from outside, with
[`src/benchmark/topdown.py`](../src/benchmark/topdown.py): every video frame is straightened to a flat view of the mat, the car is found as the difference to the
empty mat, and a lap ends when the car passes a line across the lane. Three such lines agree within 0.21 s (white) and 0.09 s (pink).

![Path driven on both mats](assets/topdown_paths.jpg)

*Green: path of the car. Left: 4 laps on the white board. Right: 3 laps on the pink mat.*

```bash
python -m src.benchmark.topdown      # repeats the measurement, about 2 minutes
```

The recording that belongs to each video was found by comparing the turns seen from above with the recorded wheel commands (correlation 0.94 white, 0.96 pink).

## 4. Analysis

### 4.1 Wheel and speed

![Wheel and speed over the measured laps](assets/race_wheel_speed.png)

The speed in this chart and in `telemetry.csv` is the driver's own scale (0-100 %). It is spread over the motor power window chosen in the app:
25 % is the slowest corner speed, about 60 % the fastest straight.

- **The laps repeat.** Lap times differ by 0.9 s on the white board and 1.0 s on the pink mat.
- **Corners are driven at full lock.** On the pink mat the wheel stands at a stop in 50 % of the frames (38 % right, 12 % left), on the white board in 22 %.
- **Most of the time is spent in corners.** The car drives at its slowest speed in 63 % of the frames on the pink mat and 50 % on the white board. More power on the straights would
  therefore gain little. A tighter turning circle would gain more.
- **Short drops to 1 %** are moments without a lane, all in full-lock corners and at most 0.2 s long. The wheel is held, and the car is back on the lane straight after.

On the pink mat a lap is about 2.8 m long, driven at 15-16 cm/s.

### 4.2 Seeing and reacting

Whole recordings, measured during the race on the laptop:

| | White board | Pink mat |
| :--- | ---: | ---: |
| Frames with a usable lane | 99.7 % | 98.9 % |
| Vision time, mean / P95 | 4.9 / 9.0 ms | 5.6 / 10.4 ms |
| Camera frame received to command sent, mean / P95 | 6.3 / 10.6 ms | 7.0 / 12.4 ms |
| Skipped camera frames | 0 | 0 |
| Camera rate | 24.5 FPS | 24.8 FPS |

A new picture arrives every 40 ms, so the computer is never the bottleneck. The remaining delay of about 0.25 s comes from the camera, the Wi-Fi and the steering servo. On the pink
mat the mean vision time is a little above our own 5 ms goal.

### 4.3 The weak spot

In laps 1 and 3 on the pink mat the car runs **onto the outer line at the bottom right corner** for 0.5 to 0.75 s (video time 14.3 s and 51.2 s). It stays on the mat, finds the
way back by itself, and nobody touches it. Lap 2 takes the same corner inside the lane.

The reason is mechanical. At full lock the car needs a circle of about 22 cm (estimate), and the U-turn leaves room for about 23 cm. Entering a centimetre too far out is enough to touch the line.

### 4.4 From the first run to this one

| Date | What the car did | What was changed |
| :--- | :--- | :--- |
| 14-21 Dec | left the mat at the first tight corners | one detector that reads both borders and the dashes together; recording moved out of the control loop (vision from 27-41 ms to about 5 ms) |
| 23 Dec | **4 laps on the white board** | full lock through corners, calm steering on straights |
| 23 Dec, late | worse on every course | a corner rule that locked the wheel too early; removed the next day |
| 24 Dec, 18:22 | difficult course: one clean lap, then off at the same U-turn | wheel kept locked while the corner's outer border fills the picture; wider steering limits (40/216) |
| 24 Dec, 21:07 | **difficult course: 3 laps on video, 7 in a row in the recording** | none |
| 28 Dec, class | another pink mat: left the mat in the U-turns | **bug fix:** a black mark beside the lane was taken for a dash and turned the wheel the wrong way; steering a little gentler |
| 28 Dec, 20:01 | same class: 90 s on a pink mat and 60 s on a white board without a stop | none, this is the present version |

## 5. All recorded races

Every run is in [`runs/`](../runs/README.md): **183 recordings**, among them all races of the real car. Each folder has the files the assignment asks for:

| File | Content |
| :--- | :--- |
| `original.mp4` | the camera video |
| `overlay.mp4` | the same frames with lane centre, wheel and speed |
| `telemetry.csv` | `time,frame,wheel,speed`, one row per video frame |

In all 183 recordings the two videos have the same number of frames, and the CSV has one row for each of them.

Races of the real car with at least two laps in a row:

| Recording | Course | Length | Laps in a row | Counted from |
| :--- | :--- | ---: | ---: | :--- |
| `20261223_185843` | white board | 74 s | 4 | wheel pattern |
| **`20261223_191953`** | white board | 65 s | **4** | video from above |
| `20261223_192123` | white board | 40 s | 2 | wheel pattern |
| `20261223_192221` | white board | 30 s | 2 | wheel pattern |
| `20261223_192821` | white board | 64 s | 4 | wheel pattern |
| `20261224_182218` | pink, difficult | 110 s | 3 | wheel pattern |
| `20261224_210629` | pink, difficult | 61 s | 2 | wheel pattern |
| **`20261224_210751`** | pink, difficult | 131 s | **7** (3 on video) | wheel pattern and video from above |
| `20261224_221623` | pink, difficult | 160 s | 5 | wheel pattern |
| `20261224_222307` | pink, difficult | 48 s | 2 | wheel pattern |
| `20261224_222640` | pink, difficult | 99 s | 4 | wheel pattern |
| `20261224_222849` | pink, difficult | 93 s | 3 | wheel pattern |
| `20261228_192341` | pink, class | 60 s | 4 | wheel pattern |
| `20261228_192847` | pink, class | 90 s | 3 | video from above (not in the repository) |
| `20261228_200126` | pink, class | 90 s | 5 | wheel pattern |
| `20261228_201615` | white board, class | 60 s | 4 | wheel pattern |

*Wheel pattern:* every lap has the same order of turns, so the wheel commands repeat. This counts laps, but **it does not show whether the car stayed inside the lane**. For that only
the filmed races are evidence. The four runs of 28 December were driven with the present version.

The runs that failed are included on purpose. They are where the improvements came from.

## 6. Simulator races

Six recorded races of 60 s, driven from the simulated camera image alone, on 24 December (`runs/20261224_2351*_sim_*`):

| Track | Laps | Times off the lane | Mean / worst distance to the centre (cm) | Half lane (cm) |
| :--- | ---: | ---: | ---: | ---: |
| `oval` | 3 | 0 | 1.9 / 7.1 | 14 |
| `s_curve` | 3 | 0 | 2.3 / 5.1 | 14 |
| `hairpin` | 2 | 0 | 3.3 / 13.3 | 14 |
| `pink_course` | 3 | 0 | 3.1 / 7.3 | 14 |
| `pink_loop` | 4 | 0 | 2.6 / 6.3 | 14 |
| `pink_hairpins` | 3 | 0 | 2.9 / 10.1 | 16.5 |

(Mean: root mean square.) At its worst moment the car was only 0.7 cm from the edge of the lane on `hairpin`, the same kind of corner that is hard for the real car.

The six races were repeated with the present version on 28 December, with the same laps, 0 times off the lane and the same distances to the centre.

## 7. Class demo

About five minutes. The setup is in [`DEMO_GUIDE.md`](DEMO_GUIDE.md).

| Minute | Show | Point to make |
| :--- | :--- | :--- |
| 0-1 | The two side-by-side videos | the result first: 4 laps and 3 laps |
| 1-2 | Web app, **Video Replay**: a race from the list, or a video uploaded by someone in class | yellow lane centre, wheel and speed in real time |
| 2-3 | **Simulator**, *Start Autonomous Race* | the same driver, closed loop, with lap counter |
| 3-4 | **Live RC Car**: one recorded race; then E-STOP | nobody steers; it can always be stopped |
| 4-5 | Recordings, **ZIP** | original, overlay and CSV are there at once |

**If the car or the Wi-Fi fails:** Video Replay and Simulator need neither.

## 8. Conclusions

**The framework in one paragraph.** One camera, one laptop, one control loop. The program finds the lane's middle from the borders and the dashes, steers towards it, slows down for corners and
records everything. The same code drives the simulator, analyses videos and drives the car. It is operated from a phone.

**What we learned**

1. **The delay decides, not the computer.** Vision takes 5 ms, but a command shows its effect about 250 ms later. Calm steering and early braking beat fast reactions.
2. **Look at the whole lane.** Following one line fails as soon as it leaves the picture. Two borders and the dashes back each other up.
3. **Simulation is for finding mistakes, the mat is for proof.** One corner rule passed on every recording and in the simulator, and failed on the real mat.
4. **Recording everything paid off.** Each improvement began with a recording of a failure, replayed frame by frame.
5. **The rest is mechanics.** The turning circle limits the difficult course more than the software does.
6. **Fit the steering range to the course.** A wide range makes tight U-turns possible, but every correction gets stronger too: at 0/255 the car weaved. The filmed white board race was driven
   with 64/192, the difficult pink mat with 40/216. For a course with few sharp turns we therefore recommend the narrower range
   ([how to set it](DEMO_GUIDE.md#3-30-second-race-day-calibration--pulse-test-checklist)).

**Limits**

- The outer line is still touched in one corner of the difficult course, and crossed for up to about a second in the U-turns of the class mat.
- The lane is judged from the filmed races. The other recordings have no view from above.
- On a bare floor without a track the detector can see a lane that is not there. Put the car on the mat before Start.
- The laptop should be on mains power. On battery the vision time grows.

**Next steps, if there were more time:** a tighter steering linkage, a lap counter based on a start line, and more filmed races for better statistics.
