# Control Loop Framework

How a picture becomes a wheel and a speed command, first in the simulation and then, with the same code, in the real car.

- [1. The loop](#1-the-loop)
- [2. What is measured in the picture](#2-what-is-measured-in-the-picture)
- [3. Steering](#3-steering)
- [4. Speed](#4-speed)
- [5. States](#5-states)
- [6. Closing the loop in the simulation](#6-closing-the-loop-in-the-simulation)
- [7. From the simulation to the real car](#7-from-the-simulation-to-the-real-car)
- [8. Try it](#8-try-it)

---

## 1. The loop

The assignment asks for a control loop that drives the car **in the simulation, from its video**. The loop only ever gets the video frame.
Position, track shape and distance to the lane are known to the simulator but never passed on: they are used for the score alone.

```mermaid
flowchart LR
    CAM["Frame\n(simulator or real camera)"] --> DET["Detector\nCorridorLaneDetector"]
    DET -- "offset, look-ahead,\ncorner cue, confidence" --> CTL["Driver\nRacingController"]
    CTL -- "wheel 0-100 %\nspeed 0-100 %" --> ACT["Actuator\n(simulated car or UDP packets)"]
    ACT --> CAR["Car moves"]
    CAR --> CAM
    DET -. copy .-> REC["Overlay + recorder\n(separate thread)"]
    CTL -. copy .-> REC
```

One pass, in this order (`src/pipeline.py`):

| Step | Code | Simulator | Real car |
| ---: | :--- | :--- | :--- |
| 1 | `source.read()` | rendered frame, 30 FPS | newest camera frame, 25 FPS; older ones are thrown away |
| 2 | `detector.detect(frame)` | yellow centreline and four signals | the same, with the real camera's geometry |
| 3 | `controller.compute(detection, dt)` | wheel and speed | the same, with the real car's gains |
| 4 | `actuator.send(command)` | moves the simulated car | 16-byte UDP packet |
| 5 | `post.submit(...)` | overlay, `original.mp4`, `overlay.mp4`, `telemetry.csv` | the same |

Step 5 runs in its own thread **after** the command is sent, so drawing and recording never delay the car.

Every arrow is an interface in `src/interfaces.py` (`FrameSource`, `LaneDetector`, `Controller`, `CarActuator`). Replacing the simulator by a
video file or by the car changes steps 1 and 4 only.

## 2. What is measured in the picture

All distances are in **half picture widths**, positive to the right. `0` is the middle of the picture, where the car is heading.

| Signal | Meaning | Used for |
| :--- | :--- | :--- |
| `lateral_offset` | lane centre **beside** the car | staying in the middle |
| `lookahead` | lane centre a fixed distance **ahead** | steering early enough |
| `turn` | early corner cue, -1 (left) to +1 (right) | braking, then turning in |
| `path_end_x` | where the traced lane leaves the picture | sharp corners |
| `confidence` | 0 to 1; below 0.25 there is no lane | permission to drive |

The detector works on a band below the horizon, 320 px wide. It keeps thin lines, sorts them into dashes and solid borders, and follows the left border,
the dashes and the right border together from the bumper upwards. When the dashes are hidden, the borders alone still give the centre.

## 3. Steering

The error mixes "where am I" and "where does the lane go":

$$e = w\cdot\text{offset} + (1-w)\cdot\text{lookahead}, \qquad w = 0.5$$

$$\text{steer} = \underbrace{k_p\,e\,(1+0.7\,|e|)}_{\text{stronger far from the middle}} + \underbrace{k_i\!\int\! e\,dt}_{\text{only on straights}} + \underbrace{k_d\,\dot e}_{\text{limited to }\pm 30}$$

$$\text{wheel} = 50 + \tfrac12\,\text{steer}, \qquad \text{steer}\in[-100, 100]$$

So 50 % is straight, below 50 % is left and 55 % is slightly right, as in the assignment's example.

**Why the extra parts:**

- **Progressive P:** gentle near the middle (no weaving), strong near a border.
- **Integral only on straights:** it removes the car's constant pull to one side, but would build up in a bend and push the car out of it.
- **Limited D:** calms the car. Without the limit, one shaky frame would shake the wheel.
- **Slew limit:** 600 % per second normally, 2000 % per second in a corner. A single wrong frame cannot throw the wheel over.
- **Corner lock:** when the lane ahead reaches a corner, the wheel goes to full lock and stays there until the lane ahead is straight again. A small car with a
  wide turning circle has no better line through a hairpin. Following the error alone would open the wheel half way round.
  A doubtful sighting does not end the lock, and a corner cue waits while the inner border still runs beside the car.

## 4. Speed

$$\text{speed} = v_{max} - (v_{max}-v_{min})\cdot\max(\text{steering},\ \text{error},\ \text{bend ahead})$$

Each of the three is between 0 and 1. The car brakes at once and speeds up gradually. It never reverses: a command below 0 is impossible, and the packet builder
refuses a throttle byte below `0x80` once more.

On the real car these speeds are spread over the **speed window** chosen in the app: the slowest corner speed gets its lower end, the fastest straight its upper end.

## 5. States

```mermaid
stateDiagram-v2
    [*] --> WAIT
    WAIT --> CONFIRM: lane seen
    CONFIRM --> TRACK: 3 good frames in a row
    CONFIRM --> WAIT: lane gone
    TRACK --> COMMIT: strong corner cue
    TRACK --> LOCK: lane ahead reaches the corner
    COMMIT --> LOCK
    LOCK --> TRACK: lane ahead is straight again
    COMMIT --> TRACK: corner is over
    TRACK --> LOST_HOLD: no lane
    COMMIT --> LOST_HOLD: no lane
    LOCK --> LOST_HOLD: no lane
    LOST_HOLD --> TRACK: lane is back
    LOST_HOLD --> STOP: 0.4 s without a lane
    STOP --> CONFIRM: lane seen again
```

`LOST_HOLD` keeps the wheel where it was and drives at the slowest speed. In a corner it holds that corner's strongest steering, because the lane is round
the bend. After 0.4 s the car stops; it drives on after three good frames.

## 6. Closing the loop in the simulation

`src/sim/simulator.py` answers every command with the next frame:

1. **Delay.** The command waits in a queue, like a packet on its way to the car.
2. **Car.** A bicycle model: servo 65 ms, motor 140 ms, then

$$\dot x = v\cos\psi,\quad \dot y = v\sin\psi,\quad \dot\psi = \frac{v}{L}\tan\delta$$

3. **Camera.** The ground is projected into a wide low camera (5.5 cm high, 105° wide, horizon at 52 %) with changing brightness, noise and shaking.
4. **Score.** Laps, distance to the centreline and times off the lane, from the true position.

The six tracks in `config/tracks/` cover an oval, an S, a hairpin and three layouts measured from the real pink mats. Each is a short YAML list of points.

**The first question was whether the loop is stable at all.** With the real delay of about 0.25 s, seven frames pass between a picture and its effect. A gain that is
perfect without delay makes the car weave with it. That is why the simulator has a configurable delay, and why every change is driven at 0, 6 and 8 frames of delay.

## 7. From the simulation to the real car

The loop and its code stay the same. Three things differ and have their own values (`live_*` in `src/config.py`):

| | Simulator's car | Real car | Consequence |
| :--- | :--- | :--- | :--- |
| Camera | horizon 52.4 % | horizon 51.7 %, other lane slope | measured from recordings |
| Turning circle | very tight | about 1 lane width radius | earlier braking (from 0.10 instead of 0.25), full lock held at least 0.48 s |
| Delay | 1 frame | about 0.25 s | calmer steering on fast straights |

Between the two stands the **emulated real car** (`src/benchmark/real_car_check.py`): the simulator driven by the real 16-byte packets, with the measured turning circle,
delay, steering pull and throttle window. A change goes to the mat only after it has driven cleanly there.

## 8. Try it

```bash
# Closed loop: the driver drives the simulated car for 60 s and records the three files
python -m src.cli sim --track config/tracks/oval.yaml --duration 60
python -m src.cli sim --all-tracks --duration 60

# Open loop: the same detector and driver on a finished simulation video
python -m src.cli video --input runs/<simulation run>/original.mp4

# The real car's delay, turning circle and packets
python -m src.benchmark.real_car_check --real-course
```

In the web app: **Simulator** → *Start Autonomous Race*, and **Video Replay** for any recorded or uploaded video. Turn on *CV Vision View* to see the lines the
detector works with.

**Tests of this loop:** `tests/test_simulator_e2e.py` (60 s races, at least one lap, never off the lane), `tests/test_controller.py`, and the bad starts and broken pictures in
`tests/test_edge_cases.py`.
