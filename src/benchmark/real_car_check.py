"""Offline real-car check: the full autonomy stack against a car that behaves like the real one.

``RealCarEmulator`` drives the FPV simulator through the REAL 16-byte packets and adds what the plain
simulator leaves out: loop delay (frames), a pulling steering rack, servo deadband, the throttle-byte
window with a break-away byte, and full-lock tyre friction that eats throttle bytes.

The car constants below are ASSUMPTIONS (nobody has measured this car's speed per throttle byte):
use the numbers to compare settings and catch regressions, not to predict lap times on the mat.

    python -m src.benchmark.real_car_check [--stack classic|racing|config] [--duration 40]
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, dataclass
from typing import Callable, Optional

from src.config import AppConfig, load_config, resolve_repo_path
from src.hardware.rc_car_adapter import command_to_packet, decode_packet, speed_to_throttle_byte
from src.interfaces import CarActuator, ControlCommand, FramePacket, FrameSource
from src.sim.simulator import FPVSimulator

STACKS = {"classic": ("bev", "classic"), "racing": ("corridor", "racing")}
DEFAULT_CASES = (("oval", None), ("s_curve", None), ("hairpin", None), ("oval", "pink_mat"),
                 ("s_curve", "pink_mat"), ("hairpin", "pink_mat"))


CHECK_THROTTLE = (0x94, 0x98)  # fixed window: results must not depend on the live calibration


@dataclass
class CarModel:
    delay_frames: int = 7            # camera -> decode -> vision -> Wi-Fi -> servo (30 fps frames)
    steering_bias: float = 0.0       # fraction of full lock the rack pulls by (+ = right)
    steering_deadband: float = 0.20  # commands below this fraction of full lock do not move the wheels
    breakaway_byte: int = 0x8A       # effective throttle byte at which the car starts to roll
    full_speed_byte: int = 0xA8      # effective throttle byte of the simulator's top speed
    steering_load_bytes: float = 9.0 # throttle bytes eaten by tyre friction at full lock
    steering_trim: float = 0.0       # the calibration entered for this car (hardware.steering_trim)
    # None = the simulator's own (easy) car: 0.46 lane widths turning radius
    wheelbase_m: Optional[float] = None
    max_steer_rad: Optional[float] = None
    camera_height_m: Optional[float] = None
    camera_pitch_deg: Optional[float] = None
    camera_forward_m: Optional[float] = None


# The physical car on the two pink mats, measured from its recordings and bird's-eye videos and scaled to
# the 0.28 m simulator lane. Right turns at full lock: radius 8 - 13 cm from above, median 10 cm; 10.5 cm
# (0.88 lane widths) is used here. It pulls to the right (drives straight at 42 % wheel), turns left about a
# quarter less, and answers after 0.24 - 0.28 s. On the loop it does about 24 cm/s on a straight and
# 15 cm/s in a corner: throttle bytes 0x98..0x9C here (REAL_PACE).
PINK_COURSE_CAR = CarModel(delay_frames=7, steering_bias=0.16, steering_deadband=0.05, steering_trim=-8.0,
                           wheelbase_m=0.105, max_steer_rad=0.405, camera_height_m=0.07, camera_pitch_deg=-1.4, camera_forward_m=0.07)
PINK_COURSES = ("pink_course", "pink_loop")  # two hairpins | four bends and an S
REAL_PACE = (0x98, 0x9C)


class RealCarEmulator(FrameSource, CarActuator):
    """Simulated car driven by real UDP packet bytes."""

    def __init__(self, cfg: AppConfig, track: str, theme: Optional[str] = None, duration_sec: float = 40.0,
                 seed: int = 42, car: Optional[CarModel] = None) -> None:
        self.hw = cfg.hardware
        self.car = car or CarModel()
        sim_cfg = copy.deepcopy(cfg.simulator)
        sim_cfg.actuation_lag_frames = int(self.car.delay_frames)
        for name in ("wheelbase_m", "max_steer_rad", "camera_height_m", "camera_pitch_deg", "camera_forward_m"):
            if getattr(self.car, name) is not None:
                setattr(sim_cfg, name, float(getattr(self.car, name)))
        self.sim = FPVSimulator(str(resolve_repo_path(f"config/tracks/{track}.yaml")), sim_cfg,
                                duration_sec=duration_sec, theme_override=theme, seed=seed)
        self.stalled_frames = 0
        self.speed_span = None  # the driver's own speed range, like on the car
        self.longest_halt_frames = self._halt = 0
        self._moved = False
        self.last_packet: bytes = b""

    def packet_to_motion(self, packet: bytes) -> ControlCommand:
        """What the wheels and motor actually do for one packet."""
        wheel, _, ok = decode_packet(packet, self.hw)
        if not ok:
            return ControlCommand(wheel=50.0, speed=0.0)
        lock = (wheel - 50.0) / 50.0
        if abs(lock) < self.car.steering_deadband:
            lock = 0.0
        lock = max(-1.0, min(1.0, lock + self.car.steering_bias))
        byte = float(packet[self.hw.throttle_byte_offset])
        effective = byte - self.car.steering_load_bytes * abs(lock)
        span = max(1.0, float(self.car.full_speed_byte - self.car.breakaway_byte))
        speed = 0.0 if byte <= self.hw.throttle_stop_byte else (effective - self.car.breakaway_byte) / span * 100.0
        return ControlCommand(wheel=50.0 + 50.0 * lock, speed=max(0.0, min(100.0, speed)))

    def send(self, command: ControlCommand) -> None:
        self.last_packet = command_to_packet(command, self.hw, self.speed_span() if self.speed_span else None)
        motion = self.packet_to_motion(self.last_packet)
        if command.speed > 0.0 and motion.speed <= 0.0:
            self.stalled_frames += 1
        self._moved = self._moved or motion.speed > 0.0
        self._halt = self._halt + 1 if self._moved and motion.speed <= 0.0 else 0
        self.longest_halt_frames = max(self.longest_halt_frames, self._halt)
        self.sim.send(motion)

    def stop(self) -> None:
        self.sim.stop()

    def open(self) -> None:
        self.sim.open()

    def read(self) -> Optional[FramePacket]:
        return self.sim.read()

    def close(self) -> None:
        self.sim.close()

    @property
    def fps(self) -> float:
        return self.sim.fps

    @property
    def frame_size(self) -> tuple[int, int]:
        return self.sim.frame_size


@dataclass
class CheckResult:
    track: str
    theme: str
    delay: int
    bias: float
    laps: int
    progress_m: float
    off_track: int
    stalled_frames: int
    longest_halt_s: float = 0.0  # longest stop after first moving off (lane lost, or pushed too weakly)

    @property
    def clean(self) -> bool:
        """On track the whole time AND never standing still: a car that stops for good is no pass."""
        return self.off_track == 0 and self.progress_m > 1.0 and self.longest_halt_s <= 1.5


def run_check(cfg: AppConfig, track: str, theme: Optional[str] = None, car: Optional[CarModel] = None,
              duration_sec: float = 40.0, seed: int = 42,
              throttle: Optional[tuple[int, int]] = CHECK_THROTTLE, live_camera: bool = False,
              on_step: Optional[Callable] = None) -> CheckResult:
    """``throttle``: (min, max) byte window; ``None`` = the one in ``cfg.hardware``. ``live_camera``: the
    emulated car is the real one (``PINK_COURSE_CAR``): detector and driver use their real-car presets."""
    from src.control.controller import build_controller
    from src.vision.corridor_tracker import build_lane_detector

    cfg = copy.deepcopy(cfg)
    cfg.hardware.steering_trim = (car or CarModel()).steering_trim
    if throttle is not None:
        cfg.hardware.throttle_min_move_byte, cfg.hardware.throttle_max_byte = throttle
    emu = RealCarEmulator(cfg, track, theme, duration_sec, seed, car)
    detector = build_lane_detector(cfg.vision, live=live_camera)
    controller = build_controller(cfg.control, live=live_camera)
    emu.speed_span = controller.speed_range
    emu.open()
    try:
        while (packet := emu.read()) is not None:
            detection = detector.detect(packet.frame)
            command = controller.compute(detection, 1.0 / emu.fps)
            emu.send(command)
            if on_step is not None:
                on_step(emu, detector, controller, detection, command)
    finally:
        emu.close()
    m = emu.sim.get_metrics()
    return CheckResult(track, m.theme, emu.car.delay_frames, emu.car.steering_bias, m.laps_completed,
                       round(m.total_distance_m, 2), m.lane_violations, emu.stalled_frames,
                       round(emu.longest_halt_frames / emu.fps, 2))


def with_stack(cfg: AppConfig, stack: str) -> AppConfig:
    cfg = copy.deepcopy(cfg)
    if stack in STACKS:
        cfg.vision.detector, cfg.control.controller = STACKS[stack]
    return cfg


def _job(args: tuple) -> dict:
    cfg, track, theme, car, duration, seed, throttle = args
    r = run_check(cfg, track, theme, car, duration, seed, throttle, live_camera=track in PINK_COURSES)
    return {**asdict(r), "clean": r.clean}


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stack", choices=[*STACKS, "config"], default="config")
    ap.add_argument("--delays", type=int, nargs="+", default=[0, 6, 8])
    ap.add_argument("--bias", type=float, nargs="+", default=[0.0], help="steering bias, e.g. -0.1 0 0.1")
    ap.add_argument("--duration", type=float, default=40.0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--config-throttle", action="store_true",
                    help="use hardware.throttle_* from the config instead of 0x94..0x98")
    ap.add_argument("--real-course", action="store_true",
                    help="the two measured pink mats and the measured car instead of the generic tracks")
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args(argv)
    cfg = with_stack(load_config(), a.stack)
    jobs = [(cfg, t, th, CarModel(delay_frames=d, steering_bias=b), a.duration, seed,
             None if a.config_throttle else CHECK_THROTTLE)
            for d in a.delays for b in a.bias for seed in a.seeds for t, th in DEFAULT_CASES]
    if a.real_course:
        jobs = [(cfg, t, None, PINK_COURSE_CAR, a.duration, seed, None if a.config_throttle else window)
                for t, window in zip(PINK_COURSES, (CHECK_THROTTLE, REAL_PACE)) for seed in a.seeds]
    print(f"stack: {cfg.vision.detector} + {cfg.control.controller}")
    print(f"{'track':12s}{'theme':13s}{'delay':>6s}{'bias':>7s}{'laps':>6s}{'m':>8s}{'off':>5s}{'stalled':>9s}{'halt s':>8s}")
    from multiprocessing import Pool

    clean = 0
    with Pool(max(1, a.jobs)) as pool:
        for r in pool.imap(_job, jobs):
            clean += r["clean"]
            print(f"{r['track']:12s}{r['theme']:13s}{r['delay']:6d}{r['bias']:+7.2f}{r['laps']:6d}"
                  f"{r['progress_m']:8.1f}{r['off_track']:5d}{r['stalled_frames']:9d}{r['longest_halt_s']:8.1f}{'' if r['clean'] else '  FAIL'}",
                  flush=True)
    print(f"{clean}/{len(jobs)} clean")
    return 0 if clean == len(jobs) else 1


if __name__ == "__main__":
    raise SystemExit(main())


class ThrottleWindowSim:
    """Actuator for the simulator that goes through the car's throttle bytes, so the web speed
    slider (``throttle_min_move_byte`` .. ``throttle_max_byte``) acts in the simulator as on the car:
    speed % -> byte (with the driver's ``speed_span``) -> the emulated car's speed (``CarModel``)."""

    def __init__(self, sim, hw, speed_span=None, car: Optional[CarModel] = None) -> None:
        self.sim, self.hw, self.speed_span = sim, hw, speed_span
        self.car = car or CarModel(delay_frames=0)

    def send(self, command: ControlCommand) -> None:
        c = command.clamped()
        span = self.speed_span() if self.speed_span else None
        byte = speed_to_throttle_byte(c.speed, self.hw, span) if c.speed > 0 and not c.safety_stop else 0x80
        full = max(1.0, float(self.car.full_speed_byte - self.car.breakaway_byte))
        speed = 0.0 if byte <= self.hw.throttle_stop_byte else (byte - self.car.breakaway_byte) / full * 100.0
        self.sim.send(ControlCommand(wheel=c.wheel, speed=float(min(100.0, max(0.0, speed))),
                                     safety_stop=c.safety_stop, reason=c.reason))

    def stop(self) -> None:
        self.sim.stop()

    def __getattr__(self, name):  # everything else (metrics, ground truth...) is the simulator's
        return getattr(self.sim, name)
