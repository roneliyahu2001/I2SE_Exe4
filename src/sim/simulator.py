"""Closed-loop FPV RC Car Simulator implementing FrameSource & CarActuator.

STRICT VISION-ONLY ARCHITECTURE (ZERO CHEATING):
- `read()` emits ONLY the rendered BGR FPV camera frame (`FramePacket`) — never ground-truth
  track geometry, pose, or cross-track error to the detector or controller.
- Ground-truth state (`SimGroundTruth`) is tracked internally ONLY for physics integration,
  lap counting, out-of-lane violation detection, and post-run quantitative benchmarking.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

from src.config import SimulatorConfig
from src.interfaces import CarActuator, ControlCommand, FramePacket, FrameSource
from src.sim.renderer import FPVGroundRenderer
from src.sim.track import TrackModel, load_track


@dataclass
class SimGroundTruth:
    """Simulator ground-truth state (for evaluator/scoring ONLY, never exposed to vision/control)."""

    x_m: float
    y_m: float
    yaw_rad: float
    speed_mps: float
    steer_rad: float
    s_m: float
    total_progress_m: float
    lateral_error_m: float
    in_lane: bool
    laps_completed: int
    lane_violations: int


@dataclass
class SimMetrics:
    """Aggregate ground-truth performance metrics collected over a simulation run."""

    track_name: str
    theme: str
    track_length_m: float
    lane_half_width_m: float
    duration_sec: float
    frames: int
    laps_completed: int
    total_distance_m: float
    lane_violations: int
    out_of_lane_frames: int
    lane_stay_pct: float
    cte_rmse_m: float
    max_abs_cte_m: float


class FPVSimulator(FrameSource, CarActuator):
    """Mini FPV RC car physics & camera simulator."""

    def __init__(
        self,
        track: TrackModel | str,
        config: SimulatorConfig | None = None,
        duration_sec: float = 60.0,
        theme_override: Optional[str] = None,
        seed: int = 1234,
        start_offset_m: float = 0.0,
        start_yaw_offset_rad: float = 0.0,
    ) -> None:
        self.cfg = config or SimulatorConfig()
        self.track: TrackModel = (
            track if isinstance(track, TrackModel) else load_track(track, theme_override=theme_override)
        )
        self.duration_sec = float(duration_sec)
        self.seed = int(seed)
        self.start_offset_m = float(start_offset_m)
        self.start_yaw_offset_rad = float(start_yaw_offset_rad)

        self.renderer = FPVGroundRenderer(
            track=self.track,
            width=self.cfg.frame_width,
            height=self.cfg.frame_height,
            camera_height_m=self.cfg.camera_height_m,
            camera_pitch_deg=self.cfg.camera_pitch_deg,
            camera_hfov_deg=self.cfg.camera_hfov_deg,
            brightness_jitter=self.cfg.brightness_jitter,
            noise_std=self.cfg.noise_std,
            pitch_jitter_deg=self.cfg.camera_pitch_jitter_deg,
            roll_jitter_deg=self.cfg.camera_roll_jitter_deg,
            seed=self.seed,
        )

        # Internal vehicle state
        self._x: float = 0.0
        self._y: float = 0.0
        self._yaw: float = 0.0
        self._speed_mps: float = 0.0
        self._steer_rad: float = 0.0

        # Actuation delay queue (simulates Wi-Fi UDP + servo latency)
        self._cmd_queue: deque[ControlCommand] = deque()
        self._latest_cmd: ControlCommand = ControlCommand(wheel=50.0, speed=0.0)

        # Scoring & progression state
        self._frame_idx: int = 0
        self._max_frames: int = int(round(self.duration_sec * self.cfg.fps))
        self._last_proj_idx: Optional[int] = None
        self._last_s_m: float = 0.0
        self._total_progress_m: float = 0.0
        self._laps_completed: int = 0
        self._lane_violations: int = 0
        self._currently_out_of_lane: bool = False
        self._out_of_lane_frames: int = 0
        self._cte_history_m: list[float] = []
        self._ground_truth: Optional[SimGroundTruth] = None
        self._opened: bool = False

    def open(self) -> None:
        self.reset()
        self._opened = True

    def reset(self) -> None:
        sx, sy, syaw = self.track.pose_at_s(self.track.start_s_m)
        # Apply optional initial lateral perturbation along right normal
        proj0 = self.track.project(sx, sy)
        nx, ny = self.track.right_normals[proj0.index]
        self._x = sx + self.start_offset_m * float(nx)
        self._y = sy + self.start_offset_m * float(ny)
        self._yaw = syaw + self.start_yaw_offset_rad
        self._speed_mps = 0.0
        self._steer_rad = 0.0

        lag = max(0, int(self.cfg.actuation_lag_frames))
        self._cmd_queue = deque(
            [ControlCommand(wheel=50.0, speed=0.0) for _ in range(lag)]
        )
        self._latest_cmd = ControlCommand(wheel=50.0, speed=0.0)

        self._frame_idx = 0
        self._max_frames = int(round(self.duration_sec * self.cfg.fps))
        proj = self.track.project(self._x, self._y)
        self._last_proj_idx = proj.index
        self._last_s_m = proj.s_m
        self._total_progress_m = 0.0
        self._laps_completed = 0
        self._lane_violations = 0
        self._currently_out_of_lane = False
        self._out_of_lane_frames = 0
        self._cte_history_m = []
        self._update_ground_truth(proj)

    def read(self) -> Optional[FramePacket]:
        if not self._opened:
            self.open()
        if self._frame_idx >= self._max_frames:
            return None

        # Step physics for frames > 0 using the command emitted after the previous frame
        if self._frame_idx > 0:
            self._step_physics(1.0 / max(1.0, self.cfg.fps))

        # Render pure FPV camera image (zero ground-truth hints!)
        fwd = self.cfg.camera_forward_m  # the pose is the rear axle, where the car pivots
        frame = self.renderer.render(self._x + fwd * math.cos(self._yaw), self._y + fwd * math.sin(self._yaw),
                                     self._yaw, self._speed_mps)
        pkt = FramePacket(
            frame=frame,
            frame_index=self._frame_idx,
            timestamp_sec=self._frame_idx / self.cfg.fps,
            fps=self.cfg.fps,
            lap_count=self._laps_completed,
            lane_violations=self._lane_violations,
        )
        self._frame_idx += 1
        return pkt

    def send(self, command: ControlCommand) -> None:
        self._latest_cmd = command.clamped()

    def stop(self) -> None:
        self._latest_cmd = ControlCommand(wheel=50.0, speed=0.0, safety_stop=True, reason="sim_stop")

    def close(self) -> None:
        self._opened = False

    @property
    def fps(self) -> float:
        return float(self.cfg.fps)

    @property
    def frame_size(self) -> tuple[int, int]:
        return (int(self.cfg.frame_width), int(self.cfg.frame_height))

    @property
    def total_frames(self) -> Optional[int]:
        return self._max_frames

    @property
    def ground_truth(self) -> Optional[SimGroundTruth]:
        """Ground-truth state for evaluation/metrics ONLY."""
        return self._ground_truth

    def get_metrics(self) -> SimMetrics:
        n = max(1, len(self._cte_history_m))
        cte_arr = np.asarray(self._cte_history_m, dtype=np.float64) if self._cte_history_m else np.zeros(1)
        lane_stay_pct = 100.0 * (1.0 - self._out_of_lane_frames / float(n))
        return SimMetrics(
            track_name=self.track.name,
            theme=self.track.theme,
            track_length_m=self.track.total_length_m,
            lane_half_width_m=self.track.lane_half_width_m,
            duration_sec=self._frame_idx / max(1.0, self.cfg.fps),
            frames=self._frame_idx,
            laps_completed=self._laps_completed,
            total_distance_m=self._total_progress_m,
            lane_violations=self._lane_violations,
            out_of_lane_frames=self._out_of_lane_frames,
            lane_stay_pct=lane_stay_pct,
            cte_rmse_m=float(np.sqrt(np.mean(cte_arr ** 2))),
            max_abs_cte_m=float(np.max(np.abs(cte_arr))),
        )

    # ------------------------------------------------------------------
    # Kinematic Bicycle Model + Actuation Lag + Scoring
    # ------------------------------------------------------------------

    def _step_physics(self, dt: float) -> None:
        # FIFO command delay simulating Wi-Fi + servo latency
        if len(self._cmd_queue) > 0:
            self._cmd_queue.append(self._latest_cmd)
            active_cmd = self._cmd_queue.popleft()
        else:
            active_cmd = self._latest_cmd

        # Map wheel [0..100] (50=straight, >50=right) -> target front-wheel steer angle
        steer_norm = (active_cmd.wheel - 50.0) / 50.0  # [-1, +1]
        target_steer = float(np.clip(steer_norm, -1.0, 1.0)) * self.cfg.max_steer_rad

        # Map speed [0..100] (forward-only, no reverse) -> target forward speed (m/s)
        speed_norm = float(np.clip(active_cmd.speed, 0.0, 100.0)) / 100.0
        target_speed = speed_norm * self.cfg.max_speed_mps

        # Sub-stepped bicycle kinematics with first-order servo & motor dynamics
        sub_steps = 4
        sub_dt = dt / sub_steps
        tau_steer = 0.065  # ~65ms mini steering servo response time constant
        tau_speed = 0.140  # ~140ms DC drive motor + inertia response time constant
        wb = max(0.03, self.cfg.wheelbase_m)

        for _ in range(sub_steps):
            self._steer_rad += (target_steer - self._steer_rad) * min(1.0, sub_dt / tau_steer)
            self._speed_mps += (target_speed - self._speed_mps) * min(1.0, sub_dt / tau_speed)
            self._speed_mps = max(0.0, self._speed_mps)

            self._x += self._speed_mps * math.cos(self._yaw) * sub_dt
            self._y += self._speed_mps * math.sin(self._yaw) * sub_dt
            self._yaw += (self._speed_mps / wb) * math.tan(self._steer_rad) * sub_dt
            # Wrap yaw to [-pi, pi]
            self._yaw = math.atan2(math.sin(self._yaw), math.cos(self._yaw))

        # Project updated position onto track centerline for lap & lane-violation scoring
        proj = self.track.project(self._x, self._y, hint_idx=self._last_proj_idx)
        self._last_proj_idx = proj.index

        # Unwrap forward arc-length delta across closed-loop wrap boundary [0, L)
        L = self.track.total_length_m
        ds = proj.s_m - self._last_s_m
        if ds < -0.5 * L:
            ds += L
        elif ds > 0.5 * L:
            ds -= L
        self._last_s_m = proj.s_m
        self._total_progress_m += ds
        self._laps_completed = max(0, int(math.floor(self._total_progress_m / L)))

        self._update_ground_truth(proj)

    def _update_ground_truth(self, proj) -> None:
        in_lane = self.track.in_lane(self._x, self._y, proj.lateral_error_m)
        self._cte_history_m.append(proj.lateral_error_m)
        if not in_lane:
            self._out_of_lane_frames += 1
            if not self._currently_out_of_lane:
                self._lane_violations += 1
                self._currently_out_of_lane = True
        else:
            self._currently_out_of_lane = False

        self._ground_truth = SimGroundTruth(
            x_m=self._x,
            y_m=self._y,
            yaw_rad=self._yaw,
            speed_mps=self._speed_mps,
            steer_rad=self._steer_rad,
            s_m=proj.s_m,
            total_progress_m=self._total_progress_m,
            lateral_error_m=proj.lateral_error_m,
            in_lane=in_lane,
            laps_completed=self._laps_completed,
            lane_violations=self._lane_violations,
        )
