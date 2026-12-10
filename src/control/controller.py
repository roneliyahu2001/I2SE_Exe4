"""Autonomous steering and curvature-adaptive forward speed controller.

Control convention (Ex4 hard constraint):
- wheel: 0.0..100.0 (50.0 = straight forward, <50.0 = left, >50.0 = right)
- speed: 0.0..100.0 (forward only — strictly no reverse)
"""

from __future__ import annotations

import math

import numpy as np

from src.config import ControlConfig
from src.interfaces import ControlCommand, Controller, LaneDetection


class AutonomousController(Controller):
    """Combined Lateral+Heading PD/Pure-Pursuit steering and adaptive forward speed controller."""

    def __init__(self, config: ControlConfig | None = None) -> None:
        self.cfg = config or ControlConfig()
        self._prev_lateral: float = 0.0
        self._integral: float = 0.0
        self._prev_wheel: float = self.cfg.wheel_center
        self._lost_frames: int = 0
        self._initialized: bool = False

    def reset(self) -> None:
        self._prev_lateral = 0.0
        self._integral = 0.0
        self._prev_wheel = self.cfg.wheel_center
        self._lost_frames = 0
        self._initialized = False

    def compute(self, detection: LaneDetection, dt: float) -> ControlCommand:
        dt = max(1e-3, min(dt, 0.25))
        cfg = self.cfg

        # Track consecutive low-confidence / lost-lane frames for fail-safe stopping
        if detection.confidence < cfg.min_confidence_to_drive:
            self._lost_frames += 1
        else:
            self._lost_frames = 0

        # If lane is completely lost for too long, stop safely and hold gentle recovery or center
        if self._lost_frames >= cfg.lost_lane_stop_frames:
            # Decay wheel smoothly back toward center while commanding 0 speed
            wheel = self._apply_slew_and_smooth(cfg.wheel_center, dt)
            return ControlCommand(
                wheel=wheel,
                speed=0.0,
                steering_error=detection.lateral_offset,
                safety_stop=True,
                reason=f"lane_lost_{self._lost_frames}_frames",
            ).clamped()

        # Combined lateral offset + lookahead heading error
        lat = float(np.clip(detection.lateral_offset, -1.0, 1.0))
        head = float(np.clip(detection.heading_error, -1.2, 1.2))

        if not self._initialized:
            d_lat = 0.0
            self._initialized = True
        else:
            d_lat = (lat - self._prev_lateral) / dt
            # Clamp derivative spike on noisy transitions
            d_lat = float(np.clip(d_lat, -3.0, 3.0))

        self._prev_lateral = lat

        if cfg.ki_lateral > 0.0:
            self._integral = float(
                np.clip(self._integral + lat * dt, -cfg.max_integral, cfg.max_integral)
            )
        else:
            self._integral = 0.0

        # Steering law: positive lat (lane is right) or positive head (curves right) -> wheel > 50%
        steer_delta = (
            cfg.kp_lateral * lat
            + cfg.kp_heading * head
            + cfg.kd_lateral * (d_lat * 0.033)  # Normalized to ~30fps time scale
            + cfg.ki_lateral * self._integral
        )
        raw_wheel = float(np.clip(cfg.wheel_center + steer_delta, cfg.wheel_min, cfg.wheel_max))

        # Slew-rate limit & light EMA to prevent oscillation on physical servo/UDP lag
        wheel = self._apply_slew_and_smooth(raw_wheel, dt)

        # Curvature- and confidence-adaptive forward speed (strictly >= 0, no reverse)
        if detection.confidence < cfg.min_confidence_to_drive:
            speed = cfg.low_confidence_crawl_speed
            reason = "low_confidence_crawl"
        else:
            steer_dev = abs(wheel - cfg.wheel_center)  # 0..50
            curv_term = abs(detection.curvature) * cfg.curvature_slowdown_gain
            steer_term = steer_dev * cfg.steering_slowdown_gain
            # Reduce speed smoothly on curves & large steering angles
            target_speed = cfg.speed_max_straight - curv_term - steer_term
            # Scale conservatively when confidence is low (< 0.45) to stay safe on blind corners,
            # while preserving full straightaway pace whenever confidence is solid (>= 0.55)
            conf = float(np.clip(detection.confidence, 0.0, 1.0))
            if conf < 0.45:
                # Cap speed smoothly down toward safe cornering cruise when confidence is weak
                c_frac = (conf - cfg.min_confidence_to_drive) / max(0.05, 0.45 - cfg.min_confidence_to_drive)
                c_frac = float(np.clip(c_frac, 0.0, 1.0))
                max_safe = cfg.speed_min_cruise + c_frac * 18.0
                speed = float(np.clip(target_speed * (0.65 + 0.25 * c_frac), cfg.speed_min_cruise, max_safe))
            else:
                conf_scale = 0.78 + 0.22 * conf
                speed = float(
                    np.clip(
                        target_speed * conf_scale,
                        cfg.speed_min_cruise,
                        cfg.speed_max_straight,
                    )
                )
            reason = "autonomous"

        if not math.isfinite(wheel):
            wheel = cfg.wheel_center
        if not math.isfinite(speed):
            speed = 0.0

        return ControlCommand(
            wheel=wheel,
            speed=speed,
            steering_error=lat,
            safety_stop=False,
            reason=reason,
        ).clamped()

    def _apply_slew_and_smooth(self, raw_wheel: float, dt: float) -> float:
        cfg = self.cfg
        # Scale max allowed delta proportionally to frame dt (reference 1/30s)
        max_delta = cfg.max_wheel_delta_per_step * max(0.5, min(2.5, dt * 30.0))
        clamped_step = float(
            np.clip(raw_wheel, self._prev_wheel - max_delta, self._prev_wheel + max_delta)
        )
        # 1-Euro style speed-adaptive EMA:
        # Smoothly damps small high-frequency micro-jitter on straights/gentle curves (Mean|dW| < 1.8%),
        # while ramping up to crisp low-lag response on genuine sharp hairpin/chicane turn-ins!
        err_mag = abs(raw_wheel - self._prev_wheel)
        base_alpha = float(np.clip(cfg.wheel_ema_alpha, 0.15, 1.0))
        if base_alpha >= 0.99:
            alpha = 1.0
        else:
            low_alpha = max(0.28, base_alpha * 0.55)
            high_alpha = min(0.92, base_alpha * 1.45)
            blend = float(np.clip((err_mag - 4.0) / 14.0, 0.0, 1.0))
            alpha = low_alpha + blend * (high_alpha - low_alpha)

        smoothed = alpha * clamped_step + (1.0 - alpha) * self._prev_wheel
        smoothed = float(np.clip(smoothed, cfg.wheel_min, cfg.wheel_max))
        self._prev_wheel = smoothed
        return smoothed
