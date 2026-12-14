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
        self._speed_cmd: float | None = None
        self._far_straight: bool = False
        self._boost_streak: int = 0
        self._reset_turn_memory()

    def reset(self) -> None:
        self._prev_lateral = 0.0
        self._integral = 0.0
        self._prev_wheel = self.cfg.wheel_center
        self._lost_frames = 0
        self._initialized = False
        self._speed_cmd = None
        self._far_straight = False
        self._boost_streak = 0
        self._reset_turn_memory()

    # ------------------------------------------------------------------
    # Turn memory (latch a confirmed turn, keep executing it through bad frames)
    # ------------------------------------------------------------------
    def _reset_turn_memory(self) -> None:
        self._turn_streak_dir: int = 0
        self._turn_streak: int = 0
        self._turn_dir: int = 0          # latched direction: -1 left, +1 right, 0 none
        self._turn_wheel: float = self.cfg.wheel_center
        self._turn_frames_left: int = 0
        self._straight_streak: int = 0

    @property
    def turn_memory_active(self) -> bool:
        return self._turn_dir != 0

    def _update_turn_memory(self, raw_wheel: float, good: bool) -> None:
        cfg = self.cfg
        dev = raw_wheel - cfg.wheel_center
        if good:
            d = int(np.sign(dev)) if abs(dev) >= cfg.turn_threshold_wheel else 0
            if d != 0 and d == self._turn_streak_dir:
                self._turn_streak += 1
            else:
                self._turn_streak_dir, self._turn_streak = d, (1 if d != 0 else 0)
            if d != 0 and self._turn_streak >= cfg.turn_confirm_frames:
                # (Re)latch: track the turn's intensity on confident frames
                if self._turn_dir != d:
                    self._turn_wheel = raw_wheel
                self._turn_dir = d
                self._turn_wheel = 0.6 * raw_wheel + 0.4 * self._turn_wheel
                self._turn_frames_left = cfg.turn_hold_frames
                self._straight_streak = 0
            elif self._turn_dir != 0:
                self._turn_frames_left = cfg.turn_hold_frames
                if abs(dev) <= cfg.turn_release_wheel or (d != 0 and d != self._turn_dir):
                    self._straight_streak += 1
                    if self._straight_streak >= cfg.turn_release_frames:
                        self._turn_dir = 0  # confident straight / reversal confirmed: release
                else:
                    self._straight_streak = 0
        else:
            self._turn_streak = 0
            if self._turn_dir != 0:
                self._turn_frames_left -= 1
                if self._turn_frames_left <= 0:
                    self._turn_dir = 0

    def _shape_speed(self, target: float, dt: float) -> float:
        """Asymmetric filter: speed drops are applied (almost) immediately, rises are slew-limited."""
        cfg = self.cfg
        if self._speed_cmd is None:
            self._speed_cmd = target
        elif target < self._speed_cmd:
            self._speed_cmd += float(np.clip(cfg.speed_brake_alpha, 0.0, 1.0)) * (target - self._speed_cmd)
        else:
            step = cfg.speed_accel_per_step * max(0.5, min(2.5, dt * 30.0))
            if self._far_straight and self._boost_streak >= 3:
                # Fast out of the corner, but only once the straight is confirmed on 3 frames in a
                # row (a single noisy "straight" frame mid-corner never surges the throttle)
                step *= max(1.0, getattr(cfg, "exit_accel_mult", 1.0))
            self._speed_cmd = min(target, self._speed_cmd + step)
        return self._speed_cmd

    @property
    def speed_scale(self) -> float:
        """Autonomous speed dial as a factor in [0, 1] (from ``ControlConfig.autonomous_speed_scale``)."""
        pct = float(getattr(self.cfg, "autonomous_speed_scale", 100.0))
        return float(np.clip(pct if math.isfinite(pct) else 100.0, 0.0, 100.0)) / 100.0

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
            self._reset_turn_memory()
            self._speed_cmd = 0.0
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
        # Speed-scheduled damping: the same lateral rate means a larger overshoot at speed (and
        # the Wi-Fi/servo lag grows in metres), so damp harder the faster the car is going.
        v_frac = float(np.clip((self._speed_cmd or 0.0) / 100.0, 0.0, 1.0))
        kd_eff = cfg.kd_lateral * (1.0 + getattr(cfg, "kd_speed_gain", 0.0) * v_frac)
        steer_delta = (
            cfg.kp_lateral * lat
            + cfg.kp_heading * head
            + kd_eff * (d_lat * 0.033)  # Normalized to ~30fps time scale
            + cfg.ki_lateral * self._integral
        )
        raw_wheel = float(np.clip(cfg.wheel_center + steer_delta, cfg.wheel_min, cfg.wheel_max))

        # Turn memory: a blurred / glared / lost frame in the middle of a confirmed turn must not
        # straighten the car out. Keep executing the latched turn (unless this frame asks for an
        # even harder turn the same way) until confident frames confirm the straight exit.
        on_memory = False
        if cfg.turn_memory_enabled:
            good = (
                detection.confidence >= cfg.turn_memory_conf
                and detection.detection_mode not in ("bev_hold", "none", "hold")
            )
            # Reversing a latched turn (left hairpin -> sudden hard right) needs strong evidence:
            # a medium-confidence corridor frame that flips direction mid-hairpin is far more
            # often the neighbouring leg than a real S-bend, so it is held like a bad frame.
            dev_now = raw_wheel - cfg.wheel_center
            if (
                good
                and self._turn_dir != 0
                and np.sign(dev_now) == -self._turn_dir
                and abs(dev_now) >= cfg.turn_threshold_wheel
                and detection.confidence < getattr(cfg, "turn_reversal_conf", 0.0)
            ):
                good = False
            self._update_turn_memory(raw_wheel, good)
            if not good and self._turn_dir != 0:
                dev = raw_wheel - cfg.wheel_center
                if not (np.sign(dev) == self._turn_dir and abs(dev) > abs(self._turn_wheel - cfg.wheel_center)):
                    raw_wheel = self._turn_wheel
                on_memory = True

        # Slew-rate limit & light EMA to prevent oscillation on physical servo/UDP lag
        wheel = self._apply_slew_and_smooth(raw_wheel, dt)

        # Curvature- and confidence-adaptive forward speed (strictly >= 0, no reverse)
        if self._far_straight:
            self._far_straight = False  # re-evaluated below on a good frame only
        if on_memory or detection.confidence < cfg.min_confidence_to_drive:
            self._boost_streak = 0
        if on_memory:
            speed = min(cfg.turn_hold_speed, max(cfg.low_confidence_crawl_speed, cfg.speed_min_cruise))
            reason = "turn_memory"
        elif detection.confidence < cfg.min_confidence_to_drive:
            speed = cfg.low_confidence_crawl_speed
            reason = "low_confidence_crawl"
        else:
            steer_dev = abs(wheel - cfg.wheel_center)  # 0..50
            curv_term = abs(detection.curvature) * cfg.curvature_slowdown_gain
            steer_term = steer_dev * cfg.steering_slowdown_gain
            # Far-field bearing: a corner shows up at the lookahead before the wheel turns, so
            # braking on it slows the car BEFORE the turn-in instead of in the middle of it.
            head_term = abs(head) * cfg.heading_slowdown_gain
            # Slow in: the far field (u ~0.55..0.90) bends ~0.5 s before the corner reaches the
            # pure-pursuit point -> brake on it early, before the turn-in.
            far = abs(float(getattr(detection, "far_heading", 0.0) or 0.0))
            # Scaled by the current speed: it matters when arriving fast (brake early from a
            # straight), and does not slow the car further once it is already at corner pace.
            far_term = far * getattr(cfg, "far_slowdown_gain", 0.0) * v_frac
            # Fast out: a higher top speed only on a verified straight (far field straight, near
            # field aligned, high confidence, no latched turn).
            straight_ok = (
                detection.confidence >= getattr(cfg, "boost_min_conf", 1.1)
                and far < getattr(cfg, "boost_max_far_heading", 0.0)
                and abs(head) < 0.12
                and abs(detection.curvature) < 0.30
                and self._turn_dir == 0
            )
            top = max(cfg.speed_max_straight, getattr(cfg, "speed_max_boost", 0.0)) if straight_ok else cfg.speed_max_straight
            self._far_straight = straight_ok
            self._boost_streak = self._boost_streak + 1 if straight_ok else 0
            # Reduce speed smoothly on curves & large steering angles
            target_speed = top - curv_term - steer_term - head_term - far_term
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
                speed = float(np.clip(target_speed * conf_scale, cfg.speed_min_cruise, top))
            reason = "autonomous_turn" if self._turn_dir != 0 else "autonomous"

        if not math.isfinite(speed):
            speed = 0.0
        # Live speed dial (web UI): read every frame so a change applies without a restart
        speed *= self.speed_scale
        speed = self._shape_speed(speed, dt)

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
