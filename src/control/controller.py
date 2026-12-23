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

    def speed_range(self) -> tuple[float, float]:
        c = self.cfg
        top = max(c.speed_max_straight, float(getattr(c, "speed_max_boost", 0.0)))
        return (c.speed_min_cruise * self.speed_scale, top * self.speed_scale)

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


# ======================================================================
# Racing controller for the perspective corridor tracker (max clean laps / minute)
# ======================================================================


def _median3(buf: list[float], x: float) -> float:
    buf.append(float(x))
    if len(buf) > 3:
        buf.pop(0)
    return sorted(buf)[len(buf) // 2]


class RacingController(Controller):
    """Delay-tolerant racing controller (uses ``lateral_offset``, ``lookahead`` and ``turn``).

    All steering math is signed, ``-100 .. +100`` (0 = straight, +-100 = full lock); it becomes the
    assignment's 0..100 wheel only at the output (``50 + 0.5 * signed``).

    - blended error ``e = w * near + (1 - w) * lookahead`` (image half-widths), median-of-3
    - progressive P, zoned + bled integral, low-passed and capped D (cleared on any lost frame)
    - corner cue (``turn``): below ``r_curve_feed_from`` it only brakes; above it the turn is
      committed (steering floor ``r_commit_floor * feed``, slew ``r_commit_slew`` %/s) and held for
      up to ``r_turn_hold_s`` through frames that do not show the corner
    - a cue the lane itself contradicts is ignored (``r_turn_veto_*``)
    - corner lock: full lock while the lane ahead leans into a seen (or visibly bent) corner
    - speed: brake on steering, error and the curve ahead; ramped exit; never below 0
    - dropout: hold steering at ``r_lost_speed`` for ``r_lost_hold_s``, then stop; restart only after
      ``r_start_confirm_frames`` consecutive valid frames
    - optional ``reverse_recovery_enabled`` (OFF by default): one short bounded reverse after a stop
    """

    def __init__(self, config: ControlConfig | None = None, live: bool = False) -> None:
        self.cfg = config or ControlConfig()
        self.live = bool(live)
        self.reset()

    def reset(self) -> None:
        self._e_buf: list[float] = []
        self._sev_buf: list[float] = []
        self._prev_e: float | None = None
        self._d_f = 0.0
        self._integral = 0.0
        self._wheel_signed = 0.0
        self._speed = 0.0
        self._lost_t = 0.0
        self._valid_streak = 0
        self._moving = False
        self._reset_turns()
        self._loop_dir = 0.0         # which way this course turns: + right, - left (sum of full turns)
        self._far_ratio = 0.4        # lookahead / near offset of a straight lane beside the car
        self._recovery = ""          # "" | "BRAKE" | "REVERSE" | "SETTLE"
        self._recovery_t = 0.0
        self._recovery_used = False
        self._recovery_dir = 0
        self._good_t = 0.0
        self.terms: dict[str, float] = {}
        self.state = "WAIT"

    def _reset_turns(self) -> None:
        self._lock_dir = 0
        self._lead_dir = 0
        self._lead_frames = 0
        self._cue_age = {1: math.inf, -1: math.inf}  # seconds since a corner was seen each way
        self._hold_left = 0.0
        self._hold_dir = 0
        self._hold_out = 0.0          # how long the lane has looked straight again during a held turn
        self._hold_level = 0.0
        self._spent_dir = 0    # turn just released by the lock: may not be held again
        self._unwind_dir = 0   # side the wheel is unwinding from (fast)
        self._approach_dir = 0        # corner coming up that way ...
        self._approach_left = 0.0     # ... seconds the approach line is still held
        self._approach_level = 0.0    # share of the shift that is built up (signed: + = to the left)
        self._lock_age = 0.0           # seconds since the lock latched
        self._lock_shown = True        # its corner has come into view (a lock at the mat's end is earlier)
        self._lock_fresh = True       # latched on a new corner, not again on the one just finished
        self._full_time = 0.0         # seconds at full lock in the present direction
        self._full_dir = 0
        self._release_age = {1: math.inf, -1: math.inf}  # seconds since the lock let go each way
        self._peak = 0.0              # most extreme signed wheel of the present / last turn
        self._peak_age = math.inf     # seconds since that turn was last steered

    @property
    def speed_scale(self) -> float:
        pct = float(getattr(self.cfg, "autonomous_speed_scale", 100.0))
        return float(np.clip(pct if math.isfinite(pct) else 100.0, 0.0, 100.0)) / 100.0

    def speed_range(self) -> tuple[float, float]:
        return (self._p("r_min_speed", 25.0) * self.speed_scale, self._p("r_max_speed", 100.0) * self.speed_scale)

    def _p(self, name: str, default: float) -> float:
        # Read live from the shared config every frame (web dials apply without a restart);
        # optional real-car values are ``live_r_*`` overrides on the same object.
        if self.live:
            v = getattr(self.cfg, "live_" + name, None)
            if v is not None:
                return float(v)
        return float(getattr(self.cfg, name, default))

    def _slew(self, target: float, rate_pct_s: float, dt: float) -> float:
        step = rate_pct_s * dt
        self._wheel_signed = float(np.clip(target, self._wheel_signed - step, self._wheel_signed + step))
        return self._wheel_signed

    def _command(self, speed: float, reason: str, error: float = 0.0, stop: bool = False,
                 allow_reverse: bool = False) -> ControlCommand:
        c = self.cfg
        wheel = float(np.clip(50.0 + 0.5 * self._wheel_signed, c.wheel_min, c.wheel_max))
        return ControlCommand(wheel=wheel, speed=speed, steering_error=error, safety_stop=stop, reason=reason,
                              allow_reverse=allow_reverse).clamped()

    def compute(self, detection: LaneDetection, dt: float) -> ControlCommand:
        dt = max(1e-3, min(float(dt), 0.25))
        valid = bool(getattr(detection, "found", True)) and detection.confidence >= self._p("r_min_conf", 0.25)
        if self._recovery:
            cmd = self._recover(valid, dt)
            if cmd is not None:
                return cmd
        if not valid:
            return self._dropout(dt)
        self._lost_t = 0.0
        self._valid_streak += 1

        near = float(np.clip(detection.lateral_offset, -1.0, 1.0))
        look = float(np.clip(getattr(detection, "lookahead", detection.heading_error), -1.0, 1.0))
        cue = float(np.clip(getattr(detection, "turn", 0.0), -1.0, 1.0))

        # ---------------- steering (signed, -100 .. +100) ----------------
        room = {-1: getattr(detection, "left_clearance", None), 1: getattr(detection, "right_clearance", None)}
        edge = float(getattr(detection, "mat_end", 0.0)), int(getattr(detection, "mat_side", 0))
        lock = self._corner_lock(near, look, cue, room, edge, dt)
        w = self._p("r_near_weight", 0.5)
        outward, ahead = self._approach(near, look, cue, lock, room, edge, w, dt)
        turning = lock or (self._hold_dir if self._hold_left > 0.0 else 0)
        beside_me = near
        if turning and near * turning < 0.0:
            # cutting inside a corner with room left is no reason to steer against the corner
            clear, seen = self._p("r_turn_near_clear", 0.0), room[turning]
            if clear > 0.0 and seen is not None and seen >= clear:
                beside_me = self._p("r_turn_near_share", 1.0) * near
        lane_e = _median3(self._e_buf, w * beside_me + (1.0 - w) * ahead)
        e = lane_e + outward
        zone, bleed, i_max = self._p("r_int_zone", 0.25), self._p("r_int_bleed_s", 0.5), self._p("r_int_max", 0.5)
        beside = abs(cue) < 0.1 and abs(look - self._far_ratio * near) <= self._p("r_int_bend", 0.0)
        if (abs(e) <= zone or beside) and not lock and self._approach_left <= 0.0:  # a straight, also far off its middle
            self._integral = float(np.clip(self._integral + e * dt, -i_max, i_max))
        else:
            self._integral *= max(0.0, 1.0 - dt / max(1e-3, bleed))
        de = 0.0 if self._prev_e is None else (lane_e - self._prev_e) / dt  # (a new line is no movement)
        self._prev_e = lane_e
        a = self._p("r_d_alpha", 0.7)
        self._d_f = a * de + (1.0 - a) * self._d_f
        d_lim = self._p("r_d_limit", 30.0)
        kp = self._p("r_kp", 58.0)
        calm = self._p("r_straight_calm", 0.0)
        if calm > 0.0 and not turning and not self._approach_level:  # the same wheel moves a fast car sooner
            top = max(1.0, self._p("r_max_speed", 100.0) * self.speed_scale)
            kp *= 1.0 - calm * min(1.0, self._speed / top)
        p_term = kp * e * (1.0 + self._p("r_prog", 0.7) * abs(e))
        i_term = self._p("r_ki", 29.0) * self._integral
        d_term = float(np.clip(self._p("r_kd", 25.0) * self._d_f, -d_lim, d_lim))
        target = p_term + i_term + d_term
        # On a straight the way to the outside is a gentle one (after a bend that way the lane itself turns)
        if self._approach_level and self._release_age[-self._approach_dir] >= self._p("r_approach_counter_s", 0.0):
            out, most = (1.0 if self._approach_level > 0.0 else -1.0), self._p("r_approach_limit", 100.0)
            target = out * min(target * out, most)

        commit = self._p("r_curve_feed_from", 0.40)
        if self._spent_dir and cue * self._spent_dir < commit:
            self._spent_dir = 0
        curv = self._veto(self._held_curvature(cue, look, dt, near), near, look)
        committed = abs(curv) >= commit
        feed = 0.0
        if committed:
            feed = self._p("r_curve_gain", 100.0) * curv
            floor = self._p("r_commit_floor", 1.6) * feed
            target = max(target + feed, floor) if feed > 0.0 else min(target + feed, floor)
        if lock:
            target = lock * 100.0
        target = float(np.clip(target, -100.0, 100.0))
        if self._unwind_dir and (lock or self._wheel_signed * self._unwind_dir <= target * self._unwind_dir):
            self._unwind_dir = 0
        fast = bool(committed or lock or self._unwind_dir)
        steer = self._slew(target, self._p("r_commit_slew", 2000.0) if fast else self._p("r_slew", 600.0), dt)
        self._note_turn(bool(committed or lock), steer, dt)
        self.terms = {"p": p_term, "i": i_term, "d": d_term, "feed": feed, "target": target}

        if not self._moving and self._valid_streak < int(self._p("r_start_confirm_frames", 3)):
            self.state, self._speed = "CONFIRM", 0.0  # steer already, drive once the lane is steady
            return self._command(0.0, "start_confirm", e)
        self._moving = True
        self._good_t += dt
        if self._good_t >= 2.0:
            self._recovery_used = False  # back to normal driving: a later loss is a new event
        self.state = "LOCK" if lock else ("COMMIT" if committed else "TRACK")

        # ---------------- speed ----------------
        sev = _median3(self._sev_buf, max(abs(look), abs(look - near), abs(curv), abs(cue)))
        b0, b1 = self._p("r_brake_from", 0.25), self._p("r_brake_to", 0.60)
        slow = max(abs(steer) / 100.0, min(1.0, abs(e) / max(1e-3, self._p("r_slow_error", 1.2))),
                   float(np.clip((sev - b0) / max(1e-3, b1 - b0), 0.0, 1.0)))
        vmax, vmin = self._p("r_max_speed", 100.0), self._p("r_min_speed", 25.0)
        speed = (vmax - (vmax - vmin) * slow) * self.speed_scale
        if speed > self._speed:  # brake at once, ramp up
            speed = min(speed, max(self._speed, vmin * self.speed_scale) + self._p("r_speed_rise_per_s", 150.0) * dt)
        self._speed = speed
        reason = {"LOCK": "corner_lock", "COMMIT": "curve_commit"}.get(self.state, "autonomous")
        return self._command(speed, reason, e)

    # ------------------------------------------------------------------ corner logic
    def _approach(self, near: float, look: float, cue: float, lock: int, room: dict, edge: tuple, w: float,
                  dt: float) -> tuple[float, float]:
        """``(error shift, lookahead to steer by)`` while a corner is seen but not yet turned into.

        The car's turning circle is wider than a hairpin's centre line, so it should arrive a little on
        the OUTSIDE of the lane: at most ``r_approach_outside`` (near offset), never when it is there
        already, and only while the outer border is seen with room to spare. Straights: the middle."""
        target = self._p("r_approach_outside", 0.0)
        commit = self._p("r_curve_feed_from", 0.40)
        line = -self._loop_side() * self._p("r_loop_outside", 0.0)
        if target <= 0.0:
            return (0.0 if lock else line), look
        d = 1 if cue > 0.0 else -1
        if lock or abs(cue) >= commit or self._hold_left > 0.0:  # turn in now
            self._approach_left = self._approach_level = 0.0
            return (0.0 if lock else line), look
        seen = abs(cue) >= self._p("r_approach_cue", 0.08)
        side = self._edge_side(edge, self._p("r_approach_edge", 0.0))
        if not seen and side:
            seen, d = True, side
        loop = self._loop_side()
        against = bool(loop) and (seen and d == -loop or
                                  self._release_age[-loop] < self._p("r_approach_counter_s", 0.0))
        if against and self._p("r_approach_counter_s", 0.0) > 0.0:
            # A bend against the course's direction is an open one, a tight turn follows: already take the
            # line for that one (it is this bend's inside)
            seen, d = True, loop
            target = max(target, self._p("r_approach_counter_outside", 0.0))
        if seen:
            if d != self._approach_dir:
                self._approach_left = 0.0
            self._approach_dir, self._approach_left = d, self._p("r_approach_hold_s", 0.4)
        elif self._approach_left > 0.0:
            self._approach_left -= dt
        if self._approach_left <= 0.0:
            self._approach_level = 0.0
            return line, look
        d = self._approach_dir
        outer = room[-d]  # a border that is not seen may be right beside the car
        clear, keep = self._p("r_approach_clear", 0.0), self._p("r_approach_keep", 0.0)
        safe = outer is not None and outer >= clear
        if against and not safe and 0.0 < keep <= (outer or 0.0) and self._approach_level * d < 0.0:
            # The short link between two bends: no farther out, but there is no room to swing back in either
            safe, target = True, min(target, max(0.0, near * d))
        # just out of a corner and still outside: back to the middle first (from the inside, this is the way)
        settled = (min(self._release_age.values()) >= self._p("r_recenter_s", 0.0)
                   or near * d <= self._p("r_recenter_to", 0.15) or against)
        if self._release_age[d] < 0.6 and self._edge_side(edge, 1.3 * self._p("r_lock_edge", 0.0)) == d:
            settled = False  # that lock was for this very corner: no second swing to the outside
        share = float(np.clip((target + 0.1 - near * d) / 0.1, 0.0, 1.0)) if safe and settled else 0.0
        ramp = self._p("r_approach_ramp_s", 0.0)
        level = max(0.0, -d * self._approach_level)
        level = min(share, level + dt / ramp) if ramp > 0.0 else share
        self._approach_level = -d * level
        # the car settles where w * near + (1 - w) * far_ratio * near equals the shift: on ``target``
        gain = w + (1.0 - w) * self._far_ratio
        # From here on the lane ahead leans into the corner: that does not pull the car inside yet.
        # Farther away it is still straight, and shows the car's own angle: that keeps the change calm.
        far = edge[0] > self._p("r_approach_far", 0.0) > 0.0 and abs(cue) < self._p("r_approach_cue", 0.08)
        ahead = d * min(look * d, self._far_ratio * near * d) if level > 0.0 and not far else look
        return -d * gain * target * level, ahead

    def _loop_side(self) -> int:
        """The way the course goes round, once known: +1 clockwise, -1 the other way, 0 = not yet."""
        return int(math.copysign(1.0, self._loop_dir)) if abs(self._loop_dir) >= 0.3 else 0

    def _edge_side(self, edge: tuple, within: float) -> int:
        """Direction of the corner before the mat's end if that is at most ``within`` lane widths ahead.
        Where the mat goes on both ways, the hard corner goes the way the course goes round."""
        return (edge[1] or self._loop_side()) if 0.0 < edge[0] <= within else 0

    def _note_turn(self, turning: bool, steer: float, dt: float) -> None:
        """Remember the most extreme wheel of a confirmed turn (``_dropout`` holds it) and the way the
        course goes round."""
        if turning:
            if abs(steer) >= 95.0:
                self._loop_dir = float(np.clip(self._loop_dir + math.copysign(dt, steer), -5.0, 5.0))
            if self._peak * steer < 0.0 or self._peak_age > self._p("r_peak_memory_s", 0.0):
                self._peak = 0.0
            if abs(steer) > abs(self._peak):
                self._peak = steer
            self._peak_age = 0.0
        else:
            self._peak_age += dt

    def _corner_lock(self, near: float, look: float, cue: float, room: dict, edge: tuple, dt: float) -> int:
        """Direction of the full-lock latch (+1 right, -1 left, 0 none)."""
        on = self._p("r_lock_look", 0.45)
        if on <= 0.0:
            return 0
        for d in (1, -1):
            seen = cue * d >= self._p("r_lock_cue", 0.15) or (look - near) * d >= self._p("r_lock_bend", 0.30)
            self._cue_age[d] = 0.0 if seen else self._cue_age[d] + dt
        # The car's own angle shifts the whole lane sideways, near and far alike: without it, near is
        beside = (near - look) / (1.0 - self._far_ratio)
        lead = (1 if look > 0.0 else -1) if abs(look) >= on else 0
        lock_edge = self._p("r_lock_edge", 0.0)
        side = self._edge_side(edge, lock_edge)
        at_edge = bool(side) and beside * side >= self._p("r_lock_outside", 0.4) and look * side >= 0.2
        if at_edge:  # outside, and the mat ends right ahead: every further inch is missing in the turn
            lead = side
        self._lead_frames = self._lead_frames + 1 if lead and lead == self._lead_dir else int(lead != 0)
        self._lead_dir = lead
        armed = bool(lead) and self._lead_frames >= int(self._p("r_lock_frames", 2)) and (
            at_edge or self._cue_age[lead] <= self._p("r_lock_cue_window_s", 0.6))
        wall = self._p("r_lock_wall", 0.0)

        def walled(side: int) -> bool:
            """The border on that side is right beside the car and the lane lies on the other side."""
            return (wall > 0.0 and room[side] is not None and room[side] < wall and near * side <= -0.5
                    and cue * side < self._p("r_lock_cue", 0.15))

        # the mat's end is still too far for this corner: the car is only turned toward the outside
        waits = 0.0 < lock_edge < edge[0] and self._edge_side(edge, edge[0]) == lead
        armed = armed and not walled(lead) and not waits
        for k in self._release_age:
            self._release_age[k] += dt
        full = (1 if self._wheel_signed > 0.0 else -1) if abs(self._wheel_signed) >= 98.0 else 0
        self._full_time = self._full_time + dt if full and full == self._full_dir else 0.0
        self._full_dir = full
        self._lock_age += dt
        d = self._lock_dir
        # A new corner's lock lasts at least r_lock_min_s: the first dashes past the apex look like the
        # exit long before the car, turning with its delay, has come round.
        # (The time counts from full lock; the wheel needs a few frames to get there.)
        least = self._p("r_lock_min_s", 0.0)
        guarded = bool(d) and self._lock_fresh and least > 0.0 and (
            self._full_time < least if full == d else self._lock_age < 0.25)
        # ... and while the mat's end is still right ahead or the lane (seen from beside its middle) still
        # leans into the corner: hardly at all at first when the lock came from the mat's end
        if d:
            bend = (look - self._far_ratio * near) * d
            self._lock_shown = self._lock_shown or bend >= self._p("r_lock_bend", 0.30)
            lean = self._p("r_lock_lean", 0.0) * (1.0 if self._lock_shown else 0.4)
            guarded = guarded or 0.0 < lean <= bend or (
                not self._lock_shown and self._edge_side(edge, 1.3 * lock_edge) == d)
        # a car that cut inside sees the whole lane shifted away from the turn: count part of it
        ahead = look * d + self._p("r_lock_inside", 0.33) * max(0.0, -near * d)
        if d and ((ahead < self._p("r_lock_release", 0.40) and not guarded) or (armed and lead == -d) or walled(d)):
            self._lock_dir = 0
            self._release_age[d] = 0.0
            self._spent_dir = self._unwind_dir = d
            if self._hold_dir == d:
                self._hold_left = 0.0
        if not self._lock_dir and armed:
            self._lock_dir = lead
            self._lock_fresh = self._release_age[lead] >= 0.5
            self._lock_age, self._lock_shown = 0.0, self._edge_side(edge, 1.3 * lock_edge) != lead
            if lead == self._spent_dir:
                self._spent_dir = 0
        return self._lock_dir

    def _held_curvature(self, cue: float, look: float, dt: float, near: float = 0.0) -> float:
        """The detector's cue, or a committed turn held for up to ``r_turn_hold_s`` at its peak."""
        hold_s, commit = self._p("r_turn_hold_s", 0.2), self._p("r_curve_feed_from", 0.40)
        if hold_s <= 0.0:
            return cue
        d = 1 if cue > 0.0 else -1
        if abs(cue) >= commit:
            if d == self._spent_dir:
                return cue  # the lock just finished this turn: act on this frame only
            if d != self._hold_dir or self._hold_left <= 0.0:
                self._hold_level = 0.0
            self._hold_dir, self._hold_left, self._hold_out = d, hold_s, 0.0
            self._hold_level = max(self._hold_level, abs(cue))
            return cue
        if self._hold_left <= 0.0:
            return cue
        self._hold_left -= dt
        # (r_turn_hold_far: the car's own angle, which moves near and far alike, is taken out of the look)
        ahead = look - self._p("r_turn_hold_far", 0.0) * near
        straight = ahead * self._hold_dir < self._p("r_turn_hold_exit", 0.15)
        self._hold_out = self._hold_out + dt if straight else 0.0
        if self._hold_out > self._p("r_turn_hold_exit_s", 0.0):
            self._hold_left = 0.0  # the lane ahead is straight again (or lies the other way)
            return cue
        return self._hold_dir * self._hold_level

    def _veto(self, curv: float, near: float, look: float) -> float:
        """0 for a turn cue that the lane itself contradicts."""
        if curv == 0.0:
            return curv
        d = 1 if curv > 0.0 else -1
        off, ahead = near * d, look * d
        side, bend = self._p("r_turn_veto_side", 0.35), self._p("r_turn_veto_bend", 0.30)
        away = bend > 0.0 and ahead <= -bend / 3.0 and ahead - off <= -bend
        if away or (side > 0.0 and min(off, ahead) <= -side):
            # (live: a car still wide out of the last corner turns in as soon as it is back, not never)
            if self._hold_dir == d and (away or self._p("r_turn_hold_far", 0.0) <= 0.0):
                self._hold_left = 0.0
            return 0.0
        return curv

    # ------------------------------------------------------------------ lane lost
    def _dropout(self, dt: float) -> ControlCommand:
        self._valid_streak = 0
        self._prev_e = None  # never differentiate across a gap
        self._d_f = 0.0
        self._integral *= 0.9
        self._approach_left = 0.0
        self._e_buf.clear()
        self._sev_buf.clear()
        self._good_t = 0.0
        self._hold_left = max(0.0, self._hold_left - dt)
        self._lead_dir = self._lead_frames = 0  # a corner lock stays: the wheel is held anyway
        for d in self._cue_age:
            self._cue_age[d] += dt
        self._lost_t += dt
        self._peak_age += dt
        memory = self._p("r_peak_memory_s", 0.0)
        if memory > 0.0 and self._peak and self._peak_age <= self._lost_t + memory:
            # lost in (or right after) a turn: the lane is round the corner, so turn as hard as this
            # turn ever asked for; on a straight there is no turn to remember and the wheel stays
            self._slew(self._peak, self._p("r_commit_slew", 2000.0), dt)
        if self._moving and self._lost_t <= self._p("r_lost_hold_s", 0.4):
            self.state = "LOST_HOLD"
            self._speed = self._p("r_lost_speed", 1.0)
            return self._command(self._speed, "lost_hold")
        was_driving = self._moving
        self._moving = False
        self._speed = 0.0
        if was_driving and self._start_recovery():
            return self._recover(False, dt)
        self._reset_turns()
        self.state = "STOP"
        self._slew(0.0, 600.0, dt)
        return self._command(0.0, "lane_lost", stop=True)

    # ------------------------------------------------------------------ optional reverse recovery
    def _start_recovery(self) -> bool:
        """Only with the explicit opt-in, only right after driving, once per loss."""
        if getattr(self.cfg, "reverse_recovery_enabled", False) is not True or self._recovery_used:
            return False
        self._recovery_used = True
        self._recovery, self._recovery_t = "BRAKE", 0.0
        self._recovery_dir = 1 if self._wheel_signed > 5.0 else (-1 if self._wheel_signed < -5.0 else 0)
        return True

    def _recover(self, valid: bool, dt: float) -> ControlCommand | None:
        """BRAKE -> REVERSE (bounded) -> SETTLE. Returns None once normal control takes over."""
        if getattr(self.cfg, "reverse_recovery_enabled", False) is not True:
            return self._end_recovery()  # switched off mid-manoeuvre: stop at once
        pause = self._p("reverse_recovery_pause_s", 0.12)
        self._valid_streak = self._valid_streak + 1 if valid else 0
        if self._recovery == "BRAKE" and self._recovery_t >= pause:
            self._recovery, self._recovery_t = "REVERSE", 0.0
        if self._recovery == "REVERSE":
            max_s = min(0.7, self._p("reverse_recovery_max_s", 0.7))
            if self._valid_streak >= 2 or self._recovery_t + dt > max_s + 1e-6:
                self._recovery, self._recovery_t = "SETTLE", 0.0
            else:
                self._recovery_t += dt
                self.state = "REVERSE"
                self._wheel_signed = -self._recovery_dir * self._p("reverse_recovery_steer", 40.0)
                speed = -float(np.clip(self._p("reverse_recovery_speed", 25.0), 0.0, 100.0))
                return self._command(speed, "reverse_recovery", allow_reverse=True)
        if self._recovery == "SETTLE" and self._recovery_t >= pause:
            return self._end_recovery()
        self._recovery_t += dt
        self.state = "RECOVER_" + self._recovery
        if self._recovery == "SETTLE":
            self._wheel_signed = 0.0
        return self._command(0.0, "recovery_pause", stop=True)

    def _end_recovery(self) -> None:
        used = self._recovery_used
        self.reset()
        self._recovery_used = used  # still one attempt until the car has driven normally again
        self._lost_t = math.inf


def build_controller(cfg: ControlConfig, live: bool = False) -> Controller:
    """Controller factory: ``control.controller`` = ``racing`` (default) | ``classic``.
    ``live=True`` (physical car) applies the ``live_r_*`` preset."""
    if str(getattr(cfg, "controller", "racing")).lower() == "classic":
        return AutonomousController(cfg)
    return RacingController(cfg, live=live)
