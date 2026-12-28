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
    - sharp apex reached off the middle (``r_apex_end``): no steering away from the corner, and a car on its
      inside may lock on the inside-corrected lane ahead; never while the inner border still runs beside it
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
        self._apex = {1: 0, -1: 0}    # frames in a row that show a sharp corner to that side
        self._looks: list[float] = []  # lane ahead in the last three frames
        self._cue_age = {1: math.inf, -1: math.inf}  # seconds since a corner was seen each way
        self._hold_left = 0.0
        self._hold_dir = 0
        self._hold_level = 0.0
        self._spent_dir = 0    # turn just released by the lock: may not be held again
        self._unwind_dir = 0   # side the wheel is unwinding from (fast)
        self._out_time = 0.0           # seconds the lane ahead has looked like the way out of the corner
        self._lock_age = 0.0           # seconds since the lock latched
        self._lock_early = False      # latched by the sharp-apex rule, not yet confirmed by the lane ahead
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
        valid = detection.found and detection.confidence >= self._p("r_min_conf", 0.25)
        if self._recovery:
            cmd = self._recover(valid, dt)
            if cmd is not None:
                return cmd
        if not valid:
            return self._dropout(dt)
        self._lost_t = 0.0
        self._valid_streak += 1

        near = float(np.clip(detection.lateral_offset, -1.0, 1.0))
        look = float(np.clip(detection.lookahead, -1.0, 1.0))
        cue = float(np.clip(detection.turn, -1.0, 1.0))
        end = float(np.clip(detection.path_end_x, -1.0, 1.0))

        # ---------------- steering (signed, -100 .. +100) ----------------
        wall = {1: detection.inner_wall_right, -1: detection.inner_wall_left}
        apex = self._sharp_apex(near, look, end, wall)
        lock = self._corner_lock(near, look, cue, apex, wall, dt, detection.detection_mode == "dash",
                                 {1: detection.outer_ahead_right, -1: detection.outer_ahead_left}, detection.confidence)
        w = self._p("r_near_weight", 0.5)
        e = _median3(self._e_buf, w * near + (1.0 - w) * look)  # the middle of the lane, always
        zone, bleed, i_max = self._p("r_int_zone", 0.25), self._p("r_int_bleed_s", 0.5), self._p("r_int_max", 0.5)
        beside = abs(cue) < 0.1 and abs(look - self._far_ratio * near) <= self._p("r_int_bend", 0.0)
        if (abs(e) <= zone or beside) and not lock:  # a straight, also far off its middle
            self._integral = float(np.clip(self._integral + e * dt, -i_max, i_max))
        else:
            self._integral *= max(0.0, 1.0 - dt / max(1e-3, bleed))
        de = 0.0 if self._prev_e is None else (e - self._prev_e) / dt
        self._prev_e = e
        a = self._p("r_d_alpha", 0.7)
        self._d_f = a * de + (1.0 - a) * self._d_f
        d_lim = self._p("r_d_limit", 30.0)
        kp = self._p("r_kp", 58.0)
        calm = self._p("r_straight_calm", 0.0)
        if calm > 0.0 and not lock and self._hold_left <= 0.0:  # the same wheel moves a fast car sooner
            top = max(1.0, self._p("r_max_speed", 100.0) * self.speed_scale)
            kp *= 1.0 - calm * min(1.0, self._speed / top)
        p_term = kp * e * (1.0 + self._p("r_prog", 0.7) * abs(e))
        i_term = self._p("r_ki", 29.0) * self._integral
        d_term = float(np.clip(self._p("r_kd", 25.0) * self._d_f, -d_lim, d_lim))
        target = p_term + i_term + d_term

        commit = self._p("r_curve_feed_from", 0.40)
        if self._spent_dir and cue * self._spent_dir < commit:
            self._spent_dir = 0
        curv = self._veto(self._held_curvature(cue, look, dt), near, look, end, wall)
        committed = abs(curv) >= commit
        feed = 0.0
        if committed:
            feed = self._p("r_curve_gain", 100.0) * curv
            floor = self._p("r_commit_floor", 1.6) * feed
            target = max(target + feed, floor) if feed > 0.0 else min(target + feed, floor)
        if lock:
            target = lock * 100.0
        elif apex and not committed:  # do not steer out of the corner to get back to the middle first
            target = apex * max(target * apex, 0.0)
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
    def _note_turn(self, turning: bool, steer: float, dt: float) -> None:
        """Remember the most extreme wheel of a confirmed turn (``_dropout`` holds it)."""
        if turning:
            if self._peak * steer < 0.0 or self._peak_age > self._p("r_peak_memory_s", 0.0):
                self._peak = 0.0
            if abs(steer) > abs(self._peak):
                self._peak = steer
            self._peak_age = 0.0
        else:
            self._peak_age += dt

    def _sharp_apex(self, near: float, look: float, end: float, wall: dict[int, bool]) -> int:
        """Side (+1 right, -1 left, 0 none) of a sharp corner whose apex the car is just reaching.

        In two frames running the traced path leaves the picture to that side and the lane ahead lies far over from
        the lane beside the car, and it is swinging there quickly (in a wide curve it hardly moves). Never while the
        inner border still runs beside the car: turning in then would cut across it."""
        on = self._p("r_apex_end", 0.0)
        self._looks = [*self._looks[-2:], look]
        swing = look - self._looks[0] if len(self._looks) == 3 else 0.0
        for d in (1, -1):
            sharp = on > 0.0 and end * d >= on and (look - near) * d >= self._p("r_lock_look", 0.45)
            self._apex[d] = self._apex[d] + 1 if sharp else 0
            # (just out of a corner the other way this may still be the tail of that one)
            if (self._apex[d] >= 2 and swing * d >= 0.10 and not wall[d]
                    and self._lock_dir != -d and self._release_age[-d] >= 0.5):
                return d
        return 0

    def _corner_lock(self, near: float, look: float, cue: float, apex: int, wall: dict[int, bool],
                     dt: float, dashes: bool = True, facing: dict[int, bool] | None = None, conf: float = 1.0) -> int:
        """Direction of the full-lock latch (+1 right, -1 left, 0 none)."""
        on = self._p("r_lock_look", 0.45)
        if on <= 0.0:
            return 0
        for d in (1, -1):
            seen = cue * d >= self._p("r_lock_cue", 0.15) or (look - near) * d >= self._p("r_lock_bend", 0.30)
            self._cue_age[d] = 0.0 if seen else self._cue_age[d] + dt
        lead = (1 if look > 0.0 else -1) if abs(look) >= on else 0
        self._lead_frames = self._lead_frames + 1 if lead and lead == self._lead_dir else int(lead != 0)
        self._lead_dir = lead
        armed = bool(lead) and self._lead_frames >= int(self._p("r_lock_frames", 2)) and (
            self._cue_age[lead] <= self._p("r_lock_cue_window_s", 0.6))
        # A car on the inside of the corner sees the whole lane shifted away from the turn: count part of it.
        # Such a lock is provisional until the lane ahead alone confirms it.
        inside = self._p("r_lock_inside", 0.33)
        early = not armed and apex != 0 and near * apex < 0.0 and (look - inside * near) * apex >= on
        if early:
            lead, armed = apex, True
        elif armed and lead == self._lock_dir:
            self._lock_early = False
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
        guarded = bool(d) and self._lock_fresh and not self._lock_early and least > 0.0 and (
            self._full_time < least if full == d else self._lock_age < 0.25)
        # Half way round a hairpin the lane is hardly in view, and what is seen may be a mark beside it: a doubtful
        # sighting neither ends this turn nor starts one the other way (a lane not seen at all still stops the car).
        if d and conf < self._p("r_lock_sure", 0.0) and self._full_time < self._p("r_lock_sure_s", 2.0):
            guarded, armed = True, armed and lead == d
        ahead = look * d + inside * max(0.0, -near * d)
        out = ahead < self._p("r_lock_release", 0.40) and not guarded
        # Half way round a hairpin only borders are in view and the lane ahead can look straight for a moment:
        # the dashes show the way out at once, borders alone only if they keep showing it.
        self._out_time = self._out_time + dt if d and out else 0.0
        if out and not dashes and not self._lock_early and self._out_time <= self._p("r_lock_border_s", 0.0):
            out = False
        # Nor is a corner finished while its outer border still crosses the whole picture in front of the car.
        if out and facing and facing.get(d) and self._out_time <= self._p("r_lock_facing_s", 0.0):
            out = False
        done = out or (self._lock_early and wall.get(d, False))
        if d and (done or (armed and lead == -d)):
            self._lock_dir = 0
            self._release_age[d] = 0.0
            self._spent_dir = self._unwind_dir = d
            if self._hold_dir == d:
                self._hold_left = 0.0
        if not self._lock_dir and armed:
            self._lock_dir, self._lock_early = lead, early
            self._lock_fresh = self._release_age[lead] >= 0.5
            self._lock_age = 0.0
            if lead == self._spent_dir:
                self._spent_dir = 0
        return self._lock_dir

    def _held_curvature(self, cue: float, look: float, dt: float) -> float:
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
            self._hold_dir, self._hold_left = d, hold_s
            self._hold_level = max(self._hold_level, abs(cue))
            return cue
        if self._hold_left <= 0.0:
            return cue
        self._hold_left -= dt
        if look * self._hold_dir < self._p("r_turn_hold_exit", 0.15):
            self._hold_left = 0.0  # the lane ahead is straight again (or lies the other way)
            return cue
        return self._hold_dir * self._hold_level

    def _veto(self, curv: float, near: float, look: float, end: float = 0.0,
              wall: dict[int, bool] | None = None) -> float:
        """0 for a turn cue that the lane itself contradicts."""
        if curv == 0.0:
            return curv
        d = 1 if curv > 0.0 else -1
        off, ahead = near * d, look * d
        side, bend = self._p("r_turn_veto_side", 0.35), self._p("r_turn_veto_bend", 0.30)
        away = bend > 0.0 and ahead <= -bend / 3.0 and ahead - off <= -bend
        path = self._p("r_apex_end", 0.0) > 0.0 and ahead <= -0.15 and end * d <= -0.40
        if away or path or (side > 0.0 and min(off, ahead) <= -side):
            if self._hold_dir == d:
                self._hold_left = 0.0
            return 0.0
        # Beside the inner border the corner has not begun until the lane ahead leans into it (the cue is kept).
        if wall and wall.get(d) and ahead < self._p("r_commit_wall_look", -1.0):
            return 0.0
        return curv

    # ------------------------------------------------------------------ lane lost
    def _dropout(self, dt: float) -> ControlCommand:
        self._valid_streak = 0
        self._prev_e = None  # never differentiate across a gap
        self._d_f = 0.0
        self._integral *= 0.9
        self._e_buf.clear()
        self._sev_buf.clear()
        self._good_t = 0.0
        self._hold_left = max(0.0, self._hold_left - dt)
        self._lead_dir = self._lead_frames = 0  # a corner lock stays: the wheel is held anyway
        self._apex = {1: 0, -1: 0}
        self._looks.clear()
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
    """The driver of every mode; ``live=True`` (physical car) applies the ``live_r_*`` preset."""
    return RacingController(cfg, live=live)
