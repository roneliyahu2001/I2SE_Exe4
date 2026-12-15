"""Unit tests verifying Ex4 steering (0-100%, 50%=straight) and forward-only speed (0-100%)."""

from __future__ import annotations

import pytest

from src.config import ControlConfig
from src.control.controller import AutonomousController
from src.interfaces import LaneDetection


def test_straight_lane_keeps_wheel_centered() -> None:
    ctrl = AutonomousController(ControlConfig())
    det = LaneDetection(lateral_offset=0.0, heading_error=0.0, curvature=0.0, confidence=0.95)
    cmd = ctrl.compute(det, dt=1 / 30.0)
    assert abs(cmd.wheel - 50.0) < 1.0
    assert 50.0 < cmd.speed <= 100.0
    assert not cmd.safety_stop


def test_lane_right_steers_above_50() -> None:
    ctrl = AutonomousController(ControlConfig())
    det = LaneDetection(lateral_offset=0.35, heading_error=0.25, curvature=0.1, confidence=0.9)
    cmd = ctrl.compute(det, dt=1 / 30.0)
    assert cmd.wheel > 52.0
    assert 0.0 <= cmd.wheel <= 100.0
    assert 0.0 <= cmd.speed <= 100.0


def test_lane_left_steers_below_50() -> None:
    ctrl = AutonomousController(ControlConfig())
    det = LaneDetection(lateral_offset=-0.35, heading_error=-0.25, curvature=0.1, confidence=0.9)
    cmd = ctrl.compute(det, dt=1 / 30.0)
    assert cmd.wheel < 48.0
    assert 0.0 <= cmd.wheel <= 100.0
    assert 0.0 <= cmd.speed <= 100.0


def test_curvature_slows_forward_speed_without_reverse() -> None:
    cfg = ControlConfig()
    straight_cmd = AutonomousController(cfg).compute(
        LaneDetection(lateral_offset=0.0, heading_error=0.0, curvature=0.0, confidence=0.95),
        dt=1 / 30.0,
    )
    curve_cmd = AutonomousController(cfg).compute(
        LaneDetection(lateral_offset=0.4, heading_error=0.5, curvature=1.2, confidence=0.95),
        dt=1 / 30.0,
    )
    assert 0.0 <= curve_cmd.speed < straight_cmd.speed <= 100.0


def test_lost_lane_triggers_safety_stop() -> None:
    cfg = ControlConfig(lost_lane_stop_frames=4, min_confidence_to_drive=0.25)
    ctrl = AutonomousController(cfg)
    lost = LaneDetection(confidence=0.05)
    for _ in range(4):
        cmd = ctrl.compute(lost, dt=1 / 30.0)
    assert cmd.safety_stop is True
    assert cmd.speed == 0.0


def test_slew_rate_limits_single_frame_spike() -> None:
    cfg = ControlConfig(max_wheel_delta_per_step=10.0, wheel_ema_alpha=1.0)
    ctrl = AutonomousController(cfg)
    det = LaneDetection(lateral_offset=1.0, heading_error=1.0, curvature=0.5, confidence=1.0)
    cmd = ctrl.compute(det, dt=1 / 30.0)
    assert cmd.wheel <= 60.5


DT = 1 / 30.0


def _det(lat: float = 0.0, head: float = 0.0, curv: float = 0.0, conf: float = 0.9, mode: str = "bev_dash") -> LaneDetection:
    return LaneDetection(lateral_offset=lat, heading_error=head, curvature=curv, confidence=conf, detection_mode=mode)


def test_proactive_slowdown_before_and_during_turn() -> None:
    """A corner seen only at the far lookahead (heading, curvature) already cuts speed."""
    cfg = ControlConfig()
    straight = AutonomousController(cfg).compute(_det(), DT).speed
    # Turn visible at the lookahead only: car still centred, wheel barely moving yet
    approach = AutonomousController(cfg).compute(_det(lat=0.0, head=0.35, curv=0.4), DT).speed
    inside = AutonomousController(cfg).compute(_det(lat=0.3, head=0.6, curv=1.0), DT).speed
    assert inside < approach < straight
    assert straight - approach >= 10.0
    assert cfg.speed_min_cruise <= inside


def test_asymmetric_speed_fast_brake_slow_accel() -> None:
    cfg = ControlConfig()
    ctrl = AutonomousController(cfg)
    for _ in range(10):
        v_straight = ctrl.compute(_det(), DT).speed
    # Corner appears: speed must drop almost fully within ONE frame
    target_corner = AutonomousController(cfg).compute(_det(lat=0.3, head=0.6, curv=1.0), DT).speed
    v_brake = ctrl.compute(_det(lat=0.3, head=0.6, curv=1.0), DT).speed
    assert v_straight - v_brake >= 0.8 * (v_straight - target_corner)
    for _ in range(6):
        v_corner = ctrl.compute(_det(lat=0.3, head=0.6, curv=1.0), DT).speed
    # A single noisy "straight" frame mid-corner must not surge the throttle
    v_spike = ctrl.compute(_det(), DT).speed
    assert v_spike - v_corner <= cfg.speed_accel_per_step + 1e-6
    # Back on a real straight, speed ramps up (faster once the straight is confirmed on several
    # frames: "fast out"), but never in one jump
    speeds = [ctrl.compute(_det(), DT).speed for _ in range(40)]
    max_step = cfg.speed_accel_per_step * cfg.exit_accel_mult
    assert all(b - a <= max_step + 1e-6 for a, b in zip(speeds, speeds[1:]))
    assert speeds[1] - speeds[0] <= cfg.speed_accel_per_step + 1e-6  # not yet confirmed straight
    assert speeds[-1] > v_corner + 15.0


def test_turn_memory_completes_turn_through_bad_frames() -> None:
    cfg = ControlConfig()
    ctrl = AutonomousController(cfg)
    left_turn = _det(lat=-0.35, head=-0.55, curv=0.9, conf=0.92)
    for _ in range(8):
        cmd = ctrl.compute(left_turn, DT)
    assert ctrl.turn_memory_active
    turning_wheel = cmd.wheel
    assert turning_wheel < 50.0 - cfg.turn_threshold_wheel

    # 5 consecutive bad frames that (wrongly) look straight / low confidence / lost
    bad = [
        _det(conf=0.30, mode="bev_corridor"),
        _det(conf=0.25, mode="bev_hold"),
        _det(lat=0.05, conf=0.20, mode="bev_hold"),
        _det(conf=0.10, mode="none"),
        _det(conf=0.35, mode="bev_corridor"),
    ]
    for det in bad:
        cmd = ctrl.compute(det, DT)
        assert cmd.wheel < 50.0 - cfg.turn_threshold_wheel, "car straightened out mid-turn"
        assert not cmd.safety_stop
        assert cmd.speed <= cfg.turn_hold_speed + 1e-6
        assert cmd.reason == "turn_memory"

    # Confident straight exit releases the latch and the wheel returns toward centre
    for _ in range(cfg.turn_release_frames + 8):
        cmd = ctrl.compute(_det(), DT)
    assert not ctrl.turn_memory_active
    assert abs(cmd.wheel - 50.0) < 6.0


def test_turn_memory_still_honours_lost_lane_safety_stop() -> None:
    cfg = ControlConfig(lost_lane_stop_frames=6)
    ctrl = AutonomousController(cfg)
    for _ in range(8):
        ctrl.compute(_det(lat=0.35, head=0.55, curv=0.9), DT)
    assert ctrl.turn_memory_active
    for _ in range(6):
        cmd = ctrl.compute(_det(conf=0.0, mode="none"), DT)
    assert cmd.safety_stop and cmd.speed == 0.0
    assert not ctrl.turn_memory_active


def test_noise_without_confirmed_turn_does_not_latch() -> None:
    cfg = ControlConfig()
    ctrl = AutonomousController(cfg)
    for k in range(12):  # alternating short wiggles never reach turn_confirm_frames
        ctrl.compute(_det(lat=0.3 if k % 2 else -0.3, head=0.4 if k % 2 else -0.4), DT)
        assert not ctrl.turn_memory_active


def test_autonomous_speed_scale_scales_straight_and_corner_speeds_live() -> None:
    """The GUI speed dial multiplies every autonomous speed, applies on the next frame (the
    controller reads the shared config) and never produces reverse."""
    cfg = ControlConfig()
    ctl = AutonomousController(cfg)
    straight = LaneDetection(confidence=0.95, detection_mode="bev_dash")
    corner = LaneDetection(confidence=0.95, detection_mode="bev_dash", heading_error=0.5, curvature=0.6)

    def settle(det: LaneDetection) -> float:
        ctl.reset()
        for _ in range(60):
            cmd = ctl.compute(det, 1 / 30)
        return cmd.speed

    full_s, full_c = settle(straight), settle(corner)
    cfg.autonomous_speed_scale = 50.0
    half_s, half_c = settle(straight), settle(corner)
    assert half_s == pytest.approx(0.5 * full_s, rel=0.03)
    assert half_c == pytest.approx(0.5 * full_c, rel=0.03)
    # Live change mid-run (no reset): next frames move toward the new target
    cfg.autonomous_speed_scale = 100.0
    for _ in range(60):
        cmd = ctl.compute(straight, 1 / 30)
    assert cmd.speed == pytest.approx(full_s, rel=0.03)
    for bad in (-50.0, float("nan"), 500.0):
        cfg.autonomous_speed_scale = bad
        assert 0.0 <= ctl.compute(straight, 1 / 30).speed <= 100.0


def test_slow_in_fast_out_far_field_braking_and_verified_straight_boost() -> None:
    """Slow in: a far-field bend cuts speed when arriving fast (before the near field turns).
    Fast out: the boost top speed unlocks only on a verified straight."""
    cfg = ControlConfig(speed_max_straight=72.0, speed_max_boost=84.0)  # shipped YAML values

    def settle(det: LaneDetection, n: int = 90) -> tuple[AutonomousController, float]:
        ctl = AutonomousController(cfg)
        for _ in range(n):
            cmd = ctl.compute(det, DT)
        return ctl, cmd.speed

    straight = LaneDetection(confidence=0.95, detection_mode="bev_dash")
    _, v_boost = settle(straight)
    assert v_boost > cfg.speed_max_straight + 5.0  # verified straight -> boost
    assert v_boost <= cfg.speed_max_boost + 1e-6
    # Same frames at corridor-level confidence: no boost
    _, v_plain = settle(LaneDetection(confidence=0.6, detection_mode="bev_corridor"))
    assert v_plain <= cfg.speed_max_straight + 1e-6

    # Arriving fast, a bend appears ONLY in the far field: speed drops within a few frames
    ctl, _ = settle(straight)
    far_bend = LaneDetection(confidence=0.95, detection_mode="bev_dash", far_heading=0.45)
    speeds = [ctl.compute(far_bend, DT).speed for _ in range(4)]
    assert speeds[-1] < v_boost - 20.0
    assert all(abs(ctl.compute(far_bend, DT).wheel - 50.0) < 1.0 for _ in range(2))  # no steering yet

    # At corner pace the far term is scaled down by speed (does not crawl the car further)
    slow_cfg = ControlConfig(far_slowdown_gain=45.0)
    a = AutonomousController(slow_cfg)
    a._speed_cmd = 22.0
    b = AutonomousController(ControlConfig(far_slowdown_gain=0.0))
    b._speed_cmd = 22.0
    corner = LaneDetection(confidence=0.9, detection_mode="bev_dash", heading_error=0.3, far_heading=0.3)
    assert a.compute(corner, DT).speed >= b.compute(corner, DT).speed - 6.0


def test_speed_scheduled_damping_is_stronger_at_high_speed() -> None:
    cfg = ControlConfig(kd_speed_gain=0.8, kp_lateral=0.0, kp_heading=0.0, wheel_ema_alpha=1.0,
                        max_wheel_delta_per_step=100.0, turn_memory_enabled=False)

    def d_kick(speed: float) -> float:
        ctl = AutonomousController(cfg)
        ctl.compute(LaneDetection(lateral_offset=0.0, confidence=0.9, detection_mode="bev_dash"), DT)
        ctl._speed_cmd = speed
        return ctl.compute(LaneDetection(lateral_offset=0.05, confidence=0.9, detection_mode="bev_dash"), DT).wheel - 50.0

    assert d_kick(80.0) > 1.4 * d_kick(5.0) > 0.0
