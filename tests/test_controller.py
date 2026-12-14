"""Unit tests verifying Ex4 steering (0-100%, 50%=straight) and forward-only speed (0-100%)."""

from __future__ import annotations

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
    # Back on a real straight, speed ramps up gradually (not in one step)
    speeds = [ctrl.compute(_det(), DT).speed for _ in range(40)]
    assert all(b - a <= cfg.speed_accel_per_step + 1e-6 for a, b in zip(speeds, speeds[1:]))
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
