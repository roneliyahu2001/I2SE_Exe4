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
