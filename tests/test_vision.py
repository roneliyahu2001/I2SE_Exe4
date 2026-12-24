"""Lane detector on the simulator's correctly projected frames and on real camera frames."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.config import SimulatorConfig, VisionConfig, load_config
from src.interfaces import LaneDetection
from src.sim.simulator import FPVSimulator
from src.vision.corridor_tracker import CorridorLaneDetector, build_lane_detector

DATA = Path(__file__).parent / "data"
MATS = [("dark_mat", "dark"), ("white_board", "light"), ("pink_mat", "pink")]


def sim_frame(theme: str = "dark_mat", offset_m: float = 0.0, track: str = "oval") -> np.ndarray:
    sim = FPVSimulator(f"config/tracks/{track}.yaml", SimulatorConfig(), duration_sec=5.0, theme_override=theme,
                       seed=3, start_offset_m=offset_m)
    sim.open()
    frame = sim.read().frame
    sim.close()
    return frame


def _settle(det: CorridorLaneDetector, frame: np.ndarray, n: int = 8) -> LaneDetection:
    for _ in range(n):
        out = det.detect(frame)
    return out


@pytest.mark.parametrize("theme,mat", MATS)
def test_centred_car_sees_a_centred_lane(theme: str, mat: str) -> None:
    out = _settle(CorridorLaneDetector(VisionConfig()), sim_frame(theme))
    assert out.found and out.theme == mat and out.confidence >= 0.55
    assert len(out.centerline_points) >= 10
    assert abs(out.lateral_offset) < 0.10 and abs(out.lookahead) < 0.10


@pytest.mark.parametrize("theme,mat", MATS)
@pytest.mark.parametrize("offset_m", [0.07, -0.07])  # + = the car is right of the centre line
def test_offset_points_back_to_the_lane(theme: str, mat: str, offset_m: float) -> None:
    out = _settle(CorridorLaneDetector(VisionConfig()), sim_frame(theme, offset_m))
    assert out.found and out.theme == mat
    assert out.lateral_offset * -np.sign(offset_m) > 0.3
    assert abs(out.lookahead) < abs(out.lateral_offset)  # further ahead the same lane is nearer the middle


def test_blank_frame_has_no_lane() -> None:
    out = _settle(CorridorLaneDetector(VisionConfig()), np.full((360, 640, 3), 128, np.uint8))
    assert not out.found and out.confidence < 0.25


def test_dash_points_are_on_the_drawn_centre_line() -> None:
    out = _settle(CorridorLaneDetector(VisionConfig()), sim_frame("pink_mat", 0.05))
    pts = np.array(out.centerline_points, float)
    pts = pts[np.argsort(pts[:, 1])]
    dash = np.array([p for p in out.dash_points if pts[0, 1] <= p[1] <= pts[-1, 1]], float)
    assert len(dash) and np.median(abs(np.interp(dash[:, 1], pts[:, 1], pts[:, 0]) - dash[:, 0])) < 13


def test_full_hd_input_stays_real_time() -> None:
    frame = cv2.resize(sim_frame("dark_mat"), (1920, 1080))
    det = CorridorLaneDetector(VisionConfig())
    _settle(det, frame, 5)
    assert float(np.median([det.detect(frame).latency_ms for _ in range(40)])) < 25.0  # generous: CI machines


# ---------------------------------------------------------------- mat vote (runs of 23 Dec 2026, evening)


@pytest.mark.parametrize("name", ["real_192520_f0", "real_192310_f40"])
def test_white_board_in_dim_light_is_never_taken_for_the_dark_mat(name: str) -> None:
    """Dim light puts the board's grey level at the dark mat's; its lines are still darker than the board."""
    det = build_lane_detector(load_config().vision, live=True)
    frame = cv2.imread(str(DATA / f"{name}.jpg"))
    themes = {det.detect(frame).theme for _ in range(40)}
    assert "dark" not in themes and det._theme_locked and det.detect(frame).found


def test_mat_is_not_locked_before_a_lane_is_traced() -> None:
    """The floor in front of the car must not decide what the mat looks like."""
    det = build_lane_detector(load_config().vision, live=True)
    floor = np.clip(np.random.default_rng(0).normal(95, 8, (360, 640, 1)), 0, 255).astype(np.uint8).repeat(3, axis=2)
    _settle(det, floor, 60)
    assert not det._theme_locked
    out = _settle(det, cv2.imread(str(DATA / "real_192520_f0.jpg")), 40)
    assert out.found and out.theme == "light"


def test_path_end_shows_the_corner_the_lane_beside_the_car_does_not() -> None:
    """192821 f1548: the lane is centred beside the car, but the path runs out to the right."""
    det = build_lane_detector(load_config().vision, live=True)
    out = _settle(det, cv2.imread(str(DATA / "real_192821_f1548.jpg")))
    assert out.found and out.path_end_x > 0.65 and out.lateral_offset < 0.1
    straight = _settle(CorridorLaneDetector(VisionConfig()), sim_frame("pink_mat"))
    assert abs(straight.path_end_x) < 0.2


def test_inner_border_beside_the_car_is_reported_until_the_apex() -> None:
    """Straight: both borders run on. In a right corner the left one turns away first."""
    det = build_lane_detector(load_config().vision, live=True)
    straight = _settle(det, cv2.imread(str(DATA / "real_192310_f40.jpg")))
    assert straight.inner_wall_left and straight.inner_wall_right
    det = build_lane_detector(load_config().vision, live=True)
    corner = _settle(det, cv2.imread(str(DATA / "real_192821_f1548.jpg")))
    assert not corner.inner_wall_left and corner.inner_wall_right
