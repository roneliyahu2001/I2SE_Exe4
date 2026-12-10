"""Unit tests for polarity-adaptive lane & yellow-centerline detection."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.config import VisionConfig
from src.vision.lane_detector import PolarityAdaptiveLaneDetector


def _make_synthetic_fpv_frame(
    polarity: str = "dark_road",
    offset_norm: float = 0.0,
    curve_px: float = 0.0,
    width: int = 640,
    height: int = 360,
) -> np.ndarray:
    """Create a realistic synthetic low-angle FPV frame for dark mat or white board."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    horizon = int(height * 0.50)

    # Background classroom above horizon
    frame[:horizon, :] = (120, 125, 130)
    cv2.rectangle(frame, (80, 30), (220, horizon - 10), (70, 90, 110), -1)

    if polarity == "dark_road":
        # Colorful grass/sand outside road
        frame[horizon:, :] = (40, 145, 55)
        road_color = (58, 55, 52)
        dash_color = (238, 238, 238)
        border_color = None
    else:
        # Dark glossy classroom floor outside white board
        frame[horizon:, :] = (78, 84, 92)
        road_color = (208, 210, 212)
        dash_color = (28, 28, 28)
        border_color = (25, 25, 25)

    # Build lane polygon with perspective foreshortening
    left_pts = []
    right_pts = []
    center_pts = []
    for y in range(horizon + 4, height, 4):
        t = (y - horizon) / float(height - horizon)  # 0 at horizon, 1 at bottom
        half_w = 45.0 + 210.0 * t
        cx = width * 0.5 + offset_norm * (width * 0.35) * (0.55 + 0.45 * t) + curve_px * ((1.0 - t) ** 2)
        left_pts.append((int(cx - half_w), y))
        right_pts.append((int(cx + half_w), y))
        center_pts.append((cx, y, t))

    poly = np.array(left_pts + list(reversed(right_pts)), dtype=np.int32)
    cv2.fillPoly(frame, [poly], road_color)

    if border_color is not None:
        cv2.polylines(frame, [np.array(left_pts, dtype=np.int32)], False, border_color, 4, cv2.LINE_AA)
        cv2.polylines(frame, [np.array(right_pts, dtype=np.int32)], False, border_color, 4, cv2.LINE_AA)

    # Draw genuinely discrete dashed centerline (clear gaps between dashes matching real tracks)
    for idx in range(0, len(center_pts) - 2, 7):
        cx1, y1, t1 = center_pts[idx]
        cx2, y2, _ = center_pts[min(idx + 2, len(center_pts) - 1)]
        thick = max(3, int(3 + 6 * t1))
        cv2.line(frame, (int(cx1), int(y1)), (int(cx2), int(y2)), dash_color, thick, cv2.LINE_AA)

    return frame


@pytest.mark.parametrize("polarity", ["dark_road", "light_road"])
def test_auto_polarity_and_center_accuracy(polarity: str) -> None:
    detector = PolarityAdaptiveLaneDetector(VisionConfig(polarity_mode="auto"))
    frame = _make_synthetic_fpv_frame(polarity=polarity, offset_norm=0.0, curve_px=0.0)
    det = detector.detect(frame)

    assert det.detected_polarity == polarity
    assert det.confidence >= 0.55
    assert len(det.centerline_points) >= 10
    assert abs(det.lateral_offset) < 0.08
    assert abs(det.heading_error) < 0.15


@pytest.mark.parametrize("polarity", ["dark_road", "light_road"])
def test_lateral_offset_sign_left_and_right(polarity: str) -> None:
    det_right = PolarityAdaptiveLaneDetector(VisionConfig(polarity_mode="auto")).detect(
        _make_synthetic_fpv_frame(polarity=polarity, offset_norm=0.45, curve_px=25.0)
    )
    det_left = PolarityAdaptiveLaneDetector(VisionConfig(polarity_mode="auto")).detect(
        _make_synthetic_fpv_frame(polarity=polarity, offset_norm=-0.45, curve_px=-25.0)
    )

    assert det_right.lateral_offset > 0.10
    assert det_left.lateral_offset < -0.10


def test_blank_frame_reports_low_confidence() -> None:
    detector = PolarityAdaptiveLaneDetector(VisionConfig())
    blank = np.full((360, 640, 3), 128, dtype=np.uint8)
    det = detector.detect(blank)
    assert det.confidence < 0.25


def test_white_board_barrier_never_leaks_to_outer_margin() -> None:
    """Regression test for sharp left corner on White Marker Board (5.mp4 T=17.2s).

    Even when a large bright white foam-board margin sits outside the solid black right lane border
    and only 1-2 dashes are visible on the far left, the barrier-bounded ego-lane mask must NOT
    leak across the solid black border or pull steering right.
    """
    h, w = 360, 640
    frame = np.full((h, w, 3), (85, 90, 95), dtype=np.uint8)
    # Bright white foam board covering bottom 40% of frame (including large margin on bottom-right!)
    board_poly = np.array([[0, 240], [560, 235], [640, 290], [640, 360], [0, 360]], dtype=np.int32)
    cv2.fillPoly(frame, [board_poly], (210, 212, 214))

    # Solid black right outer lane border curving sharply LEFT across the white board
    border_pts = np.array([[520, 358], [440, 320], [340, 290], [220, 278], [0, 265]], dtype=np.int32)
    cv2.polylines(frame, [border_pts], False, (20, 20, 22), 6, cv2.LINE_AA)

    # Sparse dash on far left inside the lane
    cv2.line(frame, (85, 355), (120, 345), (20, 20, 22), 7, cv2.LINE_AA)
    cv2.line(frame, (15, 315), (42, 310), (20, 20, 22), 6, cv2.LINE_AA)

    detector = PolarityAdaptiveLaneDetector(VisionConfig(polarity_mode="auto"))
    det = detector.detect(frame)
    assert det.detected_polarity == "light_road"
    # Centerline & target must stay left of center (commanding LEFT turn, never RIGHT!)
    assert det.lateral_offset < -0.10
    assert det.heading_error < -0.10


def test_dark_mat_rejects_yellow_tire_barrier_and_curbs() -> None:
    """Regression test for Dark Printed Mat (2026110811251900.mp4 T=19.5s & T=8.9s).

    With a bright yellow/tan printed tire barrier on the far left and a horizontal red/white curb
    across the upper road, the detector MUST reject the tire barrier & curb specks and lock onto
    the real neutral-white dashes on the dark charcoal asphalt to the center-right.
    """
    h, w = 360, 640
    frame = np.full((h, w, 3), (125, 130, 132), dtype=np.uint8)
    horizon = 185

    # Low-light slightly blue-tinted charcoal asphalt (matches real Wi-Fi camera AWB!)
    frame[horizon:, :] = (44, 34, 30)

    # Horizontal red/white curb sealing off a background lane above y=218
    cv2.line(frame, (0, 215), (w, 215), (235, 235, 235), 6)
    for x0 in range(0, w, 40):
        cv2.line(frame, (x0, 215), (x0 + 20, 215), (40, 40, 210), 6)
    # Distractor bright speck in background lane ABOVE the curb
    cv2.rectangle(frame, (260, 195), (274, 203), (240, 240, 240), -1)

    # Yellow/tan printed tire-barrier wall on the left with black tire rings (like T=19.5s!)
    barrier_poly = np.array([[0, 290], [210, 225], [250, 235], [70, 360], [0, 360]], dtype=np.int32)
    cv2.fillPoly(frame, [barrier_poly], (75, 155, 195))
    for cx, cy, r in [(55, 330, 24), (115, 292, 19), (165, 265, 15), (205, 244, 11)]:
        cv2.circle(frame, (cx, cy), r, (22, 24, 26), 6)
        cv2.circle(frame, (cx, cy), max(3, r - 8), (115, 175, 205), -1)

    # Real ego lane neutral-white dashes on the center-right dark asphalt (below the curb!)
    dashes = [
        ((470, 348), (445, 326), 12),
        ((425, 304), (405, 286), 9),
        ((390, 270), (378, 256), 7),
        ((368, 244), (360, 234), 5),
    ]
    for p1, p2, thick in dashes:
        cv2.line(frame, p1, p2, (230, 232, 234), thick, cv2.LINE_AA)

    detector = PolarityAdaptiveLaneDetector(VisionConfig(polarity_mode="auto"))
    det = detector.detect(frame)

    assert det.detected_polarity == "dark_road"
    assert det.confidence >= 0.45
    assert len(det.dash_points) >= 3
    # Every detected dash and the centerline target MUST lie on the right-hand real lane (not left tire wall)
    assert all(dx > 300 for dx, _ in det.dash_points), f"Hijacked by left tire barrier: {det.dash_points}"
    assert det.lateral_offset > 0.10
    # Centerline & target MUST stay strictly below the horizontal red/white curb (y >= 214)
    assert det.target_point is not None and det.target_point[1] >= 214
    assert all(py >= 210 for _, py in det.centerline_points)


