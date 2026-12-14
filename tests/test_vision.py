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
    road_bgr: tuple[int, int, int] | None = None,
    bumper_dash: bool = False,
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
    elif polarity == "pink_mat":
        # Real classroom course: saturated pink foam mat on a light-grey floor, black borders/dashes
        frame[horizon:, :] = (150, 152, 150)
        road_color = (108, 83, 197)
        dash_color = (30, 28, 34)
        border_color = (30, 28, 34)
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

    if road_bgr is not None:
        road_color = road_bgr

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

    if bumper_dash:
        # Thick near dash right under the bumper, touching the bottom of the frame (real course)
        cx_b = center_pts[-1][0]
        cv2.line(frame, (int(cx_b), height - 1), (int(cx_b), int(height * 0.80)), dash_color, 22, cv2.LINE_AA)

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




# ----------------------------------------------------------------------
# Low-latency ROI band / neutral preprocessing (dev-ran)
# ----------------------------------------------------------------------


@pytest.mark.parametrize("size", [(640, 360), (848, 478), (1920, 1080)])
def test_early_roi_band_warp_matches_full_frame_warp(size: tuple[int, int]) -> None:
    """Cropping the road band BEFORE resize must give the same BEV as resizing the full frame."""
    w, h = size
    frame = cv2.resize(_make_synthetic_fpv_frame("dark_road", curve_px=60.0), (w, h))
    det = PolarityAdaptiveLaneDetector(VisionConfig())
    (oy0, oy1, ox0, ox1), (bw, bh), m_band = det._band_mapping(w, h)
    assert oy0 > int(0.45 * h)  # everything above the horizon is never touched
    band = frame[oy0:oy1, ox0:ox1]
    if band.shape[:2] != (bh, bw):
        band = cv2.resize(band, (bw, bh), interpolation=cv2.INTER_LINEAR)
    bev_band = cv2.warpPerspective(band, m_band, (det.BEV_W, det.BEV_H), flags=cv2.INTER_LINEAR)

    small = cv2.resize(frame, (det._proc_w, det._proc_h), interpolation=cv2.INTER_LINEAR)
    bev_full = cv2.warpPerspective(small, det._M, (det.BEV_W, det.BEV_H), flags=cv2.INTER_LINEAR)
    inside = det._bev_fov_mask > 0
    diff = np.abs(bev_band.astype(np.int16) - bev_full.astype(np.int16))[inside]
    assert float(np.mean(diff)) < 3.0


def test_neutral_white_balance_removes_color_cast() -> None:
    """A strong warm tint must not change polarity or the detected centerline."""
    base = _make_synthetic_fpv_frame("light_road", offset_norm=0.15)
    tinted = np.clip(base.astype(np.float32) * np.array([0.78, 0.95, 1.18]), 0, 255).astype(np.uint8)
    d_ref = PolarityAdaptiveLaneDetector(VisionConfig())
    d_tint = PolarityAdaptiveLaneDetector(VisionConfig())
    for _ in range(8):
        ref = d_ref.detect(base)
        out = d_tint.detect(tinted)
    assert out.detected_polarity == ref.detected_polarity == "light_road"
    assert out.confidence >= 0.4
    assert abs(out.lateral_offset - ref.lateral_offset) < 0.08


def test_vision_latency_budget_on_hd_frames() -> None:
    """Vision must stay real-time on 1080p input (target < 10 ms mean; generous CI bound)."""
    frame = cv2.resize(_make_synthetic_fpv_frame("dark_road", curve_px=40.0), (1920, 1080))
    det = PolarityAdaptiveLaneDetector(VisionConfig())
    for _ in range(5):
        det.detect(frame)
    lat = [det.detect(frame).latency_ms for _ in range(40)]
    assert float(np.median(lat)) < 25.0


@pytest.mark.parametrize("offset", [0.0, -0.30, 0.30])
def test_colored_pink_mat_is_road_not_barrier(offset: float) -> None:
    """Pink foam mat with black borders + black dashes (the real course) must be tracked as road.

    Regression: the saturated mat used to be classified as a colored barrier wall, so the
    detector fell back to dark-mat mode and locked onto a black border line.
    """
    detector = PolarityAdaptiveLaneDetector(VisionConfig(polarity_mode="auto"))
    frame = _make_synthetic_fpv_frame(polarity="pink_mat", offset_norm=offset)
    for _ in range(4):  # let the surface-color model settle (EMA + hysteresis)
        det = detector.detect(frame)

    assert det.surface_colored
    assert det.detected_polarity == "light_road"
    assert det.detection_mode == "bev_dash"
    assert det.confidence >= 0.55
    if offset == 0.0:
        assert abs(det.lateral_offset) < 0.08
        assert abs(det.heading_error) < 0.15
    else:
        assert np.sign(det.lateral_offset) == np.sign(offset)


def test_neutral_surfaces_never_enter_colored_mat_mode() -> None:
    for polarity in ("dark_road", "light_road"):
        detector = PolarityAdaptiveLaneDetector(VisionConfig(polarity_mode="auto"))
        frame = _make_synthetic_fpv_frame(polarity=polarity)
        for _ in range(6):
            det = detector.detect(frame)
        assert not det.surface_colored
        assert det.detected_polarity == polarity


# Real-course lighting variants measured on the physical car: dusk-dim pink and cool
# (blue-cast fluorescent) pink. Both under-saturated compared to the nominal mat.
_DUSKY_COOL_PINKS = {
    "dusky": (92, 74, 150),
    "cool": (150, 118, 178),
}


@pytest.mark.parametrize("variant", sorted(_DUSKY_COOL_PINKS))
@pytest.mark.parametrize("offset", [0.0, 0.25])
def test_dusky_cool_pink_mat_with_dash_under_bumper(variant: str, offset: float) -> None:
    """Thick black dash centred under the bumper must not bias the surface model or split the lane.

    Regression (real run 2026-12-14 17:44): the near dash touched the BEV bottom edge, was
    classified as a border wall and split the lane, so the car tracked the half-lane to the
    right of the dashes (steering right into a left-hand bend).
    """
    detector = PolarityAdaptiveLaneDetector(VisionConfig(polarity_mode="auto"))
    frame = _make_synthetic_fpv_frame(
        polarity="pink_mat", offset_norm=offset, road_bgr=_DUSKY_COOL_PINKS[variant], bumper_dash=True
    )
    for _ in range(4):
        det = detector.detect(frame)

    assert det.surface_colored, "pink surface not learned (dash polluted the surface sample?)"
    assert det.detected_polarity == "light_road"
    assert det.detection_mode == "bev_dash"
    assert det.confidence >= 0.80
    if offset == 0.0:
        assert abs(det.lateral_offset) < 0.08
    else:
        assert det.lateral_offset > 0.05


def test_pink_polarity_never_dark_road_without_colored_model() -> None:
    """Even with the colored-surface model off, a bright mat with dark dashes is not a dark road."""
    detector = PolarityAdaptiveLaneDetector(VisionConfig(polarity_mode="auto", colored_surface=False))
    frame = _make_synthetic_fpv_frame(polarity="pink_mat", bumper_dash=True)
    for _ in range(4):
        det = detector.detect(frame)
    assert det.detected_polarity == "light_road"
