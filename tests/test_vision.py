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


def _pink_course_frame(offset: float = 0.0, curve_px: float = 0.0, neighbour_loops: bool = True) -> np.ndarray:
    """Real-course look: pink lane (black borders + dashes) with neighbouring loops' solid borders."""
    frame = _make_synthetic_fpv_frame(polarity="pink_mat", offset_norm=offset, curve_px=curve_px)
    h, w = frame.shape[:2]
    horizon = int(h * 0.50)
    if neighbour_loops:
        # The mat continues past both borders (looped course): repaint the floor pink and add the
        # neighbouring lanes' solid black borders outside ours.
        pink = (108, 83, 197)
        floor = np.all(frame[horizon:] == (150, 152, 150), axis=-1)
        frame[horizon:][floor] = pink
        for side in (-1, 1):
            pts = []
            for y in range(horizon + 4, h, 4):
                t = (y - horizon) / float(h - horizon)
                half_w = 45.0 + 210.0 * t
                cx = w * 0.5 + offset * (w * 0.35) * (0.55 + 0.45 * t) + curve_px * ((1.0 - t) ** 2)
                pts.append((int(cx + side * 2.15 * half_w), y))
            cv2.polylines(frame, [np.array(pts, dtype=np.int32)], False, (30, 28, 34), 4, cv2.LINE_AA)
    return frame


def _settle(det: PolarityAdaptiveLaneDetector, frame: np.ndarray, n: int = 5):
    for _ in range(n):
        out = det.detect(frame)
    return out


def test_neighbour_loop_solid_borders_are_never_the_centerline() -> None:
    """Regression (real run 18:36): a solid border flanked by other loops' borders was demoted to
    'centerline' and tracked. Only the dashed centerline may be followed."""
    detector = PolarityAdaptiveLaneDetector(VisionConfig(polarity_mode="auto"))
    det = _settle(detector, _pink_course_frame(offset=0.0))
    assert det.surface_colored
    assert det.detection_mode == "bev_dash"
    assert det.confidence >= 0.80
    assert abs(det.lateral_offset) < 0.08
    # Every validated dash point lies near the image's dashed centerline (x ~ 320), none on a border
    assert det.dash_points, "no dashes validated"
    assert all(abs(x - 320) < 45 for x, _ in det.dash_points)


@pytest.mark.parametrize("offset", [-0.42, 0.42])
def test_drift_onto_border_steers_back_to_dashes(offset: float) -> None:
    """Car drifted onto a lane border: the fit must follow the dash chain (large offset toward the
    dashes), never lock onto the border running under the bumper."""
    detector = PolarityAdaptiveLaneDetector(VisionConfig(polarity_mode="auto"))
    det = _settle(detector, _pink_course_frame(offset=offset))
    assert det.detected_polarity == "light_road"
    assert det.confidence >= 0.55
    assert np.sign(det.lateral_offset) == np.sign(offset)
    assert abs(det.lateral_offset) >= 0.20


@pytest.mark.parametrize("curve_px", [-160.0, 160.0])
def test_borders_clipped_in_sharp_turn_are_rejected(curve_px: float) -> None:
    """In a sharp turn the borders are clipped by the BEV edges into short fragments; they must
    never be validated as dashes, and the turn direction must come out right."""
    detector = PolarityAdaptiveLaneDetector(VisionConfig(polarity_mode="auto"))
    frame = _pink_course_frame(curve_px=curve_px)
    det = _settle(detector, frame)
    assert det.confidence >= 0.55
    assert np.sign(det.heading_error) == np.sign(curve_px)
    # Dash points must follow the curved centerline, not the borders 100+ px to the side
    h, w = frame.shape[:2]
    horizon = int(h * 0.50)
    for x, y in det.dash_points:
        t = (y - horizon) / float(h - horizon)
        cx = w * 0.5 + curve_px * ((1.0 - t) ** 2)
        half_w = 45.0 + 210.0 * t
        assert abs(x - cx) < 0.45 * half_w + 12, f"dash point {(x, y)} far from centerline"


def test_lookahead_stretches_with_speed_hint() -> None:
    """Speed-adaptive pure pursuit: the target point moves further up the lane at speed."""
    frame = _make_synthetic_fpv_frame(polarity="dark_road", curve_px=120.0)
    tgt = {}
    for v in (0.0, 90.0):
        det = PolarityAdaptiveLaneDetector(VisionConfig(polarity_mode="auto"))
        det.set_speed_hint(v)
        for _ in range(6):
            out = det.detect(frame)
        assert out.target_point is not None
        tgt[v] = out
    assert tgt[90.0].target_point[1] < tgt[0.0].target_point[1] - 4  # higher in the image = further
    assert abs(tgt[90.0].far_heading) > 0.02 and np.sign(tgt[90.0].far_heading) == np.sign(120.0)


def test_neighbour_lane_dashes_beyond_a_border_are_not_followed() -> None:
    """Regression (sim hairpin on pink): inside a hairpin the ego dashes leave the view and the
    return leg's dashes appear ahead, behind a solid border. A dash chain the car cannot reach
    without crossing a border must never pull the fit into that lane."""
    frame = _pink_course_frame(offset=0.0)
    h, w = frame.shape[:2]
    horizon = int(h * 0.50)
    pink = (108, 83, 197)
    # Erase the ego centerline dashes (lane interior only), draw dashes in the right neighbour lane
    for y in range(horizon + 2, h):
        t = (y - horizon) / float(h - horizon)
        half_w = 45.0 + 210.0 * t
        cx = w * 0.5
        x0, x1 = int(cx - 0.75 * half_w), int(cx + 0.75 * half_w)
        frame[y, max(0, x0):min(w, x1)] = pink
    for k in range(6):
        y0 = horizon + 8 + k * 30
        y1 = y0 + 14
        pts = []
        for y in (y0, y1):
            t = (y - horizon) / float(h - horizon)
            half_w = 45.0 + 210.0 * t
            pts.append((int(w * 0.5 + 1.58 * half_w), y))
        cv2.line(frame, pts[0], pts[1], (30, 28, 34), 5, cv2.LINE_AA)
    detector = PolarityAdaptiveLaneDetector(VisionConfig(polarity_mode="auto"))
    det = _settle(detector, frame, 6)
    assert det.surface_colored
    # Ego lane is straight ahead: the fit must stay in it (no pull toward the right-hand lane)
    assert abs(det.lateral_offset) < 0.15
    assert abs(det.heading_error) < 0.15
    assert all(x < w * 0.5 + 0.9 * (45.0 + 210.0 * ((y - horizon) / float(h - horizon))) for x, y in det.dash_points)
