"""Bird's-Eye View (BEV) + Unified Sliding-Window + Huber-Kalman Lane Detector.

Architectural pipeline (shared identically across real FPV videos, simulator, and live RC car):
1. Strict Near/Mid-Field ROI + Inverse Perspective Mapping (IPM) into a 240x240 top-down BEV.
2. Automatic surface-polarity detection using RGB chroma (`max-min`, immune to low-light HSV
   saturation inflation on dark charcoal asphalt) to handle both dark printed mats & white boards.
3. Barrier-bounded ego drivable corridor segmentation in BEV:
   - `dark_road`: colorful curbs/tire-barriers/grass + long white curb strips form watertight walls.
   - `light_road`: solid black outer lane border curves form watertight walls inside the foam board.
4. Unified continuous centerline likelihood map combining validated dash heat + Euclidean distance-
   transform ridge of the ego corridor (eliminates discrete mode-switching jumps!).
5. Bottom-up stacked sliding-window tracker inside the bounded ego corridor (cannot jump across
   curbs, tire walls, or into adjacent loops).
6. 3-state Huber-clamped Kalman filter tracking the BEV polynomial `x(u) = c0 + c1*u + c2*u^2`,
   projecting the smooth yellow centerline and boundaries back into full-resolution FPV coordinates.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from src.config import VisionConfig
from src.interfaces import LaneDetection, LaneDetector


_HAS_STACK_BLUR = hasattr(cv2, "stackBlur")


def _local_background(gray: np.ndarray) -> np.ndarray:
    """Smooth local-luminance background for top-hat / black-hat lane contrast.

    ``cv2.stackBlur(25)`` matches ``GaussianBlur(35x35, sigma~5.9)`` within ~0.8 gray levels on
    average while running ~8x faster on the 240x240 BEV (falls back to the Gaussian if absent).
    """
    if _HAS_STACK_BLUR:
        return cv2.stackBlur(gray, (25, 25))
    return cv2.GaussianBlur(gray, (35, 35), 0)


def _ge(img: np.ndarray, c: float) -> np.ndarray:
    """uint8 mask (0/255) of ``img >= c`` via a single SIMD ``cv2.threshold`` pass."""
    return cv2.threshold(img, math.ceil(c) - 1, 255, cv2.THRESH_BINARY)[1]


def _le(img: np.ndarray, c: float) -> np.ndarray:
    """uint8 mask (0/255) of ``img <= c``."""
    return cv2.threshold(img, math.floor(c), 255, cv2.THRESH_BINARY_INV)[1]


def _and(*masks: np.ndarray) -> np.ndarray:
    out = masks[0]
    for m in masks[1:]:
        out = cv2.bitwise_and(out, m)
    return out


@dataclass
class _BEVWindowSample:
    y_bev: float
    x_bev: float
    left_bev: float
    right_bev: float
    weight: float
    dash_hit: bool


class PolarityAdaptiveLaneDetector(LaneDetector):
    """Real-time BEV Sliding-Window + Huber-Kalman autonomous lane centerline detector."""

    BEV_W = 240
    BEV_H = 240
    NUM_WINDOWS = 10

    def __init__(self, config: VisionConfig | None = None) -> None:
        self.cfg = config or VisionConfig()
        self._proc_w = int(self.cfg.proc_width)
        self._proc_h = int(self.cfg.proc_height)
        # OpenCV's default worker pool (one thread per core) costs more in fork/join overhead
        # than it saves on 240x240 BEV images: a small pool cuts mean latency ~35% on 16 cores.
        n_threads = int(getattr(self.cfg, "opencv_threads", 0) or 0)
        if n_threads > 0 and cv2.getNumThreads() != n_threads:
            cv2.setNumThreads(n_threads)

        # Precompute IPM homography (FPV near/mid-field trapezoid <-> 240x240 top-down BEV)
        # Strictly crops below the ~52% camera horizon (starts at y = 0.56*H) to reject
        # distant classroom clutter, people's feet, ceiling lights, and background track loops.
        self._M, self._M_inv, self._bev_fov_mask = self._build_ipm_matrices(
            self._proc_w, self._proc_h
        )

        # Early ROI band (proc-resolution rows/cols) actually needed by the IPM trapezoid. Only this
        # band of the incoming frame is ever resized/warped: the ceiling, walls and classroom clutter
        # above the horizon are never touched (no full-frame resize, no frame.copy()).
        self._band_rows, self._band_cols = self._compute_roi_band(self._proc_w, self._proc_h)
        self._band_cache: dict[tuple[int, int], tuple[tuple[int, int, int, int], tuple[int, int], np.ndarray]] = {}
        self._wb_gains = np.ones(3, dtype=np.float32)
        self._wb_seeded = False
        # Colored-mat surface model (e.g. pink/red/blue foam mats with black borders & dashes)
        self._surf_lab: Optional[np.ndarray] = None
        self._surf_colored: bool = False

        # Persistent stateful tracker (Kalman filter on BEV curve state [c0, c1, c2])
        self._ema_v_med: Optional[float] = None
        self._last_polarity: str = "dark_road"
        self._kf_state: Optional[np.ndarray] = None  # [c0, c1, c2] in BEV coords
        self._kf_cov: np.ndarray = np.diag([400.0, 400.0, 400.0]).astype(np.float64)
        self._u_max_ema: float = 0.80
        self._lost_count: int = 0
        self._ema_lat: float = 0.0
        self._ema_head: float = 0.0
        self._ema_curv: float = 0.0

    def reset(self) -> None:
        self._ema_v_med = None
        self._last_polarity = "dark_road"
        self._kf_state = None
        self._kf_cov = np.diag([400.0, 400.0, 400.0]).astype(np.float64)
        self._u_max_ema = 0.80
        self._lost_count = 0
        self._ema_lat = 0.0
        self._ema_head = 0.0
        self._ema_curv = 0.0
        self._wb_gains = np.ones(3, dtype=np.float32)
        self._wb_seeded = False
        self._surf_lab = None
        self._surf_colored = False

    def _compute_roi_band(self, w: int, h: int) -> tuple[tuple[int, int], tuple[int, int]]:
        """Rows/cols (proc resolution) covering the IPM trapezoid plus a 2px interpolation guard."""
        y_top = float(np.clip(max(self.cfg.roi_top_frac + 0.06, 0.56), 0.52, 0.68) * h)
        y_bot = float(np.clip(self.cfg.roi_bottom_frac, 0.90, 1.0) * h)
        r0 = max(0, int(math.floor(y_top)) - 2)
        r1 = min(h, int(math.ceil(y_bot)) + 2)
        side = float(np.clip(getattr(self.cfg, "roi_side_margin_frac", 0.0), 0.0, 0.15))
        c0 = max(0, int(math.floor(side * w)))
        c1 = min(w, w - c0)
        return (r0, r1), (c0, c1)

    def _band_mapping(
        self, orig_w: int, orig_h: int
    ) -> tuple[tuple[int, int, int, int], tuple[int, int], np.ndarray]:
        """Cached (orig crop box, resized band size, band->BEV homography) for an input frame size."""
        key = (orig_w, orig_h)
        cached = self._band_cache.get(key)
        if cached is not None:
            return cached
        pw, ph = self._proc_w, self._proc_h
        (r0, r1), (c0, c1) = self._band_rows, self._band_cols
        ky, kx = orig_h / float(ph), orig_w / float(pw)
        oy0, oy1 = int(math.floor(r0 * ky)), min(orig_h, int(math.ceil(r1 * ky)))
        ox0, ox1 = int(math.floor(c0 * kx)), min(orig_w, int(math.ceil(c1 * kx)))
        bh = max(2, int(round((oy1 - oy0) / ky)))
        bw = max(2, int(round((ox1 - ox0) / kx)))
        # Exact pixel-center mapping: band pixel (b) -> original pixel -> proc pixel (p)
        ay = ((oy1 - oy0) / float(bh)) / ky
        ax = ((ox1 - ox0) / float(bw)) / kx
        ty = (oy0 + 0.5 * (oy1 - oy0) / float(bh)) / ky - 0.5
        tx = (ox0 + 0.5 * (ox1 - ox0) / float(bw)) / kx - 0.5
        T = np.array([[ax, 0.0, tx], [0.0, ay, ty], [0.0, 0.0, 1.0]], dtype=np.float64)
        M_band = (self._M.astype(np.float64) @ T).astype(np.float64)
        entry = ((oy0, oy1, ox0, ox1), (bw, bh), M_band)
        self._band_cache[key] = entry
        return entry

    def _neutralize_color_cast(self, bev: np.ndarray) -> np.ndarray:
        """Gray-world white balance on near-neutral road pixels of the cropped BEV.

        Removes ambient color tint (warm classroom lights, blue daylight, camera AWB drift) so the
        luminance/chroma thresholds see a neutral surface. Gains are EMA-smoothed and bounded,
        costing ~0.1 ms on the 240x240 BEV.
        """
        patch = bev[110:235:2, 45:195:2].reshape(-1, 3).astype(np.float32)
        if patch.size == 0:
            return bev
        mx = patch.max(axis=1)
        mn = patch.min(axis=1)
        # BRIGHT near-neutral references only (the white board itself), selected by RELATIVE chroma
        # so a strongly tinted board still counts while turf, sand, curbs and barriers do not.
        # Correction is applied only when such a surface DOMINATES the near field (>= 25%): on dark
        # mats the few white dashes/curbs are too sparse for a reliable estimate, and correcting
        # by dark asphalt would push white dashes into high chroma, so gains relax back to 1.
        bright_neutral = ((mx - mn) <= 0.36 * mx + 6.0) & (mx >= 110.0)
        sel = patch[bright_neutral]
        if sel.shape[0] >= 0.25 * patch.shape[0]:
            means = sel.mean(axis=0)
            gains = np.clip(float(means.mean()) / np.maximum(means, 1.0), 0.75, 1.33).astype(np.float32)
            if not self._wb_seeded:
                self._wb_gains = gains
                self._wb_seeded = True
            else:
                self._wb_gains = 0.25 * gains + 0.75 * self._wb_gains
        else:
            self._wb_gains = 0.25 * np.ones(3, dtype=np.float32) + 0.75 * self._wb_gains
        g = self._wb_gains
        if float(np.max(np.abs(g - 1.0))) < 0.02:
            return bev
        return cv2.transform(bev, np.diag(g).astype(np.float32))

    def _build_ipm_matrices(
        self, w: int, h: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        y_top = float(np.clip(max(self.cfg.roi_top_frac + 0.06, 0.56), 0.52, 0.68) * h)
        y_bot = float(np.clip(self.cfg.roi_bottom_frac, 0.90, 1.0) * h)

        src = np.array(
            [
                [0.16 * w, y_top],
                [0.84 * w, y_top],
                [1.06 * w, y_bot],
                [-0.06 * w, y_bot],
            ],
            dtype=np.float32,
        )
        # Leave 24px horizontal margin in BEV so sharp curves remain inside BEV canvas
        dst = np.array(
            [
                [24.0, 0.0],
                [self.BEV_W - 24.0, 0.0],
                [self.BEV_W - 24.0, float(self.BEV_H)],
                [24.0, float(self.BEV_H)],
            ],
            dtype=np.float32,
        )
        M = cv2.getPerspectiveTransform(src, dst)
        M_inv = cv2.getPerspectiveTransform(dst, src)

        ones = np.full((h, w), 255, dtype=np.uint8)
        fov = cv2.warpPerspective(ones, M, (self.BEV_W, self.BEV_H), flags=cv2.INTER_NEAREST)
        # Slightly erode FOV boundary to avoid warp border artifacts
        fov = cv2.erode(fov, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
        return M, M_inv, fov

    def detect(self, frame: np.ndarray) -> LaneDetection:
        t0 = time.perf_counter()
        orig_h, orig_w = frame.shape[:2]
        pw, ph = self._proc_w, self._proc_h

        # 1. Aggressive early ROI crop: slice (zero-copy view) only the near/mid-field road band
        #    below the horizon, resize just that band, then warp it into the 240x240 BEV.
        (oy0, oy1, ox0, ox1), (bw, bh), M_band = self._band_mapping(orig_w, orig_h)
        band = frame[oy0:oy1, ox0:ox1]
        if band.shape[1] != bw or band.shape[0] != bh:
            band = cv2.resize(band, (bw, bh), interpolation=cv2.INTER_LINEAR)
        bev = cv2.warpPerspective(
            band,
            M_band,
            (self.BEV_W, self.BEV_H),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        # Colored-mat surface model is measured on the RAW BEV (before cast removal, which would
        # otherwise wash the mat's own color out); white balance is only for neutral boards.
        surface_colored = False
        if getattr(self.cfg, "colored_surface", True) and self.cfg.polarity_mode != "dark_road":
            surface_colored = self._update_surface_model(bev)
        if getattr(self.cfg, "neutral_white_balance", True) and not surface_colored:
            bev = self._neutralize_color_cast(bev)

        # Neutral luminance channel (lighting-invariant contrast is taken against a local
        # background inside the segmenters: white top-hat on dark mats / black-hat on boards)
        gray = cv2.cvtColor(bev, cv2.COLOR_BGR2GRAY)
        b_ch, g_ch, r_ch = cv2.split(bev)
        val = cv2.max(cv2.max(b_ch, g_ch), r_ch)
        min_ch = cv2.min(cv2.min(b_ch, g_ch), r_ch)
        # RGB absolute chroma (max - min) stays tiny on low-light charcoal asphalt even when HSV S spikes!
        chroma = cv2.subtract(val, min_ch)
        gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)

        # 2. Polarity auto-detection in BEV near-field
        polarity, v_med = self._determine_polarity(val, chroma)

        # 2b. Colored mat (pink/red/blue foam with black borders + dashes): the road itself is
        #     saturated, so the neutral-chroma surface tests would classify it as a barrier wall.
        #     Learn the surface color under the bumper and segment it as a light road whose board
        #     mask is "same color as the surface" instead of "neutral white".
        board_override: Optional[np.ndarray] = None
        if surface_colored:
            polarity = "light_road"
            y0, y1 = self._SURF_ROWS
            x0, x1 = self._SURF_COLS
            v_med = float(np.median(gray[y0:y1, x0:x1]))
            board_override = self._colored_surface_mask(bev)

        # 3. Barrier-bounded ego drivable corridor + validated dash mask in BEV
        anchor_x = float(self._kf_state[0]) if self._kf_state is not None else (self.BEV_W * 0.5)
        anchor_x = float(np.clip(anchor_x, 32.0, self.BEV_W - 32.0))

        if polarity == "dark_road":
            ego_corridor, dash_mask, dash_centroids = self._segment_dark_road_bev(
                gray_blur, val, chroma, v_med, anchor_x
            )
        else:
            ego_corridor, dash_mask, dash_centroids = self._segment_light_road_bev(
                gray_blur, val, chroma, v_med, anchor_x, board_override
            )

        # 4. Unified continuous centerline likelihood map:
        #    distance-transform ridge of the barrier-bounded ego corridor
        #    + smoothed validated dash heat (zero discrete mode-switching cliffs)
        likelihood, dash_heat = self._build_unified_likelihood(
            ego_corridor, dash_mask
        )

        # 5. Bottom-up stacked sliding-window search strictly inside ego_corridor
        # Guard against blank/occluded/featureless frames (e.g., lens covered or flat gray screen)
        bev_fov_vals = gray[self._bev_fov_mask > 0]
        has_scene_structure = (bev_fov_vals.size > 0) and (float(np.std(bev_fov_vals)) >= 6.0)
        windows = (
            self._sliding_window_search(likelihood, dash_heat, ego_corridor, anchor_x)
            if has_scene_structure
            else []
        )

        # 6. Fit regularized BEV curve & update 3-state Huber-clamped Kalman filter
        if len(windows) >= 2:
            meas_state, fit_rmse, dash_win_count, u_max_obs = self._fit_bev_polynomial(windows)
            raw_conf = self._compute_confidence(windows, dash_win_count, fit_rmse)
            state = self._kalman_update(meas_state, raw_conf)
            self._u_max_ema = 0.35 * u_max_obs + 0.65 * self._u_max_ema
            self._lost_count = 0
            confidence = raw_conf
            mode = "bev_dash" if dash_win_count >= 2 else "bev_corridor"
        else:
            self._lost_count += 1
            if self._kf_state is not None and self._lost_count <= self.cfg.hold_frames_on_loss:
                # Coast on the tracked curve. During the first few lost frames (blur / glare in the
                # middle of a turn) keep heading & curvature intact so the turn is completed; only
                # longer losses decay gently toward straight.
                if self._lost_count > 3:
                    self._kf_state[2] *= 0.90
                state = self._kf_state.copy()
                decay = max(0.15, 1.0 - self._lost_count / (self.cfg.hold_frames_on_loss + 1.0))
                confidence = 0.28 * decay
                mode = "bev_hold"
            else:
                state = None
                confidence = 0.0
                mode = "none"

        # 7. Compute Pure-Pursuit control errors directly in metric-proportional BEV space
        #    and project smooth yellow centerline & boundaries back into full-res FPV image!
        sx = orig_w / float(pw)
        sy = orig_h / float(ph)

        if state is not None:
            c0, c1, c2 = float(state[0]), float(state[1]), float(state[2])
            # Evaluate at near-field u_near = 0.16 and lookahead u_look = min(0.56, u_max_ema)
            u_near = 0.16
            u_look = float(np.clip(min(0.56, self._u_max_ema), 0.28, 0.62))
            u_mid = 0.5 * (u_near + u_look)

            x_near_bev = float(np.clip(c0 + c1 * u_near + c2 * u_near * u_near, 0.0, self.BEV_W - 1.0))
            x_mid_bev = float(np.clip(c0 + c1 * u_mid + c2 * u_mid * u_mid, 0.0, self.BEV_W - 1.0))
            x_look_bev = float(np.clip(c0 + c1 * u_look + c2 * u_look * u_look, 0.0, self.BEV_W - 1.0))

            # Normalized lateral offset in [-1, 1] (+ = lane to the right -> steer right >50%)
            half_span = self.BEV_W * 0.42
            lat_err = float(
                np.clip(((0.45 * x_near_bev + 0.55 * x_mid_bev) - self.BEV_W * 0.5) / half_span, -1.0, 1.0)
            )

            # Pure-Pursuit bearing in top-down BEV from car bumper (BEV_W/2, BEV_H) to lookahead target
            y_look_bev = self.BEV_H * (1.0 - u_look)
            dy_bev = max(24.0, float(self.BEV_H) - y_look_bev)
            head_err = math.atan2(x_look_bev - self.BEV_W * 0.5, dy_bev)

            # Normalized BEV curvature magnitude
            curv = float(np.clip(abs(2.0 * c2) / (self.BEV_W * 0.5), 0.0, 2.5))

            # Direct Kalman output without stacked scalar EMA (keeps closed-loop phase lag minimal!)
            s_alpha = 0.92 if confidence >= 0.45 else 0.60
            self._ema_lat = s_alpha * lat_err + (1.0 - s_alpha) * self._ema_lat
            self._ema_head = s_alpha * head_err + (1.0 - s_alpha) * self._ema_head
            self._ema_curv = 0.40 * curv + 0.60 * self._ema_curv

            # Project smooth BEV centerline strictly within [0, u_max_ema] back to FPV coordinates
            us_draw = np.linspace(0.02, float(np.clip(self._u_max_ema, 0.25, 0.92)), 20)
            bev_center_pts = np.column_stack(
                [
                    np.clip(c0 + c1 * us_draw + c2 * us_draw * us_draw, 2.0, self.BEV_W - 3.0),
                    (1.0 - us_draw) * self.BEV_H,
                ]
            )
            center_pts = self._bev_to_fpv_points(bev_center_pts, sx, sy, orig_w, orig_h)

            target_fpv_list = self._bev_to_fpv_points(
                np.array([[x_look_bev, y_look_bev]], dtype=np.float32), sx, sy, orig_w, orig_h
            )
            target_pt = target_fpv_list[0] if target_fpv_list else None
        else:
            center_pts = []
            target_pt = None

        # Project ego-corridor left/right boundaries (smoothed in BEV to remove zebra-gap zigzags)
        if windows:
            left_bev_raw = [(w.left_bev, w.y_bev) for w in windows]
            right_bev_raw = [(w.right_bev, w.y_bev) for w in windows]
            left_bev = np.array(self._smooth_bev_edges(left_bev_raw), dtype=np.float32)
            right_bev = np.array(self._smooth_bev_edges(right_bev_raw), dtype=np.float32)
            left_pts = self._bev_to_fpv_points(left_bev, sx, sy, orig_w, orig_h)
            right_pts = self._bev_to_fpv_points(right_bev, sx, sy, orig_w, orig_h)
            lane_w_bev = float(np.median([w.right_bev - w.left_bev for w in windows]))
            lane_width_px = lane_w_bev * (orig_w / float(self.BEV_W))
        else:
            left_pts = []
            right_pts = []
            lane_width_px = 0.0

        if dash_centroids:
            dash_pts = self._bev_to_fpv_points(
                np.array(dash_centroids, dtype=np.float32), sx, sy, orig_w, orig_h
            )
        else:
            dash_pts = []

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return LaneDetection(
            centerline_points=center_pts,
            left_boundary_points=left_pts,
            right_boundary_points=right_pts,
            dash_points=dash_pts,
            target_point=target_pt,
            lateral_offset=self._ema_lat if state is not None else 0.0,
            heading_error=self._ema_head if state is not None else 0.0,
            curvature=self._ema_curv if state is not None else 0.0,
            lane_width_px=lane_width_px,
            confidence=float(np.clip(confidence, 0.0, 1.0)),
            detected_polarity=polarity,
            surface_colored=surface_colored,
            detection_mode=mode,
            latency_ms=latency_ms,
        )

    # ------------------------------------------------------------------
    # Polarity Detection & Barrier-Bounded BEV Corridor Segmentation
    # ------------------------------------------------------------------

    def _determine_polarity(self, val: np.ndarray, chroma: np.ndarray) -> tuple[str, float]:
        cfg = self.cfg
        patch_v = val[110:235, 45:195]
        patch_c = chroma[110:235, 45:195]
        patch_f = self._bev_fov_mask[110:235, 45:195]
        in_fov = patch_f > 0
        neutral = patch_v[(patch_c <= 48) & in_fov]
        n_fov = int(np.count_nonzero(in_fov))
        if neutral.size >= 80 and neutral.size >= 0.35 * n_fov:
            v_med = float(np.median(neutral))
        else:
            # Neutral pixels are a minority: the road itself is colored and the neutral pixels
            # are just its dark markings. Measuring only them (v_med ~40) would call a bright
            # colored mat with black dashes a dark road; use the whole road's brightness instead.
            v_med = float(np.median(patch_v[in_fov])) if n_fov >= 80 else float(np.median(patch_v))

        if self._ema_v_med is None:
            self._ema_v_med = v_med
        else:
            self._ema_v_med = 0.25 * v_med + 0.75 * self._ema_v_med

        if cfg.polarity_mode in ("dark_road", "light_road"):
            self._last_polarity = cfg.polarity_mode
            return cfg.polarity_mode, self._ema_v_med

        thresh = float(cfg.auto_light_road_v_thresh)
        if self._last_polarity == "dark_road" and self._ema_v_med > thresh + 10.0:
            self._last_polarity = "light_road"
        elif self._last_polarity == "light_road" and self._ema_v_med < thresh - 10.0:
            self._last_polarity = "dark_road"
        elif self._ema_v_med >= thresh and self._kf_state is None:
            self._last_polarity = "light_road"

        return self._last_polarity, self._ema_v_med

    # Near/mid-field road zone in BEV used as the road-surface color reference. Wide enough that
    # a thick black dash under the bumper is a small minority; dark strokes are excluded anyway.
    _SURF_ROWS = (150, 236)
    _SURF_COLS = (60, 180)

    def _update_surface_model(self, bev: np.ndarray) -> bool:
        """EMA Lab color of the surface right under the bumper; True while it is a colored mat.

        Measured with this sampler (EMA): neutral surfaces (charcoal asphalt, white foam board,
        gray floor, both reference videos) peak at Lab chroma 17.4; the real pink mat never
        drops below ~30 while on the mat. Entry 20 / exit 14 separates them with margin.
        """
        y0, y1 = self._SURF_ROWS
        x0, x1 = self._SURF_COLS
        lab_img = cv2.cvtColor(bev[y0:y1:2, x0:x1:2], cv2.COLOR_BGR2LAB)
        lab = lab_img.reshape(-1, 3)
        # Drop black dashes/borders (and the black out-of-FOV border): keep pixels brighter than
        # 60% of the 75th luminance percentile, so markings never bias the surface estimate.
        l_img = lab_img[:, :, 0]
        l_vals = lab[:, 0]
        l_thr = max(30.0, 0.6 * float(np.percentile(l_vals, 75)))
        bright = l_img >= l_thr
        # The bright pixels only describe the ROAD when they are the majority of the zone AND of
        # the bumper footprint (the car sits on the road). On a dark mat the bright minority is
        # grass / sand / curbs at the lane edges and must never be learned as the surface.
        core = bright[25:, 18:42]  # BEV rows ~200-236, cols ~96-144 (sub-sampled grid)
        if bright.mean() >= 0.5 and core.mean() >= 0.5:
            med = np.median(lab[bright.reshape(-1)], axis=0).astype(np.float32)
            self._surf_lab = med if self._surf_lab is None else 0.3 * med + 0.7 * self._surf_lab
        elif self._surf_lab is not None:
            # Not a bright road surface: relax the chromaticity toward neutral so the latch releases
            neutral = np.array([self._surf_lab[0], 128.0, 128.0], dtype=np.float32)
            self._surf_lab = 0.7 * self._surf_lab + 0.3 * neutral
        else:
            return self._surf_colored

        L, a, b = (float(v) for v in self._surf_lab)
        c = math.hypot(a - 128.0, b - 128.0)
        c_on = float(getattr(self.cfg, "colored_surface_min_chroma", 20.0))
        if not self._surf_colored and c >= c_on and L >= 70.0:
            self._surf_colored = True
        elif self._surf_colored and (c < c_on - float(getattr(self.cfg, "colored_surface_hysteresis", 6.0)) or L < 55.0):
            self._surf_colored = False
        return self._surf_colored

    def _colored_surface_mask(self, bev: np.ndarray) -> np.ndarray:
        """Pixels whose Lab chromaticity matches the learned colored-mat surface (lighting-robust)."""
        lab = cv2.cvtColor(bev, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        L_ref, a_ref, b_ref = (float(v) for v in self._surf_lab)
        c_ref = math.hypot(a_ref - 128.0, b_ref - 128.0)
        dist = cv2.add(cv2.absdiff(a_ch, int(round(a_ref))), cv2.absdiff(b_ch, int(round(b_ref))))
        tol = max(12.0, 0.6 * c_ref)
        return _and(_le(dist, tol), _ge(l_ch, 0.45 * L_ref), self._bev_fov_mask)

    def _segment_dark_road_bev(
        self,
        gray_blur: np.ndarray,
        val: np.ndarray,
        chroma: np.ndarray,
        v_med: float,
        anchor_x: float,
    ) -> tuple[np.ndarray, np.ndarray, list[tuple[float, float]]]:
        """Segment barrier-bounded ego asphalt and neutral-white asphalt-flanked dashes in BEV."""
        # 1. Colored barriers (red curbs, yellow/tan tire walls, green grass, blue borders)
        fov = self._bev_fov_mask
        color_barrier = _and(_ge(chroma, 44), _ge(val, 54), fov)
        near_color = cv2.dilate(
            color_barrier, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        )

        # 2. Local contrast neutral-white markings
        local_bg = _local_background(gray_blur)
        contrast = cv2.subtract(gray_blur, local_bg)
        white_raw = _and(
            _ge(contrast, max(16, self.cfg.dash_contrast_thresh - 4)),
            _le(chroma, 42),
            _ge(gray_blur, max(86, int(v_med + 25))),
            cv2.bitwise_not(color_barrier),
            fov,
        )
        white_raw = cv2.morphologyEx(
            white_raw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        )

        # 3. Classify white blobs into white_curb_wall vs. candidate centerline dashes
        n_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(white_raw, connectivity=8)
        curb_lut = np.zeros(max(1, n_lbl), dtype=np.uint8)
        cand_blobs: list[tuple[int, int, int, int, int, float, float]] = []  # lbl, x, y, w, h, cx, cy

        for lbl in range(1, n_lbl):
            x = int(stats[lbl, cv2.CC_STAT_LEFT])
            y = int(stats[lbl, cv2.CC_STAT_TOP])
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            cx, cy = float(centroids[lbl, 0]), float(centroids[lbl, 1])

            if area < 14:
                continue

            # Any long continuous white strip OR white block touching a red/yellow/green barrier is a CURB!
            diag = math.hypot(bw, bh)
            is_curb = bw > 40 or bh > 72 or diag > 74 or area > 1600
            if not is_curb:
                comp_mask = labels[y : y + bh, x : x + bw] == lbl  # bbox-local (no full-frame scan)
                touches_color = (
                    np.count_nonzero(near_color[y : y + bh, x : x + bw][comp_mask]) > 0.20 * area
                )
                is_curb = touches_color
            if is_curb:
                curb_lut[lbl] = 255
            else:
                cand_blobs.append((lbl, x, y, bw, bh, cx, cy))
        white_curb_wall = curb_lut[labels]

        # 4. Watertight hard walls & flood-filled ego asphalt corridor
        # Separate true_walls (real curbs/barriers) from FOV border so sharp corner exits stay open!
        true_walls = cv2.bitwise_or(color_barrier, white_curb_wall)
        true_walls = cv2.dilate(
            true_walls, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        )
        hard_walls = cv2.bitwise_or(true_walls, cv2.bitwise_not(self._bev_fov_mask))

        asphalt_v_hi = max(112.0, min(155.0, v_med + 58.0))
        is_asphalt = _and(_le(chroma, 48), _le(val, asphalt_v_hi))
        is_dash_px = cv2.bitwise_and(white_raw, cv2.bitwise_not(white_curb_wall))
        drivable = cv2.bitwise_and(cv2.bitwise_or(is_asphalt, is_dash_px), cv2.bitwise_not(hard_walls))

        ego_corridor = self._flood_select_ego_corridor(drivable, anchor_x, color_barrier)

        # 5. Validate centerline dashes: strictly inside ego_corridor, asphalt-flanked, not checkered
        dash_lut = np.zeros(max(1, n_lbl), dtype=np.uint8)
        dash_centroids: list[tuple[float, float]] = []
        valid_blobs: list[tuple[int, int, int, int, int, float, float]] = []
        asphalt_flank_v = max(100.0, min(145.0, v_med + 46.0))

        for item in cand_blobs:
            lbl, x, y, bw, bh, cx, cy = item
            cxi = int(np.clip(round(cx), 0, self.BEV_W - 1))
            cyi = int(np.clip(round(cy), 0, self.BEV_H - 1))
            if ego_corridor[cyi, cxi] == 0 or hard_walls[cyi, cxi] > 0:
                continue

            # Check immediate left & right flanks are dark charcoal asphalt (rejects curbs & tire walls)
            pad_in = 3
            pad_out = 12
            flank_ok = True
            for fx0, fx1 in ((max(0, x - pad_out), max(0, x - pad_in)), (min(self.BEV_W, x + bw + pad_in), min(self.BEV_W, x + bw + pad_out))):
                if fx1 - fx0 < 3:
                    continue
                fv = val[y : y + bh, fx0:fx1]
                fc = chroma[y : y + bh, fx0:fx1]
                fw = hard_walls[y : y + bh, fx0:fx1]
                n_px = fv.size
                if (
                    np.count_nonzero((fv <= asphalt_flank_v) & (fc <= 50)) < 0.45 * n_px
                    or np.count_nonzero(fw) > 0.40 * n_px
                ):
                    flank_ok = False
                    break
            if flank_ok:
                valid_blobs.append(item)

        # Reject dense horizontal checkered finish-line rows (>= 4 blobs in same 12px BEV y-band)
        for item in valid_blobs:
            lbl, x, y, bw, bh, cx, cy = item
            same_row = [b for b in valid_blobs if abs(b[6] - cy) <= 12.0]
            if len(same_row) >= 4:
                continue
            dash_lut[lbl] = 255
            dash_centroids.append((cx, cy))

        dash_mask = dash_lut[labels]
        return ego_corridor, dash_mask, dash_centroids

    def _segment_light_road_bev(
        self,
        gray_blur: np.ndarray,
        val: np.ndarray,
        chroma: np.ndarray,
        v_med: float,
        anchor_x: float,
        board_override: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, np.ndarray, list[tuple[float, float]]]:
        """Segment barrier-bounded ego lane inside white foam board + black centerline dashes in BEV."""
        # 1. White foam board surface mask (eliminates dark glossy classroom floor, chairs, shoes);
        #    a colored mat supplies its own same-color surface mask instead.
        if board_override is not None:
            # Same-color mask already excludes the black borders: close only speckle so the thin
            # solid borders stay watertight walls (dashes become interior holes, refilled below).
            board_raw = board_override
            close_k = 3
        else:
            v_lo = max(96.0, min(155.0, v_med - 54.0))
            board_raw = _and(_le(chroma, 50), _ge(val, v_lo), self._bev_fov_mask)
            close_k = 15
        board_closed = cv2.morphologyEx(
            board_raw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
        )
        board_mask = self._flood_select_ego_corridor(board_closed, anchor_x, None)

        # 2. Local contrast dark marker strokes strictly inside white board
        inner_board = cv2.erode(
            board_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        )
        if np.count_nonzero(inner_board) < 0.05 * self.BEV_W * self.BEV_H:
            inner_board = board_mask
        if board_override is not None:
            # Colored mat: search strokes anywhere on/next to the mat so the solid borders are seen
            # full-length (and classified as walls) instead of clipped into dash-sized fragments.
            inner_board = cv2.bitwise_and(
                cv2.dilate(board_closed, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))),
                self._bev_fov_mask,
            )

        local_bg = _local_background(gray_blur)
        contrast = cv2.subtract(local_bg, gray_blur)
        dark_raw = _and(
            _ge(contrast, max(15, self.cfg.dash_contrast_thresh - 5)),
            _le(gray_blur, min(172, int(v_med - 18))),
            inner_board,
        )
        dark_raw = cv2.morphologyEx(
            dark_raw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        )

        # 3. Separate long continuous solid black outer lane borders from compact centerline dashes in BEV
        n_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(dark_raw, connectivity=8)
        border_lut = np.zeros(max(1, n_lbl), dtype=np.uint8)
        cand_blobs: list[tuple[int, float, float]] = []

        for lbl in range(1, n_lbl):
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            cx, cy = float(centroids[lbl, 0]), float(centroids[lbl, 1])

            if area < 12:
                continue

            diag = math.hypot(bw, bh)
            fill_ratio = area / max(1.0, float(bw * bh))
            # In 240x240 BEV, solid outer lane lines span long arcs (diag > 62 or bh > 66 or bw > 44)
            # while discrete centerline dashes are compact strokes (~6-22px wide, 15-50px tall)
            if board_override is not None:
                # Colored mat (real course): borders are long (>90 px) or very sparse in their
                # bbox (slanted/curved thin line, fill 0.06-0.09 measured). The thick near dash
                # under the bumper is up to ~75 px long with fill >= 0.4 and must stay a dash,
                # otherwise it walls off half the lane.
                is_solid_border = max(bw, bh) > 90 or area > 1600 or (diag > 62.0 and fill_ratio < 0.25)
            else:
                is_solid_border = (
                    (diag > 62.0 and fill_ratio < 0.50)
                    or (bh > 68 and bw > 14)
                    or (bw > 44 and fill_ratio < 0.50)
                    or area > 1600
                )
            if is_solid_border:
                border_lut[lbl] = 255
            else:
                cand_blobs.append((lbl, cx, cy))
        if board_override is not None and int(np.count_nonzero(border_lut)) >= 3:
            cand_blobs.extend(self._demote_flanked_centerline(labels, stats, centroids, border_lut))
        border_wall = border_lut[labels]
        if board_override is not None and border_lut.any():
            border_wall = self._extend_borders_upward(border_wall, labels, stats, border_lut)

        # 4. Barrier-bounded ego lane flood-fill: solid black outer lane borders form watertight walls!
        if board_override is not None and cand_blobs:
            # A thick dash right under the bumper touches the BEV bottom edge, so hole-filling
            # never closes it: it would split the lane and the car would track one half of it.
            # Dash-shaped strokes are road (the centerline), so they join the drivable surface.
            cand_lut = np.zeros(max(1, n_lbl), dtype=np.uint8)
            cand_lut[[lbl for lbl, _, _ in cand_blobs]] = 255
            board_mask = cv2.bitwise_or(board_mask, cand_lut[labels])
        if np.count_nonzero(border_wall) > 0:
            walls = cv2.dilate(
                border_wall, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            )
            drivable = cv2.bitwise_and(board_mask, cv2.bitwise_not(walls))
            ego_corridor = self._flood_select_ego_corridor(drivable, anchor_x, None)
            ego_corridor = cv2.bitwise_and(
                cv2.dilate(ego_corridor, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))),
                board_mask,
            )
        else:
            ego_corridor = board_mask

        # 5. Keep ONLY discrete black dashes strictly inside the barrier-bounded ego_corridor
        dash_lut = np.zeros(max(1, n_lbl), dtype=np.uint8)
        dash_centroids: list[tuple[float, float]] = []
        for lbl, cx, cy in cand_blobs:
            cxi = int(np.clip(round(cx), 0, self.BEV_W - 1))
            cyi = int(np.clip(round(cy), 0, self.BEV_H - 1))
            if ego_corridor[cyi, cxi] > 0 and border_wall[cyi, cxi] == 0:
                dash_lut[lbl] = 255
                dash_centroids.append((cx, cy))

        dash_mask = dash_lut[labels]
        return ego_corridor, dash_mask, dash_centroids

    @staticmethod
    def _demote_flanked_centerline(
        labels: np.ndarray, stats: np.ndarray, centroids: np.ndarray, border_lut: np.ndarray
    ) -> list[tuple[int, float, float]]:
        """A long dark stroke with solid borders on BOTH sides is the (merged) centerline.

        On the real course the thick near dash under the bumper often merges with the next dash
        into one stroke long enough to look like a border. Walled off, it splits the lane and
        the car tracks one half of it. Strokes flanked left AND right (on shared rows) by other
        border strokes are returned to the dash candidates and removed from ``border_lut``.
        """
        rows_x: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for lbl in np.flatnonzero(border_lut):
            x, y, bw, bh = (int(v) for v in stats[lbl, :4])
            sub = labels[y : y + bh, x : x + bw] == lbl
            cnt = sub.sum(axis=1)
            ok = cnt > 0
            mean_x = (sub * np.arange(x, x + bw)).sum(axis=1)[ok] / cnt[ok]
            rows_x[int(lbl)] = (np.arange(y, y + bh)[ok], mean_x)

        demoted: list[tuple[int, float, float]] = []
        for lbl, (ys, xs) in rows_x.items():
            left = right = False
            for other, (oys, oxs) in rows_x.items():
                if other == lbl:
                    continue
                common, ia, ib = np.intersect1d(ys, oys, return_indices=True)
                if common.size < 10:
                    continue
                gap = float(np.median(oxs[ib] - xs[ia]))
                if gap <= -14.0:
                    left = True
                elif gap >= 14.0:
                    right = True
            if left and right:
                border_lut[lbl] = 0
                demoted.append((lbl, float(centroids[lbl, 0]), float(centroids[lbl, 1])))
        return demoted

    @staticmethod
    def _extend_borders_upward(
        border_wall: np.ndarray, labels: np.ndarray, stats: np.ndarray, border_lut: np.ndarray
    ) -> np.ndarray:
        """Continue each solid border along its far-end direction (<= 60 px) to the BEV top.

        Thin black borders fade out in the far field, which would let the ego lane flood-fill
        leak over the top into the neighbouring lane of a looped track.
        """
        out = border_wall.copy()
        for lbl in np.flatnonzero(border_lut):
            x, y, bw, bh = (int(v) for v in stats[lbl, :4])
            if bh < 40 or y <= 2:
                continue
            sub = labels[y : y + min(bh, 30), x : x + bw] == lbl
            ys, xs = np.nonzero(sub)
            if ys.size < 8 or np.ptp(ys) < 8:
                continue
            slope, x_mid = np.polyfit(ys.astype(np.float64), xs.astype(np.float64), 1)
            y_top = y
            x_top = x + x_mid  # fitted x at the component's top row
            ext = min(60, y_top)
            x_end = x_top - slope * ext
            cv2.line(out, (int(round(x_top)), y_top), (int(round(x_end)), y_top - ext), 255, 3)
        return out

    def _flood_select_ego_corridor(
        self,
        drivable: np.ndarray,
        anchor_x: float,
        color_barrier: Optional[np.ndarray],
    ) -> np.ndarray:
        """Select the single connected drivable component under the car's bumper (bottom-center)."""
        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(drivable, connectivity=4)
        if n_lbl <= 1:
            return drivable

        min_comp_area = int(0.03 * self.BEV_W * self.BEV_H)
        seed_label = 0

        # First probe around ego bumper anchor (blend toward BEV center 120 to prevent edge lock-in)
        probe_center = int(np.clip(round(0.65 * anchor_x + 0.35 * (self.BEV_W * 0.5)), 36, self.BEV_W - 36))
        for dy in (4, 14, 26, 40):
            yy = self.BEV_H - 1 - dy
            for dx in (0, -12, 12, -26, 26, -42, 42, -62, 62):
                xx = int(np.clip(probe_center + dx, 0, self.BEV_W - 1))
                lbl = int(labels[yy, xx])
                if lbl > 0 and stats[lbl, cv2.CC_STAT_AREA] >= min_comp_area:
                    seed_label = lbl
                    break
            if seed_label > 0:
                break

        if seed_label == 0:
            # Fallback to largest component touching bottom-center band
            bot = labels[int(0.72 * self.BEV_H) :, int(0.18 * self.BEV_W) : int(0.82 * self.BEV_W)]
            uniq, cnts = np.unique(bot[bot > 0], return_counts=True)
            if uniq.size > 0:
                seed_label = int(uniq[int(np.argmax(cnts))])
            else:
                seed_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))

        ego = cv2.compare(labels, seed_label, cv2.CMP_EQ)

        # Fill ONLY small interior dash holes (never crossing outer barrier walls!)
        inv = cv2.bitwise_not(ego)
        nh, hlbl, hst, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
        fill_lut = np.zeros(max(1, nh), dtype=np.uint8)
        for i in range(1, nh):
            x, y, bw, bh, area = (
                hst[i, cv2.CC_STAT_LEFT],
                hst[i, cv2.CC_STAT_TOP],
                hst[i, cv2.CC_STAT_WIDTH],
                hst[i, cv2.CC_STAT_HEIGHT],
                hst[i, cv2.CC_STAT_AREA],
            )
            touches_edge = (x == 0) or (y == 0) or (x + bw >= self.BEV_W) or (y + bh >= self.BEV_H)
            if not touches_edge and area < int(0.03 * self.BEV_W * self.BEV_H):
                if color_barrier is None:
                    fill_lut[i] = 255
                else:
                    sub = hlbl[y : y + bh, x : x + bw] == i
                    if np.count_nonzero(color_barrier[y : y + bh, x : x + bw][sub]) < 0.25 * area:
                        fill_lut[i] = 255
        if nh > 1 and fill_lut.any():
            ego = cv2.bitwise_or(ego, fill_lut[hlbl])

        return ego

    # ------------------------------------------------------------------
    # Unified Likelihood Map + Bottom-Up Sliding Windows + Huber-Kalman
    # ------------------------------------------------------------------

    @staticmethod
    def _build_unified_likelihood(
        ego_corridor: np.ndarray, dash_mask: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build smooth per-pixel centerline likelihood = dash_heat + ego-corridor distance ridge."""
        dist = cv2.distanceTransform(ego_corridor, cv2.DIST_L2, 5).astype(np.float32)
        row_max = np.max(dist, axis=1, keepdims=True)
        dist_norm = np.where(row_max > 2.0, dist / np.maximum(2.0, row_max), 0.0)
        ridge = dist_norm * dist_norm

        dash_f = (dash_mask > 0).astype(np.float32)
        dash_heat = cv2.GaussianBlur(dash_f, (11, 5), 0)
        dmax = float(np.max(dash_heat))
        if dmax > 0.05:
            dash_heat = np.clip(dash_heat / max(0.35, dmax), 0.0, 1.0)

        inside = (ego_corridor > 0).astype(np.float32)
        likelihood = (2.2 * dash_heat + 0.70 * ridge) * inside
        return likelihood, dash_heat

    def _sliding_window_search(
        self,
        likelihood: np.ndarray,
        dash_heat: np.ndarray,
        ego_corridor: np.ndarray,
        anchor_x: float,
    ) -> list[_BEVWindowSample]:
        """Stack 10 bottom-up sliding windows strictly inside ego_corridor."""
        win_h = self.BEV_H // self.NUM_WINDOWS  # 24 px each
        half_win_base = 56
        half_win_step = 38

        # Anchor bottom window using bottom 3 slices (~72px) strictly inside ego_corridor.
        # Since ego_corridor is already barrier-bounded, widening to full ego_corridor when
        # the local box misses (e.g., rapid 180-deg switchback) stays 100% barrier-safe!
        bot_band = likelihood[self.BEV_H - 3 * win_h :, :]
        bot_col = np.sum(bot_band, axis=0)
        global_peak = float(np.max(bot_col))
        if global_peak <= 0.4:
            return []

        x0_lo = max(0, int(round(anchor_x)) - half_win_base)
        x0_hi = min(self.BEV_W, int(round(anchor_x)) + half_win_base + 1)
        local_peak = float(np.max(bot_col[x0_lo:x0_hi])) if x0_hi > x0_lo else 0.0

        if local_peak >= 0.45 * global_peak:
            xs_idx = np.arange(x0_lo, x0_hi, dtype=np.float32)
            prior = np.exp(-0.5 * ((xs_idx - anchor_x) / 48.0) ** 2)
            cur_x = float(x0_lo + int(np.argmax(bot_col[x0_lo:x0_hi] * (0.75 + 0.25 * prior))))
        else:
            cur_x = float(int(np.argmax(bot_col)))

        samples: list[_BEVWindowSample] = []
        slope = 0.0  # dx per window going upward
        missed_streak = 0

        for w_idx in range(self.NUM_WINDOWS):
            y_hi = self.BEV_H - w_idx * win_h
            y_lo = max(0, y_hi - win_h)
            y_mid = 0.5 * (y_lo + y_hi)

            pred_x = float(np.clip(cur_x + slope, 6.0, self.BEV_W - 7.0))
            x_lo = max(0, int(round(pred_x)) - half_win_step)
            x_hi = min(self.BEV_W, int(round(pred_x)) + half_win_step + 1)

            slice_lik = likelihood[y_lo:y_hi, x_lo:x_hi]
            slice_cor = ego_corridor[y_lo:y_hi, :]
            slice_dash = dash_heat[y_lo:y_hi, x_lo:x_hi]

            # Stop marching upward as soon as ego_corridor terminates at a horizontal curb/barrier!
            row_cor_cols = np.where(np.any(slice_cor > 0, axis=0))[0]
            if row_cor_cols.size < 14:
                missed_streak += 1
                if missed_streak >= 2 and len(samples) >= 2:
                    break
                continue

            col_profile = np.mean(slice_lik, axis=0)
            peak_val = float(np.max(col_profile))
            if peak_val < 0.12:
                missed_streak += 1
                if missed_streak >= 2 and len(samples) >= 2:
                    break
                continue

            missed_streak = 0
            # Weighted centroid of top-scoring pixels around the peak (sub-pixel smooth!)
            active = col_profile >= (0.65 * peak_val)
            xs_local = np.arange(x_lo, x_hi, dtype=np.float32)
            w_local = np.where(active, col_profile, 0.0)
            x_center = float(np.sum(xs_local * w_local) / max(1e-6, float(np.sum(w_local))))

            # Verify x_center lies inside the contiguous ego_corridor segment at this row
            l_edge, r_edge = self._corridor_edges_around(row_cor_cols, x_center)
            if (r_edge - l_edge) < 16.0:
                continue
            x_center = float(np.clip(x_center, l_edge + 6.0, r_edge - 6.0))

            # Check whether this window actually locked onto a validated dash
            dash_peak = float(np.max(np.mean(slice_dash, axis=0)))
            dash_hit = dash_peak >= 0.16

            # Weight: near/mid-field + validated dashes get stronger weight; corridor ridge smoothly bridges gaps
            near_factor = 1.0 + 0.5 * (1.0 - w_idx / float(self.NUM_WINDOWS))
            weight = (3.2 if dash_hit else 1.15) * near_factor

            samples.append(
                _BEVWindowSample(
                    y_bev=y_mid,
                    x_bev=x_center,
                    left_bev=l_edge,
                    right_bev=r_edge,
                    weight=weight,
                    dash_hit=dash_hit,
                )
            )

            # Update running upward slope smoothly (bounded so one noisy window cannot whip search box)
            if len(samples) >= 2:
                inst_dx = float(np.clip(x_center - cur_x, -28.0, 28.0))
                slope = 0.55 * inst_dx + 0.45 * slope
            cur_x = x_center

        return samples

    @staticmethod
    def _corridor_edges_around(cols: np.ndarray, x_target: float) -> tuple[float, float]:
        splits = np.where(np.diff(cols) > 4)[0]
        starts = np.concatenate(([0], splits + 1))
        ends = np.concatenate((splits, [cols.size - 1]))
        best_l, best_r = float(cols[0]), float(cols[-1])
        best_dist = 1e9
        for s, e in zip(starts, ends):
            lv, rv = float(cols[s]), float(cols[e])
            if lv <= x_target <= rv:
                return lv, rv
            dist = min(abs(x_target - lv), abs(x_target - rv))
            if dist < best_dist:
                best_dist = dist
                best_l, best_r = lv, rv
        return best_l, best_r

    def _fit_bev_polynomial(
        self, windows: list[_BEVWindowSample]
    ) -> tuple[np.ndarray, float, int, float]:
        """Fit ridge-regularized quadratic x(u) = c0 + c1*u + c2*u^2 in normalized BEV u=(H-y)/H."""
        us = np.array([(self.BEV_H - w.y_bev) / float(self.BEV_H) for w in windows], dtype=np.float64)
        xs = np.array([w.x_bev for w in windows], dtype=np.float64)
        ws = np.array([w.weight for w in windows], dtype=np.float64)
        dash_hits = sum(1 for w in windows if w.dash_hit)
        u_max = float(np.max(us))

        if len(windows) >= 4 and (u_max - float(np.min(us))) >= 0.25:
            A = np.column_stack([np.ones_like(us), us, us * us])
            W = ws[:, None]
            AtWA = (A * W).T @ A
            # Ridge regularization on slope & quadratic curvature prevents curve blow-up on short spans
            AtWA[1, 1] += 0.12
            AtWA[2, 2] += 0.65
            AtWb = (A * W).T @ xs
            try:
                state = np.linalg.solve(AtWA, AtWb)
            except np.linalg.LinAlgError:
                c1, c0 = np.polyfit(us, xs, 1, w=ws)
                state = np.array([c0, c1, 0.0], dtype=np.float64)
        else:
            c1, c0 = np.polyfit(us, xs, 1, w=ws)
            state = np.array([c0, c1, 0.0], dtype=np.float64)

        preds = state[0] + state[1] * us + state[2] * us * us
        rmse = float(np.sqrt(np.average((xs - preds) ** 2, weights=ws)))
        return state, rmse, dash_hits, u_max

    def _kalman_update(self, meas: np.ndarray, confidence: float) -> np.ndarray:
        """3-state Huber-bounded Kalman filter on BEV curve parameters [c0, c1, c2]."""
        if self._kf_state is None:
            self._kf_state = meas.copy()
            self._kf_cov = np.diag([90.0, 140.0, 180.0]).astype(np.float64)
            return self._kf_state.copy()

        # Balanced Kalman Q/R with Huber innovation bounds scaled to physical BEV state units:
        # c0 is in px (0..240), while c1/c2 are in px per normalized u in [0, 1] (range +/-180).
        Q = np.diag([14.0, 120.0, 80.0]).astype(np.float64)
        P_pred = self._kf_cov + Q

        # Measurement noise R scales inversely with confidence (keeps corridor-only hairpins responsive)
        conf_eff = max(0.30, float(confidence))
        r_scale = 1.0 / conf_eff
        R = np.diag([28.0 * r_scale, 90.0 * r_scale, 120.0 * r_scale]).astype(np.float64)

        # Huber-style physical innovation clipping in BEV units:
        innov = meas - self._kf_state
        max_innov = np.array(
            [16.0, 55.0, 40.0] if confidence >= 0.45 else [12.0, 38.0, 28.0],
            dtype=np.float64,
        )
        innov_clipped = np.clip(innov, -max_innov, max_innov)

        S = P_pred + R
        K = np.linalg.solve(S.T, P_pred.T).T
        self._kf_state = self._kf_state + K @ innov_clipped
        self._kf_cov = (np.eye(3) - K) @ P_pred

        self._kf_state[0] = float(np.clip(self._kf_state[0], 10.0, self.BEV_W - 10.0))
        return self._kf_state.copy()

    @staticmethod
    def _smooth_bev_edges(pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
        """Remove single-slice BEV edge spikes (e.g., gaps between zebra blocks) for clean overlay."""
        if len(pts) < 3:
            return pts
        cleaned: list[tuple[float, float]] = [pts[0]]
        for p in pts[1:]:
            if abs(p[0] - cleaned[-1][0]) <= 34.0:
                cleaned.append(p)
        return cleaned

    def _compute_confidence(
        self, windows: list[_BEVWindowSample], dash_hits: int, fit_rmse: float
    ) -> float:
        win_score = min(1.0, len(windows) / 7.0)
        dash_score = min(1.0, dash_hits / 4.0)
        fit_score = max(0.0, 1.0 - fit_rmse / 26.0)
        if dash_hits >= 2:
            conf = 0.42 * dash_score + 0.33 * win_score + 0.25 * fit_score
        else:
            # Corridor-only tracking still valid and smooth, with appropriately conservative confidence
            conf = 0.62 * (0.55 * win_score + 0.45 * fit_score)
        return float(np.clip(conf, 0.0, 1.0))

    def _bev_to_fpv_points(
        self,
        bev_pts: np.ndarray,
        sx: float,
        sy: float,
        orig_w: int,
        orig_h: int,
    ) -> list[tuple[int, int]]:
        if bev_pts.size == 0:
            return []
        pts = bev_pts.reshape(-1, 1, 2).astype(np.float32)
        fpv = cv2.perspectiveTransform(pts, self._M_inv).reshape(-1, 2)
        x, y = fpv[:, 0], fpv[:, 1]
        keep = (
            (x >= -0.1 * self._proc_w) & (x <= 1.1 * self._proc_w)
            & (y >= 0.40 * self._proc_h) & (y <= 1.05 * self._proc_h)
        )
        if not np.any(keep):
            return []
        ox = np.clip(np.rint(x[keep] * sx), 0, orig_w - 1).astype(np.int32)
        oy = np.clip(np.rint(y[keep] * sy), 0, orig_h - 1).astype(np.int32)
        return list(zip(ox.tolist(), oy.tolist()))
