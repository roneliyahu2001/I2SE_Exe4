"""Closed-loop spline track representation and high-resolution procedural texture renderer.

Supports both real course themes discovered in Phase 0:
- `dark_mat`: Dark charcoal asphalt, white dashed centerline, red/white curbs, yellow/black barriers,
  green/tan mat surround, and a checkered start/finish line.
- `white_board`: Bright white foam board over darker classroom floor, solid black outer lane borders,
  and black dashed centerline.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import yaml

from src.config import resolve_repo_path


@dataclass
class TrackProjection:
    """Closest point on track centerline to a world (x, y) query."""

    index: int
    s_m: float                 # Arc-length along closed track [0, total_length_m)
    lateral_error_m: float     # Signed distance from centerline (+ = right of tangent, - = left)
    tangent_yaw: float         # Track heading angle in radians (+x right, +y down)
    cx: float                  # Closest centerline x (m)
    cy: float                  # Closest centerline y (m)


class TrackModel:
    """Smooth closed-loop 2D track with procedural top-down ground texture."""

    def __init__(
        self,
        name: str,
        waypoints_m: np.ndarray,
        theme: str = "dark_mat",
        lane_width_m: float = 0.28,
        pixels_per_meter: int = 280,
        dash_length_m: float = 0.085,
        dash_gap_m: float = 0.075,
        dash_width_m: float = 0.018,
        start_s_m: float = 0.30,
        margin_m: float = 0.70,
    ) -> None:
        self.name = name
        self.theme = theme
        self.lane_width_m = float(lane_width_m)
        self.lane_half_width_m = 0.5 * self.lane_width_m
        self.ppm = int(pixels_per_meter)
        self.dash_length_m = float(dash_length_m)
        self.dash_gap_m = float(dash_gap_m)
        self.dash_width_m = float(dash_width_m)
        self.start_s_m = float(start_s_m)

        # Build dense uniformly-spaced periodic Catmull-Rom spline centerline
        pts = self._build_periodic_spline(waypoints_m, ds_m=0.005)
        self.centerline_m = pts  # (N, 2)
        diffs = np.roll(pts, -1, axis=0) - pts
        seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
        self.arc_s_m = np.concatenate(([0.0], np.cumsum(seg_lens[:-1])))
        self.total_length_m = float(np.sum(seg_lens))

        # Smooth tangent vectors & normals (+normal points RIGHT of forward tangent in +y-down coords)
        tangents = np.roll(pts, -1, axis=0) - np.roll(pts, 1, axis=0)
        t_norm = np.hypot(tangents[:, 0], tangents[:, 1])[:, None]
        self.tangents = tangents / np.maximum(1e-8, t_norm)
        self.yaws = np.arctan2(self.tangents[:, 1], self.tangents[:, 0])
        # Right normal for (+x right, +y down): (-ty, tx)
        self.right_normals = np.column_stack([-self.tangents[:, 1], self.tangents[:, 0]])

        # World bounds for ground-plane texture
        min_xy = np.min(pts, axis=0) - (self.lane_half_width_m + margin_m)
        max_xy = np.max(pts, axis=0) + (self.lane_half_width_m + margin_m)
        self.origin_x_m = float(min_xy[0])
        self.origin_y_m = float(min_xy[1])
        self.world_w_m = float(max_xy[0] - min_xy[0])
        self.world_h_m = float(max_xy[1] - min_xy[1])

        self.tex_w = int(math.ceil(self.world_w_m * self.ppm))
        self.tex_h = int(math.ceil(self.world_h_m * self.ppm))
        self.texture: np.ndarray = self._render_texture()

    def world_to_tex(self, wx: np.ndarray | float, wy: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
        tx = (np.asarray(wx, dtype=np.float32) - self.origin_x_m) * self.ppm
        ty = (np.asarray(wy, dtype=np.float32) - self.origin_y_m) * self.ppm
        return tx, ty

    def pose_at_s(self, s_m: float) -> tuple[float, float, float]:
        s_wrapped = s_m % self.total_length_m
        idx = int(np.searchsorted(self.arc_s_m, s_wrapped)) % len(self.centerline_m)
        return (
            float(self.centerline_m[idx, 0]),
            float(self.centerline_m[idx, 1]),
            float(self.yaws[idx]),
        )

    def project(self, x_m: float, y_m: float, hint_idx: Optional[int] = None) -> TrackProjection:
        """Project world (x, y) onto closest centerline point (fast local window with global fallback)."""
        n = len(self.centerline_m)
        if hint_idx is not None:
            # Search +/- 90 samples (~0.45 m) around last index first
            offs = (np.arange(-90, 91) + hint_idx) % n
            sub = self.centerline_m[offs]
            d2 = (sub[:, 0] - x_m) ** 2 + (sub[:, 1] - y_m) ** 2
            local_min = int(np.argmin(d2))
            if d2[local_min] < (self.lane_width_m * 1.5) ** 2:
                idx = int(offs[local_min])
            else:
                d2_all = (self.centerline_m[:, 0] - x_m) ** 2 + (self.centerline_m[:, 1] - y_m) ** 2
                idx = int(np.argmin(d2_all))
        else:
            d2_all = (self.centerline_m[:, 0] - x_m) ** 2 + (self.centerline_m[:, 1] - y_m) ** 2
            idx = int(np.argmin(d2_all))

        cx, cy = float(self.centerline_m[idx, 0]), float(self.centerline_m[idx, 1])
        nx, ny = float(self.right_normals[idx, 0]), float(self.right_normals[idx, 1])
        lat_err = (x_m - cx) * nx + (y_m - cy) * ny
        return TrackProjection(
            index=idx,
            s_m=float(self.arc_s_m[idx]),
            lateral_error_m=float(lat_err),
            tangent_yaw=float(self.yaws[idx]),
            cx=cx,
            cy=cy,
        )

    # ------------------------------------------------------------------
    # Geometry & Procedural Texture Generation
    # ------------------------------------------------------------------

    @staticmethod
    def _build_periodic_spline(waypoints: np.ndarray, ds_m: float = 0.005) -> np.ndarray:
        """Centripetal periodic Catmull-Rom spline resampled at uniform arc-length ds_m."""
        wp = np.asarray(waypoints, dtype=np.float64)
        m = len(wp)
        if m < 4:
            raise ValueError("Track requires at least 4 waypoints.")

        dense: list[np.ndarray] = []
        samples_per_seg = 40
        ts = np.linspace(0.0, 1.0, samples_per_seg, endpoint=False)[:, None]

        for i in range(m):
            p0 = wp[(i - 1) % m]
            p1 = wp[i]
            p2 = wp[(i + 1) % m]
            p3 = wp[(i + 2) % m]
            # Standard Catmull-Rom basis (tension = 0.5)
            t2 = ts * ts
            t3 = t2 * ts
            seg = 0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * ts
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            )
            dense.append(seg)

        raw = np.vstack(dense)
        # Uniform arc-length resampling
        diffs = np.roll(raw, -1, axis=0) - raw
        lens = np.hypot(diffs[:, 0], diffs[:, 1])
        cum = np.concatenate(([0.0], np.cumsum(lens)))
        total_len = float(cum[-1])
        n_out = max(200, int(round(total_len / ds_m)))
        target_s = np.linspace(0.0, total_len, n_out, endpoint=False)

        raw_closed = np.vstack([raw, raw[0:1]])
        x_u = np.interp(target_s, cum, raw_closed[:, 0])
        y_u = np.interp(target_s, cum, raw_closed[:, 1])
        return np.column_stack([x_u, y_u])

    def _to_px(self, pts_m: np.ndarray) -> np.ndarray:
        tx, ty = self.world_to_tex(pts_m[:, 0], pts_m[:, 1])
        return np.column_stack([np.round(tx), np.round(ty)]).astype(np.int32)

    def _render_texture(self) -> np.ndarray:
        if self.theme == "white_board":
            return self._render_white_board_texture()
        return self._render_dark_mat_texture()

    def _render_dark_mat_texture(self) -> np.ndarray:
        """Render dark printed race mat with white dashes, curbs, barriers & checkered finish."""
        rng = np.random.default_rng(42)
        tex = np.zeros((self.tex_h, self.tex_w, 3), dtype=np.uint8)

        # Warm sand/tan mat base with subtle green infield islands (like demo1 / 20261108 videos)
        tex[:, :] = (82, 165, 205)  # Tan/sand BGR
        # Add lush green patches around track edges
        yy, xx = np.mgrid[0 : self.tex_h, 0 : self.tex_w]
        green_zone = ((np.sin(xx / 130.0) * np.cos(yy / 130.0)) > -0.15)
        tex[green_zone] = (46, 138, 62)

        # Compute outer and inner curb / asphalt ribbons
        left_curb = self.centerline_m - self.right_normals * (self.lane_half_width_m + 0.024)
        right_curb = self.centerline_m + self.right_normals * (self.lane_half_width_m + 0.024)
        left_edge = self.centerline_m - self.right_normals * self.lane_half_width_m
        right_edge = self.centerline_m + self.right_normals * self.lane_half_width_m

        # Draw red/white alternating curbs along both track edges
        curb_stride = max(4, int(round(0.055 / 0.005)))
        n = len(self.centerline_m)
        for i in range(0, n, curb_stride):
            j = (i + curb_stride) % n
            col = (42, 42, 210) if ((i // curb_stride) % 2 == 0) else (232, 232, 232)
            # Left curb quad
            quad_l = self._to_px(
                np.array([left_curb[i], left_curb[j], left_edge[j], left_edge[i]])
            )
            cv2.fillConvexPoly(tex, quad_l, col, cv2.LINE_AA)
            # Right curb quad
            quad_r = self._to_px(
                np.array([right_edge[i], right_edge[j], right_curb[j], right_curb[i]])
            )
            cv2.fillConvexPoly(tex, quad_r, col, cv2.LINE_AA)

        # Draw dark charcoal asphalt road surface
        # Fill in overlapping quads along spline (handles concave S-curves & hairpins cleanly!)
        step = 3
        asphalt_col = (56, 54, 52)
        for i in range(0, n, step):
            j = (i + step) % n
            quad = self._to_px(
                np.array([left_edge[i], right_edge[i], right_edge[j], left_edge[j]])
            )
            cv2.fillConvexPoly(tex, quad, asphalt_col)

        # Subtle asphalt surface grain so it isn't flat synthetic color
        grain = rng.integers(-6, 7, size=(self.tex_h, self.tex_w, 1), dtype=np.int16)
        tex = np.clip(tex.astype(np.int16) + grain, 0, 255).astype(np.uint8)

        # Draw checkered start/finish line around s = 0
        self._draw_checkered_finish(tex, s_center=0.0)

        # Draw bright white dashed centerline (skipping right on top of checkered start/finish)
        self._draw_centerline_dashes(
            tex,
            dash_color=(236, 236, 236),
            skip_near_start_m=0.14,
        )

        # Slight anti-aliasing blur matching real camera optical softness
        tex = cv2.GaussianBlur(tex, (3, 3), 0.6)
        return tex

    def _render_white_board_texture(self) -> np.ndarray:
        """Render white marker board on darker classroom floor with black borders & black dashes."""
        rng = np.random.default_rng(108)
        tex = np.zeros((self.tex_h, self.tex_w, 3), dtype=np.uint8)

        # Darker grey-brown glossy classroom floor surround (like Ex4_FPV/4-8.mp4)
        tex[:, :] = (82, 88, 96)

        # Bright off-white foam board rectangle encompassing track with realistic margin
        pad_px = int(0.18 * self.ppm)
        pts_px = self._to_px(self.centerline_m)
        rad_px = int((self.lane_half_width_m + 0.08) * self.ppm)
        bx0 = max(pad_px // 2, int(np.min(pts_px[:, 0]) - rad_px))
        by0 = max(pad_px // 2, int(np.min(pts_px[:, 1]) - rad_px))
        bx1 = min(self.tex_w - pad_px // 2, int(np.max(pts_px[:, 0]) + rad_px))
        by1 = min(self.tex_h - pad_px // 2, int(np.max(pts_px[:, 1]) + rad_px))

        # Slight illumination gradient across the white foam board
        board_h = max(1, by1 - by0)
        board_w = max(1, bx1 - bx0)
        gy, gx = np.mgrid[0:board_h, 0:board_w]
        grad = (196.0 + 16.0 * (gx / board_w) - 10.0 * (gy / board_h)).astype(np.float32)
        board = np.stack([grad - 2, grad, grad + 1], axis=-1)
        noise = rng.normal(0.0, 2.2, size=(board_h, board_w, 1))
        tex[by0:by1, bx0:bx1] = np.clip(board + noise, 0, 255).astype(np.uint8)

        # Thin subtle board edge shadow
        cv2.rectangle(tex, (bx0, by0), (bx1, by1), (135, 138, 140), 3)

        # Draw solid black left & right lane boundaries
        left_edge = self.centerline_m - self.right_normals * self.lane_half_width_m
        right_edge = self.centerline_m + self.right_normals * self.lane_half_width_m
        border_thick = max(3, int(round(0.013 * self.ppm)))
        cv2.polylines(tex, [self._to_px(left_edge)], True, (24, 24, 26), border_thick, cv2.LINE_AA)
        cv2.polylines(tex, [self._to_px(right_edge)], True, (24, 24, 26), border_thick, cv2.LINE_AA)

        # Draw black dashed centerline
        self._draw_centerline_dashes(tex, dash_color=(24, 24, 26), skip_near_start_m=0.0)

        tex = cv2.GaussianBlur(tex, (3, 3), 0.6)
        return tex

    def _draw_centerline_dashes(
        self,
        tex: np.ndarray,
        dash_color: tuple[int, int, int],
        skip_near_start_m: float = 0.0,
    ) -> None:
        cycle = self.dash_length_m + self.dash_gap_m
        half_w = 0.5 * self.dash_width_m
        s = 0.0
        while s < self.total_length_m:
            s_end = s + self.dash_length_m
            # Skip checkered finish zone on dark_mat
            dist_start = min(s, self.total_length_m - s)
            if dist_start >= skip_near_start_m:
                i0 = int(np.searchsorted(self.arc_s_m, s % self.total_length_m)) % len(self.centerline_m)
                i1 = int(np.searchsorted(self.arc_s_m, s_end % self.total_length_m)) % len(self.centerline_m)
                if i0 != i1:
                    p0, n0 = self.centerline_m[i0], self.right_normals[i0]
                    p1, n1 = self.centerline_m[i1], self.right_normals[i1]
                    quad = self._to_px(
                        np.array([p0 - n0 * half_w, p0 + n0 * half_w, p1 + n1 * half_w, p1 - n1 * half_w])
                    )
                    cv2.fillConvexPoly(tex, quad, dash_color, cv2.LINE_AA)
            s += cycle

    def _draw_checkered_finish(self, tex: np.ndarray, s_center: float = 0.0) -> None:
        n_rows = 2
        n_cols = 8
        row_len = 0.035
        col_w = self.lane_width_m / n_cols
        for r in range(n_rows):
            s0 = (s_center + (r - n_rows / 2.0) * row_len) % self.total_length_m
            s1 = (s0 + row_len) % self.total_length_m
            i0 = int(np.searchsorted(self.arc_s_m, s0)) % len(self.centerline_m)
            i1 = int(np.searchsorted(self.arc_s_m, s1)) % len(self.centerline_m)
            p0, n0 = self.centerline_m[i0], self.right_normals[i0]
            p1, n1 = self.centerline_m[i1], self.right_normals[i1]
            for c in range(n_cols):
                lat0 = -self.lane_half_width_m + c * col_w
                lat1 = lat0 + col_w
                col = (238, 238, 238) if (r + c) % 2 == 0 else (30, 30, 32)
                quad = self._to_px(
                    np.array([p0 + n0 * lat0, p0 + n0 * lat1, p1 + n1 * lat1, p1 + n1 * lat0])
                )
                cv2.fillConvexPoly(tex, quad, col)


def load_track(path: str | Path, theme_override: Optional[str] = None) -> TrackModel:
    """Load a TrackModel from a YAML track config file."""
    track_path = resolve_repo_path(path)
    with track_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    theme = theme_override or raw.get("theme", "dark_mat")
    return TrackModel(
        name=raw.get("name", track_path.stem),
        waypoints_m=np.asarray(raw["waypoints_m"], dtype=np.float64),
        theme=theme,
        lane_width_m=float(raw.get("lane_width_m", 0.28)),
        pixels_per_meter=int(raw.get("pixels_per_meter", 280)),
        dash_length_m=float(raw.get("dash_length_m", 0.085)),
        dash_gap_m=float(raw.get("dash_gap_m", 0.075)),
        dash_width_m=float(raw.get("dash_width_m", 0.018)),
        start_s_m=float(raw.get("start_s_m", 0.30)),
    )
