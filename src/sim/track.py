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
        texture_supersample: float = 2.0,
        border_width_m: float = 0.013,
        left_border_m: Optional[np.ndarray] = None,
        right_border_m: Optional[np.ndarray] = None,
        mat_m: Optional[tuple[float, float, float, float]] = None,
    ) -> None:
        """``left_border_m`` / ``right_border_m``: the lines as drawn on a real mat (closed polygons, driven
        clockwise: left = outer), instead of a constant distance from the dashes. ``mat_m``: x0, y0, x1, y1."""
        self.name = name
        self.theme = theme
        self.borders_m = None if left_border_m is None or right_border_m is None else (
            np.asarray(left_border_m, dtype=np.float64), np.asarray(right_border_m, dtype=np.float64))
        self.mat_m = mat_m
        self.lane_width_m = float(lane_width_m)
        self.lane_half_width_m = 0.5 * self.lane_width_m
        # Texture is rendered supersampled (default 2x) so the low 5.5 cm FPV camera sees crisp
        # near-field markings; the renderer's mip-LOD pyramid keeps the far field alias-free.
        self.base_ppm = int(pixels_per_meter)
        self.ppm = max(1, int(round(self.base_ppm * float(texture_supersample))))
        # Plain floor colour visible beyond the printed mat / foam board (renderer border value)
        self.floor_color_bgr: tuple[int, int, int] = (88, 94, 100) if theme == "dark_mat" else (72, 88, 106)
        self.dash_length_m = float(dash_length_m)
        self.dash_gap_m = float(dash_gap_m)
        self.dash_width_m = float(dash_width_m)
        self.border_width_m = float(border_width_m)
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

    def in_lane(self, x_m: float, y_m: float, lateral_error_m: float) -> bool:
        """Is this point between the two borders?"""
        if self.borders_m is None:
            return abs(lateral_error_m) <= self.lane_half_width_m
        outer, inner = (b.astype(np.float32) for b in self.borders_m)
        p = (float(x_m), float(y_m))
        return cv2.pointPolygonTest(outer, p, False) >= 0 and cv2.pointPolygonTest(inner, p, False) <= 0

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
        if self.theme == "pink_mat":
            # Real classroom course: saturated pink foam mat, black borders & black dashes
            return self._render_white_board_texture(board_tint_bgr=(0.56, 0.43, 1.0))
        return self._render_dark_mat_texture()

    def _fractal_noise(
        self, rng: np.random.Generator, cells_m: tuple[float, ...], amps: tuple[float, ...],
        aspect: float = 1.0,
    ) -> np.ndarray:
        """Spatially-correlated (value-noise) texture in grey levels: sum of bicubic octaves."""
        out = np.zeros((self.tex_h, self.tex_w), dtype=np.float32)
        for cell_m, amp in zip(cells_m, amps):
            gw = max(2, int(self.world_w_m / cell_m))
            gh = max(2, int(self.world_h_m / (cell_m * aspect)))
            grid = rng.normal(0.0, 1.0, size=(gh, gw)).astype(np.float32)
            out += amp * cv2.resize(grid, (self.tex_w, self.tex_h), interpolation=cv2.INTER_CUBIC)
        return out

    def _offset_band_quads(
        self, tex: np.ndarray, off_in: float, off_out: float, stride: int, colors: tuple[tuple[int, int, int], ...]
    ) -> None:
        """Fill alternating-colour quads in a ribbon between two lateral offsets on both sides."""
        n = len(self.centerline_m)
        for sign in (-1.0, 1.0):
            a = self.centerline_m + sign * self.right_normals * off_in
            b = self.centerline_m + sign * self.right_normals * off_out
            for k, i in enumerate(range(0, n, stride)):
                j = (i + stride) % n
                quad = self._to_px(np.array([a[i], a[j], b[j], b[i]]))
                cv2.fillConvexPoly(tex, quad, colors[k % len(colors)], cv2.LINE_AA)

    def _render_dark_mat_texture(self) -> np.ndarray:
        """Printed race mat: mowed turf, sand runoff, yellow/black barriers, curbs, grainy asphalt."""
        rng = np.random.default_rng(42)
        hw = self.lane_half_width_m

        # 1. Infield turf with mowed stripes (period 0.30 m) + soft mottling
        yy, xx = np.mgrid[0 : self.tex_h, 0 : self.tex_w].astype(np.float32)
        stripe = np.sin((xx + yy) * (2.0 * math.pi / (0.30 * self.ppm * math.sqrt(2.0)))) * 7.0
        mottle = self._fractal_noise(rng, (0.12, 0.04), (4.0, 2.0))
        shade = stripe + mottle
        base = np.array([44.0, 122.0, 52.0], dtype=np.float32)
        tex = np.clip(base[None, None, :] + shade[:, :, None] * np.array([0.6, 1.0, 0.7], dtype=np.float32), 0, 255).astype(np.uint8)
        del yy, xx, stripe, mottle, shade

        n = len(self.centerline_m)
        step = 2
        # 2. Yellow/black trackside barrier ribbon (outermost), then sand runoff over it
        self._offset_band_quads(
            tex, hw + 0.078, hw + 0.098, max(4, int(round(0.05 / 0.005))),
            ((0, 196, 236), (34, 34, 36)),
        )
        left_runoff = self.centerline_m - self.right_normals * (hw + 0.078)
        right_runoff = self.centerline_m + self.right_normals * (hw + 0.078)
        runoff_col = (116, 166, 196)
        for i in range(0, n, step):
            j = (i + step) % n
            quad = self._to_px(np.array([left_runoff[i], right_runoff[i], right_runoff[j], left_runoff[j]]))
            cv2.fillConvexPoly(tex, quad, runoff_col, cv2.LINE_AA)

        # 3. Red/white racing curbs
        self._offset_band_quads(
            tex, hw, hw + 0.024, max(4, int(round(0.055 / 0.005))),
            ((44, 48, 214), (236, 238, 240)),
        )

        # 4. Charcoal asphalt ribbon
        left_edge = self.centerline_m - self.right_normals * hw
        right_edge = self.centerline_m + self.right_normals * hw
        asphalt_col = (54, 54, 56)
        road_mask = np.zeros((self.tex_h, self.tex_w), dtype=np.uint8)
        for i in range(0, n, step):
            j = (i + step) % n
            quad = self._to_px(np.array([left_edge[i], right_edge[i], right_edge[j], left_edge[j]]))
            cv2.fillConvexPoly(tex, quad, asphalt_col, cv2.LINE_AA)
            cv2.fillConvexPoly(road_mask, quad, 255)

        # 5. Correlated grain everywhere (aggregate-like on asphalt, weave on sand/turf), no static
        grain = self._fractal_noise(rng, (0.05, 0.012, 0.004), (1.6, 1.8, 1.4))
        grain += (road_mask > 0).astype(np.float32) * self._fractal_noise(rng, (0.0025,), (2.2,))
        tex = np.clip(tex.astype(np.float32) + grain[:, :, None], 0, 255).astype(np.uint8)
        del grain, road_mask

        # 6. Thin white shoulder lines, checkered start/finish, curved white dashes
        edge_thick = max(2, int(round(0.0055 * self.ppm)))
        cv2.polylines(tex, [self._to_px(left_edge)], True, (214, 218, 222), edge_thick, cv2.LINE_AA)
        cv2.polylines(tex, [self._to_px(right_edge)], True, (214, 218, 222), edge_thick, cv2.LINE_AA)
        self._draw_checkered_finish(tex, s_center=0.0)
        self._draw_centerline_dashes(tex, dash_color=(240, 242, 244), skip_near_start_m=0.14)

        # Gentle optical softness (~1.2 mm) so edges are anti-aliased but still crisp
        return cv2.GaussianBlur(tex, (0, 0), 0.0012 * self.ppm)

    def _render_wood_floor(self, rng: np.random.Generator) -> np.ndarray:
        """Grey-brown laminate classroom floor: staggered planks, per-plank tint, long grain."""
        plank_w = 0.14 * self.ppm
        plank_l = 1.10 * self.ppm
        yy, xx = np.mgrid[0 : self.tex_h, 0 : self.tex_w].astype(np.float32)
        row = np.floor(yy / plank_w)
        stagger = (row * 0.37 % 1.0) * plank_l
        col = np.floor((xx + stagger) / plank_l)
        plank_id = (row * 131 + col * 17).astype(np.int64) % 97
        tint = (np.sin(plank_id * 12.9898) * 43758.5453) % 1.0  # deterministic per-plank hash
        lum = 92.0 + (tint - 0.5) * 16.0
        grain = self._fractal_noise(rng, (0.30, 0.06), (3.0, 2.5), aspect=0.08)
        lum = lum + grain
        # Dark seams along plank edges and end joints
        seam = (np.mod(yy, plank_w) < max(1.0, 0.0025 * self.ppm)) | (
            np.mod(xx + stagger, plank_l) < max(1.0, 0.0025 * self.ppm)
        )
        lum = np.where(seam, lum - 22.0, lum)
        tex = np.stack([lum * 0.80, lum * 0.94, lum * 1.12], axis=-1)
        return np.clip(tex, 0, 255).astype(np.uint8)

    def _render_white_board_texture(
        self, board_tint_bgr: tuple[float, float, float] = (1.0, 1.0, 1.0)
    ) -> np.ndarray:
        """Foam board (white, or tinted e.g. pink) over a laminate classroom floor; black borders & dashes."""
        rng = np.random.default_rng(108)
        tex = self._render_wood_floor(rng)

        pts_px = self._to_px(self.centerline_m)
        rad_px = int((self.lane_half_width_m + 0.08) * self.ppm)
        pad_px = int(0.09 * self.ppm)
        bx0 = max(pad_px, int(np.min(pts_px[:, 0]) - rad_px))
        by0 = max(pad_px, int(np.min(pts_px[:, 1]) - rad_px))
        bx1 = min(self.tex_w - pad_px, int(np.max(pts_px[:, 0]) + rad_px))
        by1 = min(self.tex_h - pad_px, int(np.max(pts_px[:, 1]) + rad_px))
        if self.mat_m is not None:
            (bx0, by0), (bx1, by1) = self._to_px(np.asarray(self.mat_m, dtype=np.float64).reshape(2, 2)).tolist()

        # Soft contact shadow under the board edge
        shadow = np.zeros((self.tex_h, self.tex_w), dtype=np.float32)
        sh = int(0.012 * self.ppm)
        cv2.rectangle(shadow, (bx0 - sh, by0 - sh), (bx1 + sh, by1 + sh), 1.0, -1)
        shadow = cv2.GaussianBlur(shadow, (0, 0), 0.008 * self.ppm)
        tex = (tex.astype(np.float32) * (1.0 - 0.35 * shadow[:, :, None])).astype(np.uint8)

        # Foam board: gentle illumination gradient + paper-like micro texture
        board_h, board_w = max(1, by1 - by0), max(1, bx1 - bx0)
        gy, gx = np.mgrid[0:board_h, 0:board_w].astype(np.float32)
        grad = 200.0 + 14.0 * (gx / board_w) - 10.0 * (gy / board_h)
        micro = self._fractal_noise(rng, (0.08, 0.01), (1.6, 1.2))[by0:by1, bx0:bx1]
        lum = grad + micro
        tb, tg, tr = board_tint_bgr
        board = np.stack([(lum - 3.0) * tb, lum * tg, (lum + 1.0) * tr], axis=-1)
        tex[by0:by1, bx0:bx1] = np.clip(board, 0, 255).astype(np.uint8)
        # Thin light-grey foam edge
        cv2.rectangle(tex, (bx0, by0), (bx1 - 1, by1 - 1), (168, 172, 175), max(2, int(0.004 * self.ppm)), cv2.LINE_AA)

        # Solid black outer lane borders (marker tape) + black dashed centerline
        left_edge = self.centerline_m - self.right_normals * self.lane_half_width_m
        right_edge = self.centerline_m + self.right_normals * self.lane_half_width_m
        if self.borders_m is not None:
            left_edge, right_edge = self.borders_m
        border_thick = max(3, int(round(self.border_width_m * self.ppm)))
        cv2.polylines(tex, [self._to_px(left_edge)], True, (26, 26, 28), border_thick, cv2.LINE_AA)
        cv2.polylines(tex, [self._to_px(right_edge)], True, (26, 26, 28), border_thick, cv2.LINE_AA)
        self._draw_centerline_dashes(tex, dash_color=(26, 26, 28), skip_near_start_m=0.0)

        return cv2.GaussianBlur(tex, (0, 0), 0.0012 * self.ppm)

    def _draw_centerline_dashes(
        self,
        tex: np.ndarray,
        dash_color: tuple[int, int, int],
        skip_near_start_m: float = 0.0,
    ) -> None:
        cycle = self.dash_length_m + self.dash_gap_m
        half_w = 0.5 * self.dash_width_m
        n = len(self.centerline_m)
        s = 0.0
        while s < self.total_length_m:
            s_end = s + self.dash_length_m
            dist_start = min(s, self.total_length_m - s)
            if dist_start >= skip_near_start_m:
                # Subdivide each dash into 3 curved sub-segments so dashes bend smoothly on hairpins
                sub_s = np.linspace(s, s_end, 4)
                for k in range(3):
                    i0 = int(np.searchsorted(self.arc_s_m, sub_s[k] % self.total_length_m)) % n
                    i1 = int(np.searchsorted(self.arc_s_m, sub_s[k + 1] % self.total_length_m)) % n
                    if i0 != i1:
                        p0, n0 = self.centerline_m[i0], self.right_normals[i0]
                        p1, n1 = self.centerline_m[i1], self.right_normals[i1]
                        quad = self._to_px(
                            np.array([p0 - n0 * half_w, p0 + n0 * half_w, p1 + n1 * half_w, p1 - n1 * half_w])
                        )
                        cv2.fillConvexPoly(tex, quad, dash_color, cv2.LINE_AA)
            s += cycle

    def _draw_checkered_finish(self, tex: np.ndarray, s_center: float = 0.0) -> None:
        n_rows = 3
        n_cols = 8
        row_len = 0.028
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
                cv2.fillConvexPoly(tex, quad, col, cv2.LINE_AA)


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
        border_width_m=float(raw.get("border_width_m", 0.013)),
        texture_supersample=float(raw.get("texture_supersample", 2.0)),
        left_border_m=raw.get("left_border_m"),
        right_border_m=raw.get("right_border_m"),
        mat_m=raw.get("mat_m"),
    )
