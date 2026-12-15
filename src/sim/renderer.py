"""Vectorized 3D pinhole ground-plane FPV camera renderer.

Reproduces the exact roof-mounted mini RC car camera geometry observed in Phase 0:
- ~5.5 cm camera height above ground
- ~105 deg horizontal FOV
- Horizon at ~52-53% image height (above horizon = parallax-scrolling indoor classroom backdrop)
- Realistic micro-imperfections: camera pitch/roll vibration jitter, lighting variation, Gaussian noise
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from src.sim.track import TrackModel


class FPVGroundRenderer:
    """Fast vectorized projective ground-plane camera renderer (100+ FPS on CPU)."""

    def __init__(
        self,
        track: TrackModel,
        width: int = 640,
        height: int = 360,
        camera_height_m: float = 0.055,
        camera_pitch_deg: float = -2.0,
        camera_hfov_deg: float = 105.0,
        brightness_jitter: float = 6.0,
        noise_std: float = 3.0,
        pitch_jitter_deg: float = 0.4,
        roll_jitter_deg: float = 0.6,
        seed: int = 1234,
    ) -> None:
        self.track = track
        self.width = int(width)
        self.height = int(height)
        self.camera_height_m = float(camera_height_m)
        self.camera_pitch_deg = float(camera_pitch_deg)
        self.camera_hfov_deg = float(camera_hfov_deg)
        self.brightness_jitter = float(brightness_jitter)
        self.noise_std = float(noise_std)
        self.pitch_jitter_deg = float(pitch_jitter_deg)
        self.roll_jitter_deg = float(roll_jitter_deg)
        self._rng = np.random.default_rng(seed)

        # Pinhole camera intrinsics
        self.cx = 0.5 * self.width
        self.cy = 0.5 * self.height
        self.fx = (0.5 * self.width) / math.tan(math.radians(0.5 * self.camera_hfov_deg))
        self.fy = self.fx  # Square pixels

        # Precompute unrotated camera rays in car-aligned coordinates:
        #   +X_c = forward, +Y_c = right, +Z_c = up
        u = np.arange(self.width, dtype=np.float32)
        v = np.arange(self.height, dtype=np.float32)
        uu, vv = np.meshgrid(u, v)
        self._base_rx = np.ones_like(uu, dtype=np.float32)
        self._base_ry = (uu - self.cx) / np.float32(self.fx)
        self._base_rz = -(vv - self.cy) / np.float32(self.fy)

        # Precompute subtle optical vignette mask (darker corners like real wide-angle FPV lens)
        nx = (uu - self.cx) / (0.5 * self.width)
        ny = (vv - self.cy) / (0.5 * self.height)
        r2 = nx * nx + ny * ny
        self._vignette = np.clip(1.0 - 0.14 * r2, 0.78, 1.0).astype(np.float32)[:, :, None]

        # Nominal horizon row for the configured pitch (used to align the backdrop with the floor)
        pitch0 = math.radians(self.camera_pitch_deg)
        self._horizon_row = float(self.cy + self.fy * math.tan(-pitch0))

        # Mip pyramid of the (supersampled) ground texture: per-row LOD selection removes
        # far-field shimmer/aliasing while near-field markings stay razor sharp.
        self._mips: list[np.ndarray] = [track.texture]
        while len(self._mips) < 6 and min(self._mips[-1].shape[:2]) > 64:
            self._mips.append(cv2.pyrDown(self._mips[-1]))
        self._floor_bgr = tuple(float(c) for c in getattr(track, "floor_color_bgr", (90, 96, 102)))
        self.max_ground_dist_m = 9.0

        # Precompute 360-degree indoor classroom backdrop panorama for above-horizon realism
        self._pano_w = 2400
        self._pano_h = self.height
        self._panorama = self._build_classroom_panorama(self._pano_w, self._pano_h)

        # Pre-generated sensor-noise frames (drawing fresh Gaussian noise per frame costs ~5 ms)
        self._noise_bank: list[np.ndarray] = []
        if self.noise_std > 0.0:
            for _ in range(6):
                self._noise_bank.append(
                    self._rng.normal(0.0, self.noise_std, size=(self.height, self.width, 3)).astype(np.float32)
                )

        # Slow smoothly-varying lighting drift state
        self._light_offset = 0.0

    def _build_classroom_panorama(self, pw: int, ph: int) -> np.ndarray:
        """Soft-focus 360-degree classroom backdrop: ceiling lights, walls, whiteboards, furniture.

        The wall/floor junction sits exactly on the camera horizon and everything below it is the
        same plain floor colour the ground renderer fades into, so there is no horizon seam.
        """
        rng = np.random.default_rng(7)
        hz = int(round(self._horizon_row))
        pano = np.zeros((ph, pw, 3), dtype=np.float32)
        ceil_y = int(0.16 * ph)
        ys = np.arange(ph, dtype=np.float32)[:, None]
        # Ceiling (cool grey) -> wall (warm off-white, slightly darker toward the floor)
        ceiling = np.array([150.0, 152.0, 156.0]) - 18.0 * (ys / max(1, ceil_y))
        wall_t = np.clip((ys - ceil_y) / max(1.0, hz - ceil_y), 0.0, 1.0)
        wall = np.array([176.0, 184.0, 190.0]) - 34.0 * wall_t
        pano[:ceil_y] = ceiling[:ceil_y, None, :]
        pano[ceil_y:hz] = wall[ceil_y:hz, None, :]
        pano[hz:] = np.array(self._floor_bgr)

        def rect(x0: int, y0: int, x1: int, y1: int, col: tuple[float, float, float]) -> None:
            for off in (0, pw):  # wrap-around safe
                cv2.rectangle(pano, (x0 - off, y0), (x1 - off, y1), col, -1)

        wall_h = max(1, hz - ceil_y)
        for k, x in enumerate(range(0, pw, 300)):
            # Recessed ceiling light panels
            rect(x + 60, int(0.03 * ph), x + 170, int(0.075 * ph), (240.0, 244.0, 246.0))
            rect(x + 200, int(0.10 * ph), x + 270, int(0.13 * ph), (228.0, 232.0, 235.0))
            if k % 3 == 0:  # whiteboard with dark frame
                rect(x + 40, ceil_y + int(0.18 * wall_h), x + 250, ceil_y + int(0.62 * wall_h), (70.0, 72.0, 76.0))
                rect(x + 46, ceil_y + int(0.18 * wall_h) + 5, x + 244, ceil_y + int(0.62 * wall_h) - 5, (218.0, 224.0, 228.0))
            elif k % 3 == 1:  # door
                rect(x + 120, ceil_y + int(0.12 * wall_h), x + 175, hz, (96.0, 120.0, 150.0))
            else:  # stacked cardboard boxes
                for b in range(3):
                    bx = x + 60 + 46 * b
                    rect(bx, hz - int((0.30 + 0.12 * (b % 2)) * wall_h), bx + 42, hz, (88.0, 128.0, 168.0))
            # Chair / table silhouettes resting on the floor line
            for c in range(2):
                cx = x + 20 + 140 * c + int(rng.integers(0, 40))
                top = hz - int(0.34 * wall_h)
                rect(cx, top, cx + 52, top + 6, (48.0, 50.0, 54.0))            # seat
                rect(cx + 4, top, cx + 8, hz, (44.0, 46.0, 50.0))              # legs
                rect(cx + 44, top, cx + 48, hz, (44.0, 46.0, 50.0))
                rect(cx + 40, top - int(0.22 * wall_h), cx + 50, top, (52.0, 54.0, 60.0))  # back

        # Baseboard right above the floor line
        cv2.rectangle(pano, (0, hz - 3), (pw, hz - 1), (86.0, 92.0, 98.0), -1)
        pano = cv2.GaussianBlur(pano, (0, 0), 2.2)  # far-away & out of focus
        pano[hz:] = np.array(self._floor_bgr)
        return np.clip(pano, 0, 255).astype(np.uint8)

    def _sample_ground_lod(
        self, map_x: np.ndarray, map_y: np.ndarray, dist_fwd: np.ndarray, ground_rows: np.ndarray
    ) -> np.ndarray:
        """Remap the ground texture with per-row trilinear mip-LOD blending (float32 BGR)."""
        h, w = map_x.shape
        out = np.zeros((h, w, 3), dtype=np.float32)
        ppm = float(self.track.ppm)
        center = dist_fwd[:, w // 2]
        d = np.where(ground_rows, np.maximum(center, 1e-3), 1e-3).astype(np.float64)
        # Texels covered by one pixel: depth footprint d^2/(f*h), lateral footprint d/f
        foot_depth = ppm * d * d / (self.fy * self.camera_height_m)
        foot_lat = ppm * d / self.fx
        lod = np.log2(np.maximum(1e-6, np.sqrt(foot_depth * foot_lat))) - 0.25
        n_lev = len(self._mips)
        lod = np.clip(lod, 0.0, n_lev - 1.0)
        border = self._floor_bgr
        for k in range(n_lev):
            wk = np.clip(1.0 - np.abs(lod - k), 0.0, 1.0)
            wk = np.where(ground_rows, wk, 0.0)
            rows = np.nonzero(wk > 1e-3)[0]
            if rows.size == 0:
                continue
            r0, r1 = int(rows[0]), int(rows[-1]) + 1
            sc = np.float32(1.0 / (1 << k))
            mx = (map_x[r0:r1] + 0.5) * sc - 0.5
            my = (map_y[r0:r1] + 0.5) * sc - 0.5
            img = cv2.remap(
                self._mips[k], mx, my,
                interpolation=cv2.INTER_CUBIC if k == 0 else cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT, borderValue=border,
            )
            out[r0:r1] += img.astype(np.float32) * wk[r0:r1, None, None].astype(np.float32)

        # Near-field rows are magnified (one texel spans several pixels): restore crisp marking
        # edges like the real lens with an unsharp mask whose strength follows the magnification.
        foot = np.sqrt(foot_depth * foot_lat)
        amount = np.where(ground_rows, np.clip((1.0 / np.maximum(foot, 1e-3) - 1.0) * 0.45, 0.0, 1.1), 0.0)
        rows = np.nonzero(amount > 0.02)[0]
        if rows.size:
            r0, r1 = int(rows[0]), int(rows[-1]) + 1
            band = out[r0:r1]
            blur = cv2.GaussianBlur(band, (0, 0), 1.6)
            a = amount[r0:r1, None, None].astype(np.float32)
            out[r0:r1] = band + a * (band - blur)
        return out

    def render(self, x_m: float, y_m: float, yaw_rad: float, speed_mps: float = 0.0) -> np.ndarray:
        """Render one realistic BGR FPV camera frame from pose (x_m, y_m, yaw_rad)."""
        # Vibration jitter scales slightly with car speed
        vib = 0.35 + 0.65 * min(1.0, abs(speed_mps) / 0.8)
        pitch_deg = self.camera_pitch_deg + float(self._rng.normal(0.0, self.pitch_jitter_deg * vib))
        roll_deg = float(self._rng.normal(0.0, self.roll_jitter_deg * vib))

        pitch = math.radians(pitch_deg)
        roll = math.radians(roll_deg)
        cp, sp = math.cos(pitch), math.sin(pitch)
        cr, sr = math.cos(roll), math.sin(roll)

        # Apply camera roll (around +X_c forward) then pitch (positive = nose down -> +X toward -Z)
        # Step 1: roll around X
        ry1 = cr * self._base_ry - sr * self._base_rz
        rz1 = sr * self._base_ry + cr * self._base_rz
        rx1 = self._base_rx
        # Step 2: pitch around Y (+pitch tilts forward ray downward toward -Z)
        rx = cp * rx1 + sp * rz1
        ry = ry1
        rz = -sp * rx1 + cp * rz1

        # Ground-plane intersection (Z = 0, camera at Z = h_cam)
        ground_mask = rz < -0.012
        denom = np.where(ground_mask, -rz, 1.0)
        scale = np.float32(self.camera_height_m) / denom
        dist_fwd = np.where(ground_mask, rx * scale, 0.0)
        dist_right = np.where(ground_mask, ry * scale, 0.0)

        # Ground extends (floor beyond the mat/board) almost to the horizon; mip-LOD handles aliasing
        valid_ground = ground_mask & (dist_fwd > 0.01) & (dist_fwd < self.max_ground_dist_m)

        cos_y = np.float32(math.cos(yaw_rad))
        sin_y = np.float32(math.sin(yaw_rad))
        wx = np.float32(x_m) + dist_fwd * cos_y - dist_right * sin_y
        wy = np.float32(y_m) + dist_fwd * sin_y + dist_right * cos_y

        map_x, map_y = self.track.world_to_tex(wx, wy)
        ground_rows = np.any(valid_ground, axis=1)
        ground_img = self._sample_ground_lod(map_x, map_y, dist_fwd, ground_rows)

        # Build parallax-shifted indoor arena backdrop for pixels above the horizon
        yaw_shift = int(round((yaw_rad / (2.0 * math.pi)) * self._pano_w)) % self._pano_w
        slice_w = int(round((self.camera_hfov_deg / 360.0) * self._pano_w))
        cols = (np.linspace(0, slice_w - 1, self.width).astype(np.int32) + yaw_shift) % self._pano_w
        bg = self._panorama[:, cols, :]

        # Short soft blend over the last metres before the horizon (no hard seam, no fog smear)
        fade_m = 2.5
        alpha_ground = np.where(
            valid_ground,
            np.clip((self.max_ground_dist_m - dist_fwd) / fade_m, 0.0, 1.0),
            0.0,
        ).astype(np.float32)[:, :, None]
        f32 = ground_img * alpha_ground + bg.astype(np.float32) * (1.0 - alpha_ground)

        # Apply subtle lens vignette, smooth ambient brightness variation, and sensor noise
        if self.brightness_jitter > 0.0:
            self._light_offset = 0.92 * self._light_offset + float(
                self._rng.normal(0.0, self.brightness_jitter * 0.25)
            )
            self._light_offset = float(
                np.clip(self._light_offset, -self.brightness_jitter, self.brightness_jitter)
            )
        else:
            self._light_offset = 0.0

        f32 = f32 * self._vignette + np.float32(self._light_offset)
        if self._noise_bank:
            f32 += self._noise_bank[int(self._rng.integers(0, len(self._noise_bank)))]

        return np.clip(f32, 0.0, 255.0).astype(np.uint8)
