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

        # Precompute 360-degree indoor classroom backdrop panorama for above-horizon realism
        self._pano_w = 1800
        self._pano_h = self.height
        self._panorama = self._build_classroom_panorama(self._pano_w, self._pano_h)

        # Slow smoothly-varying lighting drift state
        self._light_offset = 0.0

    def _build_classroom_panorama(self, pw: int, ph: int) -> np.ndarray:
        """Build a 360-degree indoor classroom backdrop (ceiling lights, beige walls, tables)."""
        pano = np.zeros((ph, pw, 3), dtype=np.uint8)
        # Ceiling gradient (top 38%)
        for y in range(int(0.42 * ph)):
            t = y / max(1.0, 0.42 * ph)
            val = int(145 - 25 * t)
            pano[y, :] = (val - 12, val - 2, val + 6)

        # Classroom wall & wooden wainscoting (middle band up to horizon)
        wall_top = int(0.32 * ph)
        wall_mid = int(0.46 * ph)
        pano[wall_top:wall_mid, :] = (118, 132, 140)
        pano[wall_mid:, :] = (84, 98, 108)

        # Vertical wall panels / pillars & table silhouettes (give realistic yaw parallax)
        for x in range(0, pw, 150):
            cv2.rectangle(pano, (x + 20, wall_top), (x + 48, wall_mid + 20), (62, 86, 114), -1)
            # Distant ceiling fluorescent fixtures
            cv2.rectangle(pano, (x + 40, int(0.08 * ph)), (x + 95, int(0.14 * ph)), (235, 240, 242), -1)
            cv2.rectangle(pano, (x + 65, int(0.20 * ph)), (x + 115, int(0.25 * ph)), (225, 232, 236), -1)

        # Dark chair/table legs right above horizon (mimics real classroom floor clutter)
        for x in range(30, pw, 95):
            cv2.rectangle(pano, (x, wall_mid), (x + 12, int(0.58 * ph)), (45, 48, 52), -1)
            cv2.rectangle(pano, (x + 35, wall_mid + 8), (x + 44, int(0.58 * ph)), (52, 55, 60), -1)

        # Horizontal baseboard rail near horizon
        cv2.line(pano, (0, int(0.51 * ph)), (pw, int(0.51 * ph)), (65, 72, 78), 3)
        pano = cv2.GaussianBlur(pano, (5, 5), 1.2)
        return pano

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

        # Cap max ground distance to avoid extreme aliasing right on horizon pixel line
        valid_ground = ground_mask & (dist_fwd > 0.01) & (dist_fwd < 4.5)

        cos_y = np.float32(math.cos(yaw_rad))
        sin_y = np.float32(math.sin(yaw_rad))
        wx = np.float32(x_m) + dist_fwd * cos_y - dist_right * sin_y
        wy = np.float32(y_m) + dist_fwd * sin_y + dist_right * cos_y

        map_x, map_y = self.track.world_to_tex(wx, wy)
        ground_img = cv2.remap(
            self.track.texture,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

        # Build parallax-shifted classroom backdrop for pixels above the horizon
        yaw_shift = int(round((yaw_rad / (2.0 * math.pi)) * self._pano_w)) % self._pano_w
        # Slice width proportional to HFOV
        slice_w = int(round((self.camera_hfov_deg / 360.0) * self._pano_w))
        cols = (np.linspace(0, slice_w - 1, self.width).astype(np.int32) + yaw_shift) % self._pano_w
        bg = self._panorama[:, cols, :]

        frame = np.where(valid_ground[:, :, None], ground_img, bg)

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

        f32 = frame.astype(np.float32) * self._vignette + np.float32(self._light_offset)
        if self.noise_std > 0.0:
            noise = self._rng.normal(0.0, self.noise_std, size=frame.shape).astype(np.float32)
            f32 += noise

        return np.clip(f32, 0.0, 255.0).astype(np.uint8)
