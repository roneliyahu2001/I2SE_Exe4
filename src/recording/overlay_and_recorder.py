"""HUD overlay renderer and synchronized race bundle recorder.

Every run produces a synchronized bundle:
  1. original.mp4   -- raw unmodified frames (QuickTime/browser-playable H.264 avc1)
  2. overlay.mp4    -- annotated frames with YELLOW lane centerline + Wheel/Speed HUD
  3. telemetry.csv  -- exact columns `time,frame,wheel,speed` (1 row per video frame at exact FPS)
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from src.config import RecordingConfig, resolve_repo_path
from src.interfaces import ControlCommand, FramePacket, LaneDetection


@dataclass
class RecordingMetadata:
    bundle_dir: Path
    original_video_path: Path
    overlay_video_path: Path
    telemetry_csv_path: Path
    codec_used: str
    fps: float
    frame_count: int


def render_hud_overlay(
    frame: np.ndarray,
    detection: LaneDetection,
    command: ControlCommand,
    fps_actual: float = 0.0,
    elapsed_sec: float = 0.0,
    lap_count: int = 0,
    mode_label: str = "AUTO",
    config: RecordingConfig | None = None,
) -> np.ndarray:
    """Render yellow centerline, subtle lane boundaries, and Wheel/Speed HUD onto a copy of frame."""
    cfg = config or RecordingConfig()
    out = frame.copy()
    h, w = out.shape[:2]
    scale = max(0.55, min(1.35, w / 848.0))

    yellow = tuple(int(c) for c in cfg.overlay_centerline_color_bgr)  # (0, 255, 255)
    boundary_col = tuple(int(c) for c in cfg.overlay_boundary_color_bgr)
    target_col = tuple(int(c) for c in cfg.overlay_target_color_bgr)
    line_thick = max(2, int(round(cfg.centerline_thickness * scale)))

    # 1. Draw subtle lane boundaries (translucent ribbon + thin boundary strokes)
    if len(detection.left_boundary_points) >= 2 and len(detection.right_boundary_points) >= 2:
        ribbon = out.copy()
        poly_pts = np.array(
            detection.left_boundary_points + list(reversed(detection.right_boundary_points)),
            dtype=np.int32,
        )
        cv2.fillPoly(ribbon, [poly_pts], (60, 110, 40))
        cv2.addWeighted(ribbon, 0.16, out, 0.84, 0, out)

    for pts in (detection.left_boundary_points, detection.right_boundary_points):
        if len(pts) >= 2:
            arr = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(out, [arr], False, boundary_col, max(1, int(round(2 * scale))), cv2.LINE_AA)

    # 2. Draw detected dash centroids subtly so reviewer can verify tracking anchor points
    for dx, dy in detection.dash_points:
        cv2.circle(out, (dx, dy), max(3, int(round(4 * scale))), (0, 200, 255), -1, cv2.LINE_AA)

    # 3. Draw the primary YELLOW lane centerline ("middle line") with dark outline for contrast on white boards!
    if len(detection.centerline_points) >= 2:
        pts_arr = np.array(detection.centerline_points, dtype=np.int32).reshape((-1, 1, 2))
        # Dark casing makes bright yellow pop cleanly on BOTH dark mats AND bright white boards
        cv2.polylines(
            out, [pts_arr], False, (20, 20, 20), line_thick + max(2, int(round(3 * scale))), cv2.LINE_AA
        )
        cv2.polylines(out, [pts_arr], False, yellow, line_thick, cv2.LINE_AA)

    # 4. Draw lookahead target point & reference center guide
    if detection.target_point is not None:
        tx, ty = detection.target_point
        cv2.line(out, (w // 2, h - 1), (tx, ty), (180, 180, 180), max(1, int(round(1.5 * scale))), cv2.LINE_AA)
        cv2.circle(out, (tx, ty), max(5, int(round(7 * scale))), (20, 20, 20), -1, cv2.LINE_AA)
        cv2.circle(out, (tx, ty), max(3, int(round(5 * scale))), target_col, -1, cv2.LINE_AA)

    # 5. Top translucent HUD bar (Wheel %, Speed %, Confidence, FPS, Timer/Laps)
    hud_h = int(round(88 * scale))
    hud_overlay = out.copy()
    cv2.rectangle(hud_overlay, (0, 0), (w, hud_h), (16, 18, 24), -1)
    cv2.addWeighted(hud_overlay, 0.72, out, 0.28, 0, out)

    pad = int(round(14 * scale))
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Wheel text + visual steering bar (0..100%, 50% centered)
    wheel = command.wheel
    speed = command.speed
    dir_txt = "STRAIGHT" if abs(wheel - 50.0) < 3.0 else ("RIGHT" if wheel > 50.0 else "LEFT")
    wheel_str = f"Wheel: {wheel:5.1f}% ({dir_txt})"
    speed_str = f"Speed: {speed:5.1f}%"

    cv2.putText(
        out, wheel_str, (pad, int(round(28 * scale))), font, 0.65 * scale, (0, 255, 255), max(1, int(round(2 * scale))), cv2.LINE_AA
    )
    # Steering gauge bar
    bar_x = pad
    bar_y = int(round(40 * scale))
    bar_w = int(round(210 * scale))
    bar_h = int(round(14 * scale))
    cv2.rectangle(out, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (70, 75, 85), -1)
    mid_x = bar_x + bar_w // 2
    knob_x = bar_x + int(round((wheel / 100.0) * bar_w))
    cv2.line(out, (mid_x, bar_y - 3), (mid_x, bar_y + bar_h + 3), (230, 230, 230), max(1, int(round(1.5 * scale))))
    fill_col = (0, 230, 120) if abs(wheel - 50.0) < 18 else (0, 180, 255)
    cv2.rectangle(out, (min(mid_x, knob_x), bar_y + 2), (max(mid_x, knob_x), bar_y + bar_h - 2), fill_col, -1)
    cv2.circle(out, (knob_x, bar_y + bar_h // 2), max(4, int(round(6 * scale))), (0, 255, 255), -1, cv2.LINE_AA)

    # Speed text + throttle bar (0..100%, forward only)
    sp_x = pad + int(round(295 * scale))
    sp_col = (80, 90, 255) if command.safety_stop else (90, 240, 140)
    cv2.putText(
        out, speed_str, (sp_x, int(round(28 * scale))), font, 0.65 * scale, sp_col, max(1, int(round(2 * scale))), cv2.LINE_AA
    )
    sp_bar_w = int(round(170 * scale))
    cv2.rectangle(out, (sp_x, bar_y), (sp_x + sp_bar_w, bar_y + bar_h), (70, 75, 85), -1)
    sp_fill_w = int(round((speed / 100.0) * sp_bar_w))
    cv2.rectangle(out, (sp_x, bar_y + 2), (sp_x + sp_fill_w, bar_y + bar_h - 2), sp_col, -1)

    # Status line under bars (polarity, detection mode, confidence)
    conf_pct = int(round(detection.confidence * 100))
    pol_short = "DARK-MAT" if detection.detected_polarity == "dark_road" else "WHITE-BOARD"
    status_line = f"Conf: {conf_pct:3d}% | Track: {pol_short} ({detection.detection_mode})"
    if command.safety_stop:
        status_line += " | SAFETY STOP"
    cv2.putText(
        out, status_line, (pad, int(round(74 * scale))), font, 0.48 * scale, (215, 220, 230), max(1, int(round(1.3 * scale))), cv2.LINE_AA
    )

    # Right-aligned telemetry block (Mode, FPS, Timer, Laps)
    right_x = w - int(round(220 * scale))
    cv2.putText(
        out, f"{mode_label} | {fps_actual:4.1f} FPS", (right_x, int(round(28 * scale))), font, 0.55 * scale, (235, 240, 245), max(1, int(round(1.6 * scale))), cv2.LINE_AA
    )
    cv2.putText(
        out, f"T: {elapsed_sec:5.1f}s | Laps: {lap_count}", (right_x, int(round(56 * scale))), font, 0.55 * scale, (190, 230, 255), max(1, int(round(1.5 * scale))), cv2.LINE_AA
    )

    return out


class RaceRecorder:
    """Writes synchronized original.mp4, overlay.mp4, and telemetry.csv (time,frame,wheel,speed)."""

    def __init__(
        self,
        run_name: str,
        fps: float,
        frame_size: tuple[int, int],
        config: RecordingConfig | None = None,
        output_dir: Path | None = None,
    ) -> None:
        self.cfg = config or RecordingConfig()
        self.fps = float(fps) if fps > 0 else 25.0
        self.frame_size = (int(frame_size[0]), int(frame_size[1]))

        if output_dir is not None:
            self.bundle_dir = Path(output_dir)
        else:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            safe_name = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in run_name)
            root = resolve_repo_path(self.cfg.output_root)
            self.bundle_dir = root / f"{ts}_{safe_name}"

        self.bundle_dir.mkdir(parents=True, exist_ok=True)
        self.original_path = self.bundle_dir / "original.mp4"
        self.overlay_path = self.bundle_dir / "overlay.mp4"
        self.csv_path = self.bundle_dir / "telemetry.csv"

        self._orig_writer, self._codec_used = self._open_writer(self.original_path)
        self._over_writer, _ = self._open_writer(self.overlay_path, forced_codec=self._codec_used)

        self._csv_file = self.csv_path.open("w", newline="", encoding="utf-8")
        self._csv_writer = csv.writer(self._csv_file)
        self._csv_writer.writerow(["time", "frame", "wheel", "speed"])

        self._frames_written = 0
        self._closed = False

    def _open_writer(
        self, path: Path, forced_codec: Optional[str] = None
    ) -> tuple[cv2.VideoWriter, str]:
        codecs = [forced_codec] if forced_codec else list(self.cfg.codec_preference)
        if "mp4v" not in codecs:
            codecs.append("mp4v")

        for codec in codecs:
            fourcc = cv2.VideoWriter_fourcc(*codec)
            writer = cv2.VideoWriter(str(path), fourcc, self.fps, self.frame_size)
            if writer.isOpened():
                return writer, codec
            writer.release()

        raise RuntimeError(
            f"Failed to open OpenCV VideoWriter for {path} with codecs {codecs}"
        )

    def write(
        self,
        packet: FramePacket,
        overlay_frame: np.ndarray,
        command: ControlCommand,
    ) -> None:
        if self._closed:
            return
        w, h = self.frame_size
        orig = packet.frame
        if orig.shape[1] != w or orig.shape[0] != h:
            orig = cv2.resize(orig, (w, h))
        over = overlay_frame
        if over.shape[1] != w or over.shape[0] != h:
            over = cv2.resize(over, (w, h))

        self._orig_writer.write(orig)
        self._over_writer.write(over)

        # Exact frame-rate-aligned timestamp (1 row per frame, zero drift/drops)
        t_sec = self._frames_written / self.fps
        self._csv_writer.writerow(
            [
                f"{t_sec:.6f}",
                self._frames_written,
                f"{command.wheel:.2f}",
                f"{command.speed:.2f}",
            ]
        )
        self._frames_written += 1

    def close(self) -> RecordingMetadata:
        if not self._closed:
            self._orig_writer.release()
            self._over_writer.release()
            self._csv_file.flush()
            self._csv_file.close()
            self._closed = True

        return RecordingMetadata(
            bundle_dir=self.bundle_dir,
            original_video_path=self.original_path,
            overlay_video_path=self.overlay_path,
            telemetry_csv_path=self.csv_path,
            codec_used=self._codec_used,
            fps=self.fps,
            frame_count=self._frames_written,
        )

    def __enter__(self) -> "RaceRecorder":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
