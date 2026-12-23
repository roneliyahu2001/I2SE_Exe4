"""HUD overlay renderer and synchronized race bundle recorder.

Every run produces a synchronized bundle:
  1. original.mp4   -- camera frames without overlay (H.264, playable on phones / macOS / Windows)
  2. overlay.mp4    -- annotated frames with YELLOW lane centerline + Wheel/Speed HUD
  3. telemetry.csv  -- exact columns `time,frame,wheel,speed` (1 row per video frame at exact FPS)
  (+ diagnostics.csv -- per-frame stage timings & stream freshness, written by the pipeline)

``RaceRecorder.write()`` only enqueues: the recorder's writer thread feeds the CSV and two ffmpeg encoder
processes in submission order, so all files stay frame-synchronized. Without ffmpeg OpenCV encodes.
"""

from __future__ import annotations

import csv
import queue
import sys
import threading
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Sequence

import cv2
import numpy as np

from src.config import RecordingConfig, VisionConfig, resolve_repo_path
from src.interfaces import ControlCommand, FramePacket, LaneDetection
from src.recording.video_writer import H264PipeWriter, ffmpeg_available, fit_frame, output_size

# Cache the first working codec per preference tuple so FFmpeg never spams errors on retries
_WORKING_CODEC_CACHE: dict[tuple[str, ...], str] = {}


def _smooth_curve(points: list[tuple[int, int]], samples: int = 40) -> np.ndarray:
    """Evenly resampled, lightly smoothed polyline along the points (follows hairpins that bend back)."""
    if len(points) < 3:
        return np.array(points, dtype=np.int32).reshape((-1, 1, 2))
    arr = np.asarray(points, dtype=np.float64)
    step = np.hypot(*np.diff(arr, axis=0).T)
    arr, step = arr[np.r_[True, step > 0]], step[step > 0]
    if len(arr) < 3:
        return np.round(arr).astype(np.int32).reshape((-1, 1, 2))
    s = np.r_[0.0, np.cumsum(step)]
    grid = np.linspace(0.0, s[-1], samples)
    pts = np.column_stack([np.interp(grid, s, arr[:, 0]), np.interp(grid, s, arr[:, 1])])
    pad = np.vstack([2 * pts[0] - pts[2:0:-1], pts, 2 * pts[-1] - pts[-2:-4:-1]])  # mirrored ends stay put
    out = (pad[:-4] + 2 * pad[1:-3] + 3 * pad[2:-2] + 2 * pad[3:-1] + pad[4:]) / 9.0
    return np.round(out).astype(np.int32).reshape((-1, 1, 2))


def _drop_edge_pinned(points: list[tuple[int, int]], w: int, margin: int = 4) -> list[tuple[int, int]]:
    """Remove boundary points collapsed onto the image's left/right edge (projection clipping).

    Poorly bounded corridors project onto x=0 / x=W-1, which drew vertical cyan bars glued to the
    frame edges. Those points carry no lane information, so they are simply not drawn.
    """
    return [(x, y) for (x, y) in points if margin < x < w - 1 - margin]


def _dashed_polyline(
    img: np.ndarray, pts: np.ndarray, color: tuple[int, int, int], thick: int, dash: int, gap: int
) -> None:
    """Draw a dashed polyline along pts (N x 2) with dash/gap lengths in pixels."""
    if len(pts) < 2:
        return
    seg = np.diff(pts.astype(np.float32), axis=0)
    seg_len = np.hypot(seg[:, 0], seg[:, 1])
    s_cum = np.concatenate(([0.0], np.cumsum(seg_len)))
    total = float(s_cum[-1])
    period = float(dash + gap)
    s = 0.0
    while s < total:
        s_end = min(total, s + dash)
        xs = np.interp([s, s_end], s_cum, pts[:, 0].astype(np.float32))
        ys = np.interp([s, s_end], s_cum, pts[:, 1].astype(np.float32))
        cv2.line(img, (int(xs[0]), int(ys[0])), (int(xs[1]), int(ys[1])), color, thick, cv2.LINE_AA)
        s += period


def _corridor_polygon(left: Optional[np.ndarray], right: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """Lane-corridor polygon sampled over the y-span BOTH boundaries share (no ragged wedges)."""
    if left is None or right is None or len(left) < 3 or len(right) < 3:
        return None
    lp = left.reshape(-1, 2).astype(np.float64)
    rp = right.reshape(-1, 2).astype(np.float64)
    y_lo = max(lp[:, 1].min(), rp[:, 1].min())
    y_hi = min(lp[:, 1].max(), rp[:, 1].max())
    span = max(float(np.ptp(lp[:, 1])), float(np.ptp(rp[:, 1])))
    if y_hi - y_lo < max(12.0, 0.45 * span):
        return None
    ys = np.linspace(y_hi, y_lo, 24)
    lo, ro = np.argsort(lp[:, 1]), np.argsort(rp[:, 1])
    xl = np.interp(ys, lp[lo, 1], lp[lo, 0])
    xr = np.interp(ys, rp[ro, 1], rp[ro, 0])
    if np.median(xr - xl) <= 4.0:
        return None
    left_side = np.column_stack([xl, ys])
    right_side = np.column_stack([xr, ys])[::-1]
    return np.round(np.vstack([left_side, right_side])).astype(np.int32)


def _blend_roi(out: np.ndarray, pts: np.ndarray, pad: int, draw, alpha: float) -> None:
    """Alpha-blend a drawing into ``out`` touching only the bounding box of ``pts`` (no full-frame copy)."""
    h, w = out.shape[:2]
    pts = np.asarray(pts).reshape(-1, 2)
    x0 = max(0, int(pts[:, 0].min()) - pad - 2)
    y0 = max(0, int(pts[:, 1].min()) - pad - 2)
    x1 = min(w, int(pts[:, 0].max()) + pad + 3)
    y1 = min(h, int(pts[:, 1].max()) + pad + 3)
    if x1 <= x0 or y1 <= y0:
        return
    roi = out[y0:y1, x0:x1]
    layer = roi.copy()
    draw(layer, np.array([x0, y0], dtype=np.int32))
    cv2.addWeighted(layer, alpha, roi, 1.0 - alpha, 0, dst=roi)


@dataclass
class RecordingMetadata:
    bundle_dir: Path
    original_video_path: Path
    overlay_video_path: Path
    telemetry_csv_path: Path
    codec_used: str
    fps: float
    frame_count: int


ROI_FRAME_COLOR = (235, 235, 235)   # soft white crop frame
ROI_TRAPEZOID_COLOR = (255, 215, 120)  # pale cyan-blue IPM outline (BGR)


def _draw_roi_frame(out: np.ndarray, vcfg: VisionConfig, scale: float) -> None:
    """Dim the ignored region, outline the ROI crop band and the IPM trapezoid (in place)."""
    from src.vision.lane_detector import roi_geometry  # local: avoid import cycle at module load

    h, w = out.shape[:2]
    geo = roi_geometry(vcfg)
    fx0, fy0, fx1, fy1 = geo.band
    x0, x1 = int(round(fx0 * w)), int(round(fx1 * w))
    y0, y1 = int(round(fy0 * h)), int(round(fy1 * h))
    # Light dim (x0.62) of what the detector never reads: above/below the band, and side margins
    for sl in (np.s_[:y0], np.s_[y1:], np.s_[y0:y1, :x0], np.s_[y0:y1, x1:]):
        region = out[sl]
        if region.size:
            cv2.convertScaleAbs(region, dst=region, alpha=0.62)
    t = max(1, int(round(1.2 * scale)))
    # Crop band: thin frame with brighter corner brackets
    cv2.rectangle(out, (x0, y0), (max(x0, x1 - 1), max(y0, y1 - 1)), ROI_FRAME_COLOR, 1, cv2.LINE_AA)
    arm = int(round(22 * scale))
    for cx, cy, dx, dy in ((x0, y0, 1, 1), (x1 - 1, y0, -1, 1), (x0, y1 - 1, 1, -1), (x1 - 1, y1 - 1, -1, -1)):
        cv2.line(out, (cx, cy), (cx + dx * arm, cy), ROI_FRAME_COLOR, t + 1, cv2.LINE_AA)
        cv2.line(out, (cx, cy), (cx, cy + dy * arm), ROI_FRAME_COLOR, t + 1, cv2.LINE_AA)
    # IPM trapezoid (bottom corners lie just outside the frame; clipped by the drawing)
    trap = np.array([[fx * w, fy * h] for fx, fy in geo.trapezoid], dtype=np.float32)
    shift = 4
    pts = np.round(trap * (1 << shift)).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(out, [pts], True, ROI_TRAPEZOID_COLOR, t, cv2.LINE_AA, shift)
    fs = 0.42 * scale
    cv2.putText(out, "ROI", (x0 + arm + int(6 * scale), y0 + int(16 * scale)),
                cv2.FONT_HERSHEY_SIMPLEX, fs, ROI_FRAME_COLOR, max(1, t - 1), cv2.LINE_AA)


def render_hud_overlay(
    frame: np.ndarray,
    detection: LaneDetection,
    command: ControlCommand,
    fps_actual: float = 0.0,
    elapsed_sec: float = 0.0,
    lap_count: int = 0,
    mode_label: str = "AUTO",
    config: RecordingConfig | None = None,
    show_roi: bool = True,
    vision_config: VisionConfig | None = None,
    diag_lines: Optional[Sequence[str]] = None,
    max_width: Optional[int] = None,
) -> np.ndarray:
    """Render yellow centerline, subtle lane boundaries, and Wheel/Speed HUD onto a copy of frame.

    ``show_roi`` draws the exact region the detector analyses (ROI crop band from
    ``vision_config`` + IPM trapezoid) and lightly dims everything it ignores.
    ``diag_lines`` (live mode) are drawn bottom-left: PC latency, stream FPS, frame age, decoder.
    ``max_width`` renders a smaller overlay (cheaper; the recording and the phone are smaller anyway).
    """
    cfg = config or RecordingConfig()
    if max_width is not None and frame.shape[1] > max_width:
        fw, fh = frame.shape[1], frame.shape[0]
        out = fit_frame(frame, output_size((fw, fh), max_width))
        kx, ky = out.shape[1] / fw, out.shape[0] / fh

        def fit(pts: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
            return [(int(round(x * kx)), int(round(y * ky))) for x, y in pts]

        target = detection.target_point
        detection = replace(
            detection,
            centerline_points=fit(detection.centerline_points),
            left_boundary_points=fit(detection.left_boundary_points),
            right_boundary_points=fit(detection.right_boundary_points),
            target_point=None if target is None else fit([target])[0],
        )
    else:
        out = frame.copy()
    h, w = out.shape[:2]
    scale = max(0.55, min(2.6, w / 848.0))  # HUD grows with resolution (crisp on 1080p too)
    if show_roi:
        _draw_roi_frame(out, vision_config or VisionConfig(), scale)

    yellow = tuple(int(c) for c in cfg.overlay_centerline_color_bgr)  # (0, 255, 255)
    boundary_col = tuple(int(c) for c in cfg.overlay_boundary_color_bgr)
    target_col = tuple(int(c) for c in cfg.overlay_target_color_bgr)
    line_thick = max(2, int(round(cfg.centerline_thickness * scale)))

    reason = getattr(command, "reason", "") or ""
    on_memory = reason == "turn_memory"
    low_conf = (
        on_memory
        or detection.confidence < 0.50
        or detection.detection_mode in ("bev_hold", "hold", "none")
    )

    # 1. Smooth lane boundary curves & clean translucent corridor fill (edge-pinned points dropped)
    left_pts = _drop_edge_pinned(detection.left_boundary_points, w)
    right_pts = _drop_edge_pinned(detection.right_boundary_points, w)
    left_curve = _smooth_curve(left_pts, samples=32) if len(left_pts) >= 3 else None
    right_curve = _smooth_curve(right_pts, samples=32) if len(right_pts) >= 3 else None
    if left_curve is not None:
        left_curve[:, 0, 0] = np.clip(left_curve[:, 0, 0], 0, w - 1)
    if right_curve is not None:
        right_curve[:, 0, 0] = np.clip(right_curve[:, 0, 0], 0, w - 1)

    poly_pts = _corridor_polygon(left_curve, right_curve) if not low_conf else None
    if poly_pts is not None:
        _blend_roi(out, poly_pts, 0, lambda img, off: cv2.fillPoly(img, [poly_pts - off], (120, 200, 70), cv2.LINE_AA), 0.08)

    for curve in (left_curve, right_curve):
        if curve is not None and len(curve) >= 2 and not low_conf:
            # Subtle dark casing + crisp cyan boundary stroke
            cv2.polylines(out, [curve], False, (20, 24, 30), max(2, int(round(3.5 * scale))), cv2.LINE_AA)
            cv2.polylines(out, [curve], False, boundary_col, max(1, int(round(2.0 * scale))), cv2.LINE_AA)

    # 2a. Low confidence / hold / turn memory: dashed translucent amber centerline (the car is
    #     steering on memory, so a crisp solid line would overstate what vision sees right now)
    if low_conf and len(detection.centerline_points) >= 2:
        smooth_cl = _smooth_curve(detection.centerline_points, samples=36)
        pts_2d = smooth_cl.reshape((-1, 2))
        amber = (0, 170, 255)
        dash_px = max(8, int(round(14 * scale)))
        _blend_roi(
            out, pts_2d, line_thick + 4,
            lambda img, off: _dashed_polyline(img, pts_2d - off, amber, line_thick, dash_px, dash_px),
            0.70,
        )

    # 2b. Smooth glowing YELLOW lane centerline with subtle perspective taper (confident frames)
    if not low_conf and len(detection.centerline_points) >= 2:
        smooth_cl = _smooth_curve(detection.centerline_points, samples=36)
        pts_2d = smooth_cl.reshape((-1, 2))
        # Soft outer glow blended cleanly into road
        glow_th = line_thick + max(6, int(round(8 * scale)))
        _blend_roi(
            out, pts_2d, glow_th,
            lambda img, off: cv2.polylines(img, [smooth_cl - off.reshape(1, 1, 2)], False, (0, 200, 255), glow_th, cv2.LINE_AA),
            0.22,
        )
        # Crisp dark casing for contrast on both dark mats and white boards
        cv2.polylines(
            out, [smooth_cl], False, (18, 20, 24), line_thick + max(2, int(round(2.5 * scale))), cv2.LINE_AA
        )
        # Perspective-tapered bright yellow core (thicker near bottom, sleeker toward horizon)
        n_seg = len(pts_2d) - 1
        for i in range(n_seg):
            t = i / max(1, n_seg - 1)  # 0 = bottom (near), 1 = top (far)
            seg_thick = max(2, int(round(line_thick * (1.15 - 0.45 * t))))
            cv2.line(out, tuple(pts_2d[i]), tuple(pts_2d[i + 1]), yellow, seg_thick, cv2.LINE_AA)

    # 3. Clean lookahead target reticle (no cluttered straight line across road)
    if detection.target_point is not None and not low_conf:
        tx, ty = detection.target_point
        r_outer = max(6, int(round(8 * scale)))
        r_inner = max(3, int(round(4 * scale)))
        cv2.circle(out, (tx, ty), r_outer + 1, (18, 20, 24), max(2, int(round(2.5 * scale))), cv2.LINE_AA)
        cv2.circle(out, (tx, ty), r_outer, target_col, max(1, int(round(1.8 * scale))), cv2.LINE_AA)
        cv2.circle(out, (tx, ty), r_inner, yellow, -1, cv2.LINE_AA)

    # 4. Compact translucent top HUD bar (leaves full view of horizon & road)
    hud_h = int(round(68 * scale))
    hud_roi = out[: min(h, hud_h + 1)]
    cv2.addWeighted(hud_roi, 0.28, np.full_like(hud_roi, (14, 17, 23)), 0.72, 0, dst=hud_roi)
    cv2.line(out, (0, hud_h), (w, hud_h), (48, 56, 70), 1)

    pad = int(round(12 * scale))
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Wheel text + visual steering bar (0..100%, 50% centered)
    wheel = command.wheel
    speed = command.speed
    dir_txt = "STRAIGHT" if abs(wheel - 50.0) < 3.0 else ("RIGHT" if wheel > 50.0 else "LEFT")
    wheel_str = f"Wheel: {wheel:5.1f}% ({dir_txt})"
    speed_str = f"Speed: {speed:5.1f}%"

    cv2.putText(
        out, wheel_str, (pad, int(round(22 * scale))), font, 0.56 * scale, (0, 245, 255), max(1, int(round(1.6 * scale))), cv2.LINE_AA
    )
    # Steering gauge bar
    bar_x = pad
    bar_y = int(round(31 * scale))
    bar_w = int(round(195 * scale))
    bar_h = int(round(11 * scale))
    cv2.rectangle(out, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (55, 62, 74), -1)
    mid_x = bar_x + bar_w // 2
    knob_x = bar_x + int(round((wheel / 100.0) * bar_w))
    cv2.line(out, (mid_x, bar_y - 2), (mid_x, bar_y + bar_h + 2), (220, 225, 235), max(1, int(round(1.2 * scale))))
    fill_col = (80, 230, 140) if abs(wheel - 50.0) < 18 else (0, 190, 255)
    cv2.rectangle(out, (min(mid_x, knob_x), bar_y + 2), (max(mid_x, knob_x), bar_y + bar_h - 2), fill_col, -1)
    cv2.circle(out, (knob_x, bar_y + bar_h // 2), max(4, int(round(5 * scale))), (0, 245, 255), -1, cv2.LINE_AA)

    # Speed text + throttle bar (0..100%, forward only)
    sp_x = pad + int(round(230 * scale))
    sp_col = (80, 95, 255) if command.safety_stop else (90, 240, 145)
    cv2.putText(
        out, speed_str, (sp_x, int(round(22 * scale))), font, 0.56 * scale, sp_col, max(1, int(round(1.6 * scale))), cv2.LINE_AA
    )
    sp_bar_w = int(round(150 * scale))
    cv2.rectangle(out, (sp_x, bar_y), (sp_x + sp_bar_w, bar_y + bar_h), (55, 62, 74), -1)
    sp_fill_w = int(round((max(0.0, speed) / 100.0) * sp_bar_w))
    cv2.rectangle(out, (sp_x, bar_y + 2), (sp_x + sp_fill_w, bar_y + bar_h - 2), sp_col, -1)

    # Compact status line under bars
    conf_pct = int(round(detection.confidence * 100))
    if getattr(detection, "surface_colored", False):
        pol_short = "COLOR-MAT"
    else:
        pol_short = "DARK-MAT" if detection.detected_polarity == "dark_road" else "WHITE-BOARD"
    status_line = f"Conf: {conf_pct:3d}% | {pol_short} ({detection.detection_mode})"
    if command.safety_stop:
        status_line += " | SAFETY STOP"
    elif on_memory:
        status_line += " | TURN MEM"
    elif reason == "autonomous_turn":
        status_line += " | CORNER"
    cv2.putText(
        out, status_line, (pad, int(round(59 * scale))), font, 0.43 * scale, (195, 205, 220), max(1, int(round(1.1 * scale))), cv2.LINE_AA
    )

    # Right-aligned telemetry block (Mode, FPS, Timer, Laps)
    right_x = w - int(round(205 * scale))
    cv2.putText(
        out, f"{mode_label} | {fps_actual:4.1f} FPS", (right_x, int(round(22 * scale))), font, 0.50 * scale, (235, 240, 248), max(1, int(round(1.4 * scale))), cv2.LINE_AA
    )
    cv2.putText(
        out, f"T: {elapsed_sec:5.1f}s | Laps: {lap_count}", (right_x, int(round(49 * scale))), font, 0.50 * scale, (180, 225, 255), max(1, int(round(1.3 * scale))), cv2.LINE_AA
    )

    # 5. Clear badge whenever the centerline is not a confident live measurement
    if low_conf and not command.safety_stop:
        badge = "TURN MEM" if on_memory else "HOLD"
        fs = 0.52 * scale
        th = max(1, int(round(1.5 * scale)))
        (tw, tht), _ = cv2.getTextSize(badge, font, fs, th)
        bx = (w - tw) // 2 - pad
        by = hud_h + int(round(10 * scale))
        bw_, bh_ = tw + 2 * pad, tht + pad
        badge_roi = out[by : by + bh_, max(0, bx) : max(0, bx) + bw_]
        if badge_roi.size:
            cv2.addWeighted(badge_roi, 0.35, np.full_like(badge_roi, (0, 120, 210)), 0.65, 0, dst=badge_roi)
            cv2.putText(out, badge, (bx + pad, by + tht + pad // 2), font, fs, (255, 255, 255), th, cv2.LINE_AA)

    if diag_lines:
        _draw_diag_block(out, list(diag_lines), scale)

    return out


def _draw_diag_block(out: np.ndarray, lines: list[str], scale: float) -> None:
    """Compact translucent latency/freshness panel in the bottom-left corner."""
    h, w = out.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    fs = 0.42 * scale
    th = max(1, int(round(1.1 * scale)))
    line_h = int(round(17 * scale))
    pad = int(round(6 * scale))
    tw = max(cv2.getTextSize(t, font, fs, th)[0][0] for t in lines)
    x0, y1 = int(round(8 * scale)), h - int(round(8 * scale))
    y0 = max(0, y1 - line_h * len(lines) - pad)
    roi = out[y0:y1, x0 : min(w, x0 + tw + 2 * pad)]
    if roi.size:
        cv2.addWeighted(roi, 0.35, np.full_like(roi, (14, 17, 23)), 0.65, 0, dst=roi)
    for i, text in enumerate(lines):
        y = y0 + pad // 2 + line_h * (i + 1) - int(round(4 * scale))
        cv2.putText(out, text, (x0 + pad, y), font, fs, (215, 235, 250), th, cv2.LINE_AA)


DIAGNOSTICS_COLUMNS = [
    "frame", "time", "wheel", "speed", "confidence", "detection_mode",
    "vision_ms", "control_ms", "send_ms", "pc_latency_ms",
    "frame_age_ms", "stream_fps", "buffer_lag_ms", "skipped",
    "post_ms", "post_backlog", "overlay_reused",
]


class DiagnosticsLogger:
    """Per-frame latency + stream-freshness CSV (``diagnostics.csv``) next to the race bundle."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._fh, fieldnames=DIAGNOSTICS_COLUMNS, extrasaction="ignore")
        self._writer.writeheader()
        self.rows = 0

    def write(self, row: dict[str, Any]) -> None:
        clean = {}
        for k in DIAGNOSTICS_COLUMNS:
            v = row.get(k)
            clean[k] = "" if v is None else (f"{v:.3f}" if isinstance(v, float) else v)
        self._writer.writerow(clean)
        self.rows += 1

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.flush()
            self._fh.close()


class RaceRecorder:
    """Writes synchronized original.mp4, overlay.mp4, and telemetry.csv (time,frame,wheel,speed)."""

    def __init__(
        self,
        run_name: str,
        fps: float,
        frame_size: tuple[int, int],
        config: RecordingConfig | None = None,
        output_dir: Path | None = None,
        writer_queue: int = 64,
    ) -> None:
        self.cfg = config or RecordingConfig()
        self.fps = float(fps) if fps > 0 else 25.0
        self.frame_size = output_size(frame_size)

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

        self._frames_written = 0   # frames accepted by write() (CSV/video index)
        self._closed = False
        # Encoding runs on its own thread; a bounded queue only back-pressures the caller (the
        # pipeline's post-processor), never the control thread.
        self._q: "queue.Queue[Optional[tuple]]" = queue.Queue(maxsize=max(1, int(writer_queue)))
        self._writer_error: list[BaseException] = []
        self._writer_thread = threading.Thread(target=self._writer_loop, name="recorder-writer", daemon=True)
        self._writer_thread.start()

    def _open_writer(
        self, path: Path, forced_codec: Optional[str] = None
    ) -> tuple[Any, str]:
        if forced_codec in (None, H264PipeWriter.codec) and ffmpeg_available():
            try:
                return H264PipeWriter(path, self.fps, self.frame_size), H264PipeWriter.codec
            except OSError:
                if forced_codec:
                    raise
        if forced_codec:
            codecs = [forced_codec]
        else:
            pref = list(self.cfg.codec_preference)
            if "mp4v" not in pref:
                pref.append("mp4v")
            # On Windows, OpenCV's bundled FFmpeg lacks Cisco's libopenh264 DLL so probing
            # avc1/H264 emits noisy VideoWriter errors before falling back. Prefer mp4v first.
            if sys.platform == "win32" and "mp4v" in pref:
                pref = ["mp4v"] + [c for c in pref if c != "mp4v"]
            cache_key = tuple(pref)
            cached = _WORKING_CODEC_CACHE.get(cache_key)
            codecs = [cached] + [c for c in pref if c != cached] if cached else pref

        for codec in codecs:
            fourcc = cv2.VideoWriter_fourcc(*codec)
            writer = cv2.VideoWriter(str(path), fourcc, self.fps, self.frame_size)
            if writer.isOpened():
                if not forced_codec:
                    _WORKING_CODEC_CACHE[tuple(codecs)] = codec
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
        if self._writer_error:
            raise self._writer_error[0]
        index = self._frames_written
        self._frames_written += 1
        self._q.put((packet.frame, overlay_frame, float(command.wheel), float(command.speed), index))

    def _writer_loop(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                return
            if self._writer_error:
                continue  # keep draining so write()/close() never block forever
            orig, over, wheel, speed, index = item
            try:
                self._orig_writer.write(fit_frame(orig, self.frame_size))
                self._over_writer.write(fit_frame(over, self.frame_size))
                # Exact frame-rate-aligned timestamp (1 row per frame, zero drift/drops)
                self._csv_writer.writerow([f"{index / self.fps:.6f}", index, f"{wheel:.2f}", f"{speed:.2f}"])
            except BaseException as exc:  # noqa: BLE001
                self._writer_error.append(exc)

    @property
    def pending(self) -> int:
        return self._q.qsize()

    def close(self) -> RecordingMetadata:
        if not self._closed:
            self._closed = True
            self._q.put(None)  # drain every queued frame, then stop
            self._writer_thread.join()
            for close in (self._orig_writer.release, self._over_writer.release, self._csv_file.close):
                try:
                    close()
                except Exception as exc:  # noqa: BLE001 - close the other files, then report
                    self._writer_error.append(exc)
            if self._writer_error:
                raise self._writer_error[0]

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
