"""Integration tests for synchronized original.mp4, overlay.mp4, and telemetry.csv output."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

from src.config import RecordingConfig
from src.interfaces import ControlCommand, FramePacket, LaneDetection
from src.recording.overlay_and_recorder import RaceRecorder, render_hud_overlay


def test_synchronized_bundle_schema_and_exact_frame_alignment(tmp_path: Path) -> None:
    fps = 25.0
    n_frames = 30
    w, h = 640, 360
    out_dir = tmp_path / "bundle"

    with RaceRecorder("test_run", fps=fps, frame_size=(w, h), config=RecordingConfig(), output_dir=out_dir) as rec:
        for i in range(n_frames):
            raw = np.full((h, w, 3), (40 + i, 50, 60), dtype=np.uint8)
            pkt = FramePacket(frame=raw, frame_index=i, timestamp_sec=i / fps, fps=fps)
            det = LaneDetection(
                centerline_points=[(w // 2, h - 10), (w // 2 + 15, h // 2 + 20)],
                target_point=(w // 2 + 10, int(h * 0.66)),
                confidence=0.88,
                detected_polarity="dark_road",
                detection_mode="dash+road",
            )
            cmd = ControlCommand(wheel=50.0 + (i - 15) * 0.5, speed=60.0)
            over = render_hud_overlay(raw, det, cmd, fps_actual=45.0, elapsed_sec=pkt.timestamp_sec)
            rec.write(pkt, over, cmd)

    orig_path = out_dir / "original.mp4"
    over_path = out_dir / "overlay.mp4"
    csv_path = out_dir / "telemetry.csv"
    assert orig_path.exists() and orig_path.stat().st_size > 1000
    assert over_path.exists() and over_path.stat().st_size > 1000
    assert csv_path.exists()

    # Check CSV schema & exact row count
    with csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert rows[0] == ["time", "frame", "wheel", "speed"]
    data_rows = rows[1:]
    assert len(data_rows) == n_frames

    for idx, row in enumerate(data_rows):
        t_val = float(row[0])
        f_idx = int(row[1])
        wheel = float(row[2])
        speed = float(row[3])
        assert f_idx == idx
        assert abs(t_val - idx / fps) < 1e-4
        assert 0.0 <= wheel <= 100.0
        assert 0.0 <= speed <= 100.0

    # Check both MP4s decode cleanly with exact frame count & FPS
    for vid_path in (orig_path, over_path):
        cap = cv2.VideoCapture(str(vid_path))
        assert cap.isOpened()
        assert abs(cap.get(cv2.CAP_PROP_FPS) - fps) < 0.2
        decoded = 0
        while True:
            ok, frm = cap.read()
            if not ok:
                break
            assert frm.shape == (h, w, 3)
            decoded += 1
        cap.release()
        assert decoded == n_frames


def test_pipeline_async_render_keeps_every_frame_and_actuates_first(tmp_path: Path) -> None:
    """Decoupled HUD/encoding worker must not drop frames, and actuation precedes rendering."""
    import threading

    from src.config import AppConfig
    from src.interfaces import CarActuator, FrameSource
    from src.pipeline import AutonomousPipeline
    from src.vision.lane_detector import PolarityAdaptiveLaneDetector
    from src.control.controller import AutonomousController
    from tests.test_vision import _make_synthetic_fpv_frame

    frame = _make_synthetic_fpv_frame("dark_road")
    events: list[str] = []
    lock = threading.Lock()

    class _Src(FrameSource):
        def __init__(self) -> None:
            self.i = 0

        def open(self) -> None: ...

        def read(self):
            if self.i >= 40:
                return None
            pkt = FramePacket(frame=frame, frame_index=self.i, timestamp_sec=self.i / 30.0, fps=30.0)
            self.i += 1
            return pkt

        def close(self) -> None: ...

        @property
        def fps(self) -> float:
            return 30.0

        @property
        def frame_size(self) -> tuple[int, int]:
            return (frame.shape[1], frame.shape[0])

    class _Act(CarActuator):
        def send(self, command: ControlCommand) -> None:
            with lock:
                events.append("send")

        def stop(self) -> None: ...

    def on_frame(pkt, overlay, det, cmd) -> None:
        with lock:
            events.append(f"frame{pkt.frame_index}")

    cfg = AppConfig()
    summary = AutonomousPipeline(
        source=_Src(), detector=PolarityAdaptiveLaneDetector(cfg.vision),
        controller=AutonomousController(cfg.control), actuator=_Act(), config=cfg,
        record=True, output_dir=tmp_path / "bundle", on_frame=on_frame,
    ).run()
    assert summary.frames_processed == 40
    assert summary.recording is not None and summary.recording.frame_count == 40
    rows = (tmp_path / "bundle" / "telemetry.csv").read_text().strip().splitlines()
    assert len(rows) == 41
    # Every frame's command is sent before that frame's overlay callback runs
    for i in range(40):
        assert events.index(f"frame{i}") > [k for k, e in enumerate(events) if e == "send"][i]


def test_overlay_skips_edge_pinned_boundaries_and_flags_turn_memory() -> None:
    """Boundary points collapsed onto x=0 / x=W-1 are never drawn as vertical edge bars, and a
    low-confidence / turn-memory frame is drawn as a dashed amber line with a badge."""
    from src.interfaces import ControlCommand as _Cmd, LaneDetection as _Det
    from src.recording.overlay_and_recorder import render_hud_overlay as _render

    h, w = 360, 640
    frame = np.full((h, w, 3), 90, dtype=np.uint8)
    center = [(320, y) for y in range(200, 360, 10)]
    det = _Det(
        centerline_points=center,
        left_boundary_points=[(0, y) for y in range(200, 360, 10)],
        right_boundary_points=[(w - 1, y) for y in range(200, 360, 10)],
        confidence=0.95,
        detection_mode="bev_dash",
    )
    out = _render(frame, det, _Cmd(wheel=50.0, speed=40.0), show_roi=False)
    edges = np.concatenate([out[120:, :6], out[120:, w - 6 :]], axis=1)
    assert np.all(edges == 90), "edge-pinned boundary drawn as a vertical bar"
    # Confident frame: solid bright yellow core on the centerline
    assert np.any(np.all(out[250:340, 316:325] == (0, 255, 255), axis=-1))

    low = _Det(centerline_points=center, confidence=0.30, detection_mode="bev_hold")
    out_low = _render(frame, low, _Cmd(wheel=30.0, speed=26.0, reason="turn_memory"), show_roi=False)
    col = out_low[200:355, 318:323]
    assert not np.any(np.all(col == (0, 255, 255), axis=-1)), "low-confidence line must not be solid yellow"
    changed_rows = np.any(np.any(col != 90, axis=-1), axis=1)
    assert 0.2 < changed_rows.mean() < 0.9, "low-confidence centerline should be dashed"
    # TURN MEM badge (amber box) under the HUD bar, horizontally centred
    badge = out_low[60:110, 250:390].astype(int)
    assert np.any((badge[..., 2] > 150) & (badge[..., 0] < 120))


def test_roi_frame_overlay_matches_detector_geometry_and_toggles() -> None:
    """show_roi draws the exact analysed band (from VisionConfig) and dims what is ignored."""
    from src.config import VisionConfig
    from src.vision.lane_detector import PolarityAdaptiveLaneDetector, roi_geometry

    vcfg = VisionConfig(roi_side_margin_frac=0.05)
    frame = np.full((360, 640, 3), 150, dtype=np.uint8)
    det = LaneDetection(confidence=0.9, detection_mode="bev_dash")
    cmd = ControlCommand(wheel=50.0, speed=30.0)
    on = render_hud_overlay(frame, det, cmd, show_roi=True, vision_config=vcfg)
    off = render_hud_overlay(frame, det, cmd, show_roi=False, vision_config=vcfg)

    x0f, y0f, x1f, y1f = roi_geometry(vcfg).band
    x0, x1, y0, y1 = int(round(x0f * 640)), int(round(x1f * 640)), int(round(y0f * 360)), int(round(y1f * 360))
    # Same geometry the detector actually crops (single source of truth)
    d = PolarityAdaptiveLaneDetector(vcfg)
    (r0, r1), (c0, c1) = d._band_rows, d._band_cols
    assert abs(r0 + 2 - y0f * d._proc_h) <= 1.0 and abs(r1 - 2 - y1f * d._proc_h) <= 1.0
    assert abs(c0 - x0f * d._proc_w) <= 1.0

    # Ignored region is dimmed (well below the HUD bar), analysed region untouched
    assert on[y0 - 20, 320].mean() < 0.75 * off[y0 - 20, 320].mean()
    assert on[(y0 + y1) // 2, max(1, x0 // 2)].mean() < 0.75 * off[(y0 + y1) // 2, max(1, x0 // 2)].mean()
    assert np.array_equal(on[(y0 + y1) // 2 + 10, 300], off[(y0 + y1) // 2 + 10, 300])
    # A frame line is drawn on the band's top edge
    assert on[y0, (x0 + x1) // 2].mean() > off[y0, (x0 + x1) // 2].mean() + 30
    assert not np.array_equal(on, off)
