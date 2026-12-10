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
