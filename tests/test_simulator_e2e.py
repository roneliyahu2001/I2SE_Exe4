"""End-to-end closed-loop autonomous racing tests in the FPV 3D simulator.

Verifies the assignment hard pass gate:
- Strict vision-only closed loop (detector & controller receive ONLY the rendered FPV RGB frame)
- >= 1 full lap completed in < 60 seconds
- 0 out-of-lane violations across multiple track geometries & both visual themes
- Exact synchronized bundle output (original.mp4 == overlay.mp4 == telemetry.csv)
"""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import pytest

from src.cli import run_simulation
from src.config import load_config, resolve_repo_path


@pytest.mark.parametrize(
    "track_rel,expected_polarity",
    [
        ("config/tracks/oval.yaml", "dark_road"),
        ("config/tracks/s_curve.yaml", "light_road"),
        ("config/tracks/hairpin.yaml", "dark_road"),
    ],
)
def test_one_minute_autonomous_race_zero_violations(
    track_rel: str, expected_polarity: str
) -> None:
    cfg = load_config()
    summary, metrics = run_simulation(
        track_path=resolve_repo_path(track_rel),
        cfg=cfg,
        duration_sec=60.0,
        record=False,
        seed=42,
    )

    assert summary.detected_polarity == expected_polarity
    assert summary.processing_fps >= 30.0
    assert metrics.laps_completed >= 1, (
        f"Expected >= 1 lap on {metrics.track_name}, got {metrics.laps_completed} "
        f"(dist={metrics.total_distance_m:.2f}m / {metrics.track_length_m:.2f}m)"
    )
    assert metrics.lane_violations == 0, (
        f"Expected 0 lane violations on {metrics.track_name}, got {metrics.lane_violations} "
        f"(max|CTE|={metrics.max_abs_cte_m:.3f}m vs half_width={metrics.lane_half_width_m:.3f}m)"
    )
    assert metrics.lane_stay_pct == 100.0


def test_sim_bundle_recording_exact_alignment(tmp_path: Path) -> None:
    cfg = load_config()
    out_dir = tmp_path / "sim_bundle"
    summary, metrics = run_simulation(
        track_path=resolve_repo_path("config/tracks/oval.yaml"),
        cfg=cfg,
        duration_sec=5.0,
        theme_override="white_board",
        output_dir=out_dir,
        record=True,
        seed=7,
    )

    assert summary.detected_polarity == "light_road"
    assert metrics.lane_violations == 0
    assert summary.recording is not None

    orig = out_dir / "original.mp4"
    over = out_dir / "overlay.mp4"
    csvp = out_dir / "telemetry.csv"
    assert orig.exists() and over.exists() and csvp.exists()

    with csvp.open("r", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert rows[0] == ["time", "frame", "wheel", "speed"]
    expected_frames = int(round(5.0 * cfg.simulator.fps))
    assert len(rows) - 1 == expected_frames

    for vid in (orig, over):
        cap = cv2.VideoCapture(str(vid))
        assert cap.isOpened()
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == expected_frames
        cap.release()
