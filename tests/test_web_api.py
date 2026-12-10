"""FastAPI integration tests for the KISS smartphone web control app."""

from __future__ import annotations

import io
import shutil
import time
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

from src.config import DEFAULT_CONFIG_PATH, load_config
from src.interfaces import ControlCommand, FramePacket, LaneDetection
from src.recording.overlay_and_recorder import RaceRecorder, render_hud_overlay
from web.server import ascii_qr, create_app, detect_lan_ip

import numpy as np


def _seed_dummy_bundle(runs_dir: Path, name: str = "20261210_120000_test_run") -> Path:
    bundle_dir = runs_dir / name
    rec = RaceRecorder(run_name="test_run", fps=25.0, frame_size=(320, 180), output_dir=bundle_dir)
    frame = np.zeros((180, 320, 3), dtype=np.uint8)
    det = LaneDetection(confidence=0.9)
    cmd = ControlCommand(wheel=50.0, speed=40.0)
    overlay = render_hud_overlay(frame, det, cmd, fps_actual=30.0, elapsed_sec=0.0)
    for idx in range(3):
        pkt = FramePacket(frame=frame, frame_index=idx, timestamp_sec=idx / 25.0, fps=25.0)
        rec.write(pkt, overlay, cmd)
    rec.close()
    return bundle_dir


def test_lan_ip_and_ascii_qr_helpers() -> None:
    ip = detect_lan_ip()
    assert isinstance(ip, str) and len(ip.split(".")) == 4
    qr = ascii_qr(f"http://{ip}:8000")
    assert len(qr.strip().splitlines()) >= 5


def test_web_app_endpoints_modes_estop_calibration_and_zip(tmp_path: Path) -> None:
    temp_cfg_path = tmp_path / "default.yaml"
    shutil.copy2(DEFAULT_CONFIG_PATH, temp_cfg_path)
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    _seed_dummy_bundle(runs_dir, "sample_bundle")

    cfg = load_config(temp_cfg_path)
    app = create_app(cfg=cfg, config_path=temp_cfg_path, runs_root=runs_dir)
    # Speed up E-STOP burst duration in test session when adapter spins up
    with TestClient(app) as client:
        # 1. Static UI & options
        r_idx = client.get("/")
        assert r_idx.status_code == 200
        assert "Ex4 Race Control" in r_idx.text

        opts = client.get("/api/options").json()
        assert set(opts["modes"]) == {"video", "sim", "live"}
        assert len(opts["tracks"]) >= 3

        # 2. Mode switching across sim, video, live (mock)
        for mode_payload in (
            {"mode": "sim", "track": "config/tracks/oval.yaml", "theme": "dark_mat"},
            {"mode": "live", "mock": True, "track": "config/tracks/oval.yaml"},
            {"mode": "sim", "track": "config/tracks/s_curve.yaml"},
        ):
            r_mode = client.post("/api/mode", json=mode_payload)
            assert r_mode.status_code == 200
            assert r_mode.json()["mode"] == mode_payload["mode"]

        # 3. Calibration update + comment-preserving YAML save + manual pulse tests
        r_cal = client.post(
            "/api/calibration",
            json={
                "polarity_mode": "dark_road",
                "invert_steering": True,
                "steering_trim": 4.5,
                "throttle_min_move_byte": 136,
                "throttle_max_byte": 170,
            },
        )
        assert r_cal.status_code == 200
        cal = r_cal.json()
        assert cal["invert_steering"] is True
        assert cal["steering_trim"] == 4.5

        r_save = client.post("/api/config/save")
        assert r_save.status_code == 200
        saved_yaml = temp_cfg_path.read_text(encoding="utf-8")
        assert "steering_trim: 4.5" in saved_yaml
        assert "# Centralized configuration" in saved_yaml  # comments preserved

        for kind in ("left", "right", "forward"):
            r_pulse = client.post(f"/api/pulse/{kind}")
            assert r_pulse.status_code == 200
            assert r_pulse.json()["mock"] is True

        # 4. Short simulated race + snapshot + stop
        r_start = client.post(
            "/api/race/start",
            json={"duration": 1.2, "record": True, "realtime": False},
        )
        assert r_start.status_code == 200

        # Wait briefly for short non-realtime race to finish
        deadline = time.monotonic() + 8.0
        st = client.get("/api/status").json()
        while st["running"] and time.monotonic() < deadline:
            time.sleep(0.05)
            st = client.get("/api/status").json()
        assert st["running"] is False
        assert st["last_summary"] is not None
        assert st["last_summary"]["frames"] > 0

        r_snap = client.get("/api/snapshot.jpg?view=overlay")
        assert r_snap.status_code == 200
        assert r_snap.headers["content-type"] == "image/jpeg"

        # 5. E-STOP latches, blocks race start & pulse tests, and clears cleanly
        r_es = client.post("/api/estop")
        assert r_es.status_code == 200
        assert r_es.json()["estop_latched"] is True

        assert client.post("/api/race/start", json={"duration": 1.0, "record": False}).status_code == 409
        assert client.post("/api/pulse/left").status_code == 409

        r_clr = client.post("/api/estop/clear")
        assert r_clr.status_code == 200
        assert r_clr.json()["estop_latched"] is False

        # 6. Recordings list + ZIP bundle download
        recs = client.get("/api/recordings").json()
        names = [r["name"] for r in recs]
        assert "sample_bundle" in names

        r_zip = client.get("/api/recordings/sample_bundle/zip")
        assert r_zip.status_code == 200
        assert r_zip.headers["content-type"] == "application/zip"
        with zipfile.ZipFile(io.BytesIO(r_zip.content)) as zf:
            members = set(zf.namelist())
            assert members == {
                "sample_bundle/original.mp4",
                "sample_bundle/overlay.mp4",
                "sample_bundle/telemetry.csv",
            }
