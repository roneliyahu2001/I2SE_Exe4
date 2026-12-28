"""FastAPI integration tests for the KISS smartphone web control app."""

from __future__ import annotations

import io
import json
import re
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

from src.config import DEFAULT_CONFIG_PATH, load_config
from src.interfaces import ControlCommand, FramePacket, LaneDetection
from src.recording.overlay_and_recorder import RaceRecorder, render_hud_overlay
from web.server import ascii_qr, create_app, detect_lan_ip, watch_phone_link

import numpy as np
import pytest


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


def test_new_qr_code_when_the_wifi_connects_after_the_start(monkeypatch, capsys) -> None:
    class Ticks:
        left = 5

        def wait(self, _seconds: float) -> bool:
            self.left -= 1
            return self.left < 0

    answers = iter([None, "10.0.0.8", "10.0.0.8", None, "192.168.1.7"])
    monkeypatch.setattr("web.server.routed_ip", lambda: next(answers))
    watch_phone_link(8000, None, Ticks())
    out = capsys.readouterr().out
    assert out.count("http://10.0.0.8:8000") == 1 and out.count("http://192.168.1.7:8000") == 1


def test_phone_joins_the_laptops_own_wifi(monkeypatch, capsys) -> None:
    """The car's Wi-Fi accepts one device only, so the phone gets a network of its own."""
    from web import hotspot
    from web.server import print_hotspot, print_phone_link

    monkeypatch.setattr(hotspot, "start_hotspot", lambda: {"ok": True, "started": True, "ssid": "My;Net", "password": "a:b"})
    monkeypatch.setattr(hotspot, "wait_for_address", lambda: True)
    assert print_hotspot(8000) is True
    assert "http://192.168.137.1:8000" in capsys.readouterr().out
    assert hotspot.wifi_qr_text("My;Net", "a:b") == "WIFI:T:WPA;S:My\\;Net;P:a\\:b;;"

    monkeypatch.setattr(hotspot, "start_hotspot", lambda: {"ok": False, "error": "no network"})
    assert print_hotspot(8000) is False and "no network" in capsys.readouterr().out  # the app starts all the same

    print_phone_link("172.16.11.5", 8000)
    out = capsys.readouterr().out
    assert "--hotspot" in out and "http://172.16.11.5" not in out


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
                "theme": "dark",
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

        client.post("/api/mode", json={"mode": "live", "mock": True})
        for kind in ("left", "right", "forward"):
            r_pulse = client.post(f"/api/pulse/{kind}")
            assert r_pulse.status_code == 200
            assert r_pulse.json()["mock"] is True
        client.post("/api/mode", json={"mode": "sim"})

        # 4. Short simulated race + snapshot + stop
        r_start = client.post(
            "/api/race/start",
            json={"duration": 1.2, "record": True, "realtime": False},
        )
        assert r_start.status_code == 200

        # Wait briefly for short non-realtime race to finish
        deadline = time.monotonic() + 30.0  # only a slow PC needs it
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


def _make_app(tmp_path: Path):
    temp_cfg_path = tmp_path / "default.yaml"
    shutil.copy2(DEFAULT_CONFIG_PATH, temp_cfg_path)
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config(temp_cfg_path)
    return create_app(cfg=cfg, config_path=temp_cfg_path, runs_root=runs_dir)


def test_manual_drive_is_physical_car_only(tmp_path: Path) -> None:
    """Simulator / video modes must refuse manual driving (manual is for the real car only)."""
    app = _make_app(tmp_path)
    with TestClient(app) as client:
        for mode in ("sim", "video"):
            assert client.post("/api/mode", json={"mode": mode}).status_code == 200
            r = client.post("/api/manual/start")
            assert r.status_code == 400
            assert "physical car" in r.json()["detail"]
            assert client.get("/api/status").json()["manual_active"] is False
        # Driving commands are rejected unless a live car feed session is active
        r_ctrl = client.post("/api/manual/control", json={"wheel": 60.0, "speed": 30.0})
        assert r_ctrl.status_code == 409


def test_live_car_unreachable_reports_clear_error_without_sim_fallback(tmp_path: Path, monkeypatch) -> None:
    import web.server as server_mod

    monkeypatch.setattr(
        server_mod,
        "check_car_reachable",
        lambda hw, timeout_sec=1.2: (False, f"Car not reachable at {hw.car_ip} — check Wi-Fi connection"),
    )
    app = _make_app(tmp_path)
    with TestClient(app) as client:
        assert client.post("/api/mode", json={"mode": "live", "mock": False}).status_code == 200
        r = client.post("/api/manual/start")
        assert r.status_code == 503
        assert "Car not reachable at 172.16.11.1" in r.json()["detail"]
        st = client.get("/api/status").json()
        assert st["manual_active"] is False
        assert st["running"] is False
        assert st["hardware"] is None  # no silent mock / simulator adapter was created

        chk = client.get("/api/car/check").json()
        assert chk["reachable"] is False and chk["car_ip"] == "172.16.11.1"

        # Autonomous race in live mode must not silently fall back to the simulator either
        assert client.post("/api/race/start", json={"duration": 1.0, "record": False}).status_code == 200
        deadline = time.monotonic() + 5.0
        st = client.get("/api/status").json()
        while st["running"] and time.monotonic() < deadline:
            time.sleep(0.05)
            st = client.get("/api/status").json()
        assert st["running"] is False
        assert "Car not reachable" in (st["last_error"] or "")
        assert st["last_summary"] is None


def test_live_car_feed_and_manual_control_via_mock_hardware(tmp_path: Path) -> None:
    """Bench test of the physical-car live feed path using explicit mock hardware (UDP byte path)."""
    app = _make_app(tmp_path)
    with TestClient(app) as client:
        assert client.post("/api/mode", json={"mode": "live", "mock": True}).status_code == 200
        r_start = client.post("/api/manual/start")
        assert r_start.status_code == 200
        assert r_start.json()["manual_active"] is True

        deadline = time.monotonic() + 30.0  # only a slow PC needs it
        while time.monotonic() < deadline:
            if client.get("/api/status").json()["telemetry"]["frame"] > 0:
                break
            time.sleep(0.05)

        r_ctrl = client.post("/api/manual/control", json={"wheel": 78.0, "speed": 60.0, "reverse": False})
        assert r_ctrl.status_code == 200
        body = r_ctrl.json()
        assert body["telemetry"]["wheel"] == 78.0
        assert body["telemetry"]["speed"] == 60.0
        assert body["hardware"]["mock"] is True
        assert body["car"]["live_is_mock"] is True

        for view in ("overlay", "original"):
            r_snap = client.get(f"/api/snapshot.jpg?view={view}")
            assert r_snap.status_code == 200

        # E-STOP during manual drive latches and ends the live session
        r_es = client.post("/api/estop")
        assert r_es.status_code == 200
        assert r_es.json()["estop_latched"] is True
        assert client.post("/api/manual/control", json={"wheel": 50.0, "speed": 40.0}).status_code == 409
        client.post("/api/estop/clear")

        r_stop = client.post("/api/manual/stop")
        assert r_stop.status_code == 200
        assert r_stop.json()["manual_active"] is False


def _push_frame(session, idx: int, value: int) -> None:
    frame = np.full((180, 320, 3), value, dtype=np.uint8)
    pkt = FramePacket(frame=frame, frame_index=idx, timestamp_sec=idx / 25.0, fps=25.0)
    session._on_frame(pkt, frame.copy(), LaneDetection(confidence=0.9), ControlCommand(wheel=50.0, speed=0.0))


def test_low_latency_websocket_stream_sends_only_newest_frame(tmp_path: Path) -> None:
    """/ws/stream: one frame in flight; frames produced while the client is busy are skipped."""
    import cv2

    app = _make_app(tmp_path)
    session = app.state.session
    with TestClient(app) as client:
        _push_frame(session, 0, 40)
        with client.websocket_connect("/ws/stream?view=original") as ws:
            ws.send_text("next")
            first = cv2.imdecode(np.frombuffer(ws.receive_bytes(), np.uint8), cv2.IMREAD_COLOR)
            assert abs(int(first[0, 0, 0]) - 40) <= 3
            # Client is "busy": 5 frames arrive meanwhile; the next ACK must get ONLY the newest
            for i, v in enumerate((60, 80, 100, 120, 200), start=1):
                _push_frame(session, i, v)
            ws.send_text("next")
            newest = cv2.imdecode(np.frombuffer(ws.receive_bytes(), np.uint8), cv2.IMREAD_COLOR)
            assert abs(int(newest[0, 0, 0]) - 200) <= 3

            # Next request blocks until a NEW frame lands, then is delivered without polling delay
            def later() -> None:
                time.sleep(0.15)
                _push_frame(session, 6, 10)

            import threading

            th = threading.Thread(target=later)
            t0 = time.perf_counter()
            th.start()
            ws.send_text("next")
            fresh = cv2.imdecode(np.frombuffer(ws.receive_bytes(), np.uint8), cv2.IMREAD_COLOR)
            waited = time.perf_counter() - t0
            th.join()
            assert abs(int(fresh[0, 0, 0]) - 10) <= 3
            assert 0.1 <= waited < 0.6


def test_mjpeg_stream_no_buffer_headers_and_condition_wakeup(tmp_path: Path) -> None:
    app = _make_app(tmp_path)
    session = app.state.session
    with TestClient(app) as client:
        _push_frame(session, 0, 90)
        r = client.get("/stream.mjpg?view=overlay&max_frames=1")
        assert r.status_code == 200
        assert "no-store" in r.headers["cache-control"]
        assert r.headers["pragma"] == "no-cache"
        assert r.headers["x-accel-buffering"] == "no"
        assert r.content.startswith(b"--frame") and b"\xff\xd8" in r.content
        # The JPEG for a frame is encoded once and shared by every viewer
        seq1, a = session.jpeg_with_seq("overlay", 640, 65)
        seq2, b = session.jpeg_with_seq("overlay", 640, 65)
        assert seq1 == seq2 and a is b


def test_shutdown_event_ends_open_streams_promptly(tmp_path: Path) -> None:
    """Ctrl+C on Windows hung because open MJPEG / WebSocket streams kept uvicorn waiting.
    request_shutdown() must wake every waiter and end both stream kinds within ~1 s."""
    import threading

    app = _make_app(tmp_path)
    session = app.state.session

    # 1) A thread blocked in wait_frame (what the MJPEG generator does) wakes immediately
    woke: list[float] = []

    def waiter() -> None:
        t0 = time.perf_counter()
        session.wait_frame("overlay", session._view_seq["overlay"], timeout=10.0)
        woke.append(time.perf_counter() - t0)

    th = threading.Thread(target=waiter)
    th.start()
    time.sleep(0.1)
    session.request_shutdown()
    th.join(timeout=2.0)
    assert woke and woke[0] < 1.0

    # 2) The MJPEG generator ends instead of looping forever
    route = next(r for r in app.routes if getattr(r, "path", "") == "/stream.mjpg")
    resp = route.endpoint(view="overlay", max_frames=0)
    t0 = time.perf_counter()
    import asyncio

    async def drain() -> int:
        n = 0
        async for _ in resp.body_iterator:
            n += 1
        return n

    asyncio.run(asyncio.wait_for(drain(), timeout=3.0))
    assert time.perf_counter() - t0 < 2.0

    # 3) A connected WebSocket client is closed by the server (code 1001 "going away")
    session.shutdown_event.clear()
    with TestClient(app) as client:
        _push_frame(session, 0, 40)
        with client.websocket_connect("/ws/stream?view=original") as ws:
            ws.send_text("next")
            assert isinstance(ws.receive_bytes(), bytes)
            t0 = time.perf_counter()
            session.request_shutdown()
            ws.send_text("next")
            from starlette.websockets import WebSocketDisconnect as _WSD

            with pytest.raises(_WSD) as exc:
                for _ in range(10):
                    ws.receive_bytes()
            assert exc.value.code == 1001
            assert time.perf_counter() - t0 < 2.0


def test_speed_window_manual_power_and_roi_api(tmp_path: Path) -> None:
    """One window sets autonomous speed (min = corners, max = straights); manual has its own power %."""
    app = _make_app(tmp_path)
    session = app.state.session
    with TestClient(app) as client:
        assert client.get("/api/autonomous/speed").status_code in (404, 405)  # the old dial is gone
        r = client.post("/api/throttle", json={"min_byte": 0x94, "max_byte": 0xA0}).json()
        assert (r["min_byte"], r["max_byte"]) == (0x94, 0xA0)
        assert r["min_power"] == pytest.approx(15.7, abs=0.1) and r["max_power"] == pytest.approx(25.2, abs=0.1)
        assert client.post("/api/throttle", json={"min_byte": 0xA0, "max_byte": 0x94}).status_code == 400
        assert client.get("/api/status").json()["throttle_range"]["max_byte"] == 0xA0

        assert client.post("/api/calibration", json={"manual_power_pct": 22}).json()["manual_power_pct"] == 22.0
        assert client.post("/api/calibration", json={"manual_power_pct": 400}).json()["manual_power_pct"] == 100.0
        client.post("/api/calibration", json={"manual_power_pct": 22})

        assert client.post("/api/view/roi", json={"show": False}).json()["show_roi_frame"] is False
        assert session.cfg.recording.show_roi_frame is False
        assert client.post("/api/config/save").status_code == 200  # Save Config keeps all of it
    saved = load_config(tmp_path / "default.yaml")
    assert (saved.hardware.throttle_min_move_byte, saved.hardware.throttle_max_byte) == (0x94, 0xA0)
    assert saved.hardware.manual_power_pct == 22.0
    assert saved.recording.show_roi_frame is False


def test_sidebar_telemetry_rest_and_websocket_push(tmp_path: Path) -> None:
    """/api/telemetry + /ws/telemetry feed the right-side gauges; the speed window changes live."""
    app = _make_app(tmp_path)
    session = app.state.session
    with TestClient(app) as client:
        idle = client.get("/api/telemetry").json()
        for key in ("drive_mode", "driving", "recording", "wheel", "speed", "elapsed", "duration", "laps",
                    "best_lap", "fps", "pc_latency_ms", "lane_lock", "theme"):
            assert key in idle, key
        assert idle["drive_mode"] == "IDLE" and idle["recording"] is False
        assert client.get("/api/status").json()["live"]["drive_mode"] == "IDLE"


        client.post("/api/mode", json={"mode": "sim"})
        client.post("/api/race/start", json={"duration": 30, "record": False})
        try:
            with client.websocket_connect("/ws/telemetry?hz=20") as ws:
                t0 = time.perf_counter()
                msgs = [ws.receive_json() for _ in range(8)]
                dt = time.perf_counter() - t0
            assert dt < 2.0  # pushed at ~20 Hz, not polled
            last = msgs[-1]
            assert last["drive_mode"] == "AUTONOMOUS" and last["duration"] == 30.0
            deadline = time.time() + 15
            while time.time() < deadline and session.live_telemetry()["pc_latency_ms"] is None:
                time.sleep(0.1)
            lv = session.live_telemetry()
            assert lv["pc_latency_ms"] is not None and lv["vision_ms"] is not None
            assert lv["theme"] in ("DARK-MAT", "WHITE-BOARD", "COLOR-MAT")
            # Live speed change while the race runs (no restart)
            assert client.post("/api/throttle", json={"max_byte": 0x9C}).status_code == 200
            assert session.cfg.hardware.throttle_max_byte == 0x9C and session.running
        finally:
            client.post("/api/race/stop")


def test_manual_keys_are_physical_keys_on_any_keyboard_layout() -> None:
    """With a Hebrew layout the W key sends key="'" (or "/"), code="KeyW": only the code may count."""
    app_js = (Path(__file__).resolve().parents[1] / "web" / "static" / "app.js").read_text(encoding="utf-8")
    block = app_js[app_js.index("const keyMap = {"): app_js.index('window.addEventListener("blur"')]
    assert not re.search(r"keyMap\[[^\]]*e\.key\b", block) and ".toLowerCase()" not in block
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed: handlers checked by their source only")
    harness = """
const H = {}, window = { addEventListener: (t, f) => (H[t] = H[t] || []).push(f) };
const activeKeys = new Set(), state = { manual_active: true }, log = [];
const syncPadHighlights = () => {}, sendManualState = () => {};
const triggerEstop = () => log.push("ESTOP"), nudgeMax = (d) => log.push(d);
%s
const fire = (type, key, code, more) => { for (const f of H[type])
  f({ key, code, repeat: false, target: { tagName: "BODY" }, preventDefault() {}, ...more }); };
const out = {};
for (const [key, code] of [["'", "KeyW"], ["ש", "KeyA"], ["ד", "KeyS"], ["ג", "KeyD"], ["w", "KeyW"],
                           ["ArrowUp", "ArrowUp"], ["ArrowLeft", "ArrowLeft"], ["w", "KeyQ"]]) {
  fire("keydown", key, code); out[key + code] = [...activeKeys].join(""); fire("keyup", key, code);
  out.left = (out.left || 0) + activeKeys.size;
}
const locks = [];  // Shift: the full steering lock, only while it is held
fire("keydown", "D", "KeyD", { shiftKey: true }); locks.push(fullLock);
fire("keyup", "Shift", "ShiftLeft"); locks.push(fullLock); fire("keyup", "d", "KeyD");
fire("keydown", " ", "Space"); fire("keydown", "Escape", "Escape"); fire("keydown", " ", "");
fire("keydown", " ", "Space", { repeat: true });
fire("keydown", " ", "Space", { target: { tagName: "INPUT", type: "text" } });
fire("keydown", "+", "Equal"); fire("keydown", "ף", "BracketLeft");
console.log(JSON.stringify({ out, log, locks }));
""" % block
    done = subprocess.run([node, "-"], input=harness.encode("utf-8"), capture_output=True, timeout=30)
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")
    result = json.loads(done.stdout.decode("utf-8"))
    assert result["out"] == {"'KeyW": "w", "שKeyA": "a", "דKeyS": "s", "גKeyD": "d", "wKeyW": "w",
                             "ArrowUpArrowUp": "w", "ArrowLeftArrowLeft": "a", "wKeyQ": "", "left": 0}
    assert result["locks"] == [True, False]
    assert result["log"] == ["ESTOP", "ESTOP", "ESTOP", 2, -2]


def test_calibration_buttons_drive_the_car_or_say_why_not(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import web.server as server

    cfg = load_config(DEFAULT_CONFIG_PATH)
    app = create_app(cfg=cfg, config_path=tmp_path / "default.yaml", runs_root=tmp_path / "runs")
    hw = load_config().hardware
    lock = {"left": f"0x{hw.steering_min_byte:02X}", "right": f"0x{hw.steering_max_byte:02X}"}
    with TestClient(app) as client:
        client.post("/api/mode", json={"mode": "sim"})
        assert client.post("/api/pulse/left").status_code == 409  # nothing real to move

        # no car on the Wi-Fi: say so instead of reporting success
        client.post("/api/mode", json={"mode": "live", "mock": False})
        monkeypatch.setattr(server, "check_car_reachable", lambda *_a, **_k: (False, "Car not reachable"))
        r = client.post("/api/pulse/left")
        assert r.status_code == 503 and "not reachable" in r.json()["detail"]

        client.post("/api/mode", json={"mode": "live", "mock": True, "track": "config/tracks/oval.yaml"})
        for feed in (False, True):  # with and without the live camera feed
            if feed:
                assert client.post("/api/manual/start").status_code == 200
                deadline = time.monotonic() + 20
                while client.get("/api/status").json()["telemetry"]["frame"] < 2 and time.monotonic() < deadline:
                    time.sleep(0.05)
            for kind in ("left", "right", "forward"):
                r = client.post(f"/api/pulse/{kind}")
                assert r.status_code == 200, r.text
                time.sleep(0.4)  # a dozen camera frames later the test must still be running
                live = client.get("/api/telemetry").json()
                if kind == "forward":
                    assert live["throttle_hex"] == f"0x{hw.throttle_min_move_byte:02X}" and live["speed"] > 0
                else:
                    assert (live["steer_hex"], live["throttle_hex"]) == (lock[kind], "0x80")
            time.sleep(0.8)
            assert client.get("/api/telemetry").json()["throttle_hex"] == "0x80"  # stops by itself
        client.post("/api/manual/stop")
