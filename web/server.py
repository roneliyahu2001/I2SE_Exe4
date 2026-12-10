"""KISS mobile-first race-control web server (FastAPI + MJPEG + E-STOP + calibration + bundles).

Run with ``python3 -m src.cli web`` (prints the LAN URL + an ASCII QR code for smartphones).
"""

from __future__ import annotations

import io
import re
import socket
import threading
import time
import zipfile
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterator, Optional

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.config import DEFAULT_CONFIG_PATH, AppConfig, load_config, resolve_repo_path
from src.control.controller import AutonomousController
from src.hardware.rc_car_adapter import MockTransport, RCCarAdapter, build_live_stack
from src.interfaces import ControlCommand, FramePacket, LaneDetection
from src.pipeline import AutonomousPipeline
from src.sim.simulator import FPVSimulator
from src.video_source import NoOpActuator, RealtimePacer, VideoFileSource
from src.vision.lane_detector import PolarityAdaptiveLaneDetector

STATIC_DIR = Path(__file__).resolve().parent / "static"
MODES = ("video", "sim", "live")
CALIBRATION_KEYS = {
    "polarity_mode": ("vision", str),
    "invert_steering": ("hardware", bool),
    "steering_trim": ("hardware", float),
    "throttle_min_move_byte": ("hardware", int),
    "throttle_max_byte": ("hardware", int),
}


# ----------------------------------------------------------------------
# Request models
# ----------------------------------------------------------------------


class ModeRequest(BaseModel):
    mode: str
    video: Optional[str] = None
    track: Optional[str] = None
    theme: Optional[str] = None
    mock: Optional[bool] = None


class StartRequest(BaseModel):
    duration: float = 60.0
    record: bool = True
    realtime: bool = True


class CalibrationRequest(BaseModel):
    polarity_mode: Optional[str] = None
    invert_steering: Optional[bool] = None
    steering_trim: Optional[float] = None
    throttle_min_move_byte: Optional[int] = None
    throttle_max_byte: Optional[int] = None


# ----------------------------------------------------------------------
# Race session manager
# ----------------------------------------------------------------------


class RaceSession:
    """Owns the single active pipeline thread, latest frames, telemetry, E-STOP latch and adapter."""

    def __init__(self, cfg: AppConfig, runs_root: Path) -> None:
        self.cfg = cfg
        self.runs_root = runs_root
        self.cfg.recording.output_root = str(runs_root)
        self.lock = threading.RLock()

        self.mode = "sim"
        self.video = self._default_video()
        self.track = "config/tracks/oval.yaml"
        self.theme: Optional[str] = None
        self.mock = bool(cfg.hardware.mock_mode)

        self.thread: Optional[threading.Thread] = None
        self.stop_event = threading.Event()
        self.estop_latched = False
        self.adapter: Optional[RCCarAdapter] = None
        self.live_is_mock: Optional[bool] = None

        self.frame_seq = 0
        self.latest_overlay: Optional[np.ndarray] = None
        self.latest_original: Optional[np.ndarray] = None
        self.telemetry: dict[str, Any] = self._blank_telemetry()
        self.last_recording: Optional[str] = None
        self.last_error: Optional[str] = None
        self.last_summary: Optional[dict[str, Any]] = None

    # -- helpers ----------------------------------------------------------
    @staticmethod
    def _blank_telemetry() -> dict[str, Any]:
        return {
            "wheel": 50.0, "speed": 0.0, "fps": 0.0, "confidence": 0.0, "polarity": "-",
            "detection_mode": "-", "elapsed": 0.0, "laps": 0, "violations": 0, "frame": 0,
            "reason": "idle",
        }

    @staticmethod
    def list_videos() -> list[str]:
        root = resolve_repo_path("data/raw_videos")
        return sorted(str(p.relative_to(resolve_repo_path("."))) for p in root.rglob("*.mp4"))

    @staticmethod
    def list_tracks() -> list[str]:
        root = resolve_repo_path("config/tracks")
        return sorted(str(p.relative_to(resolve_repo_path("."))) for p in root.glob("*.yaml"))

    def _default_video(self) -> Optional[str]:
        vids = self.list_videos()
        return vids[0] if vids else None

    @property
    def running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    # -- frame callback ----------------------------------------------------
    def _on_frame(self, pkt: FramePacket, overlay: np.ndarray, det: LaneDetection, cmd: ControlCommand) -> None:
        now = time.perf_counter()
        with self.lock:
            prev = self.telemetry.get("_t", now)
            inst = 1.0 / max(1e-3, now - prev) if now > prev else 0.0
            fps = 0.15 * inst + 0.85 * float(self.telemetry.get("fps", 0.0) or inst)
            self.latest_overlay = overlay
            self.latest_original = pkt.frame
            self.frame_seq += 1
            self.telemetry = {
                "wheel": round(cmd.wheel, 1), "speed": round(cmd.speed, 1), "fps": round(fps, 1),
                "confidence": round(det.confidence, 2), "polarity": det.detected_polarity,
                "detection_mode": det.detection_mode, "elapsed": round(pkt.timestamp_sec, 2),
                "laps": pkt.lap_count, "violations": pkt.lane_violations, "frame": pkt.frame_index,
                "reason": cmd.reason, "_t": now,
            }

    # -- control API --------------------------------------------------------
    def set_mode(self, req: ModeRequest) -> None:
        if req.mode not in MODES:
            raise HTTPException(400, f"mode must be one of {MODES}")
        if req.video is not None and req.video not in self.list_videos():
            raise HTTPException(400, f"Unknown video: {req.video}")
        if req.track is not None and req.track not in self.list_tracks():
            raise HTTPException(400, f"Unknown track: {req.track}")
        if req.theme not in (None, "", "dark_mat", "white_board"):
            raise HTTPException(400, "theme must be dark_mat | white_board")
        self.stop_race(wait=True)
        with self.lock:
            self.mode = req.mode
            if req.video is not None:
                self.video = req.video
            if req.track is not None:
                self.track = req.track
            if req.theme is not None:
                self.theme = req.theme or None
            if req.mock is not None:
                self.mock = bool(req.mock)
            if self.mode != "live":
                self._close_adapter()

    def start_race(self, req: StartRequest) -> None:
        with self.lock:
            if self.estop_latched:
                raise HTTPException(409, "E-STOP latched — clear it before starting a race")
            if self.running:
                raise HTTPException(409, "A race is already running")
            self.stop_event = threading.Event()
            self.telemetry = self._blank_telemetry()
            self.last_error = None
            self.last_summary = None
            self.thread = threading.Thread(
                target=self._run_race, args=(req,), name="race-pipeline", daemon=True
            )
            self.thread.start()

    def stop_race(self, wait: bool = True) -> None:
        self.stop_event.set()
        th = self.thread
        if wait and th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=10.0)

    def emergency_stop(self) -> None:
        with self.lock:
            self.estop_latched = True
            self.stop_event.set()
            adapter = self.adapter
        if adapter is not None:
            adapter.emergency_stop()
        self.stop_race(wait=True)

    def clear_estop(self) -> None:
        with self.lock:
            self.estop_latched = False
            if self.adapter is not None:
                self.adapter.clear_estop()

    def _ensure_idle_adapter(self) -> RCCarAdapter:
        with self.lock:
            if self.adapter is None:
                transport = MockTransport() if self.mock else None
                self.adapter = RCCarAdapter(self.cfg.hardware, transport=transport, mock=self.mock)
                self.adapter.start()
                self.live_is_mock = self.adapter.is_mock
            return self.adapter

    def _close_adapter(self) -> None:
        adapter, self.adapter = self.adapter, None
        if adapter is not None:
            adapter.close()

    def pulse(self, kind: str) -> dict[str, Any]:
        if kind not in ("left", "right", "forward"):
            raise HTTPException(400, "pulse kind must be left | right | forward")
        if self.estop_latched:
            raise HTTPException(409, "E-STOP latched")
        if self.running and self.mode == "live":
            raise HTTPException(409, "Stop the live race before running pulse tests")
        adapter = self._ensure_idle_adapter()
        adapter.pulse(kind)
        return asdict(adapter.status())

    def update_calibration(self, req: CalibrationRequest) -> dict[str, Any]:
        data = req.model_dump(exclude_none=True)
        if "polarity_mode" in data and data["polarity_mode"] not in ("auto", "dark_road", "light_road"):
            raise HTTPException(400, "polarity_mode must be auto | dark_road | light_road")
        if "steering_trim" in data:
            data["steering_trim"] = float(np.clip(data["steering_trim"], -15.0, 15.0))
        hw = self.cfg.hardware
        if "throttle_min_move_byte" in data:
            data["throttle_min_move_byte"] = int(np.clip(data["throttle_min_move_byte"], hw.throttle_stop_byte, 255))
        if "throttle_max_byte" in data:
            data["throttle_max_byte"] = int(np.clip(data["throttle_max_byte"], hw.throttle_stop_byte, 255))
        with self.lock:
            for key, value in data.items():
                section, cast = CALIBRATION_KEYS[key]
                setattr(getattr(self.cfg, section), key, cast(value))
            if hw.throttle_min_move_byte > hw.throttle_max_byte:
                hw.throttle_min_move_byte = hw.throttle_max_byte
            if self.adapter is not None:
                self.adapter.update_calibration()
        return self.calibration()

    def calibration(self) -> dict[str, Any]:
        return {key: getattr(getattr(self.cfg, sec), key) for key, (sec, _) in CALIBRATION_KEYS.items()}

    # -- pipeline thread -----------------------------------------------------
    def _run_race(self, req: StartRequest) -> None:
        cfg = self.cfg
        detector = PolarityAdaptiveLaneDetector(cfg.vision)
        controller = AutonomousController(cfg.control)
        adapter_for_race: Optional[RCCarAdapter] = None
        try:
            if self.mode == "video":
                if not self.video:
                    raise RuntimeError("No video available in data/raw_videos/")
                vp = resolve_repo_path(self.video)
                source = VideoFileSource(vp)
                actuator = NoOpActuator()
                label, run_name = "VIDEO", f"web_video_{vp.stem}"
            elif self.mode == "sim":
                sim = FPVSimulator(
                    str(resolve_repo_path(self.track)), config=cfg.simulator,
                    duration_sec=max(1.0, req.duration), theme_override=self.theme,
                )
                source, actuator = sim, sim
                label, run_name = f"SIM:{sim.track.name.upper()}", f"web_sim_{sim.track.name}_{sim.track.theme}"
            else:
                with self.lock:
                    self._close_adapter()
                source, adapter_for_race, is_mock = build_live_stack(
                    cfg.hardware, cfg.simulator, mock=self.mock, allow_fallback=True,
                    mock_track=self.track, mock_theme=self.theme,
                )
                with self.lock:
                    self.adapter = adapter_for_race
                    self.live_is_mock = is_mock
                actuator = adapter_for_race
                label = "LIVE:MOCK" if is_mock else "LIVE:CAR"
                run_name = "web_live_mock" if is_mock else "web_live_car"

            if req.realtime and self.mode in ("video", "sim"):
                source = RealtimePacer(source)

            pipeline = AutonomousPipeline(
                source=source, detector=detector, controller=controller, actuator=actuator,
                config=cfg, mode_label=label, record=req.record, run_name=run_name,
                on_frame=self._on_frame, stop_event=self.stop_event,
            )
            summary = pipeline.run(max_duration_sec=max(1.0, req.duration))
            with self.lock:
                if summary.recording is not None:
                    self.last_recording = summary.recording.bundle_dir.name
                self.last_summary = {
                    "frames": summary.frames_processed,
                    "processing_fps": round(summary.processing_fps, 1),
                    "valid_rate": round(summary.valid_detection_rate * 100.0, 1),
                    "laps": summary.laps_completed,
                    "violations": summary.lane_violations,
                    "recording": self.last_recording,
                }
        except Exception as exc:  # noqa: BLE001 - surface any failure to the UI
            with self.lock:
                self.last_error = f"{type(exc).__name__}: {exc}"
        finally:
            with self.lock:
                self.telemetry["reason"] = "estop" if self.estop_latched else "finished"
                self.telemetry["speed"] = 0.0
                if adapter_for_race is not None and self.adapter is adapter_for_race:
                    self.adapter = None
            if adapter_for_race is not None:
                adapter_for_race.close()

    # -- status / frames ------------------------------------------------------
    def status(self) -> dict[str, Any]:
        with self.lock:
            tel = {k: v for k, v in self.telemetry.items() if not k.startswith("_")}
            return {
                "mode": self.mode, "video": self.video, "track": self.track, "theme": self.theme,
                "mock": self.mock, "running": self.running, "estop_latched": self.estop_latched,
                "telemetry": tel, "last_recording": self.last_recording, "last_error": self.last_error,
                "last_summary": self.last_summary,
                "hardware": asdict(self.adapter.status()) if self.adapter is not None else None,
                "calibration": self.calibration(),
            }

    def jpeg(self, view: str = "overlay", width: int = 640, quality: int = 80) -> Optional[bytes]:
        with self.lock:
            frame = self.latest_original if view == "original" else self.latest_overlay
        if frame is None:
            return None
        h, w = frame.shape[:2]
        if w > width:
            frame = cv2.resize(frame, (width, int(round(h * width / w))), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
        return buf.tobytes() if ok else None

    def shutdown(self) -> None:
        self.stop_race(wait=True)
        with self.lock:
            self._close_adapter()


# ----------------------------------------------------------------------
# Config persistence (preserves YAML comments)
# ----------------------------------------------------------------------


def _yaml_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return f'"{value}"'
    return str(value)


def save_calibration_to_yaml(path: Path, values: dict[str, Any]) -> None:
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    for key, value in values.items():
        pattern = re.compile(rf"^(\s+{re.escape(key)}:\s*)([^#\n]*?)(\s*#.*)?$", re.MULTILINE)
        if pattern.search(text):
            text = pattern.sub(lambda m: f"{m.group(1)}{_yaml_scalar(value)}{m.group(3) or ''}", text, count=1)
        else:
            section = CALIBRATION_KEYS[key][0]
            text = re.sub(rf"^({section}:\s*\n)", rf"\g<1>  {key}: {_yaml_scalar(value)}\n", text, count=1, flags=re.MULTILINE)
    path.write_text(text, encoding="utf-8")


# ----------------------------------------------------------------------
# App factory
# ----------------------------------------------------------------------


def _list_recordings(root: Path) -> list[dict[str, Any]]:
    if not root.exists():
        return []
    out = []
    for d in root.iterdir():
        if not d.is_dir():
            continue
        files = {f: (d / f) for f in ("original.mp4", "overlay.mp4", "telemetry.csv")}
        if not all(p.exists() for p in files.values()):
            continue
        size = sum(p.stat().st_size for p in files.values())
        out.append({
            "name": d.name,
            "modified": d.stat().st_mtime,
            "size_mb": round(size / 1e6, 2),
            "frames": max(0, sum(1 for _ in files["telemetry.csv"].open()) - 1),
        })
    out.sort(key=lambda r: r["modified"], reverse=True)
    return out


def create_app(
    cfg: Optional[AppConfig] = None,
    config_path: Optional[Path] = None,
    runs_root: Optional[Path] = None,
) -> FastAPI:
    cfg_path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    cfg = cfg or load_config(cfg_path)
    root = Path(runs_root) if runs_root is not None else resolve_repo_path(cfg.recording.output_root)
    root.mkdir(parents=True, exist_ok=True)
    session = RaceSession(cfg, root)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):  # pragma: no cover - exercised by uvicorn
        yield
        session.shutdown()

    app = FastAPI(title="Ex4 Amazing Race — Race Control", version="1.0.0", lifespan=lifespan)
    app.state.session = session
    app.state.config_path = cfg_path

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/status")
    def status() -> dict[str, Any]:
        return session.status()

    @app.get("/api/options")
    def options() -> dict[str, Any]:
        return {
            "modes": list(MODES),
            "videos": session.list_videos(),
            "tracks": session.list_tracks(),
            "themes": ["dark_mat", "white_board"],
            "polarity_modes": ["auto", "dark_road", "light_road"],
        }

    @app.post("/api/mode")
    def set_mode(req: ModeRequest) -> dict[str, Any]:
        session.set_mode(req)
        return session.status()

    @app.post("/api/race/start")
    def start(req: StartRequest) -> dict[str, Any]:
        session.start_race(req)
        return session.status()

    @app.post("/api/race/stop")
    def stop() -> dict[str, Any]:
        session.stop_race(wait=True)
        return session.status()

    @app.post("/api/estop")
    def estop() -> dict[str, Any]:
        session.emergency_stop()
        return session.status()

    @app.post("/api/estop/clear")
    def estop_clear() -> dict[str, Any]:
        session.clear_estop()
        return session.status()

    @app.get("/api/calibration")
    def get_cal() -> dict[str, Any]:
        return session.calibration()

    @app.post("/api/calibration")
    def set_cal(req: CalibrationRequest) -> dict[str, Any]:
        return session.update_calibration(req)

    @app.post("/api/config/save")
    def save_cal() -> dict[str, Any]:
        values = session.calibration()
        save_calibration_to_yaml(app.state.config_path, values)
        return {"saved": True, "path": str(app.state.config_path), "values": values}

    @app.post("/api/pulse/{kind}")
    def pulse(kind: str) -> dict[str, Any]:
        return session.pulse(kind)

    @app.get("/api/recordings")
    def recordings() -> list[dict[str, Any]]:
        return _list_recordings(root)

    @app.get("/api/recordings/{name}/zip")
    def download(name: str) -> Response:
        bundle = (root / name).resolve()
        if bundle.parent != root.resolve() or not bundle.is_dir():
            raise HTTPException(404, "Recording not found")
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
            for fname in ("original.mp4", "overlay.mp4", "telemetry.csv"):
                fp = bundle / fname
                if fp.exists():
                    zf.write(fp, arcname=f"{name}/{fname}")
        return Response(
            content=buf.getvalue(),
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{name}.zip"'},
        )

    @app.get("/api/snapshot.jpg")
    def snapshot(view: str = "overlay") -> Response:
        data = session.jpeg(view)
        if data is None:
            raise HTTPException(404, "No frame yet — start a race")
        return Response(content=data, media_type="image/jpeg")

    @app.get("/stream.mjpg")
    def stream(view: str = "overlay", max_frames: int = 0) -> StreamingResponse:
        period = 1.0 / max(1, int(cfg.web.stream_fps))

        def gen() -> Iterator[bytes]:
            sent, last_seq = 0, -1
            while max_frames <= 0 or sent < max_frames:
                seq = session.frame_seq
                data = session.jpeg(view, quality=cfg.web.jpeg_quality) if seq != last_seq else None
                if data is not None:
                    last_seq = seq
                    sent += 1
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + data + b"\r\n"
                time.sleep(period)

        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    return app


# ----------------------------------------------------------------------
# Launcher helpers (LAN IP + ASCII QR)
# ----------------------------------------------------------------------


def detect_lan_ip() -> str:
    """Best-effort LAN IP detection (no packets are actually sent)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
    except OSError:
        pass
    try:
        ip = socket.gethostbyname(socket.gethostname())
        if ip and not ip.startswith("127."):
            return ip
    except OSError:
        pass
    return "127.0.0.1"


def ascii_qr(text: str) -> str:
    try:
        import qrcode

        qr = qrcode.QRCode(border=1)
        qr.add_data(text)
        qr.make(fit=True)
        out = io.StringIO()
        qr.print_ascii(out=out, invert=True)
        return out.getvalue()
    except Exception:  # noqa: BLE001 - QR is a convenience only
        return f"(install 'qrcode' for a scannable QR) {text}\n"


def run_server(cfg: Optional[AppConfig] = None, host: Optional[str] = None, port: Optional[int] = None) -> None:
    import uvicorn

    cfg = cfg or load_config()
    host = host or cfg.web.host
    port = int(port or cfg.web.port)
    url = f"http://{detect_lan_ip()}:{port}"
    print("\n=== Ex4 Amazing Race — Smartphone Race Control ===")
    print(f"  Open on your phone (same Wi-Fi): {url}")
    print(f"  Local: http://127.0.0.1:{port}\n")
    print(ascii_qr(url))
    uvicorn.run(create_app(cfg), host=host, port=port, log_level="warning")
