"""KISS mobile-first race-control web server (FastAPI + MJPEG + E-STOP + calibration + bundles).

Run with ``python3 -m src.cli web`` (prints the LAN URL + an ASCII QR code for smartphones).
"""

from __future__ import annotations

import asyncio

import io
import re
import socket
import sys
import threading
import time
import zipfile
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterator, Optional
from urllib.parse import urlparse

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.config import DEFAULT_CONFIG_PATH, AppConfig, HardwareConfig, load_config, resolve_repo_path
from src.control.controller import build_controller
from src.hardware.rc_car_adapter import (
    PULSE_MAX_SEC,
    MockTransport,
    RCCarAdapter,
    build_live_stack,
    byte_to_power,
    validate_throttle_range,
)
from src.interfaces import ControlCommand, FramePacket, LaneDetection
from src.pipeline import AutonomousPipeline
from src.realtime import boost_process, power_status
from src.recording.overlay_and_recorder import MAT_LABELS
from src.recording.video_writer import MAX_WIDTH
from src.benchmark.real_car_check import ThrottleWindowSim
from src.sim.simulator import FPVSimulator
from src.video_source import NoOpActuator, RealtimePacer, VideoFileSource
from src.vision.corridor_tracker import THEMES, build_lane_detector
from web.cv_view import CvDebugWorker
from web.uploads import MAX_UPLOAD_MB, list_videos, replay_name, save_upload, uploads_dir

STATIC_DIR = Path(__file__).resolve().parent / "static"
MODES = ("video", "sim", "live")
CALIBRATION_KEYS = {
    "theme": ("vision", str),
    "invert_steering": ("hardware", bool),
    "steering_trim": ("hardware", float),
    "throttle_min_move_byte": ("hardware", int),
    "throttle_max_byte": ("hardware", int),
    "manual_power_pct": ("hardware", float),
    "show_roi_frame": ("recording", bool),
    "reverse_recovery_enabled": ("control", bool),
}
# Session-only: "Save Config" never writes these, so a saved file cannot switch reversing on later
UNSAVED_CALIBRATION_KEYS = ("reverse_recovery_enabled",)
VIEWS = ("overlay", "original", "cv_debug")
CV_DEBUG_QUALITY = 60
TELEMETRY_PUSH_HZ = 15.0  # /ws/telemetry push rate (sidebar gauges)


def check_car_reachable(hw: HardwareConfig, timeout_sec: float = 1.2) -> tuple[bool, str]:
    """Fast TCP probe of the car's RTSP port (fails in ~1 s instead of a 4 s RTSP open timeout)."""
    parsed = urlparse(hw.rtsp_url)
    host = parsed.hostname or hw.car_ip
    port = parsed.port or 554
    try:
        with socket.create_connection((host, port), timeout=timeout_sec):
            return True, f"Car reachable at {host} (RTSP :{port}, UDP control :{hw.control_port})"
    except OSError:
        return False, (
            f"Car not reachable at {host} — check Wi-Fi connection "
            f"(join the car's FPV-XXXX network, then retry)"
        )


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
    theme: Optional[str] = None  # mat the detector expects: auto | dark | light | pink
    invert_steering: Optional[bool] = None
    steering_trim: Optional[float] = None
    throttle_min_move_byte: Optional[int] = None
    throttle_max_byte: Optional[int] = None
    manual_power_pct: Optional[float] = None
    show_roi_frame: Optional[bool] = None
    reverse_recovery_enabled: Optional[bool] = None  # opt-in; OFF = strictly forward-only


class ThrottleRangeRequest(BaseModel):
    min_byte: Optional[int] = None
    max_byte: Optional[int] = None
    min_delta: int = 0  # relative nudges (the -/+ buttons)
    max_delta: int = 0


class RoiRequest(BaseModel):
    show: bool


class ManualControlRequest(BaseModel):
    wheel: float = 50.0
    speed: float = 0.0
    reverse: bool = False


# ----------------------------------------------------------------------
# Race session manager
# ----------------------------------------------------------------------


class RaceSession:
    """Owns the single active pipeline thread, latest frames, telemetry, E-STOP latch and adapter."""

    def __init__(self, cfg: AppConfig, runs_root: Path, uploads: Optional[Path] = None) -> None:
        self.cfg = cfg
        self.runs_root = runs_root
        self.uploads = uploads or uploads_dir()
        self.cfg.recording.output_root = str(runs_root)
        self.lock = threading.RLock()

        if cfg.mode == "REAL_CAR":
            self.mode = "live"
            self.mock = False
        elif cfg.mode == "MOCK_HARDWARE":
            self.mode = "live"
            self.mock = True
        else:
            self.mode = "sim"
            # 'Live RC Car' in the web app always means the PHYSICAL car; mock hardware is an
            # explicit opt-in (MODE=MOCK_HARDWARE or the 'Bench options' checkbox), never implicit.
            self.mock = False
        self.video = self._default_video()
        self.track = cfg.simulator.default_track
        self.theme: Optional[str] = None

        self.thread: Optional[threading.Thread] = None
        self.stop_event = threading.Event()
        # Server-wide shutdown (Ctrl+C / SIGTERM / lifespan teardown): ends every open
        # MJPEG / WebSocket stream at once so uvicorn can exit instead of waiting on them.
        self.shutdown_event = threading.Event()
        self.estop_latched = False
        self.manual_active = False
        self._manual_wheel = 50.0
        self._manual_speed = 0.0
        self._manual_reverse = False
        self.adapter: Optional[RCCarAdapter] = None
        self.live_is_mock: Optional[bool] = None

        self.frame_seq = 0
        # Per-view frame sequence + condition so streams wake up the instant a frame lands
        # (no sleep polling) and each frame is JPEG-encoded once, shared by all viewers.
        self.frame_cond = threading.Condition(self.lock)
        self._view_seq: dict[str, int] = {v: 0 for v in VIEWS}
        self._jpeg_cache: dict[tuple[str, int, int], tuple[int, bytes]] = {}
        self._live_source: Any = None
        self.latest_overlay: Optional[np.ndarray] = None
        self.latest_original: Optional[np.ndarray] = None
        self.latest_cv_debug: Optional[np.ndarray] = None
        self._detector: Any = None  # detector of the running race / manual feed
        self.cv_view = CvDebugWorker(self._publish_cv_debug)
        self.telemetry: dict[str, Any] = self._blank_telemetry()
        self.last_recording: Optional[str] = None
        self.last_error: Optional[str] = None
        self.last_summary: Optional[dict[str, Any]] = None
        self._pipeline: Optional[AutonomousPipeline] = None  # active race (for live_metrics)
        self._race_duration = 60.0
        self._race_record = False
        self._power_at, self._power_state = -1e9, None

    # -- helpers ----------------------------------------------------------
    @staticmethod
    def _blank_telemetry() -> dict[str, Any]:
        return {
            "wheel": 50.0, "speed": 0.0, "fps": 0.0, "confidence": 0.0, "theme": "",
            "detection_mode": "-", "elapsed": 0.0, "laps": 0, "violations": 0, "frame": 0,
            "reason": "idle", "best_lap": None, "last_lap": None,
            "_lap_start": 0.0,
        }

    def list_videos(self) -> list[str]:
        return [v["id"] for v in list_videos(self.uploads)]

    @staticmethod
    def list_tracks() -> list[str]:
        root = resolve_repo_path("config/tracks")
        return sorted(p.relative_to(resolve_repo_path(".")).as_posix() for p in root.glob("*.yaml"))

    def _default_video(self) -> Optional[str]:
        vids = self.list_videos()
        return vids[0] if vids else None

    @property
    def running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    # -- frame callback ----------------------------------------------------
    def _on_frame(self, pkt: FramePacket, overlay: np.ndarray, det: LaneDetection, cmd: ControlCommand) -> None:
        now = time.perf_counter()
        self.cv_view.submit(self._detector)  # no-op without a viewer
        with self.lock:
            prev = self.telemetry.get("_t", now)
            inst = 1.0 / max(1e-3, now - prev) if now > prev else 0.0
            fps = 0.15 * inst + 0.85 * float(self.telemetry.get("fps", 0.0) or inst)
            self.latest_overlay = overlay
            if self.latest_original is not pkt.frame:
                self.latest_original = pkt.frame
                self._view_seq["original"] += 1
            self._view_seq["overlay"] += 1
            self.frame_seq += 1
            self.frame_cond.notify_all()
            prev_t = self.telemetry
            best, last, lap_start = prev_t.get("best_lap"), prev_t.get("last_lap"), prev_t.get("_lap_start", 0.0)
            if pkt.lap_count > int(prev_t.get("laps", 0) or 0):
                last = round(pkt.timestamp_sec - float(lap_start or 0.0), 2)
                best = last if best is None else min(best, last)
                lap_start = pkt.timestamp_sec
            self.telemetry = {
                "wheel": round(cmd.wheel, 1), "speed": round(cmd.speed, 1), "fps": round(fps, 1),
                "confidence": round(det.confidence, 2), "theme": det.theme,
                "detection_mode": det.detection_mode, "elapsed": round(pkt.timestamp_sec, 2),
                "laps": pkt.lap_count, "violations": pkt.lane_violations, "frame": pkt.frame_index,
                "reason": cmd.reason, "best_lap": best, "last_lap": last, "_lap_start": lap_start, "_t": now,
            }

    def _publish_cv_debug(self, image: np.ndarray) -> None:
        with self.lock:
            self.latest_cv_debug = image
            self._view_seq["cv_debug"] += 1
            self.frame_cond.notify_all()

    def _publish_raw(self, frame: np.ndarray) -> None:
        """Publish the raw camera frame immediately (before vision / HUD) for the Raw view."""
        with self.lock:
            self.latest_original = frame
            self._view_seq["original"] += 1
            self.frame_cond.notify_all()

    def wait_frame(self, view: str, last_seq: int, timeout: float = 1.0) -> int:
        """Block until the view's frame sequence passes ``last_seq`` (or timeout); return it."""
        key = view if view in VIEWS else "overlay"
        with self.frame_cond:
            self.frame_cond.wait_for(
                lambda: self._view_seq[key] != last_seq or self.shutdown_event.is_set(), timeout=timeout
            )
            return self._view_seq[key]

    def request_shutdown(self) -> None:
        """Wake and end all streams now (safe to call from a signal handler, idempotent)."""
        self.shutdown_event.set()
        self.stop_event.set()
        self.cv_view.close()
        with self.frame_cond:
            self.frame_cond.notify_all()

    # -- control API --------------------------------------------------------
    def set_mode(self, req: ModeRequest) -> None:
        if req.mode not in MODES:
            raise HTTPException(400, f"mode must be one of {MODES}")
        if req.video is not None and req.video not in self.list_videos():
            raise HTTPException(400, f"Unknown video: {req.video}")
        if req.track is not None and req.track not in self.list_tracks():
            raise HTTPException(400, f"Unknown track: {req.track}")
        if req.theme not in (None, "", "dark_mat", "white_board", "pink_mat"):
            raise HTTPException(400, "theme must be dark_mat | white_board | pink_mat")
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
            self._race_duration = max(1.0, float(req.duration))
            self._race_record = bool(req.record)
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
            raise HTTPException(409, "E-STOP latched — clear it first")
        if self.mode != "live":
            raise HTTPException(409, "These buttons move the real car: select 'Live RC Car' first")
        if self.running and not self.manual_active:
            raise HTTPException(409, "Stop the race first")
        with self.lock:
            adapter = self.adapter if self.manual_active else None  # the live feed's own connection
            starting = self.manual_active and adapter is None
            self._manual_wheel, self._manual_speed, self._manual_reverse = 50.0, 0.0, False
        if starting:
            raise HTTPException(409, "The live feed is still connecting — try again in a second")
        if adapter is None:
            if not self.mock:
                ok, why = check_car_reachable(self.cfg.hardware)
                if not ok:
                    raise HTTPException(503, why)
            adapter = self._ensure_idle_adapter()
        if not adapter.pulse(kind):
            raise HTTPException(409, "E-STOP latched — clear it first")
        return {**asdict(adapter.status()), "duration_sec": min(PULSE_MAX_SEC, self.cfg.hardware.pulse_test_duration_sec)}

    def update_calibration(self, req: CalibrationRequest) -> dict[str, Any]:
        data = req.model_dump(exclude_none=True)
        if "theme" in data and data["theme"] not in ("auto", *THEMES):
            raise HTTPException(400, "theme must be auto | dark | light | pink")
        if "steering_trim" in data:
            data["steering_trim"] = float(np.clip(data["steering_trim"], -15.0, 15.0))
        hw = self.cfg.hardware
        if "throttle_min_move_byte" in data:
            data["throttle_min_move_byte"] = int(np.clip(data["throttle_min_move_byte"], hw.throttle_stop_byte, 255))
        if "throttle_max_byte" in data:
            data["throttle_max_byte"] = int(np.clip(data["throttle_max_byte"], hw.throttle_stop_byte, 255))
        if "manual_power_pct" in data:
            data["manual_power_pct"] = float(np.clip(data["manual_power_pct"], 0.0, 100.0))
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

    def throttle_range(self) -> dict[str, Any]:
        hw = self.cfg.hardware
        lo, hi = int(hw.throttle_min_move_byte), int(hw.throttle_max_byte)
        return {"min_byte": lo, "max_byte": hi, "min_hex": f"0x{lo:02X}", "max_hex": f"0x{hi:02X}",
                "min_power": round(byte_to_power(lo, hw), 1), "max_power": round(byte_to_power(hi, hw), 1)}

    def set_throttle_range(self, req: ThrottleRangeRequest) -> dict[str, Any]:
        """Live throttle window: applies to the next packet of a running race, no restart."""
        with self.lock:
            hw = self.cfg.hardware
            lo = (hw.throttle_min_move_byte if req.min_byte is None else req.min_byte) + req.min_delta
            hi = (hw.throttle_max_byte if req.max_byte is None else req.max_byte) + req.max_delta
            try:
                if self.adapter is not None:
                    self.adapter.set_throttle_range(lo, hi)
                lo, hi = validate_throttle_range(lo, hi, hw)
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc
            hw.throttle_min_move_byte, hw.throttle_max_byte = lo, hi
            return self.throttle_range()

    def set_show_roi(self, show: bool) -> dict[str, Any]:
        with self.lock:
            self.cfg.recording.show_roi_frame = bool(show)
        return {"show_roi_frame": self.cfg.recording.show_roi_frame}

    # -- pipeline thread -----------------------------------------------------
    def _run_race(self, req: StartRequest) -> None:
        cfg = self.cfg
        # real-car camera preset for real footage / the physical car; mock + sim use the sim camera
        real = self.mode == "video" or (self.mode == "live" and not self.mock)
        detector = build_lane_detector(cfg.vision, live=real)
        controller = build_controller(cfg.control, live=real)
        self._detector = detector
        adapter_for_race: Optional[RCCarAdapter] = None
        try:
            if self.mode == "video":
                if not self.video:
                    raise RuntimeError("No video to replay: upload one first")
                vp = resolve_repo_path(self.video)
                source = VideoFileSource(vp)
                actuator = NoOpActuator()
                label, run_name = "VIDEO", f"web_video_{replay_name(vp)}"
            elif self.mode == "sim":
                sim = FPVSimulator(
                    str(resolve_repo_path(self.track)), config=cfg.simulator,
                    duration_sec=max(1.0, req.duration), theme_override=self.theme,
                )
                # the simulated car feels the same throttle window as the real one
                source, actuator = sim, ThrottleWindowSim(sim, cfg.hardware, controller.speed_range)
                label, run_name = f"SIM:{sim.track.name.upper()}", f"web_sim_{sim.track.name}_{sim.track.theme}"
            else:
                if not self.mock:
                    ok, why = check_car_reachable(cfg.hardware)
                    if not ok:
                        raise RuntimeError(why)
                with self.lock:
                    self._close_adapter()
                # Never silently swap the physical car for the simulator: an explicit
                # "Mock hardware" choice is the only way to drive without the car.
                source, adapter_for_race, is_mock = build_live_stack(
                    cfg.hardware, cfg.simulator, mock=self.mock, allow_fallback=False,
                    mock_track=self.track, mock_theme=self.theme,
                )
                with self.lock:
                    self.adapter = adapter_for_race
                    self.live_is_mock = is_mock
                    self._live_source = source
                adapter_for_race.speed_span = controller.speed_range
                actuator = adapter_for_race
                label = "LIVE:MOCK" if is_mock else "LIVE:CAR"
                run_name = "web_live_mock" if is_mock else "web_live_car"

            if req.realtime and self.mode in ("video", "sim"):
                source = RealtimePacer(source)

            pipeline = AutonomousPipeline(
                source=source, detector=detector, controller=controller, actuator=actuator,
                config=cfg, mode_label=label, record=req.record, run_name=run_name,
                on_frame=self._on_frame, stop_event=self.stop_event,
                # live: rendering/recording/UI never block read -> detect -> compute -> UDP out
                async_post=self.mode == "live",
            )
            with self.lock:
                self._pipeline = pipeline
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
                    "mean_pc_latency_ms": round(float(summary.extra.get("mean_pc_latency_ms", 0.0)), 1),
                    "p95_pc_latency_ms": round(float(summary.extra.get("p95_pc_latency_ms", 0.0)), 1),
                }
        except Exception as exc:  # noqa: BLE001 - surface any failure to the UI
            with self.lock:
                self.last_error = f"{exc}" if isinstance(exc, RuntimeError) else f"{type(exc).__name__}: {exc}"
        finally:
            with self.lock:
                self.telemetry["reason"] = "estop" if self.estop_latched else "finished"
                self.telemetry["speed"] = 0.0
                self._pipeline = None
                self._live_source = None
                if adapter_for_race is not None and self.adapter is adapter_for_race:
                    self.adapter = None
            if adapter_for_race is not None:
                adapter_for_race.close()

    def start_manual(self) -> None:
        """Start the PHYSICAL car live camera feed + manual drive session (never the simulator)."""
        if self.mode != "live":
            raise HTTPException(
                400, "Live feed & manual drive are only for the physical car — select 'Live RC Car' first"
            )
        with self.lock:
            if self.estop_latched:
                raise HTTPException(409, "E-STOP latched — clear it before starting manual drive")
            if self.running:
                raise HTTPException(409, "Stop the active session before starting manual drive")
        if not self.mock:
            ok, why = check_car_reachable(self.cfg.hardware)
            if not ok:
                with self.lock:
                    self.last_error = why
                raise HTTPException(503, why)
        with self.lock:
            self.stop_event = threading.Event()
            self.manual_active = True
            self._manual_wheel = 50.0
            self._manual_speed = 0.0
            self._manual_reverse = False
            self.telemetry = self._blank_telemetry()
            self.telemetry["reason"] = "manual"
            self.last_error = None
            self.last_summary = None
            self.thread = threading.Thread(
                target=self._run_manual, name="car-live-feed", daemon=True
            )
            self.thread.start()

    def set_manual_control(self, req: ManualControlRequest) -> dict[str, Any]:
        if self.estop_latched:
            raise HTTPException(409, "E-STOP latched")
        w = float(np.clip(req.wheel, 0.0, 100.0))
        s = float(np.clip(req.speed, 0.0, 100.0))
        rev = bool(req.reverse)
        with self.lock:
            if not self.manual_active:
                raise HTTPException(409, "Start the car live feed before driving manually")
            self._manual_wheel = w
            self._manual_speed = s
            self._manual_reverse = rev
            adapter = self.adapter
            self.telemetry["wheel"] = round(w, 1)
            self.telemetry["speed"] = round(s, 1)
            self.telemetry["reason"] = "manual_rev" if (rev and s > 0.0) else "manual"
        if adapter is not None:
            adapter.cancel_pulse()  # any key, STOP too, ends a calibration test
            adapter.send_manual(w, s, reverse=rev)  # immediate packet; heartbeat repeats it at 20 Hz
        return self.status()

    def _run_manual(self) -> None:
        from src.recording.overlay_and_recorder import render_hud_overlay

        cfg = self.cfg
        boost_process()
        detector = build_lane_detector(cfg.vision, live=not self.mock)
        self._detector = detector
        adapter_for_manual: Optional[RCCarAdapter] = None
        source = None
        try:
            with self.lock:
                self._close_adapter()
            try:
                source, adapter_for_manual, is_mock = build_live_stack(
                    cfg.hardware,
                    cfg.simulator,
                    mock=self.mock,
                    allow_fallback=False,
                    mock_track=self.track,
                    mock_theme=self.theme,
                )
            except (RuntimeError, OSError, cv2.error) as exc:
                raise RuntimeError(
                    f"Car camera stream not available at {cfg.hardware.rtsp_url} — "
                    f"check Wi-Fi connection to the car ({exc})"
                ) from exc
            with self.lock:
                self.adapter = adapter_for_manual
                self.live_is_mock = is_mock
                self._live_source = source
            label = "MANUAL:MOCK" if is_mock else "MANUAL:CAR"

            t0 = time.perf_counter()
            fps_smooth = float(source.fps or 25.0)
            while not self.stop_event.is_set():
                t_loop0 = time.perf_counter()
                pkt = source.read()
                if pkt is None:
                    if not self.stop_event.is_set():
                        raise RuntimeError("Car camera stream stalled — check Wi-Fi signal / car battery")
                    break
                with self.lock:
                    w = self._manual_wheel
                    s = self._manual_speed
                    rev = self._manual_reverse
                adapter_for_manual.send_manual(w, s, reverse=rev)
                w, s = adapter_for_manual.pulse_command() or (w, s)  # show a running calibration test
                # Raw view goes out before vision/HUD work so it is never delayed by them
                self._publish_raw(pkt.frame)

                # Vision runs on the live feed so you can verify the yellow centerline on the
                # real track before pressing Start Autonomous Race (Raw/Overlay toggle in UI).
                det = detector.detect(pkt.frame)
                cmd = ControlCommand(
                    wheel=w,
                    speed=s,
                    safety_stop=self.estop_latched,
                    reason="manual_rev" if (rev and s > 0.0) else "manual",
                )
                inst_fps = 1.0 / max(1e-3, time.perf_counter() - t_loop0)
                fps_smooth = 0.2 * inst_fps + 0.8 * fps_smooth
                overlay = render_hud_overlay(
                    frame=pkt.frame,
                    detection=det,
                    command=cmd,
                    fps_actual=min(999.9, fps_smooth),
                    elapsed_sec=time.perf_counter() - t0,
                    lap_count=pkt.lap_count,
                    mode_label=label,
                    config=cfg.recording,
                    show_roi=bool(cfg.recording.show_roi_frame),
                    vision_config=detector.cfg,
                    max_width=MAX_WIDTH,
                )
                self._on_frame(pkt, overlay, det, cmd)
        except Exception as exc:  # noqa: BLE001
            with self.lock:
                self.last_error = f"{exc}" if isinstance(exc, RuntimeError) else f"{type(exc).__name__}: {exc}"
        finally:
            if source is not None:
                try:
                    source.close()
                except Exception:  # noqa: BLE001
                    pass
            with self.lock:
                self._live_source = None
                self.manual_active = False
                self._manual_speed = 0.0
                self._manual_wheel = 50.0
                self._manual_reverse = False
                self.telemetry["speed"] = 0.0
                self.telemetry["reason"] = "estop" if self.estop_latched else "idle"
                if adapter_for_manual is not None and self.adapter is adapter_for_manual:
                    self.adapter = None
            if adapter_for_manual is not None:
                adapter_for_manual.close()

    # -- status / frames ------------------------------------------------------
    def status(self) -> dict[str, Any]:
        with self.lock:
            tel = {k: v for k, v in self.telemetry.items() if not k.startswith("_")}
            return {
                "mode": self.mode, "video": self.video, "track": self.track, "theme": self.theme,
                "mock": self.mock, "running": self.running, "manual_active": self.manual_active,
                "estop_latched": self.estop_latched,
                "telemetry": tel, "last_recording": self.last_recording, "last_error": self.last_error,
                "last_summary": self.last_summary,
                "hardware": asdict(self.adapter.status()) if self.adapter is not None else None,
                "car": {
                    "ip": self.cfg.hardware.car_ip,
                    "rtsp_url": self.cfg.hardware.rtsp_url,
                    "control_port": self.cfg.hardware.control_port,
                    "live_is_mock": self.live_is_mock,
                    "camera": self._camera_stats(),
                },
                "calibration": self.calibration(),
                "throttle_range": self.throttle_range(),
                "live": self.live_telemetry(),
            }

    def live_telemetry(self) -> dict[str, Any]:
        """Compact sidebar telemetry (pushed at 10-20 Hz): never touches the control thread.

        Reads the post-worker's ``pipeline.live_metrics`` snapshot, the camera reader's stats and
        the adapter's last packet; all of these are written off the control path.
        """
        with self.lock:
            t = dict(self.telemetry)
            pipeline, adapter, src = self._pipeline, self.adapter, self._live_source
            running, manual, estop = self.running, self.manual_active, self.estop_latched
            mode, duration = self.mode, self._race_duration
            recording = running and not manual and self._race_record
        metrics = dict(pipeline.live_metrics) if pipeline is not None else {}
        cam = self._camera_stats() or {}
        steer_hex = thr_hex = None
        if adapter is not None and mode == "live":
            try:
                pkt = bytes.fromhex(adapter.status().last_packet_hex.replace(" ", ""))
                hw = self.cfg.hardware
                steer_hex = f"0x{pkt[hw.steering_byte_offset]:02X}"
                thr_hex = f"0x{pkt[hw.throttle_byte_offset]:02X}"
            except (ValueError, IndexError):
                pass
        conf = float(t.get("confidence", 0.0) or 0.0)
        stream_fps = cam.get("stream_fps") or metrics.get("stream_fps") or t.get("fps", 0.0)

        def r1(v: Any) -> Any:
            return None if v is None else round(float(v), 1)

        test = adapter.pulse_command() if adapter is not None and mode == "live" else None
        if test is not None:
            t["wheel"], t["speed"] = round(test[0], 1), round(test[1], 1)

        return {
            "mode": mode,
            "drive_mode": "E-STOP" if estop else "MANUAL" if manual else "AUTONOMOUS" if running else "IDLE",
            "driving": bool((running or manual) and not estop and float(t.get("speed", 0.0)) > 0.0),
            "recording": bool(recording),
            "wheel": t.get("wheel", 50.0),
            "speed": t.get("speed", 0.0),
            "steer_hex": steer_hex,
            "throttle_hex": thr_hex,
            "elapsed": t.get("elapsed", 0.0),
            "duration": duration,
            "laps": t.get("laps", 0),
            "best_lap": t.get("best_lap"),
            "violations": t.get("violations", 0),
            "confidence": round(conf, 2),
            "lane_lock": conf >= 0.5 and t.get("detection_mode") not in ("none", "hold"),
            "theme": MAT_LABELS.get(t.get("theme"), "-"),
            "detection_mode": t.get("detection_mode"),
            "fps": r1(stream_fps),
            "ui_fps": t.get("fps", 0.0),
            "pc_latency_ms": r1(metrics.get("pc_latency_ms")),
            "vision_ms": r1(metrics.get("vision_ms")),
            "frame_age_ms": r1(cam.get("frame_age_ms", metrics.get("frame_age_ms"))),
            "buffer_lag_ms": cam.get("buffer_lag_ms"),
            "backend": cam.get("backend"),
            "skipped": cam.get("skipped"),
            "post_backlog": metrics.get("post_backlog"),
            "overlays_reused": metrics.get("overlays_reused"),
            "power": self._power(),
        }

    def _power(self) -> Optional[dict[str, Any]]:
        """Laptop battery state, looked up at most every 5 s (the UI warns when it is not plugged in)."""
        now = time.monotonic()
        if now - self._power_at > 5.0:
            self._power_at, self._power_state = now, power_status()
        return self._power_state

    def _camera_stats(self) -> Optional[dict[str, Any]]:
        src = self._live_source
        stats = getattr(src, "stats", None)
        try:
            return stats() if callable(stats) else None
        except Exception:  # noqa: BLE001
            return None

    def jpeg(self, view: str = "overlay", width: int = 640, quality: int = 80) -> Optional[bytes]:
        return self.jpeg_with_seq(view, width, quality)[1]

    def jpeg_with_seq(self, view: str = "overlay", width: int = 640, quality: int = 80) -> tuple[int, Optional[bytes]]:
        """Newest frame of ``view`` as JPEG, encoded at most once per frame (shared by all viewers)."""
        key = view if view in VIEWS else "overlay"
        with self.lock:
            frame = {"original": self.latest_original, "cv_debug": self.latest_cv_debug}.get(key, self.latest_overlay)
            seq = self._view_seq[key]
            cached = self._jpeg_cache.get((key, int(width), int(quality)))
        if frame is None:
            return seq, None
        if cached is not None and cached[0] == seq:
            return seq, cached[1]
        h, w = frame.shape[:2]
        if w > width:
            frame = cv2.resize(frame, (width, int(round(h * width / w))), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
        if not ok:
            return seq, None
        data = buf.tobytes()
        with self.lock:
            self._jpeg_cache[(key, int(width), int(quality))] = (seq, data)
        return seq, data

    def shutdown(self, join_timeout: float = 1.5) -> None:
        """Stop everything for server exit: streams, race thread, car (stop burst), sockets."""
        self.request_shutdown()
        with self.lock:
            adapter = self.adapter
        if adapter is not None:
            adapter.stop()  # neutral/zero-throttle packet right away, before any join
        self.stop_race(wait=False)
        th = self.thread
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=join_timeout)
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
    uploads_root: Optional[Path] = None,
) -> FastAPI:
    cfg_path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    cfg = cfg or load_config(cfg_path)
    root = Path(runs_root) if runs_root is not None else resolve_repo_path(cfg.recording.output_root)
    root.mkdir(parents=True, exist_ok=True)
    session = RaceSession(cfg, root, uploads_root)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):  # pragma: no cover - exercised by uvicorn
        try:
            yield
        finally:
            session.request_shutdown()
            await run_in_threadpool(session.shutdown)

    app = FastAPI(title="Ex4 Amazing Race — Race Control", version="1.0.0", lifespan=lifespan)
    app.state.session = session
    app.state.config_path = cfg_path

    @app.middleware("http")
    async def no_stale_ui(request, call_next):  # phones must never run a cached, outdated UI
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/status")
    def status() -> dict[str, Any]:
        return session.status()

    @app.get("/api/telemetry")
    def telemetry() -> dict[str, Any]:
        return session.live_telemetry()

    @app.websocket("/ws/telemetry")
    async def ws_telemetry(websocket: WebSocket, hz: float = TELEMETRY_PUSH_HZ) -> None:
        """Push the compact sidebar telemetry at 10-20 Hz (wheel, speed, FPS/latency, timer)."""
        await websocket.accept()
        period = 1.0 / float(np.clip(hz, 1.0, 30.0))
        try:
            while not session.shutdown_event.is_set():
                await websocket.send_json(await run_in_threadpool(session.live_telemetry))
                await asyncio.sleep(period)
        except (WebSocketDisconnect, RuntimeError):
            return
        try:
            await websocket.close(code=1001)
        except Exception:  # noqa: BLE001
            pass

    @app.get("/api/options")
    def options() -> dict[str, Any]:
        videos = list_videos(session.uploads)
        return {
            "modes": list(MODES),
            "videos": [v["id"] for v in videos],
            "video_labels": {v["id"]: v["label"] for v in videos},
            "tracks": session.list_tracks(),
            "themes": ["dark_mat", "white_board", "pink_mat"],
            "mats": ["auto", *THEMES],
        }

    @app.post("/api/mode")
    def set_mode(req: ModeRequest) -> dict[str, Any]:
        session.set_mode(req)
        return session.status()

    @app.post("/api/videos/upload")
    async def upload_video(request: Request, name: str) -> dict[str, Any]:
        """The file itself is the request body, so even a long video never has to fit in memory."""
        def refuse_while_driving() -> None:  # writing and checking a file must never slow a race down
            if session.running:
                raise HTTPException(409, "Stop the race or live feed before uploading a video")

        refuse_while_driving()
        if int(request.headers.get("content-length") or 0) > MAX_UPLOAD_MB * 1_000_000:
            raise HTTPException(413, f"The video is larger than {MAX_UPLOAD_MB} MB")

        async def chunks():
            async for chunk in request.stream():
                refuse_while_driving()
                yield chunk

        return await save_upload(session.uploads, name, chunks())

    @app.post("/api/race/start")
    def start(req: StartRequest) -> dict[str, Any]:
        session.start_race(req)
        return session.status()

    @app.post("/api/race/stop")
    def stop() -> dict[str, Any]:
        session.stop_race(wait=True)
        return session.status()

    @app.get("/api/car/check")
    def car_check() -> dict[str, Any]:
        ok, message = check_car_reachable(session.cfg.hardware)
        return {"reachable": ok, "message": message, "car_ip": session.cfg.hardware.car_ip,
                "rtsp_url": session.cfg.hardware.rtsp_url}

    @app.post("/api/manual/start")
    def manual_start() -> dict[str, Any]:
        session.start_manual()
        return session.status()

    @app.post("/api/manual/control")
    def manual_control(req: ManualControlRequest) -> dict[str, Any]:
        return session.set_manual_control(req)

    @app.post("/api/manual/stop")
    def manual_stop() -> dict[str, Any]:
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
        values = {k: v for k, v in session.calibration().items() if k not in UNSAVED_CALIBRATION_KEYS}
        save_calibration_to_yaml(app.state.config_path, values)
        return {"saved": True, "path": str(app.state.config_path), "values": values}

    @app.post("/api/throttle")
    def set_throttle(req: ThrottleRangeRequest) -> dict[str, Any]:
        return session.set_throttle_range(req)

    @app.post("/api/view/roi")
    def set_roi(req: RoiRequest) -> dict[str, Any]:
        return session.set_show_roi(req.show)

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

    no_buffer_headers = {
        "Cache-Control": "no-store, no-cache, must-revalidate",
        "Pragma": "no-cache",
        "X-Accel-Buffering": "no",
    }
    jpeg_q = int(getattr(cfg.web, "jpeg_quality", 65))
    stream_w = int(getattr(cfg.web, "stream_width", 640))

    def quality_of(view: str) -> int:
        return CV_DEBUG_QUALITY if view == "cv_debug" else jpeg_q

    @app.get("/stream.mjpg")
    def stream(view: str = "overlay", max_frames: int = 0) -> StreamingResponse:
        # Legacy / fallback MJPEG: wakes on the frame condition (no sleep polling). Browsers can
        # still queue MJPEG on slow links; the app uses the backpressured /ws/stream instead.
        min_period = 1.0 / max(1, int(cfg.web.stream_fps))

        def gen() -> Iterator[bytes]:
            sent, last_seq, last_t = 0, -1, 0.0
            if view == "cv_debug":
                session.cv_view.subscribe()
            try:
                yield from frames(sent, last_seq, last_t)
            finally:
                if view == "cv_debug":
                    session.cv_view.unsubscribe()

        def frames(sent: int, last_seq: int, last_t: float) -> Iterator[bytes]:
            while (max_frames <= 0 or sent < max_frames) and not session.shutdown_event.is_set():
                seq = session.wait_frame(view, last_seq, timeout=1.0)
                if session.shutdown_event.is_set():
                    return
                if seq == last_seq:
                    continue
                # Cap the rate (never sleep past a newer frame: always send the latest)
                dt = time.perf_counter() - last_t
                if dt < min_period:
                    time.sleep(min_period - dt)
                seq, data = session.jpeg_with_seq(view, stream_w, quality_of(view))
                if data is None:
                    continue
                last_seq, last_t = seq, time.perf_counter()
                sent += 1
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + data + b"\r\n"

        return StreamingResponse(
            gen(), media_type="multipart/x-mixed-replace; boundary=frame", headers=no_buffer_headers
        )

    @app.websocket("/ws/stream")
    async def ws_stream(websocket: WebSocket, view: str = "overlay") -> None:
        """Zero-backlog live stream: exactly ONE frame in flight per client.

        The client sends any text message ("next") after it has displayed a frame; the server
        then sends the newest frame (waiting for a newer one if needed). Frames produced while
        the client is busy are simply skipped, so lag can never accumulate on slow Wi-Fi.
        """
        await websocket.accept()
        last_seq = -1
        watching_cv = False  # the CV debug view is rendered only while somebody watches it
        try:
            while not session.shutdown_event.is_set():
                try:
                    # Short receive timeout so a shutdown is noticed even if the client is idle
                    msg = await asyncio.wait_for(websocket.receive_text(), timeout=0.5)
                except asyncio.TimeoutError:
                    continue
                if msg.startswith("view:"):
                    view = msg[5:] or view
                    last_seq = -1
                if (view == "cv_debug") != watching_cv:
                    watching_cv = not watching_cv
                    (session.cv_view.subscribe if watching_cv else session.cv_view.unsubscribe)()
                seq = await run_in_threadpool(session.wait_frame, view, last_seq, 2.0)
                if session.shutdown_event.is_set():
                    break
                seq, data = await run_in_threadpool(session.jpeg_with_seq, view, stream_w, quality_of(view))
                if data is None or seq == last_seq:
                    last_seq = seq  # nothing to show yet: the next request waits instead of spinning
                    await websocket.send_text("nofile")  # keep-alive; client re-requests
                    continue
                last_seq = seq
                await websocket.send_bytes(data)
        except WebSocketDisconnect:
            return
        finally:
            if watching_cv:
                session.cv_view.unsubscribe()
        try:
            await websocket.close(code=1001)  # going away: server shutting down
        except Exception:  # noqa: BLE001 - client may already be gone
            pass

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    return app


# ----------------------------------------------------------------------
# Launcher helpers (LAN IP + ASCII QR)
# ----------------------------------------------------------------------


def routed_ip() -> Optional[str]:
    """This computer's address on the Wi-Fi, or None without a network (no packets are actually sent)."""
    for target in ("10.255.255.255", "172.16.11.1"):  # any network with a router; the car's own Wi-Fi has none
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect((target, 1))
                ip = s.getsockname()[0]
                if ip and not ip.startswith(("127.", "0.")):
                    return ip
        except OSError:
            pass
    return None


def detect_lan_ip() -> str:
    """Best-effort LAN IP detection."""
    ip = routed_ip()
    if ip:
        return ip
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

        qr = qrcode.QRCode(border=4)  # phones need the empty margin of 4
        qr.add_data(text)
        qr.make(fit=True)
        out = io.StringIO()
        qr.print_ascii(out=out, invert=True)
        return out.getvalue()
    except Exception:  # noqa: BLE001 - QR is a convenience only
        return f"(install 'qrcode' for a scannable QR) {text}\n"


CAR_NET = "172.16.11."


def print_phone_link(ip: str, port: int) -> None:
    if ip.startswith(CAR_NET):
        print("  The laptop is on the car's Wi-Fi, which accepts one device only. To use a phone, stop the app and start it with:")
        print("      python -m src.cli web --hotspot\n", flush=True)
        return
    url = f"http://{ip}:{port}"
    print(f"  Open on your phone (same Wi-Fi): {url}\n")
    print(ascii_qr(url), flush=True)


def watch_phone_link(port: int, shown: Optional[str], stop: threading.Event, every: float = 2.0) -> None:
    """Print the link and QR code again whenever the Wi-Fi, and with it the address, has changed."""
    while not stop.wait(every):
        ip = routed_ip()
        if ip and ip != shown:
            shown = ip
            print("\n=== The Wi-Fi has changed: use this new QR code ===", flush=True)
            print_phone_link(ip, port)


def print_hotspot(port: int) -> bool:
    """Open the laptop's own Wi-Fi for the phone. True if this call switched it on."""
    from web.hotspot import HOTSPOT_IP, start_hotspot, wait_for_address, wifi_qr_text

    print("  Opening a Wi-Fi network for the phone ...", flush=True)
    spot = start_hotspot()
    if not spot.get("ok"):
        print(f"  Could not open it: {spot.get('error')}")
        print("  Connect the laptop to the car's Wi-Fi first, or switch on Mobile hotspot in the Windows settings.\n", flush=True)
        return False
    if not wait_for_address():
        print("  The network is open but has no address yet; the link below may need a few more seconds.")
    print(f"\n  STEP 1 - scan to join the laptop's Wi-Fi: {spot['ssid']}   password: {spot['password']}\n")
    print(ascii_qr(wifi_qr_text(spot["ssid"], spot["password"])))
    url = f"http://{HOTSPOT_IP}:{port}"
    print(f"  STEP 2 - then scan to open the app: {url}   (stay connected if the phone says 'no internet')\n")
    print(ascii_qr(url), flush=True)
    return bool(spot.get("started"))


def run_server(cfg: Optional[AppConfig] = None, host: Optional[str] = None, port: Optional[int] = None, hotspot: bool = False) -> None:
    import uvicorn

    cfg = cfg or load_config()
    host = host or cfg.web.host
    port = int(port or cfg.web.port)
    ip = routed_ip()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # the QR blocks must never stop the start
    print("\n=== Ex4 Amazing Race — Smartphone Race Control ===")
    print(f"  Local: http://127.0.0.1:{port}")
    opened = False
    if hotspot:
        opened = print_hotspot(port)
    elif ip:
        print_phone_link(ip, port)
    else:
        print("  No Wi-Fi yet: the QR code for the phone appears here once it is connected.\n")
    print("  Press Ctrl+C to stop (car is stopped, streams closed, exits in ~1-2 s).\n")
    boost_process()
    app = create_app(cfg)
    session: RaceSession = app.state.session

    class _Server(uvicorn.Server):
        def handle_exit(self, sig: int, frame: Any) -> None:  # SIGINT (Ctrl+C) / SIGTERM / SIGBREAK
            # uvicorn installs its own signal handlers, so hook its exit path: end the streams
            # and stop the car right away, otherwise open /stream.mjpg or /ws/stream
            # connections keep the graceful shutdown waiting forever (Windows Ctrl+C hang).
            session.request_shutdown()
            super().handle_exit(sig, frame)

        async def shutdown(self, sockets: Any = None) -> None:
            await super().shutdown(sockets)  # the car is stopped in here, first of all
            if opened:
                from web.hotspot import stop_hotspot

                await run_in_threadpool(stop_hotspot)

    config = uvicorn.Config(app, host=host, port=port, log_level="warning", timeout_graceful_shutdown=2)
    stop = threading.Event()
    if not hotspot:
        threading.Thread(target=watch_phone_link, args=(port, ip, stop), name="phone-link", daemon=True).start()
    try:
        _Server(config).run()
    finally:
        stop.set()
