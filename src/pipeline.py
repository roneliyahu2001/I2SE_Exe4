"""Unified real-time autonomous control pipeline shared across Video, Simulation, and Live Car.

Control thread (hot path), per frame and nothing else:
    packet = source.read() -> detector.detect() -> controller.compute() -> actuator.send()
    -> timestamps -> post.submit(packet, detection, command, hud)

Overlay rendering, MP4/CSV logging and UI updates run on a ``_PostProcessor`` worker. In live
mode (``async_post``) its queue is unbounded so the control thread never waits; under backlog it
reuses the previous overlay for at most ``MAX_OVERLAY_AGE_S`` instead of re-rendering, yet still logs
EVERY frame to original.mp4, overlay.mp4, telemetry.csv and diagnostics.csv so the bundle stays
frame-synchronized. Live mode measures the time between frames; offline modes use the source FPS.
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from src.config import AppConfig
from src.interfaces import (
    CarActuator,
    ControlCommand,
    Controller,
    FramePacket,
    FrameSource,
    LaneDetection,
    LaneDetector,
)
from src.recording.overlay_and_recorder import (
    DiagnosticsLogger,
    RaceRecorder,
    RecordingMetadata,
    render_hud_overlay,
)
from src.recording.video_writer import MAX_WIDTH
from src.realtime import boost_process, boost_thread

MAX_OVERLAY_AGE_S = 0.2   # an overlay is never reused longer than this: the view cannot freeze
MAX_LIVE_DT_S = 0.2       # controller time step limits in live mode (stalls are not driven time)
MIN_LIVE_DT_S = 0.01


@dataclass
class PipelineSummary:
    mode: str
    frames_processed: int
    source_fps: float
    processing_fps: float          # Vision + Control throughput (FPS)
    end_to_end_fps: float          # Including HUD overlay + video encoding
    mean_vision_ms: float
    p95_vision_ms: float
    mean_confidence: float
    valid_detection_rate: float    # Fraction of frames the driver accepts (confidence >= r_min_conf)
    detected_theme: str            # mat seen on most frames: "dark" | "light" | "pink"
    mean_wheel: float
    std_wheel: float
    mean_abs_wheel_delta: float    # Steering smoothness metric
    mean_speed: float
    laps_completed: int = 0
    lane_violations: int = 0
    recording: Optional[RecordingMetadata] = None
    extra: dict[str, float | str | int] = field(default_factory=dict)


FrameCallback = Callable[[FramePacket, np.ndarray, LaneDetection, ControlCommand], None]
RenderFn = Callable[[FramePacket, LaneDetection, ControlCommand, dict, Optional[dict]], np.ndarray]


class _PostProcessor:
    """Overlay rendering + recording + diagnostics + UI, off the control thread.

    ``threaded=False`` processes inline (debugging); ``max_queue=0`` is an unbounded queue (live:
    the control thread never blocks), ``max_queue>0`` applies backpressure (offline: every frame
    rendered). ``reuse_overlays`` re-emits the last overlay while ``qsize() >= max_backlog``.
    """

    def __init__(
        self,
        render_fn: RenderFn,
        recorder: Optional[RaceRecorder] = None,
        diagnostics: Optional[DiagnosticsLogger] = None,
        on_frame: Optional[FrameCallback] = None,
        source_stats: Optional[Callable[[], dict]] = None,
        on_metrics: Optional[Callable[[dict], None]] = None,
        *,
        threaded: bool = True,
        max_queue: int = 0,
        max_backlog: int = 3,
        reuse_overlays: bool = True,
        max_redraw_hz: float = 30.0,
    ) -> None:
        self.render_fn = render_fn
        self.recorder = recorder
        self.diagnostics = diagnostics
        self.on_frame = on_frame
        self.source_stats = source_stats
        self.on_metrics = on_metrics
        self.max_backlog = max(1, int(max_backlog))
        self.reuse_overlays = bool(reuse_overlays)
        self.min_redraw_s = 1.0 / max_redraw_hz if max_redraw_hz and max_redraw_hz > 0 else 0.0
        self.overlays_reused = 0
        self.overlays_rendered = 0
        self.frames_done = 0
        self.max_backlog_seen = 0
        self.post_times_ms: list[float] = []
        self._last_overlay: Optional[np.ndarray] = None
        self._last_redraw = -1e9
        self._last_render = -1e9
        self._error: list[BaseException] = []
        self._closed = False
        self._q: "queue.Queue[Optional[tuple]]" = queue.Queue(maxsize=max(0, int(max_queue)))
        self._thread: Optional[threading.Thread] = None
        if threaded:
            self._thread = threading.Thread(target=self._loop, name="pipeline-post", daemon=True)
            self._thread.start()

    @property
    def backlog(self) -> int:
        return self._q.qsize()

    def submit(self, packet: FramePacket, detection: LaneDetection, command: ControlCommand, hud: dict) -> None:
        if self._error:
            raise self._error[0]  # surface a worker failure on the control thread
        if self._thread is None:
            hud["post_backlog"] = 0
            self._process(packet, detection, command, hud)
            return
        backlog = self._q.qsize()
        hud["post_backlog"] = backlog
        if backlog > self.max_backlog_seen:
            self.max_backlog_seen = backlog
        self._q.put((packet, detection, command, hud))

    def close(self) -> None:
        """Drain every queued frame (recordings finish cleanly), stop the worker, re-raise errors."""
        if not self._closed:
            self._closed = True
            if self._thread is not None:
                self._q.put(None)
                self._thread.join()
        if self._error:
            raise self._error[0]

    def _loop(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                return
            if self._error:
                continue  # keep draining after a failure so submit()/close() never deadlock
            try:
                self._process(*item)
            except BaseException as exc:  # noqa: BLE001
                self._error.append(exc)

    def _process(self, packet: FramePacket, detection: LaneDetection, command: ControlCommand, hud: dict) -> None:
        t0 = time.perf_counter()
        stats = None
        if self.source_stats is not None:
            try:
                stats = self.source_stats()
            except Exception:  # noqa: BLE001 - stats are diagnostics only
                stats = None
        reuse = (
            self.reuse_overlays
            and self._last_overlay is not None
            and self._q.qsize() >= self.max_backlog
            and t0 - self._last_render < MAX_OVERLAY_AGE_S
        )
        if reuse:
            overlay = self._last_overlay
            self.overlays_reused += 1
        else:
            overlay = self.render_fn(packet, detection, command, hud, stats)
            self._last_overlay, self._last_render = overlay, t0
            self.overlays_rendered += 1
        if self.recorder is not None:
            self.recorder.write(packet, overlay, command)  # every frame, reused overlay or not
        now = time.perf_counter()
        if self.on_frame is not None and (now - self._last_redraw) >= self.min_redraw_s:
            self._last_redraw = now
            self.on_frame(packet, overlay, detection, command)
        post_ms = (time.perf_counter() - t0) * 1000.0
        self.post_times_ms.append(post_ms)
        self.frames_done += 1

        row = {
            "frame": packet.frame_index,
            "time": float(packet.timestamp_sec),
            "wheel": float(command.wheel),
            "speed": float(command.speed),
            "confidence": float(detection.confidence),
            "detection_mode": detection.detection_mode,
            "vision_ms": hud.get("vision_ms"),
            "control_ms": hud.get("control_ms"),
            "send_ms": hud.get("send_ms"),
            "pc_latency_ms": hud.get("pc_latency_ms"),
            "frame_age_ms": hud.get("frame_age_ms"),
            "stream_fps": (stats or {}).get("stream_fps"),
            "buffer_lag_ms": (stats or {}).get("buffer_lag_ms"),
            "skipped": (stats or {}).get("skipped"),
            "post_ms": post_ms,
            "post_backlog": hud.get("post_backlog", 0),
            "overlay_reused": int(reuse),
        }
        if self.diagnostics is not None:
            self.diagnostics.write(row)
        if self.on_metrics is not None:
            row["backend"] = (stats or {}).get("backend")
            row["overlays_reused"] = self.overlays_reused
            self.on_metrics(row)


def _fmt(v: Optional[float], spec: str = ".0f", none: str = "-") -> str:
    return none if v is None else format(float(v), spec)


def live_diag_lines(hud: dict, stats: Optional[dict]) -> list[str]:
    """HUD text: PC latency (vision), stream FPS, frame age and decoder/buffer status."""
    st = stats or {}
    lines = [
        f"PC {_fmt(hud.get('pc_latency_ms'), '.1f')} ms (vision {_fmt(hud.get('vision_ms'), '.1f')})",
        f"Stream {_fmt(st.get('stream_fps'), '.1f')} fps | Age {_fmt(hud.get('frame_age_ms'))} ms",
    ]
    if st:
        lines.append(
            f"{str(st.get('backend', '?')).upper()} {st.get('transport', '')} | lag {_fmt(st.get('buffer_lag_ms'))} ms"
            f" | skip {st.get('skipped', 0)} | q {hud.get('post_backlog', 0)}"
        )
    return lines


class AutonomousPipeline:
    """Executes FrameSource -> LaneDetector -> Controller -> CarActuator -> Overlay & Recorder."""

    def __init__(
        self,
        source: FrameSource,
        detector: LaneDetector,
        controller: Controller,
        actuator: CarActuator,
        config: AppConfig,
        mode_label: str = "VIDEO",
        record: bool = True,
        run_name: str = "run",
        output_dir: Optional[Path] = None,
        on_frame: Optional[FrameCallback] = None,
        stop_event: Optional[threading.Event] = None,
        async_render: bool = True,
        async_post: Optional[bool] = None,
        max_backlog: int = 3,
        max_redraw_hz: float = 30.0,
        write_diagnostics: bool = True,
    ) -> None:
        self.source = source
        self.detector = detector
        self.controller = controller
        self.actuator = actuator
        self.config = config
        self.mode_label = mode_label
        self.record = record
        self.run_name = run_name
        self.output_dir = output_dir
        self.on_frame = on_frame
        self.stop_event = stop_event
        # async_render: overlay/encoding/UI on a worker with a bounded queue (offline modes: every
        # overlay rendered). async_post (default: live modes): unbounded queue + overlay reuse
        # under backlog, so the control thread NEVER waits on rendering, encoding or the UI.
        self.async_post = mode_label.upper().startswith(("LIVE", "MANUAL")) if async_post is None else bool(async_post)
        self.async_render = bool(async_render) or self.async_post
        self.max_backlog = int(max_backlog)
        self.max_redraw_hz = float(max_redraw_hz)
        self.write_diagnostics = bool(write_diagnostics)
        # Latest per-frame timings/freshness (replaced atomically by the post worker; read by the UI)
        self.live_metrics: dict = {}
        self._fps_display = 0.0

    def _render(
        self, packet: FramePacket, detection: LaneDetection, command: ControlCommand, hud: dict, stats: Optional[dict]
    ) -> np.ndarray:
        return render_hud_overlay(
            frame=packet.frame,
            detection=detection,
            command=command,
            fps_actual=min(999.9, float(hud.get("fps_display", 0.0))),
            elapsed_sec=packet.timestamp_sec,
            lap_count=packet.lap_count,
            mode_label=self.mode_label,
            config=self.config.recording,
            show_roi=bool(getattr(self.config.recording, "show_roi_frame", True)),
            vision_config=getattr(self.detector, "cfg", self.config.vision),
            diag_lines=live_diag_lines(hud, stats) if self.async_post else None,
            max_width=MAX_WIDTH,
        )

    def _set_metrics(self, row: dict) -> None:
        prev = self.live_metrics
        m = dict(row)
        for key in ("pc_latency_ms", "vision_ms"):
            v, pv = row.get(key), prev.get(key)
            if v is not None and pv is not None:
                m[key] = 0.25 * float(v) + 0.75 * float(pv)  # light smoothing for the UI readout
        self.live_metrics = m

    def run(self, max_duration_sec: Optional[float] = None) -> PipelineSummary:
        self.detector.reset()
        self.controller.reset()
        self.source.open()

        recorder: Optional[RaceRecorder] = None
        diagnostics: Optional[DiagnosticsLogger] = None
        rec_meta: Optional[RecordingMetadata] = None
        post: Optional[_PostProcessor] = None

        vision_times_ms: list[float] = []
        core_times_ms: list[float] = []
        send_times_ms: list[float] = []
        pc_latency_ms: list[float] = []
        confidences: list[float] = []
        wheels: list[float] = []
        speeds: list[float] = []
        themes: dict[str, int] = {}

        laps_completed = 0
        lane_violations = 0
        t_wall_start = time.perf_counter()
        fps_smooth = self.source.fps
        stats_fn = getattr(self.source, "stats", None)

        try:
            if self.record:
                recorder = RaceRecorder(
                    run_name=self.run_name,
                    fps=self.source.fps,
                    frame_size=self.source.frame_size,
                    config=self.config.recording,
                    output_dir=self.output_dir,
                )
                if self.write_diagnostics:
                    diagnostics = DiagnosticsLogger(recorder.bundle_dir / "diagnostics.csv")

            post = _PostProcessor(
                self._render,
                recorder=recorder,
                diagnostics=diagnostics,
                on_frame=self.on_frame,
                source_stats=stats_fn if callable(stats_fn) else None,
                on_metrics=self._set_metrics,
                threaded=self.async_render,
                max_queue=0 if self.async_post else 6,
                max_backlog=self.max_backlog,
                reuse_overlays=self.async_post,
                max_redraw_hz=self.max_redraw_hz if self.async_post else 0.0,
            )

            nominal_dt = dt = 1.0 / max(1.0, self.source.fps)
            prev_received = 0.0
            if self.async_post:
                boost_process()
                boost_thread()
            speed_hint = getattr(self.detector, "set_speed_hint", None)
            last_speed = 0.0
            send = self.actuator.send
            while True:
                if self.stop_event is not None and self.stop_event.is_set():
                    break

                packet = self.source.read()
                if packet is None:
                    break
                if packet.received <= 0.0:
                    packet.received = time.perf_counter()  # files / sim: latency from read() onwards

                if max_duration_sec is not None and packet.timestamp_sec >= max_duration_sec:
                    break

                if self.async_post:  # the camera slows down and skips: count the time that really passed
                    gap = packet.received - prev_received if prev_received else nominal_dt
                    dt = min(MAX_LIVE_DT_S, max(MIN_LIVE_DT_S, gap))
                    prev_received = packet.received

                # ---- hot path: vision -> control -> UDP out ------------------------------
                t0 = time.perf_counter()
                if speed_hint is not None:
                    speed_hint(last_speed)  # speed-adaptive lookahead (further ahead when fast)
                detection = self.detector.detect(packet.frame)
                t1 = time.perf_counter()
                command = self.controller.compute(detection, dt)
                t2 = time.perf_counter()
                send(command)  # actuate FIRST, before any HUD/encoding work
                t3 = time.perf_counter()
                pc_ms = (time.perf_counter() - packet.received) * 1000.0  # frame arrival -> UDP out
                last_speed = command.speed

                core_ms = (t3 - t0) * 1000.0
                vision_ms = (t1 - t0) * 1000.0
                inst_fps = 1000.0 / max(0.5, core_ms)
                fps_smooth = 0.2 * inst_fps + 0.8 * fps_smooth
                hud = {
                    "vision_ms": vision_ms,
                    "control_ms": (t2 - t1) * 1000.0,
                    "send_ms": (t3 - t2) * 1000.0,
                    "pc_latency_ms": pc_ms,
                    "frame_age_ms": packet.frame_age_s * 1000.0,
                    "fps_display": fps_smooth,
                }
                post.submit(packet, detection, command, hud)  # returns immediately in live mode
                # ---------------------------------------------------------------------------

                vision_times_ms.append(detection.latency_ms)
                core_times_ms.append(core_ms)
                send_times_ms.append(hud["send_ms"])
                pc_latency_ms.append(pc_ms)
                confidences.append(detection.confidence)
                wheels.append(command.wheel)
                speeds.append(command.speed)
                themes[detection.theme] = themes.get(detection.theme, 0) + 1
                laps_completed = max(laps_completed, packet.lap_count)
                lane_violations = max(lane_violations, packet.lane_violations)
        finally:
            # Car first: stop it before draining the (possibly long) render/encode backlog
            self.actuator.stop()
            try:
                if post is not None:
                    post.close()
            finally:
                self.source.close()
                if diagnostics is not None:
                    diagnostics.close()
                if recorder is not None:
                    rec_meta = recorder.close()

        total_wall = max(1e-6, time.perf_counter() - t_wall_start)
        n = len(wheels)

        if n > 0:
            v_arr = np.asarray(vision_times_ms, dtype=np.float64)
            c_arr = np.asarray(core_times_ms, dtype=np.float64)
            w_arr = np.asarray(wheels, dtype=np.float64)
            s_arr = np.asarray(speeds, dtype=np.float64)
            conf_arr = np.asarray(confidences, dtype=np.float64)

            mean_vis_ms = float(np.mean(v_arr))
            p95_vis_ms = float(np.percentile(v_arr, 95))
            proc_fps = 1000.0 / max(0.01, float(np.mean(c_arr)))
            e2e_fps = n / total_wall
            mean_conf = float(np.mean(conf_arr))
            valid_rate = float(np.mean(conf_arr >= self.config.control.r_min_conf))
            mean_wheel = float(np.mean(w_arr))
            std_wheel = float(np.std(w_arr))
            mean_delta = float(np.mean(np.abs(np.diff(w_arr)))) if n > 1 else 0.0
            mean_speed = float(np.mean(s_arr))
            dom_theme = max(themes.items(), key=lambda kv: kv[1])[0]
        else:
            mean_vis_ms = p95_vis_ms = proc_fps = e2e_fps = 0.0
            mean_conf = valid_rate = mean_wheel = std_wheel = mean_delta = mean_speed = 0.0
            dom_theme = "unknown"

        def _mean(xs: list[float]) -> float:
            return float(np.mean(xs)) if xs else 0.0

        def _p95(xs: list[float]) -> float:
            return float(np.percentile(xs, 95)) if xs else 0.0

        extra: dict[str, float | str | int] = {
            "mean_core_ms": _mean(core_times_ms),
            "p95_core_ms": _p95(core_times_ms),
            "mean_send_ms": _mean(send_times_ms),
            "mean_pc_latency_ms": _mean(pc_latency_ms),
            "p95_pc_latency_ms": _p95(pc_latency_ms),
        }
        if post is not None:
            extra.update(
                mean_post_ms=_mean(post.post_times_ms),
                overlays_reused=post.overlays_reused,
                max_post_backlog=post.max_backlog_seen,
            )
        if callable(stats_fn):
            try:
                st = stats_fn()
                extra.update(stream_skipped=int(st.get("skipped", 0)), stream_fps=float(st.get("stream_fps", 0.0)))
            except Exception:  # noqa: BLE001
                pass

        return PipelineSummary(
            mode=self.mode_label,
            frames_processed=n,
            source_fps=self.source.fps,
            processing_fps=proc_fps,
            end_to_end_fps=e2e_fps,
            mean_vision_ms=mean_vis_ms,
            p95_vision_ms=p95_vis_ms,
            mean_confidence=mean_conf,
            valid_detection_rate=valid_rate,
            detected_theme=dom_theme,
            mean_wheel=mean_wheel,
            std_wheel=std_wheel,
            mean_abs_wheel_delta=mean_delta,
            mean_speed=mean_speed,
            laps_completed=laps_completed,
            lane_violations=lane_violations,
            recording=rec_meta,
            extra=extra,
        )
