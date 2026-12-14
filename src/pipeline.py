"""Unified real-time autonomous control pipeline shared across Video, Simulation, and Live Car."""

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
    RaceRecorder,
    RecordingMetadata,
    render_hud_overlay,
)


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
    valid_detection_rate: float    # Fraction of frames with confidence >= min_confidence_to_drive
    detected_polarity: str
    mean_wheel: float
    std_wheel: float
    mean_abs_wheel_delta: float    # Steering smoothness metric
    mean_speed: float
    laps_completed: int = 0
    lane_violations: int = 0
    recording: Optional[RecordingMetadata] = None
    extra: dict[str, float | str | int] = field(default_factory=dict)


FrameCallback = Callable[[FramePacket, np.ndarray, LaneDetection, ControlCommand], None]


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
        # Overlay rendering, MP4 encoding and web preview run on a worker thread so the hot
        # path is strictly read -> detect -> compute -> actuator.send (no visualization work).
        self.async_render = bool(async_render)

    def _render_and_emit(
        self,
        recorder: Optional[RaceRecorder],
        packet: FramePacket,
        detection: LaneDetection,
        command: ControlCommand,
        fps_display: float,
    ) -> None:
        overlay_frame = render_hud_overlay(
            frame=packet.frame,
            detection=detection,
            command=command,
            fps_actual=min(999.9, fps_display),
            elapsed_sec=packet.timestamp_sec,
            lap_count=packet.lap_count,
            mode_label=self.mode_label,
            config=self.config.recording,
        )
        if recorder is not None:
            recorder.write(packet, overlay_frame, command)
        if self.on_frame is not None:
            self.on_frame(packet, overlay_frame, detection, command)

    def run(self, max_duration_sec: Optional[float] = None) -> PipelineSummary:
        self.detector.reset()
        self.controller.reset()
        self.source.open()

        recorder: Optional[RaceRecorder] = None
        rec_meta: Optional[RecordingMetadata] = None

        vision_times_ms: list[float] = []
        core_times_ms: list[float] = []
        confidences: list[float] = []
        wheels: list[float] = []
        speeds: list[float] = []
        polarities: dict[str, int] = {}

        laps_completed = 0
        lane_violations = 0
        t_wall_start = time.perf_counter()
        fps_smooth = self.source.fps

        # Bounded queue: the recorder must receive EVERY frame (frame-synchronized bundle), so a
        # full queue applies backpressure instead of dropping. Commands are already sent by then.
        render_q: "queue.Queue[Optional[tuple]]" = queue.Queue(maxsize=6)
        worker_error: list[BaseException] = []
        worker: Optional[threading.Thread] = None

        try:
            if self.record:
                recorder = RaceRecorder(
                    run_name=self.run_name,
                    fps=self.source.fps,
                    frame_size=self.source.frame_size,
                    config=self.config.recording,
                    output_dir=self.output_dir,
                )

            dt = 1.0 / max(1.0, self.source.fps)

            if self.async_render:
                rec_ref = recorder

                def _worker() -> None:
                    while True:
                        item = render_q.get()
                        if item is None:
                            return
                        if worker_error:
                            continue  # drain after failure so the producer never deadlocks
                        try:
                            self._render_and_emit(rec_ref, *item)
                        except BaseException as exc:  # noqa: BLE001
                            worker_error.append(exc)

                worker = threading.Thread(target=_worker, name="pipeline-render", daemon=True)
                worker.start()

            while True:
                if self.stop_event is not None and self.stop_event.is_set():
                    break

                packet = self.source.read()
                if packet is None:
                    break

                if max_duration_sec is not None and packet.timestamp_sec >= max_duration_sec:
                    break

                t_core0 = time.perf_counter()
                detection = self.detector.detect(packet.frame)
                command = self.controller.compute(detection, dt)
                self.actuator.send(command)  # actuate FIRST, before any HUD/encoding work
                t_core1 = time.perf_counter()

                core_ms = (t_core1 - t_core0) * 1000.0
                vision_times_ms.append(detection.latency_ms)
                core_times_ms.append(core_ms)
                confidences.append(detection.confidence)
                wheels.append(command.wheel)
                speeds.append(command.speed)
                polarities[detection.detected_polarity] = (
                    polarities.get(detection.detected_polarity, 0) + 1
                )

                laps_completed = max(laps_completed, packet.lap_count)
                lane_violations = max(lane_violations, packet.lane_violations)

                inst_fps = 1000.0 / max(0.5, core_ms)
                fps_smooth = 0.2 * inst_fps + 0.8 * fps_smooth

                if worker is not None:
                    if worker_error:
                        raise worker_error[0]
                    render_q.put((packet, detection, command, fps_smooth))
                else:
                    self._render_and_emit(recorder, packet, detection, command, fps_smooth)

        finally:
            self.actuator.stop()
            if worker is not None:
                render_q.put(None)
                worker.join()
            self.source.close()
            if recorder is not None:
                rec_meta = recorder.close()
        if worker_error:
            raise worker_error[0]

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
            valid_rate = float(
                np.mean(conf_arr >= self.config.control.min_confidence_to_drive)
            )
            mean_wheel = float(np.mean(w_arr))
            std_wheel = float(np.std(w_arr))
            mean_delta = float(np.mean(np.abs(np.diff(w_arr)))) if n > 1 else 0.0
            mean_speed = float(np.mean(s_arr))
            dom_pol = max(polarities.items(), key=lambda kv: kv[1])[0]
        else:
            mean_vis_ms = p95_vis_ms = proc_fps = e2e_fps = 0.0
            mean_conf = valid_rate = mean_wheel = std_wheel = mean_delta = mean_speed = 0.0
            dom_pol = "unknown"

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
            detected_polarity=dom_pol,
            mean_wheel=mean_wheel,
            std_wheel=std_wheel,
            mean_abs_wheel_delta=mean_delta,
            mean_speed=mean_speed,
            laps_completed=laps_completed,
            lane_violations=lane_violations,
            recording=rec_meta,
            extra={
                "mean_core_ms": float(np.mean(core_times_ms)) if core_times_ms else 0.0,
                "p95_core_ms": float(np.percentile(core_times_ms, 95)) if core_times_ms else 0.0,
            },
        )
