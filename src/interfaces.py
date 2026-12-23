"""Unified abstract interfaces and data contracts shared by Video, Sim, and Live Car modes."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class FramePacket:
    """A single video frame emitted by any FrameSource."""

    frame: np.ndarray            # BGR uint8 image (H, W, 3)
    frame_index: int             # 0-based sequential frame index
    timestamp_sec: float         # Timestamp in seconds aligned with video FPS
    fps: float                   # Source nominal FPS
    lap_count: int = 0           # Optional lap count (populated by Simulator)
    lane_violations: int = 0     # Optional out-of-lane count (populated by Simulator)
    # Live streams: time.perf_counter() (monotonic, sub-microsecond) when the frame left the decoder
    # (reader thread), so the control loop measures exact frame-arrival -> UDP-out latency.
    # 0.0 = unknown (files/sim: the pipeline stamps it right after read()).
    received: float = 0.0
    frame_age_s: float = 0.0     # how old the frame was when the control loop picked it up

    @property
    def image(self) -> np.ndarray:
        """Alias of ``frame`` (BGR uint8)."""
        return self.frame


@dataclass
class LaneDetection:
    """Output of the lane & centerline perception stage."""

    centerline_points: list[tuple[int, int]] = field(default_factory=list)
    left_boundary_points: list[tuple[int, int]] = field(default_factory=list)
    right_boundary_points: list[tuple[int, int]] = field(default_factory=list)
    dash_points: list[tuple[int, int]] = field(default_factory=list)
    target_point: Optional[tuple[int, int]] = None
    lateral_offset: float = 0.0      # Normalized [-1, 1]: <0 lane left, >0 lane right
    heading_error: float = 0.0       # Radians: <0 curves left, >0 curves right
    curvature: float = 0.0           # Normalized curvature magnitude [0, ~2]
    far_heading: float = 0.0         # Radians: bearing of the far field (u~0.55..0.90) vs the near tangent;
                                     # a corner shows here ~0.5 s before it reaches the pure-pursuit point
    lane_width_px: float = 0.0       # Estimated lane width near bottom of frame
    confidence: float = 0.0          # Detection confidence in [0.0, 1.0]
    detected_polarity: str = "dark_road"  # "dark_road" | "light_road"
    surface_colored: bool = False    # light_road on a colored mat (pink/red/blue foam)
    detection_mode: str = "none"     # "dash+road" | "dash" | "boundary" | "road" | "hold" | "none"
    latency_ms: float = 0.0
    # Perspective corridor tracker (src/vision/corridor_tracker.py) racing signals:
    lookahead: float = 0.0           # lane-centre offset at the lookahead depth (image half-widths, + = right)
    turn: float = 0.0                # signed early corner cue in [-1, +1] (border sweeps; - = left)
    found: bool = True               # False = off-mat / rejected frame (never drive on it)
    theme: str = ""                  # "dark" | "light" | "pink" (corridor tracker)
    curve_state: str = ""            # "" | "GUARD" | "RELEASE" | "HOLD"
    # Room between the car and each solid border beside it, in lane half-widths (1 = the car is in the
    # middle, 0 = on the border, < 0 = beyond it). None = that border is not seen.
    left_clearance: Optional[float] = None
    right_clearance: Optional[float] = None
    # The mat ends ahead of a straight lane after this many lane widths, so a corner comes before that
    # (0 = no such end in view); side on which the mat goes on (+1 right, -1 left, 0 = both).
    mat_end: float = 0.0
    mat_side: int = 0


@dataclass
class ControlCommand:
    """Autonomous drive command obeying Ex4 hard constraints.

    - wheel: 0.0 to 100.0 (50.0 = straight forward, <50 = left, >50 = right)
    - speed: 0.0 to 100.0 (forward only — never negative / no reverse)
    """

    wheel: float = 50.0
    speed: float = 0.0
    steering_error: float = 0.0
    safety_stop: bool = False
    reason: str = "ok"
    # Explicit opt-in for the OPTIONAL lost-lane recovery (control.reverse_recovery_enabled, off by
    # default): only then may ``speed`` be negative. Everything else stays forward-only.
    allow_reverse: bool = False

    def clamped(self) -> "ControlCommand":
        reverse = self.allow_reverse is True
        return ControlCommand(
            wheel=float(np.clip(self.wheel, 0.0, 100.0)),
            speed=float(np.clip(self.speed, -100.0 if reverse else 0.0, 100.0)),
            steering_error=float(self.steering_error),
            safety_stop=self.safety_stop,
            reason=self.reason,
            allow_reverse=reverse,
        )


class FrameSource(ABC):
    """Abstract video frame producer (Video file, FPV Simulator, or Live RTSP stream)."""

    @abstractmethod
    def open(self) -> None:
        """Initialize the video source."""

    @abstractmethod
    def read(self) -> Optional[FramePacket]:
        """Return the next FramePacket, or None when the stream ends."""

    @abstractmethod
    def close(self) -> None:
        """Release underlying resources."""

    @property
    @abstractmethod
    def fps(self) -> float:
        """Nominal frame rate of the source."""

    @property
    @abstractmethod
    def frame_size(self) -> tuple[int, int]:
        """(width, height) of frames returned by read()."""

    @property
    def total_frames(self) -> Optional[int]:
        """Total frame count if known (e.g., video file), else None."""
        return None


class CarActuator(ABC):
    """Abstract car actuator (No-op for Video Replay, Sim physics, or Wi-Fi UDP RC Car)."""

    @abstractmethod
    def send(self, command: ControlCommand) -> None:
        """Apply a wheel/speed control command."""

    def send_command(self, command: ControlCommand) -> None:
        """Alias of ``send`` (control-path naming used by the live pipeline)."""
        self.send(command)

    @abstractmethod
    def stop(self) -> None:
        """Immediately stop forward motion and center steering."""

    def emergency_stop(self) -> None:
        """Hard E-STOP (override in hardware adapter for repeated UDP bursts + latch)."""
        self.stop()

    def close(self) -> None:
        """Release actuator resources safely."""
        self.stop()


class LaneDetector(ABC):
    """Abstract lane & yellow-centerline perception module."""

    @abstractmethod
    def detect(self, frame: np.ndarray) -> LaneDetection:
        """Detect lane centerline and geometric driving errors from a BGR frame."""

    def reset(self) -> None:
        """Reset any temporal smoothing state between runs."""


class Controller(ABC):
    """Abstract autonomous steering & forward-speed controller."""

    @abstractmethod
    def compute(self, detection: LaneDetection, dt: float) -> ControlCommand:
        """Compute wheel (0-100%, 50%=straight) and speed (0-100%, forward-only)."""

    def speed_range(self) -> tuple[float, float]:
        """(slowest, fastest) speed % this driver commands while moving: on the car the slowest is
        sent at the window's minimum byte and the fastest at its maximum (one slider sets both)."""
        return (0.0, 100.0)

    def reset(self) -> None:
        """Reset controller internal state (PID memory, slew limiter) between runs."""
