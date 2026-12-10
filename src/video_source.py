"""Video file FrameSource and NoOpActuator for offline / replay processing."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import cv2

from src.interfaces import CarActuator, ControlCommand, FramePacket, FrameSource


class VideoFileSource(FrameSource):
    """Reads frames sequentially from an MP4/AVI video file at its native FPS."""

    def __init__(self, video_path: str | Path, max_frames: Optional[int] = None) -> None:
        self.video_path = Path(video_path).resolve()
        self.max_frames = max_frames
        self._cap: Optional[cv2.VideoCapture] = None
        self._fps: float = 25.0
        self._size: tuple[int, int] = (640, 360)
        self._total: Optional[int] = None
        self._index: int = 0

    def open(self) -> None:
        if not self.video_path.exists():
            raise FileNotFoundError(f"Video file not found: {self.video_path}")
        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            raise RuntimeError(f"OpenCV failed to open video: {self.video_path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        self._fps = fps if fps > 1.0 else 25.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._size = (w, h)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._total = total if total > 0 else None
        self._cap = cap
        self._index = 0

    def read(self) -> Optional[FramePacket]:
        if self._cap is None:
            raise RuntimeError("VideoFileSource.open() must be called before read().")
        if self.max_frames is not None and self._index >= self.max_frames:
            return None
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None
        pkt = FramePacket(
            frame=frame,
            frame_index=self._index,
            timestamp_sec=self._index / self._fps,
            fps=self._fps,
        )
        self._index += 1
        return pkt

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def frame_size(self) -> tuple[int, int]:
        return self._size

    @property
    def total_frames(self) -> Optional[int]:
        return self._total


class RealtimePacer(FrameSource):
    """Wraps any FrameSource and throttles read() to its nominal FPS (for watchable web replays)."""

    def __init__(self, inner: FrameSource) -> None:
        self.inner = inner
        self._next_t = 0.0

    def open(self) -> None:
        self.inner.open()
        self._next_t = time.monotonic()

    def read(self) -> Optional[FramePacket]:
        delay = self._next_t - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        self._next_t = max(self._next_t + 1.0 / max(1.0, self.inner.fps), time.monotonic() - 0.1)
        return self.inner.read()

    def close(self) -> None:
        self.inner.close()

    @property
    def fps(self) -> float:
        return self.inner.fps

    @property
    def frame_size(self) -> tuple[int, int]:
        return self.inner.frame_size

    @property
    def total_frames(self) -> Optional[int]:
        return self.inner.total_frames


class NoOpActuator(CarActuator):
    """Records last command without driving physical hardware (used for Video Replay)."""

    def __init__(self) -> None:
        self.last_command: ControlCommand = ControlCommand(wheel=50.0, speed=0.0)
        self.stopped: bool = False

    def send(self, command: ControlCommand) -> None:
        self.last_command = command
        self.stopped = False

    def stop(self) -> None:
        self.last_command = ControlCommand(wheel=50.0, speed=0.0, safety_stop=True, reason="stopped")
        self.stopped = True
