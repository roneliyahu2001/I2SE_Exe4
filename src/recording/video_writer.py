"""H.264 MP4 writer in its own ffmpeg process (encoding never takes CPU time from the control loop)."""

from __future__ import annotations

import subprocess
import sys
import threading
from pathlib import Path

import cv2
import numpy as np

MAX_WIDTH = 960
_BELOW_NORMAL = 0x4000


def output_size(frame_size: tuple[int, int], max_width: int = MAX_WIDTH) -> tuple[int, int]:
    """Recorded size: at most ``max_width`` wide, same aspect ratio, even (H.264 4:2:0)."""
    w, h = int(frame_size[0]), int(frame_size[1])
    s = min(1.0, max_width / max(1, w))
    return max(2, int(round(w * s / 2)) * 2), max(2, int(round(h * s / 2)) * 2)


def fit_frame(frame: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """``frame`` at ``size`` (w, h). Area averaging only for big reductions: at 0.75x it costs 10x more
    than linear interpolation and looks the same."""
    if (frame.shape[1], frame.shape[0]) == tuple(size):
        return frame
    big = frame.shape[1] >= 2 * size[0]
    return cv2.resize(frame, tuple(size), interpolation=cv2.INTER_AREA if big else cv2.INTER_LINEAR)


class H264PipeWriter:
    """Raw YUV frames into ``ffmpeg -c:v libx264``: one encoded frame per ``write``, constant ``fps``."""

    codec = "h264"

    def __init__(self, path: Path, fps: float, size: tuple[int, int]) -> None:
        import imageio_ffmpeg

        self.path, self.size = Path(path), (int(size[0]), int(size[1]))
        cmd = [
            imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-nostats", "-y",
            "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{self.size[0]}x{self.size[1]}", "-r", f"{fps:.6f}",
            "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "28", "-pix_fmt", "yuv420p",
            "-threads", "2", "-fps_mode", "passthrough", "-movflags", "+faststart", str(self.path),
        ]
        kw: dict = {"start_new_session": True}
        if sys.platform == "win32":  # own group: Ctrl+C in the console must not cut the file
            kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | _BELOW_NORMAL}
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                      stderr=subprocess.PIPE, bufsize=0, **kw)
        self._err = b""
        self._err_thread = threading.Thread(target=self._drain, name="encoder-stderr", daemon=True)
        self._err_thread.start()

    def _drain(self) -> None:
        for chunk in iter(lambda: self._proc.stderr.read(4096), b""):
            self._err = (self._err + chunk)[-2000:]

    def write(self, frame: np.ndarray) -> None:
        view = memoryview(np.ascontiguousarray(cv2.cvtColor(fit_frame(frame, self.size), cv2.COLOR_BGR2YUV_I420))).cast("B")
        try:
            while view:  # an unbuffered pipe may take only a part
                view = view[self._proc.stdin.write(view):]
        except OSError as exc:
            raise RuntimeError(f"video encoder stopped: {self._err.decode(errors='replace').strip()}") from exc

    def release(self, timeout: float = 20.0) -> None:
        if self._proc.stdin.closed:
            return
        try:
            self._proc.stdin.close()
        except OSError:
            pass
        try:
            self._proc.wait(timeout)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            self._proc.wait(5)
        self._err_thread.join(2)
        if self._proc.returncode:
            raise RuntimeError(f"video encoder failed ({self._proc.returncode}): "
                               f"{self._err.decode(errors='replace').strip()}")


def ffmpeg_available() -> bool:
    try:
        import imageio_ffmpeg

        return bool(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:  # noqa: BLE001 - not installed / no binary for this platform
        return False
