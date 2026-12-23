"""Ultra-low-latency live video sources for the physical car's RTSP camera.

Two backends share one *latest-frame slot* (``_LatestFrameSource``):

* ``FFmpegPipeVideoSource`` (primary): spawns the bundled ``ffmpeg`` (``imageio-ffmpeg``) with
  every demuxer/decoder buffer disabled and reads raw ``bgr24`` frames from its stdout pipe.
  ``-flags low_delay`` turns off H.264 frame threading, ``-probesize 32 -analyzeduration 0``
  starts on the very first frame, so a frame leaves the pipe as soon as it is decoded.
* ``LiveStreamVideoSource`` (fallback): OpenCV's FFmpeg capture with a **single decode thread**
  (``CAP_PROP_N_THREADS = 1``). OpenCV's default multi-threaded H.264 decoder holds back
  ``cpu_cores - 1`` frames (~13 frames / ~500 ms on a 14-core laptop) as invisible constant delay.

In both, a reader thread drains frames as fast as they arrive and overwrites a single slot: the
control loop always gets the newest frame and never a queue of old ones (``skipped_frames`` counts
the frames it never saw). ``open_live_stream()`` picks the backend (``auto`` = ffmpeg, then OpenCV).
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
import threading
import time
from collections import deque
from typing import Any, Callable, Optional

import cv2
import numpy as np

from src.interfaces import FramePacket, FrameSource
from src.realtime import boost_child

logger = logging.getLogger(__name__)

# Frame-arrival clock. time.perf_counter() is monotonic AND high resolution; time.monotonic() on
# Windows (Python <= 3.12) ticks in 15.6 ms steps, which would hide an 8-15 ms PC latency.
clock = time.perf_counter

BACKENDS = ("auto", "ffmpeg", "opencv")
TRANSPORTS = ("auto", "udp", "tcp")
NETWORK_SCHEMES = ("rtsp://", "rtsps://", "rtp://", "udp://", "tcp://", "srt://", "http://", "https://")


def is_network_url(url: str) -> bool:
    return str(url).lower().startswith(NETWORK_SCHEMES)


def _detached_popen_kwargs() -> dict[str, Any]:
    """Keep Ctrl+C in the console from killing ffmpeg before we shut down cleanly."""
    if sys.platform == "win32":
        return {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)}
    return {"start_new_session": True}


class _LatestFrameSource(FrameSource):
    """Single-slot newest-frame store shared by both backends (+ freshness statistics)."""

    backend = "base"
    STARTUP_SKIP_S = 0.4   # ignore the initial burst of frames the server had buffered
    FPS_WINDOW_S = 0.8     # steady-state stream FPS measurement window

    def __init__(
        self,
        url: str,
        transport: str = "auto",
        stall_timeout_s: float = 0.5,
        first_frame_timeout_s: float = 5.0,
        nominal_fps: float = 25.0,
    ) -> None:
        if transport not in TRANSPORTS:
            raise ValueError(f"transport must be one of {TRANSPORTS}, got {transport!r}")
        self.url = url
        self.transport = transport
        self.stall_timeout_s = float(stall_timeout_s)
        self.first_frame_timeout_s = float(first_frame_timeout_s)
        self._nominal_fps = float(nominal_fps)
        self._fps = float(nominal_fps)
        self._size: tuple[int, int] = (640, 360)

        # One lock + condition: _publish() notifies, so read_frame() wakes ~0 ms after a frame
        # lands (a time.sleep() poll costs up to 15.6 ms on Windows' default timer).
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._stop = threading.Event()
        self._ended = threading.Event()  # reader thread finished (EOF / process died / closed)
        self._frame: Optional[np.ndarray] = None
        self._frame_id = 0
        self._last_returned_id = 0
        self._arrival = 0.0
        self.skipped_frames = 0
        self.frames_received = 0
        self._frame_age_s = 0.0
        self._buffer_lag_ms: Optional[float] = None
        self._min_lag_s: Optional[float] = None
        # steady-state FPS measurement
        self._first_arrival: Optional[float] = None
        self._win_t0: Optional[float] = None
        self._win_n = 0
        self._stream_fps = 0.0

        self._index = 0
        self._t0 = clock()

    # -- producer side (reader thread) -----------------------------------------
    def _publish(self, frame: np.ndarray, now: Optional[float] = None, pts_ms: Optional[float] = None) -> None:
        now = clock() if now is None else now
        with self._lock:
            if self._frame_id != self._last_returned_id:
                self.skipped_frames += 1  # previous frame never reached the control loop
            self._frame = frame
            self._frame_id += 1
            self._arrival = now
            self.frames_received += 1
            self._update_fps(now)
            if pts_ms is not None and pts_ms > 0.0:
                lag = now - pts_ms / 1000.0
                if self._min_lag_s is None or lag < self._min_lag_s:
                    self._min_lag_s = lag
                self._buffer_lag_ms = (lag - self._min_lag_s) * 1000.0
            self._cond.notify_all()

    def _mark_ended(self) -> None:
        """Reader finished (EOF / process died / closed): wake any waiting read_frame()."""
        self._ended.set()
        with self._cond:
            self._cond.notify_all()

    def _request_stop(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()

    def _update_fps(self, now: float) -> None:
        if self._first_arrival is None:
            self._first_arrival = now
            return
        if now - self._first_arrival < self.STARTUP_SKIP_S:
            return
        if self._win_t0 is None:
            self._win_t0, self._win_n = now, 0
            return
        self._win_n += 1
        span = now - self._win_t0
        if span >= self.FPS_WINDOW_S:
            self._stream_fps = self._win_n / span
            self._win_t0, self._win_n = now, 0

    # -- consumer side (control loop) ---------------------------------------------
    def read_frame(self, timeout_s: float = 5.0) -> Optional[FramePacket]:
        """Newest frame not yet returned (waits up to ``timeout_s``); ``None`` on stall/end."""
        deadline = clock() + max(0.0, float(timeout_s))
        with self._cond:
            while not (self._frame_id != self._last_returned_id and self._frame is not None):
                if self._stop.is_set() or self._ended.is_set():
                    return None
                remaining = deadline - clock()
                if remaining <= 0.0:
                    return None
                self._cond.wait(remaining)  # notified by _publish() / _mark_ended() / close()
            frame = self._frame
            arrival = self._arrival
            self._last_returned_id = self._frame_id
            now = clock()
            age = max(0.0, now - arrival)
            self._frame_age_s = age
        if (frame.shape[1], frame.shape[0]) != self._size:  # no-op resize skipped
            frame = cv2.resize(frame, self._size)
        pkt = FramePacket(
            frame=frame,
            frame_index=self._index,
            timestamp_sec=max(0.0, arrival - self._t0),
            fps=self.fps,
            received=arrival,
            frame_age_s=age,
        )
        self._index += 1
        return pkt

    def read(self) -> Optional[FramePacket]:
        # Longer grace for the very first frame (RTSP handshake / first keyframe), then the
        # stall timeout: no fresh frame -> None -> pipeline exits -> actuator.stop().
        timeout = self.stall_timeout_s if self._index > 0 else max(self.stall_timeout_s, self.first_frame_timeout_s)
        return self.read_frame(timeout)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "backend": self.backend,
                "transport": self.transport,
                "stream_fps": round(self._stream_fps, 1),
                "frame_age_ms": round(self._frame_age_s * 1000.0, 1),
                "buffer_lag_ms": None if self._buffer_lag_ms is None else round(self._buffer_lag_ms, 1),
                "skipped": self.skipped_frames,
                "frames": self.frames_received,
                "size": list(self._size),
            }

    @property
    def stream_fps(self) -> float:
        return self._stream_fps

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def frame_size(self) -> tuple[int, int]:
        return self._size

    def release(self) -> None:
        self.close()


# ----------------------------------------------------------------------
# A. Primary: bundled ffmpeg -> raw bgr24 pipe
# ----------------------------------------------------------------------


class FFmpegPipeVideoSource(_LatestFrameSource):
    """``ffmpeg`` subprocess decoding to raw BGR on stdout with all buffering disabled."""

    backend = "ffmpeg"
    SIZE_RE = re.compile(r"Video: rawvideo.*?, (\d{2,5})x(\d{2,5})")
    FPS_RE = re.compile(r"Video: .*?, (\d+(?:\.\d+)?) (?:fps|tbr)")

    def __init__(
        self,
        url: str,
        transport: str = "auto",
        stall_timeout_s: float = 0.5,
        first_frame_timeout_s: float = 5.0,
        nominal_fps: float = 25.0,
        open_timeout_s: float = 8.0,
        ffmpeg_exe: Optional[str] = None,
        realtime_files: bool = True,
    ) -> None:
        super().__init__(url, transport, stall_timeout_s, first_frame_timeout_s, nominal_fps)
        self.open_timeout_s = float(open_timeout_s)
        self._ffmpeg_exe = ffmpeg_exe
        self.realtime_files = bool(realtime_files)
        self._proc: Optional[subprocess.Popen] = None
        self._size_ready = threading.Event()
        self._stderr_tail: deque[str] = deque(maxlen=40)
        self._stdout_thread: Optional[threading.Thread] = None
        self._stderr_thread: Optional[threading.Thread] = None

    @staticmethod
    def resolve_ffmpeg_exe() -> str:
        try:
            import imageio_ffmpeg
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise RuntimeError("imageio-ffmpeg is not installed (pip install imageio-ffmpeg)") from exc
        return imageio_ffmpeg.get_ffmpeg_exe()

    @staticmethod
    def build_command(ffmpeg_exe: str, url: str, transport: str = "auto", realtime_files: bool = True) -> list[str]:
        cmd = [ffmpeg_exe, "-hide_banner", "-nostdin", "-nostats", "-loglevel", "info"]
        if is_network_url(url):
            cmd += [
                "-fflags", "nobuffer", "-flags", "low_delay", "-flags2", "fast",
                "-threads", "1",  # one decoder thread: no H.264 frame-threading delay
                "-probesize", "32", "-analyzeduration", "0",
                "-avioflags", "direct", "-max_delay", "0",
            ]
            if url.lower().startswith(("rtsp://", "rtsps://")):
                cmd += ["-reorder_queue_size", "0"]  # RTSP demuxer option (rejected elsewhere)
            if transport in ("udp", "tcp") and url.lower().startswith(("rtsp://", "rtsps://")):
                cmd += ["-rtsp_transport", transport]  # 'auto': ffmpeg tries UDP, then TCP
        else:
            # Local file (tests / bench replays): same decoder flags, paced like a live camera
            cmd += ["-fflags", "nobuffer", "-flags", "low_delay"]
            if realtime_files:
                cmd += ["-re"]
        cmd += [
            "-i", url,
            "-map", "0:v:0", "-an", "-sn",
            "-fps_mode", "passthrough", "-enc_time_base", "demux",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-flush_packets", "1", "pipe:1",
        ]
        return cmd

    def open(self) -> None:
        if self._proc is not None:
            return
        exe = self._ffmpeg_exe or self.resolve_ffmpeg_exe()
        cmd = self.build_command(exe, self.url, self.transport, self.realtime_files)
        self._stop.clear()
        self._ended.clear()
        self._size_ready.clear()
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            **_detached_popen_kwargs(),
        )
        boost_child(self._proc)
        self._stderr_thread = threading.Thread(target=self._stderr_loop, name="ffmpeg-stderr", daemon=True)
        self._stderr_thread.start()

        deadline = clock() + self.open_timeout_s
        while not self._size_ready.wait(0.02):
            if self._proc.poll() is not None or clock() >= deadline:
                tail = " | ".join(list(self._stderr_tail)[-4:]) or "no output"
                why = "exited" if self._proc.poll() is not None else f"timed out after {self.open_timeout_s:.0f} s"
                self.close()
                raise RuntimeError(f"ffmpeg could not open {self.url} ({why}): {tail}")
        self._t0 = clock()
        self._stdout_thread = threading.Thread(target=self._stdout_loop, name="ffmpeg-reader", daemon=True)
        self._stdout_thread.start()

    def _stderr_loop(self) -> None:
        """Drain stderr forever (a full pipe would stall ffmpeg) and parse the output size."""
        proc = self._proc
        if proc is None or proc.stderr is None:
            return
        seen_output = False
        try:
            for raw in iter(proc.stderr.readline, b""):
                line = raw.decode("utf-8", "replace").rstrip()
                if not line:
                    continue
                self._stderr_tail.append(line)
                if self._size_ready.is_set():
                    continue
                if not seen_output:
                    if "Output #0" in line:
                        seen_output = True
                    elif "Stream #0" in line and "Video:" in line:
                        m = self.FPS_RE.search(line)
                        if m and 1.0 < float(m.group(1)) < 240.0:
                            self._fps = float(m.group(1))
                    continue
                m = self.SIZE_RE.search(line)
                if m:
                    self._size = (int(m.group(1)), int(m.group(2)))
                    self._size_ready.set()
        except (OSError, ValueError):
            pass

    def _stdout_loop(self) -> None:
        proc = self._proc
        stdout = proc.stdout if proc is not None else None
        w, h = self._size
        size = w * h * 3
        try:
            while stdout is not None and not self._stop.is_set():
                buf = bytearray(size)
                view = memoryview(buf)
                got = 0
                while got < size:
                    n = stdout.readinto(view[got:])
                    if not n:
                        return  # EOF: ffmpeg exited / was killed
                    got += n
                self._publish(np.frombuffer(buf, np.uint8).reshape(h, w, 3), clock())
        except (OSError, ValueError):
            pass
        finally:
            self._mark_ended()

    def close(self) -> None:
        self._request_stop()
        proc, self._proc = self._proc, None
        if proc is not None:
            # Kill FIRST: that is what unblocks a readinto() waiting on a dead stream
            if proc.poll() is None:
                try:
                    proc.kill()
                except OSError:
                    pass
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:  # pragma: no cover
                logger.warning("ffmpeg did not exit after kill()")
            if self._stdout_thread is not None:
                self._stdout_thread.join(timeout=1.0)
            for pipe in (proc.stdout, proc.stderr):
                try:
                    if pipe is not None:
                        pipe.close()
                except OSError:
                    pass
        for th in (self._stdout_thread, self._stderr_thread):
            if th is not None and th is not threading.current_thread():
                th.join(timeout=1.0)
        self._stdout_thread = self._stderr_thread = None
        self._mark_ended()


# ----------------------------------------------------------------------
# B. Fallback: OpenCV FFmpeg capture with a single decoder thread
# ----------------------------------------------------------------------


class LiveStreamVideoSource(_LatestFrameSource):
    """OpenCV RTSP reader: single-threaded H.264 decode, ``BUFFERSIZE = 1``, newest-frame slot."""

    backend = "opencv"
    ENV_KEY = "OPENCV_FFMPEG_CAPTURE_OPTIONS"
    LOW_LATENCY_OPTIONS = "fflags;nobuffer|flags;low_delay|probesize;32768|max_delay;100000"

    def __init__(
        self,
        url: str,
        transport: str = "auto",
        stall_timeout_s: float = 0.5,
        first_frame_timeout_s: float = 5.0,
        nominal_fps: float = 25.0,
        open_timeout_ms: int = 4000,
        capture_factory: Optional[Callable[[str], Any]] = None,
    ) -> None:
        super().__init__(url, transport, stall_timeout_s, first_frame_timeout_s, nominal_fps)
        self.open_timeout_ms = int(open_timeout_ms)
        self._factory = capture_factory
        self._cap: Any = None
        self._thread: Optional[threading.Thread] = None
        self.read_errors = 0

    @classmethod
    def ffmpeg_capture_options(cls, transport: str = "auto") -> str:
        prefix = f"rtsp_transport;{transport}|" if transport in ("udp", "tcp") else ""
        return prefix + cls.LOW_LATENCY_OPTIONS

    def capture_params(self) -> list[int]:
        params = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, self.open_timeout_ms, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 2000]
        n_threads = getattr(cv2, "CAP_PROP_N_THREADS", None)
        if n_threads is not None:
            params += [n_threads, 1]  # one decode thread = no (cores - 1) frame hold-back
        return params

    def _open_capture(self) -> Any:
        if self._factory is not None:
            return self._factory(self.url)
        previous = os.environ.get(self.ENV_KEY)
        os.environ[self.ENV_KEY] = self.ffmpeg_capture_options(self.transport)
        try:
            try:
                return cv2.VideoCapture(self.url, cv2.CAP_FFMPEG, self.capture_params())
            except (TypeError, cv2.error):  # very old OpenCV without the params overload
                return cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
        finally:
            if previous is None:
                os.environ.pop(self.ENV_KEY, None)
            else:
                os.environ[self.ENV_KEY] = previous

    def open(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        cap = self._open_capture()
        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
            raise RuntimeError(f"Could not open RTSP stream: {self.url}")
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self._fps = fps if 1.0 < fps < 240.0 else self._nominal_fps
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if w > 0 and h > 0:
            self._size = (w, h)
        self._cap = cap
        self._stop.clear()
        self._ended.clear()
        self._t0 = clock()
        self._thread = threading.Thread(target=self._reader_loop, name="rtsp-reader", daemon=True)
        self._thread.start()

    def _reader_loop(self) -> None:
        # The reader thread OWNS the capture: release() happens only here (finally), never from
        # another thread while read() is blocked on a dead RTSP stream (that crashes OpenCV).
        cap = self._cap
        first = True
        try:
            while not self._stop.is_set():
                try:
                    ok, frame = cap.read()
                except cv2.error as exc:
                    self.read_errors += 1
                    if self.read_errors <= 3 or self.read_errors % 100 == 0:
                        logger.warning("RTSP read failed (%d): %s", self.read_errors, exc)
                    time.sleep(0.005)
                    continue
                if not ok or frame is None:
                    time.sleep(0.005)
                    continue
                now = clock()
                pts_ms: Optional[float] = None
                try:
                    pts_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC))
                except (cv2.error, TypeError, AttributeError):
                    pts_ms = None
                if first:
                    self._size = (frame.shape[1], frame.shape[0])
                    first = False
                self._publish(frame, now, pts_ms)
        finally:
            self._cap = None
            try:
                cap.release()
            except cv2.error:
                pass
            self._mark_ended()

    def close(self) -> None:
        self._request_stop()
        thread, self._thread = self._thread, None
        if thread is not None:
            thread.join(timeout=2.5)
            if thread.is_alive():
                logger.warning("rtsp-reader still blocked in read(); it releases the stream on exit")
        elif self._cap is not None:
            self._cap.release()  # opened but reader never started: no other owner
            self._cap = None


# ----------------------------------------------------------------------
# Factory
# ----------------------------------------------------------------------


def open_live_stream(
    url: str,
    backend: str = "auto",
    transport: str = "auto",
    *,
    stall_timeout_s: float = 0.5,
    first_frame_timeout_s: float = 5.0,
    nominal_fps: float = 25.0,
    open_timeout_s: float = 8.0,
    ffmpeg_exe: Optional[str] = None,
    capture_factory: Optional[Callable[[str], Any]] = None,
    log: Callable[[str], None] = logger.info,
) -> _LatestFrameSource:
    """Open the live stream with the lowest-latency backend available (``auto``: ffmpeg -> OpenCV)."""
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")
    if transport not in TRANSPORTS:
        raise ValueError(f"transport must be one of {TRANSPORTS}, got {transport!r}")

    if backend in ("auto", "ffmpeg") and capture_factory is None:
        src: _LatestFrameSource = FFmpegPipeVideoSource(
            url, transport, stall_timeout_s, first_frame_timeout_s, nominal_fps,
            open_timeout_s=open_timeout_s, ffmpeg_exe=ffmpeg_exe,
        )
        try:
            src.open()
            return src
        except (RuntimeError, OSError) as exc:
            src.close()
            if backend == "ffmpeg":
                raise RuntimeError(f"ffmpeg pipe backend failed: {exc}") from exc
            log(f"[live] ffmpeg pipe unavailable ({exc}); falling back to single-threaded OpenCV")

    src = LiveStreamVideoSource(
        url, transport, stall_timeout_s, first_frame_timeout_s, nominal_fps,
        open_timeout_ms=int(open_timeout_s * 500), capture_factory=capture_factory,
    )
    src.open()
    return src
