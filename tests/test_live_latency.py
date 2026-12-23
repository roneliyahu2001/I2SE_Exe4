"""Low-latency live path: RTSP decode backends, latest-frame slot, async post-processing, UDP send."""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pytest

from src.config import AppConfig, HardwareConfig
from src.hardware import live_stream
from src.hardware.live_stream import (
    FFmpegPipeVideoSource,
    LiveStreamVideoSource,
    open_live_stream,
)
from src.hardware.rc_car_adapter import MockTransport, RCCarAdapter, command_to_packet, stop_packet
from src.interfaces import (
    CarActuator,
    ControlCommand,
    Controller,
    FramePacket,
    FrameSource,
    LaneDetection,
    LaneDetector,
)

# ----------------------------------------------------------------------
# 1. Decoder backends: ffmpeg pipe flags + auto fallback to single-threaded OpenCV
# ----------------------------------------------------------------------


def test_ffmpeg_pipe_command_has_every_low_latency_flag() -> None:
    cmd = FFmpegPipeVideoSource.build_command("ffmpeg", "rtsp://172.16.11.1/live/ch00_1", "auto")
    joined = " ".join(cmd)
    for flag in (
        "-fflags nobuffer", "-flags low_delay", "-probesize 32", "-analyzeduration 0",
        "-avioflags direct", "-flush_packets 1", "-f rawvideo", "-pix_fmt bgr24",
        "-fps_mode passthrough", "-enc_time_base demux", "-map 0:v:0", "-an", "-sn",
        "-nostdin", "-nostats", "-loglevel info",
    ):
        assert flag in joined, flag
    assert cmd[-1] == "pipe:1"
    # Input options come before -i
    i = cmd.index("-i")
    assert cmd[i + 1] == "rtsp://172.16.11.1/live/ch00_1"
    assert cmd.index("-fflags") < i and cmd.index("-avioflags") < i
    # auto transport: ffmpeg picks (UDP first, then TCP) -> no -rtsp_transport
    assert "-rtsp_transport" not in cmd
    for t in ("udp", "tcp"):
        c = FFmpegPipeVideoSource.build_command("ffmpeg", "rtsp://cam/x", t)
        assert c[c.index("-rtsp_transport") + 1] == t
        assert c.index("-rtsp_transport") < c.index("-i")


def test_ffmpeg_size_regex_parses_output_stream_line() -> None:
    line = ("  Stream #0:0: Video: rawvideo (BGR[24] / 0x18524742), bgr24(pc, gbr/unknown/unknown, "
            "progressive), 1280x720, q=2-31, 663552 kb/s, 30 fps, 30 tbn")
    m = FFmpegPipeVideoSource.SIZE_RE.search(line)
    assert m is not None and (m.group(1), m.group(2)) == ("1280", "720")


def test_auto_backend_falls_back_to_single_threaded_opencv(monkeypatch) -> None:
    """ffmpeg pipe fails -> OpenCV opened with CAP_PROP_N_THREADS=1, low-delay env, BUFFERSIZE=1."""
    seen: dict = {}

    class FakeCap:
        def __init__(self, url, api=None, params=None) -> None:
            seen["url"], seen["api"], seen["params"] = url, api, list(params or [])
            seen["env"] = os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS")
            self.props: dict[int, float] = {}
            self.n = 0

        def isOpened(self) -> bool:
            return True

        def set(self, prop: int, value: float) -> bool:
            self.props[prop] = value
            return True

        def get(self, prop: int) -> float:
            return {cv2.CAP_PROP_FPS: 30.0, cv2.CAP_PROP_FRAME_WIDTH: 64.0, cv2.CAP_PROP_FRAME_HEIGHT: 48.0}.get(prop, 0.0)

        def read(self):
            time.sleep(0.005)
            self.n += 1
            return True, np.full((48, 64, 3), self.n % 255, np.uint8)

        def release(self) -> None:
            seen["released"] = True

    def broken_ffmpeg() -> str:
        raise RuntimeError("no ffmpeg here")

    monkeypatch.setattr(FFmpegPipeVideoSource, "resolve_ffmpeg_exe", staticmethod(broken_ffmpeg))
    monkeypatch.setattr(live_stream.cv2, "VideoCapture", FakeCap)
    monkeypatch.delenv("OPENCV_FFMPEG_CAPTURE_OPTIONS", raising=False)
    logs: list[str] = []

    src = open_live_stream("rtsp://cam/live", backend="auto", transport="udp", log=logs.append)
    try:
        assert isinstance(src, LiveStreamVideoSource)
        assert any("falling back" in m for m in logs)
        assert seen["api"] == cv2.CAP_FFMPEG
        params = seen["params"]
        if hasattr(cv2, "CAP_PROP_N_THREADS"):
            pairs = dict(zip(params[0::2], params[1::2]))
            assert pairs[cv2.CAP_PROP_N_THREADS] == 1
        assert seen["env"] == "rtsp_transport;udp|fflags;nobuffer|flags;low_delay|probesize;32768|max_delay;100000"
        assert "OPENCV_FFMPEG_CAPTURE_OPTIONS" not in os.environ  # restored after open
        assert src.read() is not None
        assert src.stats()["backend"] == "opencv"
    finally:
        src.close()
    assert seen.get("released") is True

    # backend="ffmpeg" never silently falls back
    with pytest.raises(RuntimeError):
        open_live_stream("rtsp://cam/live", backend="ffmpeg")
    with pytest.raises(ValueError):
        open_live_stream("rtsp://cam/live", backend="gstreamer")


def test_ffmpeg_pipe_reads_real_frames_end_to_end(tmp_path: Path) -> None:
    """Real bundled ffmpeg: stderr size parsing, exact-size readinto frames, newest-frame slot."""
    pytest.importorskip("imageio_ffmpeg")
    path = tmp_path / "clip.mp4"
    w, h, n = 96, 64, 45
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h))
    for i in range(n):
        vw.write(np.full((h, w, 3), (i * 5) % 255, np.uint8))
    vw.release()

    src = FFmpegPipeVideoSource(str(path), first_frame_timeout_s=10.0, open_timeout_s=20.0)
    src.open()
    try:
        assert src.frame_size == (w, h)
        assert abs(src.fps - 30.0) < 0.5
        got = []
        while True:
            pkt = src.read()
            if pkt is None:
                break
            assert pkt.frame.shape == (h, w, 3) and pkt.received > 0.0
            got.append(int(pkt.frame[0, 0, 0]))
            if len(got) == 3:
                time.sleep(0.25)  # consumer stalls: older frames must be skipped, not queued
        st = src.stats()
        assert st["backend"] == "ffmpeg"
        assert st["skipped"] >= 3
        assert len(got) + st["skipped"] >= n - 2
        assert got == sorted(got)  # never goes back in time
    finally:
        src.close()
    assert src._proc is None


# ----------------------------------------------------------------------
# 2. Latest-frame slot: drop older unread frames, freshness stats
# ----------------------------------------------------------------------


def _slot() -> LiveStreamVideoSource:
    src = LiveStreamVideoSource("rtsp://unused", capture_factory=lambda _u: None)
    src._size = (8, 6)
    return src


def test_latest_frame_slot_skips_unread_frames_and_returns_newest() -> None:
    src = _slot()
    for v in (1, 2, 3):
        src._publish(np.full((6, 8, 3), v, np.uint8))
    pkt = src.read_frame(timeout_s=0.1)
    assert pkt is not None and int(pkt.frame[0, 0, 0]) == 3
    assert src.skipped_frames == 2
    assert pkt.received > 0.0 and pkt.frame_age_s >= 0.0
    # nothing new -> waits, then None (no re-delivery of an old frame)
    t0 = time.perf_counter()
    assert src.read_frame(timeout_s=0.05) is None
    assert time.perf_counter() - t0 >= 0.045
    src._publish(np.full((6, 8, 3), 4, np.uint8))
    pkt = src.read_frame(timeout_s=0.1)
    assert int(pkt.frame[0, 0, 0]) == 4 and src.skipped_frames == 2
    st = src.stats()
    assert st["skipped"] == 2 and st["frames"] == 4 and st["frame_age_ms"] >= 0.0


def test_latest_frame_slot_measures_steady_state_fps_and_buffer_lag() -> None:
    src = _slot()
    frame = np.zeros((6, 8, 3), np.uint8)
    t = 1000.0
    # 0.4 s connect burst at 200 fps (server-side buffered frames) must be ignored ...
    for i in range(80):
        src._publish(frame, now=t + i * 0.005)
    # ... then steady 25 fps, pts advancing at 40 ms, arrival lag growing 2 ms/frame (buffering)
    t_live = t + 0.4
    for i in range(40):
        src._publish(frame, now=t_live + i * 0.04 + i * 0.002, pts_ms=1000.0 + i * 40.0)
    st = src.stats()
    assert 22.0 < st["stream_fps"] < 26.0
    assert st["buffer_lag_ms"] == pytest.approx(39 * 2.0, abs=1.0)


# ----------------------------------------------------------------------
# 3. async_post: control thread never waits for rendering / recording / UI
# ----------------------------------------------------------------------


class _BurstSource(FrameSource):
    """Live-like source that delivers frames as fast as they are asked for."""

    def __init__(self, n: int = 40, size: tuple[int, int] = (64, 48)) -> None:
        self.n, self.size, self.i = n, size, 0

    def open(self) -> None: ...

    def read(self) -> Optional[FramePacket]:
        if self.i >= self.n:
            return None
        frame = np.full((self.size[1], self.size[0], 3), self.i * 5 % 255, np.uint8)
        pkt = FramePacket(frame=frame, frame_index=self.i, timestamp_sec=self.i / 30.0, fps=30.0,
                          received=time.perf_counter())
        self.i += 1
        return pkt

    def close(self) -> None: ...

    def stats(self) -> dict:
        return {"backend": "test", "stream_fps": 30.0, "skipped": 0, "buffer_lag_ms": None}

    @property
    def fps(self) -> float:
        return 30.0

    @property
    def frame_size(self) -> tuple[int, int]:
        return self.size


class _FastDetector(LaneDetector):
    def detect(self, frame: np.ndarray) -> LaneDetection:
        return LaneDetection(confidence=0.9, detection_mode="dash")


class _FastController(Controller):
    def __init__(self) -> None:
        self.k = 0

    def compute(self, detection: LaneDetection, dt: float) -> ControlCommand:
        self.k += 1
        return ControlCommand(wheel=40.0 + self.k % 20, speed=30.0)


class _LogActuator(CarActuator):
    def __init__(self, events: list) -> None:
        self.events = events
        self.send_times: list[float] = []

    def send(self, command: ControlCommand) -> None:
        self.send_times.append(time.perf_counter())

    def stop(self) -> None:
        self.events.append("stop")


def test_async_post_keeps_control_unblocked_reuses_overlays_and_keeps_bundle_in_sync(tmp_path, monkeypatch) -> None:
    import src.pipeline as pipeline_mod
    from src.pipeline import AutonomousPipeline

    events: list[str] = []
    lock = threading.Lock()

    def slow_render(frame, **_kw):
        time.sleep(0.03)  # 30 ms overlay rendering: far slower than the control loop
        with lock:
            events.append("render")
        return frame.copy()

    monkeypatch.setattr(pipeline_mod, "render_hud_overlay", slow_render)
    redraws: list[int] = []
    act = _LogActuator(events)
    n = 40
    pipe = AutonomousPipeline(
        source=_BurstSource(n), detector=_FastDetector(), controller=_FastController(), actuator=act,
        config=AppConfig(), mode_label="LIVE:TEST", record=True, output_dir=tmp_path / "bundle",
        on_frame=lambda pkt, ov, det, cmd: redraws.append(pkt.frame_index), async_post=True,
    )
    assert pipe.async_post is True
    summary = pipe.run()

    # Control thread sent all 40 commands without waiting for the 40 x 30 ms = 1.2 s of rendering
    assert len(act.send_times) == n
    assert act.send_times[-1] - act.send_times[0] < 0.4
    # The car was stopped BEFORE the post backlog finished draining
    assert "stop" in events and events.index("stop") < len(events) - 1 and events[-1] == "render"
    # Backlog protection: overlays reused, yet every frame logged (frame-synchronized bundle)
    assert summary.extra["overlays_reused"] > 0
    assert summary.extra["max_post_backlog"] >= 3
    assert events.count("render") + summary.extra["overlays_reused"] == n
    assert summary.recording is not None and summary.recording.frame_count == n
    bundle = tmp_path / "bundle"
    tel = (bundle / "telemetry.csv").read_text().strip().splitlines()
    diag = (bundle / "diagnostics.csv").read_text().strip().splitlines()
    assert len(tel) == n + 1 and len(diag) == n + 1
    header = diag[0].split(",")
    for col in ("vision_ms", "control_ms", "send_ms", "pc_latency_ms", "post_ms", "post_backlog", "overlay_reused"):
        assert col in header
    rows = [dict(zip(header, r.split(","))) for r in diag[1:]]
    assert [int(r["frame"]) for r in rows] == list(range(n))
    assert sum(int(r["overlay_reused"]) for r in rows) == summary.extra["overlays_reused"]
    assert all(float(r["pc_latency_ms"]) < 50.0 for r in rows)
    for name in ("original.mp4", "overlay.mp4"):
        cap = cv2.VideoCapture(str(bundle / name))
        count = 0
        while cap.read()[0]:
            count += 1
        cap.release()
        assert count == n, name
    # UI redraws are throttled (<= 30 Hz) instead of one per frame
    assert 0 < len(redraws) < n
    assert pipe.live_metrics.get("pc_latency_ms") is not None


def test_post_processor_surfaces_worker_errors_on_submit_and_close() -> None:
    from src.pipeline import _PostProcessor

    def boom(packet, det, cmd, hud, stats):
        raise ValueError("render failed")

    post = _PostProcessor(boom, reuse_overlays=True)
    pkt = FramePacket(frame=np.zeros((4, 4, 3), np.uint8), frame_index=0, timestamp_sec=0.0, fps=30.0)
    post.submit(pkt, LaneDetection(), ControlCommand(), {})
    deadline = time.perf_counter() + 2.0
    while not post._error and time.perf_counter() < deadline:
        time.sleep(0.005)
    with pytest.raises(ValueError):
        post.submit(pkt, LaneDetection(), ControlCommand(), {})
    with pytest.raises(ValueError):
        post.close()


# ----------------------------------------------------------------------
# 4. UDP actuator: zero-wait sends, no duplicates, 20 Hz keep-alive, 0.5 s dead-man
# ----------------------------------------------------------------------


def test_udp_sends_immediately_on_change_and_never_spams_duplicates() -> None:
    cfg = HardwareConfig()
    tr = MockTransport()
    ad = RCCarAdapter(cfg, transport=tr, mock=True, burst_duration_sec=0.0)  # heartbeat NOT started
    a, b = ControlCommand(wheel=60.0, speed=40.0), ControlCommand(wheel=40.0, speed=40.0)

    ad.send(a)
    assert [p for _, p in tr.snapshot()] == [command_to_packet(a, cfg)]  # out inside send(): 0 ms wait
    for _ in range(5):
        ad.send(a)  # identical bytes: left to the keep-alive
    assert len(tr.snapshot()) == 1
    ad.send_command(b)
    assert tr.snapshot()[-1][1] == command_to_packet(b, cfg) and len(tr.snapshot()) == 2
    assert ad.immediate_sends == 2
    # sub-byte change (same 16 bytes) does not resend either
    ad.send(ControlCommand(wheel=40.05, speed=40.0))
    assert len(tr.snapshot()) == 2

    # keep-alive decision: not due 10 ms after a send, due after one period
    period = 0.05
    sent_at = ad._sent_at
    sleep = ad._heartbeat_step(period, now=sent_at + 0.01)
    assert len(tr.snapshot()) == 2 and 0.001 <= sleep <= period
    ad._heartbeat_step(period, now=sent_at + period)
    assert len(tr.snapshot()) == 3 and tr.snapshot()[-1][1] == command_to_packet(b, cfg)
    assert ad.heartbeat_sends == 1
    ad.close()


def test_udp_keepalive_20hz_and_deadman_stop_with_real_heartbeat() -> None:
    cfg = HardwareConfig(heartbeat_hz=20.0, watchdog_timeout_sec=0.5)
    tr = MockTransport()
    ad = RCCarAdapter(cfg, transport=tr, mock=True, burst_duration_sec=0.0)
    drive = ControlCommand(wheel=55.0, speed=50.0)
    drive_pkt = command_to_packet(drive, cfg)
    ad.start()
    try:
        ready = time.monotonic() + 1.0  # (on a busy PC the heartbeat thread may start later than the first command)
        while not tr.snapshot() and time.monotonic() < ready:
            time.sleep(0.001)
        # Fresh identical commands every 10 ms for 0.5 s: ~1 immediate + ~10 keep-alives (20 Hz)
        t_end = time.monotonic() + 0.5
        while time.monotonic() < t_end:
            ad.send(drive)
            time.sleep(0.01)
        snap = tr.snapshot()
        assert snap[0][1] == stop_packet(cfg)  # heartbeat starts by holding the car at stop
        snap = snap[next(i for i, (_, p) in enumerate(snap) if p == drive_pkt):]
        assert all(p == drive_pkt for _, p in snap)
        assert 6 <= len(snap) <= 14, len(snap)  # 20 Hz, not 100 Hz
        gaps = np.diff([t for t, _ in snap])
        assert gaps.max() < 0.09

        # Dead-man: commands stop -> stop packet within ~0.5 s (+ one heartbeat period)
        t_last = time.monotonic()
        deadline = t_last + 1.2
        while time.monotonic() < deadline and tr.snapshot()[-1][1] != stop_packet(cfg):
            time.sleep(0.005)
        stop_at = next(t for t, p in tr.snapshot() if p == stop_packet(cfg) and t >= t_last - 0.02)
        assert 0.45 <= stop_at - t_last <= 0.65, stop_at - t_last
        assert ad.status().watchdog_tripped is True
        # Stop keeps being repeated as keep-alive
        n_before = len(tr.snapshot())
        time.sleep(0.2)
        assert len(tr.snapshot()) - n_before >= 2
        assert all(p == stop_packet(cfg) for _, p in tr.snapshot()[n_before:])
    finally:
        ad.close()
