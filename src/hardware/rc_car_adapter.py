"""Physical Wi-Fi RC car adapter implementing the `naomital/my-car-control` protocol.

Protocol summary (see docs/SRS.md, Phase 0 discovery):
- Video : RTSP stream ``rtsp://172.16.11.1/live/ch00_1`` (read with a threaded latest-frame reader
          and ``CAP_PROP_BUFFERSIZE = 1`` so control always acts on the freshest frame).
- Control: 16-byte UDP packets to ``172.16.11.1:23458`` repeated at a 20 Hz heartbeat.
    * ``packet[9]``  steering byte  (0x80 = center, 0x40 = full left, 0xC0 = full right)
    * ``packet[10]`` throttle byte  (0x80 = stop, > 0x80 forward; reverse is never emitted)
    * ``packet[14]`` XOR checksum of ``packet[9] ^ packet[10] ^ packet[11]``

Safety layers:
1. Forward-only clamping: throttle byte is always within ``[throttle_stop_byte, throttle_max_byte]``.
2. Watchdog: if no fresh command arrives for ``watchdog_timeout_sec`` (frame stall, crashed
   pipeline, frozen UI) the heartbeat automatically falls back to stop + center.
3. E-STOP: latched; immediately sends a 10x repeated stop+center burst spread over 0.5 s and
   ignores all drive commands until explicitly cleared.
4. Shutdown: ``close()`` always emits the same stop burst before releasing the socket.

Mock mode replaces the UDP socket with an in-memory transport. ``MockCarSimSource`` closes the loop
by decoding every transmitted packet back into wheel/speed and driving the FPV simulator, so the
complete byte-level path (mapping, trim, inversion, checksum, watchdog, E-STOP) is exercised
without the physical car.
"""

from __future__ import annotations

import socket
import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from src.config import HardwareConfig, SimulatorConfig
from src.interfaces import CarActuator, ControlCommand, FramePacket, FrameSource

STOP_BURST_COUNT = 10
STOP_BURST_DURATION_SEC = 0.5


# ----------------------------------------------------------------------
# Pure protocol helpers (fully unit-testable, no I/O)
# ----------------------------------------------------------------------


def parse_base_packet(hex_str: str) -> bytearray:
    data = bytearray.fromhex(hex_str.replace(" ", ""))
    if len(data) != 16:
        raise ValueError(f"Base packet must be 16 bytes, got {len(data)}")
    return data


def xor_checksum(packet: bytes | bytearray, offsets: list[int]) -> int:
    value = 0
    for off in offsets:
        value ^= packet[off]
    return value & 0xFF


def wheel_to_steering_byte(wheel: float, cfg: HardwareConfig) -> int:
    """Map wheel % (0=left, 50=straight, 100=right) to the steering byte with trim & inversion."""
    w = float(np.clip(float(wheel) + float(cfg.steering_trim), 0.0, 100.0))
    if cfg.invert_steering:
        w = 100.0 - w
    center = float(cfg.steering_center_byte)
    if w >= 50.0:
        byte = center + (w - 50.0) / 50.0 * (float(cfg.steering_max_byte) - center)
    else:
        byte = center - (50.0 - w) / 50.0 * (center - float(cfg.steering_min_byte))
    lo = min(cfg.steering_min_byte, cfg.steering_max_byte)
    hi = max(cfg.steering_min_byte, cfg.steering_max_byte)
    return int(np.clip(round(byte), lo, hi))


def speed_to_throttle_byte(speed: float, cfg: HardwareConfig) -> int:
    """Map forward speed % (0..100) to throttle byte. Strictly forward-only (never < stop byte)."""
    s = float(np.clip(float(speed), 0.0, 100.0))
    stop = int(cfg.throttle_stop_byte)
    t_max = max(stop, int(cfg.throttle_max_byte))
    t_min = int(np.clip(int(cfg.throttle_min_move_byte), stop, t_max))
    if s <= 0.0:
        return stop
    byte = t_min + (s / 100.0) * (t_max - t_min)
    return int(np.clip(round(byte), stop, t_max))


def build_packet(steering_byte: int, throttle_byte: int, cfg: HardwareConfig) -> bytes:
    pkt = parse_base_packet(cfg.base_packet_hex)
    pkt[cfg.steering_byte_offset] = int(steering_byte) & 0xFF
    # Forward-only guard at the byte level as well (defence in depth)
    pkt[cfg.throttle_byte_offset] = max(int(cfg.throttle_stop_byte), int(throttle_byte)) & 0xFF
    pkt[cfg.checksum_byte_offset] = xor_checksum(pkt, list(cfg.checksum_input_offsets))
    return bytes(pkt)


def stop_packet(cfg: HardwareConfig) -> bytes:
    return build_packet(cfg.steering_center_byte, cfg.throttle_stop_byte, cfg)


def command_to_packet(command: ControlCommand, cfg: HardwareConfig) -> bytes:
    c = command.clamped()
    return build_packet(wheel_to_steering_byte(c.wheel, cfg), speed_to_throttle_byte(c.speed, cfg), cfg)


def decode_packet(packet: bytes, cfg: HardwareConfig) -> tuple[float, float, bool]:
    """Decode raw packet -> (wheel %, speed %, checksum_ok) as the physical car would see it."""
    steer = packet[cfg.steering_byte_offset]
    thr = packet[cfg.throttle_byte_offset]
    ok = packet[cfg.checksum_byte_offset] == xor_checksum(packet, list(cfg.checksum_input_offsets))
    center = float(cfg.steering_center_byte)
    if steer >= center:
        wheel = 50.0 + (steer - center) / max(1.0, float(cfg.steering_max_byte) - center) * 50.0
    else:
        wheel = 50.0 - (center - steer) / max(1.0, center - float(cfg.steering_min_byte)) * 50.0
    t_min, t_max = float(cfg.throttle_min_move_byte), float(cfg.throttle_max_byte)
    if thr <= cfg.throttle_stop_byte:
        speed = 0.0
    else:
        speed = (float(thr) - t_min) / max(1.0, t_max - t_min) * 100.0
    return float(np.clip(wheel, 0.0, 100.0)), float(np.clip(speed, 0.0, 100.0)), bool(ok)


# ----------------------------------------------------------------------
# Transports
# ----------------------------------------------------------------------


class UdpTransport:
    """Real UDP socket transport to the car's control port."""

    is_mock = False

    def __init__(self, ip: str, port: int) -> None:
        self.addr = (ip, int(port))
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setblocking(False)

    def send(self, packet: bytes) -> None:
        try:
            self._sock.sendto(packet, self.addr)
        except (BlockingIOError, OSError):
            # Wi-Fi hiccup: drop this packet; the 20 Hz heartbeat retransmits the latest state.
            pass

    def close(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass


class MockTransport:
    """In-memory transport that records every packet (and optionally forwards it to a mock car)."""

    is_mock = True

    def __init__(self, history: int = 4096) -> None:
        self.packets: deque[tuple[float, bytes]] = deque(maxlen=history)
        self.on_packet: Optional[Callable[[bytes], None]] = None
        self._lock = threading.Lock()

    def send(self, packet: bytes) -> None:
        with self._lock:
            self.packets.append((time.monotonic(), bytes(packet)))
        cb = self.on_packet
        if cb is not None:
            cb(bytes(packet))

    def close(self) -> None:
        pass

    def snapshot(self) -> list[tuple[float, bytes]]:
        with self._lock:
            return list(self.packets)


# ----------------------------------------------------------------------
# Car actuator with heartbeat, watchdog, E-STOP and pulse tests
# ----------------------------------------------------------------------


@dataclass
class AdapterStatus:
    mock: bool
    running: bool
    estop_latched: bool
    watchdog_tripped: bool
    packets_sent: int
    last_wheel: float
    last_speed: float
    last_packet_hex: str
    pulse_active: str


class RCCarAdapter(CarActuator):
    """UDP drive actuator with 20 Hz heartbeat, frame-stall watchdog, latched E-STOP & pulse tests."""

    def __init__(
        self,
        config: HardwareConfig | None = None,
        transport: UdpTransport | MockTransport | None = None,
        mock: Optional[bool] = None,
        burst_count: int = STOP_BURST_COUNT,
        burst_duration_sec: float = STOP_BURST_DURATION_SEC,
    ) -> None:
        self.cfg = config or HardwareConfig()
        use_mock = self.cfg.mock_mode if mock is None else bool(mock)
        if transport is None:
            transport = MockTransport() if use_mock else UdpTransport(self.cfg.car_ip, self.cfg.control_port)
        self.transport = transport
        self.burst_count = int(burst_count)
        self.burst_duration_sec = float(burst_duration_sec)

        self._lock = threading.RLock()
        self._packet: bytes = stop_packet(self.cfg)
        self._last_cmd = ControlCommand(wheel=50.0, speed=0.0)
        self._last_cmd_time: float = 0.0
        self._armed = False
        self._estop = False
        self._watchdog_tripped = False
        self._pulse_kind = ""
        self._pulse_until = 0.0
        self._packets_sent = 0

        self._hb_stop = threading.Event()
        self._hb_thread: Optional[threading.Thread] = None

    # -- lifecycle ------------------------------------------------------
    @property
    def is_mock(self) -> bool:
        return bool(getattr(self.transport, "is_mock", False))

    def start(self) -> None:
        if self._hb_thread is not None and self._hb_thread.is_alive():
            return
        self._hb_stop.clear()
        self._hb_thread = threading.Thread(target=self._heartbeat_loop, name="rc-heartbeat", daemon=True)
        self._hb_thread.start()

    def close(self) -> None:
        self._hb_stop.set()
        if self._hb_thread is not None:
            self._hb_thread.join(timeout=1.0)
            self._hb_thread = None
        self._send_stop_burst()
        self.transport.close()

    # -- CarActuator API ---------------------------------------------------
    def send(self, command: ControlCommand) -> None:
        with self._lock:
            now = time.monotonic()
            self._last_cmd_time = now
            self._armed = True
            self._watchdog_tripped = False
            if self._estop:
                return
            if self._pulse_kind and now < self._pulse_until:
                return  # Manual pulse test owns the actuator for its short duration
            c = command.clamped()
            if c.safety_stop:
                c = ControlCommand(wheel=c.wheel, speed=0.0, safety_stop=True, reason=c.reason)
            self._last_cmd = c
            self._packet = command_to_packet(c, self.cfg)
            pkt = self._packet
        self._transmit(pkt)

    def send_manual(self, wheel: float, speed: float, reverse: bool = False) -> None:
        """Send a manual drive command (supports forward, stop, and gentle manual reverse).

        Autonomous ``send()`` remains strictly forward-only per Ex4 rules; this method is only
        invoked by interactive manual driving (Web App / keyboard) and still enforces E-STOP,
        steering limits, XOR checksum, and the 20 Hz heartbeat.
        """
        with self._lock:
            now = time.monotonic()
            self._last_cmd_time = now
            self._armed = True
            self._watchdog_tripped = False
            if self._estop:
                return
            w = float(np.clip(float(wheel), 0.0, 100.0))
            s = float(np.clip(float(speed), 0.0, 100.0))
            steer_byte = wheel_to_steering_byte(w, self.cfg)
            if s <= 0.0:
                thr_byte = int(self.cfg.throttle_stop_byte)
            elif not reverse:
                thr_byte = speed_to_throttle_byte(s, self.cfg)
            else:
                stop = int(self.cfg.throttle_stop_byte)
                max_span = max(10, int(self.cfg.throttle_max_byte) - stop)
                min_span = max(6, int(self.cfg.throttle_min_move_byte) - stop)
                offset = min_span + (s / 100.0) * max(0, max_span - min_span)
                thr_byte = int(np.clip(round(stop - offset), 0x40, stop))

            pkt_arr = parse_base_packet(self.cfg.base_packet_hex)
            pkt_arr[self.cfg.steering_byte_offset] = steer_byte & 0xFF
            pkt_arr[self.cfg.throttle_byte_offset] = thr_byte & 0xFF
            pkt_arr[self.cfg.checksum_byte_offset] = xor_checksum(
                pkt_arr, list(self.cfg.checksum_input_offsets)
            )
            pkt = bytes(pkt_arr)
            self._last_cmd = ControlCommand(
                wheel=w,
                speed=s,
                safety_stop=False,
                reason="manual_rev" if (reverse and s > 0.0) else "manual",
            )
            self._packet = pkt
        self._transmit(pkt)

    def stop(self) -> None:
        with self._lock:
            self._last_cmd = ControlCommand(wheel=50.0, speed=0.0, safety_stop=True, reason="stop")
            self._packet = stop_packet(self.cfg)
            self._armed = False
            pkt = self._packet
        self._transmit(pkt)

    def emergency_stop(self) -> None:
        with self._lock:
            self._estop = True
            self._pulse_kind = ""
            self._last_cmd = ControlCommand(wheel=50.0, speed=0.0, safety_stop=True, reason="E-STOP")
            self._packet = stop_packet(self.cfg)
        self._send_stop_burst()

    def clear_estop(self) -> None:
        with self._lock:
            self._estop = False
            self._armed = False
            self._packet = stop_packet(self.cfg)

    @property
    def estop_latched(self) -> bool:
        return self._estop

    # -- race-day calibration -------------------------------------------
    def update_calibration(self, **kwargs: object) -> None:
        with self._lock:
            for key, value in kwargs.items():
                if value is not None and hasattr(self.cfg, key):
                    current = getattr(self.cfg, key)
                    setattr(self.cfg, key, type(current)(value) if not isinstance(current, bool) else bool(value))
            self._packet = command_to_packet(self._last_cmd, self.cfg) if not self._estop else stop_packet(self.cfg)

    def pulse(self, kind: str, duration_sec: Optional[float] = None) -> bool:
        """Short manual actuation test: 'left', 'right' (steer only) or 'forward' (gentle throttle)."""
        kind = kind.lower()
        if kind not in ("left", "right", "forward"):
            raise ValueError(f"Unknown pulse kind: {kind}")
        with self._lock:
            if self._estop:
                return False
            dur = float(self.cfg.pulse_test_duration_sec if duration_sec is None else duration_sec)
            if kind == "left":
                steer, thr = wheel_to_steering_byte(15.0, self.cfg), self.cfg.throttle_stop_byte
            elif kind == "right":
                steer, thr = wheel_to_steering_byte(85.0, self.cfg), self.cfg.throttle_stop_byte
            else:
                steer, thr = wheel_to_steering_byte(50.0, self.cfg), self.cfg.throttle_min_move_byte
            self._pulse_kind = kind
            self._pulse_until = time.monotonic() + dur
            self._packet = build_packet(steer, thr, self.cfg)
            pkt = self._packet
        self._transmit(pkt)
        return True

    def status(self) -> AdapterStatus:
        with self._lock:
            return AdapterStatus(
                mock=self.is_mock,
                running=self._hb_thread is not None and self._hb_thread.is_alive(),
                estop_latched=self._estop,
                watchdog_tripped=self._watchdog_tripped,
                packets_sent=self._packets_sent,
                last_wheel=self._last_cmd.wheel,
                last_speed=self._last_cmd.speed,
                last_packet_hex=self._packet.hex(" "),
                pulse_active=self._pulse_kind,
            )

    # -- internals --------------------------------------------------------
    def _transmit(self, pkt: bytes) -> None:
        self.transport.send(pkt)
        with self._lock:
            self._packets_sent += 1

    def _send_stop_burst(self) -> None:
        pkt = stop_packet(self.cfg)
        gap = self.burst_duration_sec / max(1, self.burst_count)
        for i in range(self.burst_count):
            self._transmit(pkt)
            if i < self.burst_count - 1 and gap > 0:
                time.sleep(gap)

    def _heartbeat_tick(self, now: Optional[float] = None) -> bytes:
        """One heartbeat step: apply watchdog / pulse expiry, then return the packet to transmit."""
        now = time.monotonic() if now is None else now
        with self._lock:
            if self._pulse_kind and now >= self._pulse_until:
                self._pulse_kind = ""
                self._packet = stop_packet(self.cfg)
            if (
                self._armed
                and not self._pulse_kind
                and (now - self._last_cmd_time) > float(self.cfg.watchdog_timeout_sec)
            ):
                self._watchdog_tripped = True
                self._armed = False
                self._last_cmd = ControlCommand(wheel=50.0, speed=0.0, safety_stop=True, reason="watchdog")
                self._packet = stop_packet(self.cfg)
            if self._estop:
                self._packet = stop_packet(self.cfg)
            return self._packet

    def _heartbeat_loop(self) -> None:
        period = 1.0 / max(1.0, float(self.cfg.heartbeat_hz))
        next_t = time.monotonic()
        while not self._hb_stop.is_set():
            self._transmit(self._heartbeat_tick())
            next_t += period
            delay = next_t - time.monotonic()
            if delay < -period:
                next_t = time.monotonic()
                delay = 0.0
            self._hb_stop.wait(max(0.0, delay))


# ----------------------------------------------------------------------
# Frame sources
# ----------------------------------------------------------------------


class LatestFrameRTSPSource(FrameSource):
    """Threaded RTSP reader that only keeps the newest frame (zero queue lag).

    ``read()`` blocks until a frame newer than the last delivered one arrives. If no new frame
    arrives within ``stall_timeout_sec`` it returns ``None`` so the pipeline exits and the actuator
    stops (frame-stall safety), complementing the actuator's own heartbeat watchdog.
    """

    def __init__(
        self,
        url: str,
        stall_timeout_sec: float = 0.5,
        open_timeout_ms: int = 4000,
        nominal_fps: float = 25.0,
        capture_factory: Optional[Callable[[str], cv2.VideoCapture]] = None,
        transport: str = "udp",
        drain_fast_grab_ms: float = 4.0,
        max_drain: int = 8,
    ) -> None:
        self.url = url
        self.transport = transport if transport in ("udp", "tcp") else "udp"
        self.drain_fast_grab_sec = max(0.0, float(drain_fast_grab_ms)) / 1000.0
        self.max_drain = max(0, int(max_drain))
        # Freshness diagnostics
        self._frame_t = 0.0           # monotonic time the newest frame was decoded
        self._cap_fps_ema = 0.0
        self._last_cap_t = 0.0
        self._drained_total = 0
        self._last_age_ms = 0.0
        self.stall_timeout_sec = float(stall_timeout_sec)
        self.open_timeout_ms = int(open_timeout_ms)
        self._nominal_fps = float(nominal_fps)
        self._factory = capture_factory
        self._cap: Optional[cv2.VideoCapture] = None
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._cond = threading.Condition()
        self._frame: Optional[np.ndarray] = None
        self._seq = 0
        self._delivered_seq = 0
        self._index = 0
        self._t0 = 0.0
        self._size = (640, 360)
        self._fps = nominal_fps

    # FFmpeg demuxer flags that disable input buffering, probing and reordering delay on the car's
    # RTSP stream. Applied only if the user has not set OPENCV_FFMPEG_CAPTURE_OPTIONS themselves.
    LOW_LATENCY_FFMPEG_OPTIONS = (
        "fflags;nobuffer|flags;low_delay|max_delay;0|reorder_queue_size;0"
        "|analyzeduration;0|probesize;32768|avioflags;direct"
    )
    _USER_FFMPEG_OPTIONS = os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS")

    @classmethod
    def ffmpeg_options(cls, transport: str) -> str:
        return f"rtsp_transport;{transport}|{cls.LOW_LATENCY_FFMPEG_OPTIONS}"

    def _open_capture(self, transport: Optional[str] = None) -> cv2.VideoCapture:
        if self._factory is not None:
            return self._factory(self.url)
        if self._USER_FFMPEG_OPTIONS is None:
            # OpenCV reads this at every FFmpeg open, so set it right before opening
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = self.ffmpeg_options(transport or self.transport)
        try:
            params = [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, self.open_timeout_ms,
                cv2.CAP_PROP_READ_TIMEOUT_MSEC, 2000,
            ]
            return cv2.VideoCapture(self.url, cv2.CAP_FFMPEG, params)
        except (TypeError, cv2.error, AttributeError):
            return cv2.VideoCapture(self.url)

    def open(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        cap = self._open_capture()
        if (cap is None or not cap.isOpened()) and self._factory is None and self.transport == "udp":
            # Some networks/firewalls drop RTP over UDP: retry over TCP (slightly more latency)
            if cap is not None:
                cap.release()
            cap = self._open_capture("tcp")
            if cap is not None and cap.isOpened():
                self.transport = "tcp"
        if cap is None or not cap.isOpened():
            raise RuntimeError(f"Could not open RTSP stream: {self.url}")
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self._fps = fps if 1.0 < fps < 120.0 else self._nominal_fps
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if w > 0 and h > 0:
            self._size = (w, h)
        self._cap = cap
        self._stop.clear()
        self._t0 = time.monotonic()
        self._index = 0
        self._thread = threading.Thread(target=self._reader_loop, name="rtsp-reader", daemon=True)
        self._thread.start()

    def _grab_newest(self) -> tuple[bool, Optional[np.ndarray]]:
        """Skip packets FFmpeg already had queued and decode only the newest one.

        A ``grab()`` that returns faster than ``drain_fast_grab_sec`` did not wait for the network,
        i.e. the packet was already buffered (decoder fell behind / Wi-Fi burst). Keep grabbing
        until a grab actually waits for a fresh packet, then ``retrieve()`` just that one, so the
        internal H.264 queue can never build up seconds of lag.
        """
        cap = self._cap
        assert cap is not None
        if not (hasattr(cap, "grab") and hasattr(cap, "retrieve")):
            return cap.read()
        ok = False
        for i in range(self.max_drain + 1):
            t0 = time.perf_counter()
            ok = bool(cap.grab())
            waited = time.perf_counter() - t0
            if not ok:
                break
            if waited >= self.drain_fast_grab_sec:
                break  # this packet arrived just now: it is the newest
            if i < self.max_drain:
                self._drained_total += 1
        if not ok:
            return False, None
        return cap.retrieve()

    def _reader_loop(self) -> None:
        assert self._cap is not None
        while not self._stop.is_set():
            ok, frame = self._grab_newest()
            if not ok or frame is None:
                time.sleep(0.005)
                continue
            now = time.monotonic()
            with self._cond:
                self._frame = frame
                self._frame_t = now
                if self._last_cap_t > 0.0:
                    inst = 1.0 / max(1e-3, now - self._last_cap_t)
                    self._cap_fps_ema = inst if self._cap_fps_ema <= 0 else 0.1 * inst + 0.9 * self._cap_fps_ema
                self._last_cap_t = now
                if self._seq == 0:
                    self._size = (frame.shape[1], frame.shape[0])
                self._seq += 1
                self._cond.notify_all()

    def stats(self) -> dict[str, float | int | str]:
        """Capture freshness diagnostics (for the web status panel / benchmarking)."""
        with self._cond:
            return {
                "transport": self.transport,
                "capture_fps": round(self._cap_fps_ema, 1),
                "frame_age_ms": round(self._last_age_ms, 1),
                "drained_packets": self._drained_total,
            }

    def read(self) -> Optional[FramePacket]:
        # Allow a longer grace period for the very first frame (RTSP handshake / keyframe wait)
        timeout = self.stall_timeout_sec if self._delivered_seq > 0 else max(3.0, self.stall_timeout_sec)
        deadline = time.monotonic() + timeout
        with self._cond:
            while self._seq == self._delivered_seq:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or self._stop.is_set():
                    return None  # frame stall -> pipeline exits -> actuator.stop()
                self._cond.wait(remaining)
            frame = self._frame
            self._delivered_seq = self._seq
            # Decode-to-consumer age of the delivered frame (how stale it is when vision gets it)
            self._last_age_ms = (time.monotonic() - self._frame_t) * 1000.0 if self._frame_t else 0.0
        if frame is None:
            return None
        if (frame.shape[1], frame.shape[0]) != self._size:
            frame = cv2.resize(frame, self._size)
        pkt = FramePacket(
            frame=frame,
            frame_index=self._index,
            timestamp_sec=time.monotonic() - self._t0,
            fps=self._fps,
        )
        self._index += 1
        return pkt

    def close(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def frame_size(self) -> tuple[int, int]:
        return self._size


class MockCarSimSource(FrameSource):
    """Mock physical car: FPV simulator driven ONLY by decoded UDP packets from a MockTransport.

    Paced at real time so the web app / live CLI behave like the real car stream.
    """

    def __init__(
        self,
        transport: MockTransport,
        hw_config: HardwareConfig,
        sim_config: SimulatorConfig | None = None,
        track_path: str | Path = "config/tracks/oval.yaml",
        theme_override: Optional[str] = None,
        realtime: bool = True,
        seed: int = 7,
    ) -> None:
        from src.config import resolve_repo_path
        from src.sim.simulator import FPVSimulator

        self.hw_cfg = hw_config
        self.realtime = realtime
        self.sim = FPVSimulator(
            track=str(resolve_repo_path(track_path)),
            config=sim_config,
            duration_sec=3600.0,
            theme_override=theme_override,
            seed=seed,
        )
        self.transport = transport
        transport.on_packet = self._on_packet
        self._next_t = 0.0
        self.checksum_errors = 0

    def _on_packet(self, packet: bytes) -> None:
        wheel, speed, ok = decode_packet(packet, self.hw_cfg)
        if not ok:
            self.checksum_errors += 1
            return  # Real car firmware ignores corrupted packets
        self.sim.send(ControlCommand(wheel=wheel, speed=speed))

    def open(self) -> None:
        self.sim.open()
        self._next_t = time.monotonic()

    def read(self) -> Optional[FramePacket]:
        if self.realtime:
            delay = self._next_t - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            self._next_t = max(self._next_t + 1.0 / self.sim.fps, time.monotonic() - 0.1)
        return self.sim.read()

    def close(self) -> None:
        self.sim.close()

    @property
    def fps(self) -> float:
        return self.sim.fps

    @property
    def frame_size(self) -> tuple[int, int]:
        return self.sim.frame_size


def build_live_stack(
    hw_cfg: HardwareConfig,
    sim_cfg: SimulatorConfig,
    mock: bool,
    allow_fallback: bool = True,
    mock_track: str = "config/tracks/oval.yaml",
    mock_theme: Optional[str] = None,
    log: Callable[[str], None] = print,
) -> tuple[FrameSource, RCCarAdapter, bool]:
    """Create (source, adapter, is_mock). Falls back to mock hardware if the car is unreachable."""
    if not mock:
        source = LatestFrameRTSPSource(
            hw_cfg.rtsp_url,
            stall_timeout_sec=hw_cfg.watchdog_timeout_sec,
            transport=getattr(hw_cfg, "rtsp_transport", "udp"),
            drain_fast_grab_ms=getattr(hw_cfg, "rtsp_drain_fast_grab_ms", 4.0),
            max_drain=getattr(hw_cfg, "rtsp_max_drain", 8),
        )
        try:
            source.open()
            adapter = RCCarAdapter(hw_cfg, mock=False)
            adapter.start()
            return source, adapter, False
        except (RuntimeError, OSError, cv2.error) as exc:
            source.close()
            if not allow_fallback:
                raise
            log(f"[live] Car not reachable ({exc}). Falling back to MOCK hardware mode.")

    transport = MockTransport()
    adapter = RCCarAdapter(hw_cfg, transport=transport, mock=True)
    source = MockCarSimSource(transport, hw_cfg, sim_cfg, track_path=mock_track, theme_override=mock_theme)
    adapter.start()
    return source, adapter, True
