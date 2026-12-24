"""Physical Wi-Fi RC car adapter implementing the `naomital/my-car-control` protocol.

Protocol summary (see docs/SRS.md, Phase 0 discovery):
- Video : RTSP stream ``rtsp://172.16.11.1/live/ch00_1`` decoded by ``src/hardware/live_stream.py``
          (bundled ffmpeg raw pipe, or single-threaded OpenCV) into a newest-frame-only slot.
- Control: 16-byte UDP packets to ``172.16.11.1:23458``: sent immediately whenever the bytes change,
          plus a 20 Hz keep-alive heartbeat while they do not.
    * ``packet[9]``  steering byte  (0x80 = center, 0x40 = full left, 0xC0 = full right)
    * ``packet[10]`` throttle byte  (0x80 = stop, > 0x80 forward; reverse is never emitted)
    * ``packet[14]`` XOR checksum of ``packet[9] ^ packet[10] ^ packet[11]``

Safety layers:
1. Forward-only clamping: throttle byte is always within ``[throttle_stop_byte, throttle_max_byte]``
   (the only autonomous exception is the opt-in, time-limited ``control.reverse_recovery_enabled``).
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

import logging
import socket
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Tuple

import cv2
import numpy as np

from src.config import HardwareConfig, SimulatorConfig
from src.hardware.live_stream import LiveStreamVideoSource, open_live_stream
from src.interfaces import CarActuator, ControlCommand, FramePacket, FrameSource

logger = logging.getLogger(__name__)

PULSE_MAX_SEC = 1.0     # calibration tests: longest run and
PULSE_MAX_BYTE = 0xA0   # fastest throttle (25 % power), whatever the speed sliders say
STOP_BURST_COUNT = 10
STOP_BURST_DURATION_SEC = 0.5
REVERSE_FLOOR_BYTE = 0x6C  # lowest byte the OPTIONAL lost-lane reverse recovery may ever send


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
    """Map wheel % (0=left, 50=straight, 100=right) to the steering byte with trim & inversion.

    ``steering_trim`` moves the straight-ahead position only: 0 % and 100 % stay the full locks (a car
    that pulls to one side needs its whole lock in the hairpins)."""
    w = float(np.clip(float(wheel), 0.0, 100.0))
    middle = float(np.clip(50.0 + float(cfg.steering_trim), 1.0, 99.0))
    w = w / 50.0 * middle if w <= 50.0 else middle + (w - 50.0) / 50.0 * (100.0 - middle)
    if cfg.invert_steering:
        w = 100.0 - w
    center = float(cfg.steering_center_byte)
    if w >= 50.0:
        byte = center + (w - 50.0) / 50.0 * (float(cfg.steering_max_byte) - center)
    else:
        byte = center - (50.0 - w) / 50.0 * (center - float(cfg.steering_min_byte))
    # Servo dead-zone: any real steering request (>= 0.5 %) jumps past the servo's deadband
    dz = float(np.clip(getattr(cfg, "steer_deadzone", 0), 0, 32))
    if dz > 0.0 and abs(w - 50.0) >= 0.5:
        byte += dz if w > 50.0 else -dz
    lo = min(cfg.steering_min_byte, cfg.steering_max_byte)
    hi = max(cfg.steering_min_byte, cfg.steering_max_byte)
    return int(np.clip(round(byte), lo, hi))


SpeedSpan = Optional[Callable[[], Tuple[float, float]]]


def power_to_byte(power_pct: float, cfg: HardwareConfig) -> int:
    """Motor power % -> throttle byte: 0 % = stop (0x80), 100 % = 0xFF. The unit of the web sliders."""
    stop = int(cfg.throttle_stop_byte)
    p = float(np.clip(float(power_pct), 0.0, 100.0))
    return int(round(stop + p / 100.0 * (0xFF - stop)))


def byte_to_power(byte: int, cfg: HardwareConfig) -> float:
    stop = int(cfg.throttle_stop_byte)
    return float(np.clip((int(byte) - stop) / float(0xFF - stop) * 100.0, 0.0, 100.0))


def span_speed(speed: float, span: Optional[Tuple[float, float]]) -> float:
    """Spread a driver's own moving range ``span`` = (slowest, fastest) over 0..100 %, so its slowest
    corner speed gets the window's minimum byte and its fastest straight the maximum byte."""
    s = float(speed)
    if span is None or s <= 0.0:
        return s
    lo, hi = float(span[0]), float(span[1])
    if hi - lo < 1e-6:
        return 100.0
    return max(1e-3, float(np.clip((s - lo) / (hi - lo), 0.0, 1.0)) * 100.0)  # > 0: never a stop


def speed_to_throttle_byte(speed: float, cfg: HardwareConfig, span: Optional[Tuple[float, float]] = None) -> int:
    """Map forward speed % (0..100) to throttle byte. Strictly forward-only (never < stop byte).
    With ``span`` the driver's own (slowest, fastest) speeds are first spread over the whole window."""
    s = float(np.clip(span_speed(float(speed), span), 0.0, 100.0))
    stop = int(cfg.throttle_stop_byte)
    t_max = max(stop, int(cfg.throttle_max_byte))
    t_min = int(np.clip(int(cfg.throttle_min_move_byte), stop, t_max))
    if s <= 0.0:
        return stop
    byte = t_min + (s / 100.0) * (t_max - t_min)
    return int(np.clip(round(byte), stop, t_max))


def steer_boost_byte(wheel: float, speed: float, cfg: HardwareConfig) -> int:
    """Extra throttle bytes against full-lock steering friction: ``steer_throttle_boost`` at full
    lock, proportional to ``|wheel - 50| / 50``; only while driving forward (0 at standstill)."""
    if float(speed) <= 0.0:
        return 0
    boost = float(np.clip(getattr(cfg, "steer_throttle_boost", 0), 0, 0x20))
    return int(round(boost * min(1.0, abs(float(wheel) - 50.0) / 50.0)))


def validate_throttle_range(min_byte: int, max_byte: int, cfg: HardwareConfig) -> tuple[int, int]:
    """Strict forward-only throttle range check: ``0x80 <= min <= max <= 0xFF``."""
    lo, hi = int(min_byte), int(max_byte)
    stop = int(cfg.throttle_stop_byte)
    if not (stop <= lo <= 0xFF) or not (stop <= hi <= 0xFF):
        raise ValueError(f"throttle bytes must be within 0x{stop:02X}..0xFF, got 0x{lo:02X}..0x{hi:02X}")
    if lo > hi:
        raise ValueError(f"throttle min 0x{lo:02X} must not exceed max 0x{hi:02X}")
    return lo, hi


def reverse_to_throttle_byte(speed: float, cfg: HardwareConfig) -> int:
    """Gentle reverse (``speed`` % magnitude) for the opt-in recovery: starts at the mirrored
    break-away offset like manual reverse, never below ``REVERSE_FLOOR_BYTE``."""
    s = float(np.clip(abs(float(speed)), 0.0, 100.0))
    stop = int(cfg.throttle_stop_byte)
    if s <= 0.0:
        return stop
    lo = max(6, int(cfg.throttle_min_move_byte) - stop)
    hi = max(lo, int(cfg.throttle_max_byte) - stop)
    return int(np.clip(round(stop - (lo + s / 100.0 * (hi - lo))), REVERSE_FLOOR_BYTE, stop))


def build_packet(steering_byte: int, throttle_byte: int, cfg: HardwareConfig, allow_reverse: bool = False) -> bytes:
    pkt = parse_base_packet(cfg.base_packet_hex)
    pkt[cfg.steering_byte_offset] = int(steering_byte) & 0xFF
    # Forward-only guard at the byte level as well (defence in depth)
    floor = REVERSE_FLOOR_BYTE if allow_reverse is True else int(cfg.throttle_stop_byte)
    pkt[cfg.throttle_byte_offset] = max(floor, int(throttle_byte)) & 0xFF
    pkt[cfg.checksum_byte_offset] = xor_checksum(pkt, list(cfg.checksum_input_offsets))
    return bytes(pkt)


def stop_packet(cfg: HardwareConfig) -> bytes:
    return build_packet(cfg.steering_center_byte, cfg.throttle_stop_byte, cfg)


def command_to_packet(command: ControlCommand, cfg: HardwareConfig,
                      span: Optional[Tuple[float, float]] = None) -> bytes:
    c = command.clamped()
    if c.allow_reverse and c.speed < 0.0 and not c.safety_stop:
        thr = reverse_to_throttle_byte(c.speed, cfg)
        return build_packet(wheel_to_steering_byte(c.wheel, cfg), thr, cfg, allow_reverse=True)
    thr = speed_to_throttle_byte(c.speed, cfg, span)
    if not c.safety_stop:
        thr = min(0xFF, thr + steer_boost_byte(c.wheel, c.speed, cfg))
    return build_packet(wheel_to_steering_byte(c.wheel, cfg), thr, cfg)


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
        # the steering boost only cancels cornering friction: it is not extra speed
        thr -= steer_boost_byte(wheel, 1.0, cfg)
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
    immediate_sends: int = 0      # packets sent inside send()/send_manual() because the bytes changed
    heartbeat_sends: int = 0      # keep-alive / state-change packets sent by the 20 Hz heartbeat


class RCCarAdapter(CarActuator):
    """UDP drive actuator: zero-wait sends, 20 Hz keep-alive, dead-man watchdog, E-STOP & pulses.

    A single lock guards the packet state AND the socket send, so packets always leave in decision
    order. ``send()`` transmits right away whenever the 16 bytes differ from the last packet sent
    (no waiting up to 50 ms for the next heartbeat tick); identical bytes are not re-sent there:
    the heartbeat repeats the current packet once per period as keep-alive and swaps in the stop
    packet when no command arrived for ``watchdog_timeout_sec`` (dead-man).
    """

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
        # driver's own (slowest, fastest) moving speeds, set while a race runs (see ``span_speed``)
        self.speed_span: SpeedSpan = None
        self._last_cmd_time: float = 0.0
        self._armed = False
        self._estop = False
        self._watchdog_tripped = False
        self._pulse_kind = ""
        self._pulse_until = 0.0
        self._pulse_cmd = (50.0, 0.0)    # what the running test shows: wheel %, motor power %
        self._packets_sent = 0
        self._sent_packet: bytes = b""   # bytes actually on the wire last
        self._sent_at: float = 0.0       # monotonic time of that send
        self.immediate_sends = 0
        self.heartbeat_sends = 0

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
                return  # a calibration test owns the actuator for its short duration
            c = command.clamped()
            if c.safety_stop:
                c = ControlCommand(wheel=c.wheel, speed=0.0, safety_stop=True, reason=c.reason)
            self._last_cmd = c
            self._packet = command_to_packet(c, self.cfg, self._span())
            self._send_if_changed_locked()

    def _span(self) -> Optional[Tuple[float, float]]:
        return self.speed_span() if self.speed_span is not None else None

    def _rebuild_auto_packet_locked(self) -> None:
        """Re-encode the last AUTONOMOUS command after a setting change (manual packets keep theirs)."""
        if self._estop:
            self._packet = stop_packet(self.cfg)
        elif not self._last_cmd.safety_stop and not str(self._last_cmd.reason).startswith("manual"):
            self._packet = command_to_packet(self._last_cmd, self.cfg, self._span())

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
            if self._pulse_kind and now < self._pulse_until:
                if w == 50.0 and s == 0.0:
                    return  # nobody drives: the calibration test runs to its end
                self._pulse_kind = ""  # a driving key always wins
            steer_byte = wheel_to_steering_byte(w, self.cfg)
            # manual ``speed`` is motor power % (the manual slider), independent of the autonomous window
            stop = int(self.cfg.throttle_stop_byte)
            if s <= 0.0:
                thr_byte = stop
            elif not reverse:
                thr_byte = power_to_byte(s, self.cfg)
            else:  # mirrored around the stop byte, never harder than 0x40
                thr_byte = int(np.clip(2 * stop - power_to_byte(s, self.cfg), 0x40, stop))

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
            self._send_if_changed_locked()

    def stop(self) -> None:
        with self._lock:
            self._last_cmd = ControlCommand(wheel=50.0, speed=0.0, safety_stop=True, reason="stop")
            self._packet = stop_packet(self.cfg)
            self._pulse_kind = ""
            self._armed = False
            self._transmit_locked(self._packet)  # safety: always on the wire, even if unchanged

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
    def set_throttle_range(self, min_byte: int, max_byte: int) -> tuple[int, int]:
        """Live (thread-safe) throttle range change; takes effect on the next packet, no restart."""
        lo, hi = validate_throttle_range(min_byte, max_byte, self.cfg)
        with self._lock:
            self.cfg.throttle_min_move_byte, self.cfg.throttle_max_byte = lo, hi
            self._rebuild_auto_packet_locked()
            if self._armed:
                self._send_if_changed_locked()
        return lo, hi

    def update_calibration(self, **kwargs: object) -> None:
        with self._lock:
            for key, value in kwargs.items():
                if value is not None and hasattr(self.cfg, key):
                    current = getattr(self.cfg, key)
                    setattr(self.cfg, key, type(current)(value) if not isinstance(current, bool) else bool(value))
            self._rebuild_auto_packet_locked()

    def pulse(self, kind: str, duration_sec: Optional[float] = None) -> bool:
        """Calibration test, at most 1 s, then stop + centre: 'left' / 'right' = full lock without throttle,
        'forward' = straight ahead at the slowest driving speed."""
        kind = kind.lower()
        if kind not in ("left", "right", "forward"):
            raise ValueError(f"Unknown pulse kind: {kind}")
        with self._lock:
            if self._estop:
                return False
            dur = min(PULSE_MAX_SEC, float(self.cfg.pulse_test_duration_sec if duration_sec is None else duration_sec))
            wheel = {"left": 0.0, "right": 100.0, "forward": 50.0}[kind]
            thr = int(self.cfg.throttle_stop_byte)
            if kind == "forward":
                thr = max(thr, min(PULSE_MAX_BYTE, int(self.cfg.throttle_min_move_byte)))
            steer = wheel_to_steering_byte(wheel, self.cfg)
            self._pulse_cmd = (wheel, byte_to_power(thr, self.cfg))
            self._pulse_kind = kind
            self._pulse_until = time.monotonic() + dur
            self._packet = build_packet(steer, thr, self.cfg)
            self._transmit_locked(self._packet)
        return True

    def pulse_command(self) -> Optional[tuple[float, float]]:
        """(wheel %, motor power %) of the calibration test that is running now, else None."""
        with self._lock:
            return self._pulse_cmd if self._pulse_kind and time.monotonic() < self._pulse_until else None

    def cancel_pulse(self) -> None:
        """End a running calibration test now (stop + centre)."""
        with self._lock:
            if self._pulse_kind:
                self._pulse_kind = ""
                self._packet = stop_packet(self.cfg)
                self._send_if_changed_locked()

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
                immediate_sends=self.immediate_sends,
                heartbeat_sends=self.heartbeat_sends,
            )

    # -- internals --------------------------------------------------------
    def _transmit_locked(self, pkt: bytes) -> None:
        """Put ``pkt`` on the wire. Caller holds ``self._lock`` (keeps packets in decision order)."""
        self.transport.send(pkt)
        self._sent_packet = pkt
        self._sent_at = time.monotonic()
        self._packets_sent += 1

    def _transmit(self, pkt: bytes) -> None:
        with self._lock:
            self._transmit_locked(pkt)

    def _send_if_changed_locked(self) -> None:
        """Zero-wait send: new bytes go out now; unchanged bytes are left to the keep-alive."""
        if self._packet != self._sent_packet:
            self._transmit_locked(self._packet)
            self.immediate_sends += 1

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

    def _heartbeat_step(self, period: float, now: Optional[float] = None) -> float:
        """One heartbeat iteration; returns how long to sleep until the next keep-alive is due."""
        now = time.monotonic() if now is None else now
        with self._lock:
            pkt = self._heartbeat_tick(now)  # dead-man / pulse expiry / E-STOP -> current packet
            if pkt != self._sent_packet or now - self._sent_at >= period * 0.999:
                self._transmit_locked(pkt)
                self.heartbeat_sends += 1
            due = self._sent_at + period
        return min(period, max(0.001, due - time.monotonic()))

    def _heartbeat_loop(self) -> None:
        period = 1.0 / max(1.0, float(self.cfg.heartbeat_hz))
        while not self._hb_stop.is_set():
            self._hb_stop.wait(self._heartbeat_step(period))


# ----------------------------------------------------------------------
# Frame sources
# ----------------------------------------------------------------------


# The live RTSP readers live in src/hardware/live_stream.py (ffmpeg pipe + single-threaded OpenCV).
# ``LatestFrameRTSPSource`` is kept as the historical name of the OpenCV backend.
LatestFrameRTSPSource = LiveStreamVideoSource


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
        middle = float(np.clip(50.0 + self.hw_cfg.steering_trim, 1.0, 99.0))  # this car needs no trim
        wheel = wheel / middle * 50.0 if wheel <= middle else 50.0 + (wheel - middle) / (100.0 - middle) * 50.0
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
        source: Optional[FrameSource] = None
        try:
            source = open_live_stream(
                hw_cfg.rtsp_url,
                backend=getattr(hw_cfg, "rtsp_backend", "auto"),
                transport=getattr(hw_cfg, "rtsp_transport", "auto"),
                stall_timeout_s=hw_cfg.watchdog_timeout_sec,
                log=log,
            )
            adapter = RCCarAdapter(hw_cfg, mock=False)
            adapter.start()
            return source, adapter, False
        except (RuntimeError, OSError, cv2.error) as exc:
            if source is not None:
                source.close()
            if not allow_fallback:
                raise
            log(f"[live] Car not reachable ({exc}). Falling back to MOCK hardware mode.")

    transport = MockTransport()
    adapter = RCCarAdapter(hw_cfg, transport=transport, mock=True)
    source = MockCarSimSource(transport, hw_cfg, sim_cfg, track_path=mock_track, theme_override=mock_theme)
    adapter.start()
    return source, adapter, True
