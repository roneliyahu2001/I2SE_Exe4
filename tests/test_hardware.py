"""Unit and integration tests for the Wi-Fi RC car UDP/RTSP hardware adapter."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from src.config import HardwareConfig, SimulatorConfig
from src.hardware.rc_car_adapter import (
    LatestFrameRTSPSource,
    MockCarSimSource,
    MockTransport,
    RCCarAdapter,
    build_packet,
    command_to_packet,
    decode_packet,
    speed_to_throttle_byte,
    stop_packet,
    wheel_to_steering_byte,
    xor_checksum,
)
from src.interfaces import ControlCommand


def test_udp_packet_structure_and_xor_checksum() -> None:
    cfg = HardwareConfig()
    pkt_stop = stop_packet(cfg)
    assert len(pkt_stop) == 16
    assert pkt_stop[:3] == bytes.fromhex("ca47d5")
    assert pkt_stop[8] == 0x66
    assert pkt_stop[9] == 0x80   # centered steering
    assert pkt_stop[10] == 0x80  # zero throttle
    assert pkt_stop[11] == 0x80
    assert pkt_stop[14] == (pkt_stop[9] ^ pkt_stop[10] ^ pkt_stop[11])
    assert pkt_stop[14] == 0x80
    assert pkt_stop[15] == 0x99

    cmd = ControlCommand(wheel=75.0, speed=50.0)
    pkt_drive = command_to_packet(cmd, cfg)
    assert len(pkt_drive) == 16
    assert pkt_drive[9] > 0x80   # right turn
    assert pkt_drive[10] > 0x80  # forward motion
    assert pkt_drive[14] == xor_checksum(pkt_drive, [9, 10, 11])

    wheel, speed, ok = decode_packet(pkt_drive, cfg)
    assert ok is True
    assert abs(wheel - 75.0) <= 1.0
    assert abs(speed - 50.0) <= 2.0

    # Corrupt checksum -> rejected
    corrupted = bytearray(pkt_drive)
    corrupted[14] ^= 0x01
    _, _, ok_bad = decode_packet(bytes(corrupted), cfg)
    assert ok_bad is False


def test_steering_trim_and_inversion() -> None:
    cfg = HardwareConfig(steering_trim=0.0, invert_steering=False)
    assert wheel_to_steering_byte(0.0, cfg) == 64     # 0x40 full left
    assert wheel_to_steering_byte(50.0, cfg) == 128   # 0x80 center
    assert wheel_to_steering_byte(100.0, cfg) == 192  # 0xC0 full right

    cfg_inv = HardwareConfig(steering_trim=0.0, invert_steering=True)
    assert wheel_to_steering_byte(0.0, cfg_inv) == 192
    assert wheel_to_steering_byte(100.0, cfg_inv) == 64

    cfg_trim = HardwareConfig(steering_trim=10.0, invert_steering=False)
    assert wheel_to_steering_byte(50.0, cfg_trim) > 128


def test_strict_forward_only_throttle_clamping() -> None:
    cfg = HardwareConfig(throttle_stop_byte=128, throttle_min_move_byte=134, throttle_max_byte=168)
    for neg_or_zero in (-100.0, -5.0, 0.0):
        assert speed_to_throttle_byte(neg_or_zero, cfg) == 128

    assert speed_to_throttle_byte(1.0, cfg) >= 134
    assert speed_to_throttle_byte(100.0, cfg) == 168
    assert speed_to_throttle_byte(250.0, cfg) == 168

    # Byte-level defence in depth: even if build_packet receives < 0x80, it clamps to >= 0x80
    pkt = build_packet(steering_byte=128, throttle_byte=0x20, cfg=cfg)
    assert pkt[cfg.throttle_byte_offset] == 0x80
    assert pkt[cfg.checksum_byte_offset] == xor_checksum(pkt, cfg.checksum_input_offsets)


def test_watchdog_estop_burst_and_pulse_tests() -> None:
    cfg = HardwareConfig(watchdog_timeout_sec=0.5, pulse_test_duration_sec=0.10)
    transport = MockTransport()
    # Fast burst duration in unit test while keeping exact 10-packet stop burst count
    adapter = RCCarAdapter(cfg, transport=transport, mock=True, burst_count=10, burst_duration_sec=0.02)

    adapter.send(ControlCommand(wheel=80.0, speed=60.0))
    st = adapter.status()
    assert st.last_speed == 60.0
    assert st.watchdog_tripped is False

    # Simulate > 0.5s frame stall in heartbeat tick -> auto-stop + center
    future_t = time.monotonic() + 0.65
    hb_pkt = adapter._heartbeat_tick(now=future_t)
    assert hb_pkt == stop_packet(cfg)
    assert adapter.status().watchdog_tripped is True
    assert adapter.status().last_speed == 0.0

    # Manual pulse tests: left, right, forward
    assert adapter.pulse("left", duration_sec=0.08) is True
    assert transport.snapshot()[-1][1][9] < 0x80
    assert transport.snapshot()[-1][1][10] == 0x80

    assert adapter.pulse("right", duration_sec=0.08) is True
    assert transport.snapshot()[-1][1][9] > 0x80
    assert transport.snapshot()[-1][1][10] == 0x80

    assert adapter.pulse("forward", duration_sec=0.05) is True
    assert transport.snapshot()[-1][1][9] == 0x80
    assert transport.snapshot()[-1][1][10] == cfg.throttle_min_move_byte

    # Pulse expires cleanly back to stop+center
    expired_pkt = adapter._heartbeat_tick(now=time.monotonic() + 0.2)
    assert expired_pkt == stop_packet(cfg)

    # E-STOP latches immediately, emits 10x stop+center burst, and blocks further drive/pulse commands
    before_n = len(transport.snapshot())
    adapter.emergency_stop()
    snaps = transport.snapshot()[before_n:]
    assert len(snaps) == 10
    assert all(p == stop_packet(cfg) for _, p in snaps)
    assert adapter.estop_latched is True

    adapter.send(ControlCommand(wheel=90.0, speed=80.0))
    assert len(transport.snapshot()) == before_n + 10  # ignored while latched
    assert adapter.pulse("forward") is False

    adapter.clear_estop()
    assert adapter.estop_latched is False
    adapter.close()


def test_latest_frame_rtsp_source_drops_stale_frames_and_detects_stall() -> None:
    class FakeCapture:
        def __init__(self) -> None:
            self.seq = 0
            self.stall = False
            self.closed = False

        def isOpened(self) -> bool:
            return True

        def set(self, _prop: int, _val: float) -> bool:
            return True

        def get(self, _prop: int) -> float:
            return 25.0

        def read(self) -> tuple[bool, np.ndarray | None]:
            if self.closed or self.stall:
                time.sleep(0.01)
                return False, None
            self.seq += 1
            img = np.full((60, 80, 3), min(255, self.seq), dtype=np.uint8)
            time.sleep(0.004)
            return True, img

        def release(self) -> None:
            self.closed = True

    fake = FakeCapture()
    src = LatestFrameRTSPSource(
        "rtsp://mock/live",
        stall_timeout_sec=0.12,
        capture_factory=lambda _url: fake,
    )
    src.open()
    try:
        pkt1 = src.read()
        assert pkt1 is not None
        # Pause consumer so producer advances multiple frames; next read() must jump to newest frame
        time.sleep(0.04)
        pkt2 = src.read()
        assert pkt2 is not None
        assert int(pkt2.frame[0, 0, 0]) > int(pkt1.frame[0, 0, 0]) + 1

        # Induce stream stall -> read() returns None within stall_timeout_sec
        fake.stall = True
        # Drain at most one already-buffered frame, then expect None on stall
        _ = src.read()
        stalled = src.read()
        assert stalled is None
    finally:
        src.close()


def test_mock_car_sim_source_closed_loop_bytes() -> None:
    hw_cfg = HardwareConfig()
    transport = MockTransport()
    adapter = RCCarAdapter(hw_cfg, transport=transport, mock=True, burst_duration_sec=0.01)
    source = MockCarSimSource(
        transport=transport,
        hw_config=hw_cfg,
        sim_config=SimulatorConfig(),
        realtime=False,
    )
    source.open()
    try:
        pkt0 = source.read()
        assert pkt0 is not None
        adapter.send(ControlCommand(wheel=55.0, speed=60.0))
        for _ in range(5):
            pkt = source.read()
            assert pkt is not None
        assert source.checksum_errors == 0
        assert source.sim.get_metrics().total_distance_m > 0.0
    finally:
        source.close()
        adapter.close()
