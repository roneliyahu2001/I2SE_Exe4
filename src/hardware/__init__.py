"""Physical Wi-Fi RC car hardware adapter & unified SIMULATION/REAL_CAR backend factory."""

from src.hardware.factory import CarBackend, create_car_backend
from src.hardware.live_stream import FFmpegPipeVideoSource, LiveStreamVideoSource, open_live_stream
from src.hardware.rc_car_adapter import (
    LatestFrameRTSPSource,
    MockCarSimSource,
    MockTransport,
    RCCarAdapter,
    UdpTransport,
    build_packet,
    decode_packet,
    xor_checksum,
)

__all__ = [
    "CarBackend",
    "FFmpegPipeVideoSource",
    "LiveStreamVideoSource",
    "LatestFrameRTSPSource",
    "MockCarSimSource",
    "MockTransport",
    "RCCarAdapter",
    "UdpTransport",
    "build_packet",
    "create_car_backend",
    "decode_packet",
    "open_live_stream",
    "xor_checksum",
]
