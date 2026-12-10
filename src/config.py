"""Typed YAML configuration loader with zero hardcoded absolute paths."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

# Resolve repository root dynamically from this file's location (src/config.py -> repo root)
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "default.yaml"


@dataclass
class VisionConfig:
    proc_width: int = 640
    proc_height: int = 360
    roi_top_frac: float = 0.50
    roi_bottom_frac: float = 0.98
    polarity_mode: str = "auto"  # "auto" | "dark_road" | "light_road"
    auto_light_road_v_thresh: int = 135
    road_max_saturation: int = 75
    blur_kernel: int = 5
    dash_contrast_thresh: int = 24
    adaptive_block_size: int = 41
    min_dash_area: int = 18
    max_dash_area: int = 8500
    max_dash_width_frac: float = 0.28
    min_dash_points: int = 3
    num_scan_slices: int = 18
    lookahead_y_frac: float = 0.62
    near_y_frac: float = 0.86
    ema_alpha: float = 0.55
    max_lateral_jump: float = 0.35
    hold_frames_on_loss: int = 6


@dataclass
class ControlConfig:
    wheel_center: float = 50.0
    wheel_min: float = 0.0
    wheel_max: float = 100.0
    kp_lateral: float = 52.0
    kp_heading: float = 52.0
    kd_lateral: float = 10.0
    ki_lateral: float = 0.0
    max_integral: float = 0.25
    max_wheel_delta_per_step: float = 14.0
    wheel_ema_alpha: float = 0.58
    speed_min_cruise: float = 24.0
    speed_max_straight: float = 84.0
    curvature_slowdown_gain: float = 75.0
    steering_slowdown_gain: float = 1.60
    min_confidence_to_drive: float = 0.22
    low_confidence_crawl_speed: float = 18.0
    lost_lane_stop_frames: int = 10


@dataclass
class RecordingConfig:
    output_root: str = "runs"
    codec_preference: list[str] = field(default_factory=lambda: ["avc1", "H264", "mp4v"])
    overlay_centerline_color_bgr: list[int] = field(default_factory=lambda: [0, 255, 255])
    overlay_boundary_color_bgr: list[int] = field(default_factory=lambda: [255, 190, 0])
    overlay_target_color_bgr: list[int] = field(default_factory=lambda: [0, 140, 255])
    centerline_thickness: int = 4


@dataclass
class HardwareConfig:
    car_ip: str = "172.16.11.1"
    control_port: int = 23458
    rtsp_url: str = "rtsp://172.16.11.1/live/ch00_1"
    heartbeat_hz: float = 20.0
    watchdog_timeout_sec: float = 0.5
    mock_mode: bool = True
    base_packet_hex: str = "ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99"
    steering_byte_offset: int = 9
    throttle_byte_offset: int = 10
    checksum_byte_offset: int = 14
    checksum_input_offsets: list[int] = field(default_factory=lambda: [9, 10, 11])
    steering_center_byte: int = 128
    steering_min_byte: int = 64
    steering_max_byte: int = 192
    invert_steering: bool = False
    steering_trim: float = 0.0
    throttle_stop_byte: int = 128
    throttle_min_move_byte: int = 134
    throttle_max_byte: int = 168
    pulse_test_duration_sec: float = 0.35


@dataclass
class SimulatorConfig:
    default_track: str = "config/tracks/oval.yaml"
    fps: float = 30.0
    frame_width: int = 640
    frame_height: int = 360
    wheelbase_m: float = 0.085
    max_steer_rad: float = 0.58
    max_speed_mps: float = 0.95
    actuation_lag_frames: int = 1
    camera_height_m: float = 0.055
    camera_pitch_deg: float = -2.0
    camera_hfov_deg: float = 105.0
    brightness_jitter: float = 6.0
    noise_std: float = 3.0
    camera_pitch_jitter_deg: float = 0.4
    camera_roll_jitter_deg: float = 0.6


@dataclass
class WebConfig:
    host: str = "0.0.0.0"
    port: int = 8000
    stream_fps: int = 25
    jpeg_quality: int = 80


@dataclass
class AppConfig:
    vision: VisionConfig = field(default_factory=VisionConfig)
    control: ControlConfig = field(default_factory=ControlConfig)
    recording: RecordingConfig = field(default_factory=RecordingConfig)
    hardware: HardwareConfig = field(default_factory=HardwareConfig)
    simulator: SimulatorConfig = field(default_factory=SimulatorConfig)
    web: WebConfig = field(default_factory=WebConfig)


def _populate_dataclass(cls: type, data: dict[str, Any] | None) -> Any:
    if not data:
        return cls()
    valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
    filtered = {k: v for k, v in data.items() if k in valid_fields}
    return cls(**filtered)


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load configuration from YAML, falling back to default.yaml."""
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not cfg_path.is_absolute():
        cfg_path = REPO_ROOT / cfg_path
    if not cfg_path.exists():
        return AppConfig()
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return AppConfig(
        vision=_populate_dataclass(VisionConfig, raw.get("vision")),
        control=_populate_dataclass(ControlConfig, raw.get("control")),
        recording=_populate_dataclass(RecordingConfig, raw.get("recording")),
        hardware=_populate_dataclass(HardwareConfig, raw.get("hardware")),
        simulator=_populate_dataclass(SimulatorConfig, raw.get("simulator")),
        web=_populate_dataclass(WebConfig, raw.get("web")),
    )


def resolve_repo_path(path: str | Path) -> Path:
    """Resolve a path relative to the repository root if not already absolute."""
    p = Path(path)
    return p if p.is_absolute() else (REPO_ROOT / p)
