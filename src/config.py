"""Typed YAML configuration loader with zero hardcoded absolute paths."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

# Resolve repository root dynamically from this file's location (src/config.py -> repo root)
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "default.yaml"
DEFAULT_ENV_PATH = REPO_ROOT / ".env"
VALID_MODES = ("SIMULATION", "REAL_CAR", "MOCK_HARDWARE")


def normalize_mode(mode: str | None) -> str:
    """Normalize and validate runtime mode ('SIMULATION', 'REAL_CAR', 'MOCK_HARDWARE')."""
    if not mode:
        return "SIMULATION"
    norm = str(mode).strip().upper().replace("-", "_")
    aliases = {
        "SIM": "SIMULATION",
        "SIMULATOR": "SIMULATION",
        "REAL": "REAL_CAR",
        "CAR": "REAL_CAR",
        "LIVE": "REAL_CAR",
        "MOCK": "MOCK_HARDWARE",
    }
    norm = aliases.get(norm, norm)
    if norm not in VALID_MODES:
        raise ValueError(f"Invalid MODE '{mode}'. Expected one of {VALID_MODES}.")
    return norm


def _read_dotenv(env_path: Path) -> dict[str, str]:
    """Parse a simple KEY=VALUE .env file without requiring third-party packages."""
    values: dict[str, str] = {}
    if not env_path.exists():
        return values
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if key:
            values[key] = val
    return values


@dataclass
class VisionConfig:
    proc_width: int = 640
    proc_height: int = 360
    roi_top_frac: float = 0.50
    roi_bottom_frac: float = 0.98
    roi_side_margin_frac: float = 0.0  # Optional symmetric side crop before IPM
    lookahead_speed_gain: float = 0.16  # pure-pursuit lookahead u grows by this * speed/100 (0 = fixed)
    neutral_white_balance: bool = True  # Gray-world cast removal on the cropped BEV road
    opencv_threads: int = 1  # cv2.setNumThreads for the vision hot path (0 = OpenCV default)
    colored_surface: bool = True  # Auto-detect colored mats (pink/red/blue) with black markings
    colored_surface_min_chroma: float = 20.0  # Lab chroma of the road zone that marks a colored mat
    colored_surface_hysteresis: float = 6.0  # Exit colored-mat mode below min_chroma - hysteresis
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
    speed_min_cruise: float = 20.0
    speed_max_straight: float = 84.0
    curvature_slowdown_gain: float = 75.0
    steering_slowdown_gain: float = 1.60
    min_confidence_to_drive: float = 0.22
    low_confidence_crawl_speed: float = 18.0
    lost_lane_stop_frames: int = 10
    # Proactive braking on the far-field bearing (turn seen at the lookahead before steering builds)
    heading_slowdown_gain: float = 22.0
    # Asymmetric speed filter: brake fast, accelerate gradually (speed % per frame @ 30 fps)
    speed_brake_alpha: float = 0.85
    speed_accel_per_step: float = 2.2
    # Turn memory / commitment across blurred, glared or lost frames
    turn_memory_enabled: bool = True
    turn_confirm_frames: int = 4        # consecutive confident same-direction turn frames to latch
    turn_threshold_wheel: float = 9.0   # |wheel - 50| that counts as a turn
    turn_release_wheel: float = 5.0     # |wheel - 50| that counts as a confirmed straight exit
    turn_release_frames: int = 2        # confident straight frames needed to release the latch
    turn_hold_frames: int = 15          # max frames the latch survives without a confident frame
    turn_memory_conf: float = 0.45      # frames below this (or bev_hold/none) are "bad"
    turn_hold_speed: float = 26.0       # speed cap while steering on memory
    turn_reversal_conf: float = 0.75   # confidence needed to reverse a latched turn (else held)
    # Live GUI speed dial: percent [0, 100] applied to every autonomous speed (straights AND
    # corners); forward-only is unchanged (0 stays 0, any motion maps to throttle >= 0x80).
    autonomous_speed_scale: float = 100.0
    # Slow in, fast out (high-speed lap optimisation)
    speed_max_boost: float = 84.0        # top speed ONLY on a verified straight (far field straight + confident)
    boost_min_conf: float = 0.80         # confidence needed to unlock the boost
    boost_max_far_heading: float = 0.10  # |far_heading| (rad) below which the far field counts as straight
    far_slowdown_gain: float = 45.0      # brake on the far-field bend BEFORE the corner reaches the car
    kd_speed_gain: float = 0.8           # kd_eff = kd_lateral * (1 + gain * speed/100): calm at speed
    exit_accel_mult: float = 1.8         # faster throttle-up when the far field is straight (corner exit)


@dataclass
class RecordingConfig:
    output_root: str = "runs"
    codec_preference: list[str] = field(default_factory=lambda: ["avc1", "H264", "mp4v"])
    overlay_centerline_color_bgr: list[int] = field(default_factory=lambda: [0, 255, 255])
    overlay_boundary_color_bgr: list[int] = field(default_factory=lambda: [255, 190, 0])
    overlay_target_color_bgr: list[int] = field(default_factory=lambda: [0, 140, 255])
    centerline_thickness: int = 4
    show_roi_frame: bool = True  # draw the analysed ROI band + IPM trapezoid on the overlay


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
    throttle_max_byte: int = 154
    pulse_test_duration_sec: float = 0.35
    # Live camera decoding (src/hardware/live_stream.py):
    #   backend   "auto" (bundled ffmpeg raw pipe, falls back to OpenCV) | "ffmpeg" | "opencv"
    #   transport "auto" (ffmpeg tries UDP then TCP) | "udp" | "tcp"
    rtsp_backend: str = "auto"
    rtsp_transport: str = "auto"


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
    jpeg_quality: int = 65
    stream_width: int = 640


@dataclass
class AppConfig:
    mode: str = "SIMULATION"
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


def _apply_env_overrides(cfg: AppConfig, env_path: Path | None = None) -> AppConfig:
    """Overlay .env file values and OS environment variables (OS env wins over .env)."""
    dotenv_vals = _read_dotenv(env_path or DEFAULT_ENV_PATH)

    def get_env(name: str) -> str | None:
        return os.environ.get(name, dotenv_vals.get(name))

    if (mode_val := get_env("MODE")) is not None:
        cfg.mode = normalize_mode(mode_val)
    if (car_ip := get_env("CAR_IP")) is not None and car_ip.strip():
        cfg.hardware.car_ip = car_ip.strip()
    if (ctrl_port := get_env("CONTROL_PORT")) is not None and ctrl_port.strip():
        cfg.hardware.control_port = int(ctrl_port.strip())
    if (rtsp_url := get_env("RTSP_URL")) is not None and rtsp_url.strip():
        cfg.hardware.rtsp_url = rtsp_url.strip()
    if (sim_track := get_env("SIM_TRACK")) is not None and sim_track.strip():
        cfg.simulator.default_track = sim_track.strip()
    return cfg


def load_config(path: str | Path | None = None, env_path: Path | None = None) -> AppConfig:
    """Load configuration from YAML, then apply .env and OS environment overrides."""
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not cfg_path.is_absolute():
        cfg_path = REPO_ROOT / cfg_path
    if not cfg_path.exists():
        return _apply_env_overrides(AppConfig(), env_path=env_path)
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    cfg = AppConfig(
        mode=normalize_mode(raw.get("mode", "SIMULATION")),
        vision=_populate_dataclass(VisionConfig, raw.get("vision")),
        control=_populate_dataclass(ControlConfig, raw.get("control")),
        recording=_populate_dataclass(RecordingConfig, raw.get("recording")),
        hardware=_populate_dataclass(HardwareConfig, raw.get("hardware")),
        simulator=_populate_dataclass(SimulatorConfig, raw.get("simulator")),
        web=_populate_dataclass(WebConfig, raw.get("web")),
    )
    return _apply_env_overrides(cfg, env_path=env_path)


def resolve_repo_path(path: str | Path) -> Path:
    """Resolve a path relative to the repository root if not already absolute."""
    p = Path(path)
    return p if p.is_absolute() else (REPO_ROOT / p)
