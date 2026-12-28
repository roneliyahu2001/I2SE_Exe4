"""Typed YAML configuration loader with zero hardcoded absolute paths."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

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
    # Perspective 3-line corridor tracker (src/vision/corridor_tracker.py)
    theme: str = "auto"               # mat: "auto" (vote, locked once a lane is traced) | "dark" | "light" | "pink"
    auto_theme_frames: int = 25
    opencv_threads: int = 1           # cv2.setNumThreads (1 = lowest latency on small images, 0 = OpenCV default)
    process_width: int = 320
    roi_top: float = 0.55             # top of the analysed road band (fraction of frame height)
    horizon: float = 0.524            # horizon row (fraction); simulator camera = 0.524
    width_slope: float = 5.09         # lane width px = slope * (y - horizon) (sim: 0.28 m / 0.055 m)
    fixed_width: bool = False         # True = never learn half-widths online
    camera_hfov_deg: float = 105.0
    line_kernel: int = 27             # black-hat kernel (px @ process_width); real car = 11
    line_min_contrast: float = 18.0
    line_rel_contrast: float = 0.22
    faint_dash_contrast: float = 0.10  # separate dash-sized blobs (motion blur) count from here (0 = off)
    min_line_area: int = 6
    dash_len_base: float = 2.0        # dash_len(d) = base + quad * d^2 (d = rows below horizon)
    dash_len_quad: float = 0.0126     # sim: dash 0.085 m / (f * h); real car = 0.0055
    light_perpendicular_dash_test: bool = True
    light_sheet_min_fraction: float = 0.45
    pink_sheet_min_fraction: float = 0.10
    dark_sheet_min_fraction: float = 0.25
    pink_max_hue_iqr: float = 14.0
    corridor_max_line_density: float = 0.15
    trace_step: int = 2
    trace_min_rows: int = 4
    trace_memory_frames: int = 8      # last frame's whole line guides the next for this long
    coast_frames: int = 2             # a missed frame right after a steady lane repeats it
    weak_max_frames: int = 45         # frames a single edge may carry an already acquired lane
    weak_bend_frames: int = 150       # ... and the outer border of a bend (nothing else is in view there)
    geometry_rate: float = 0.3        # how fast learned lane half-widths follow a new frame
    # Lane rules for the real mat (long bends with only the outer border in view, faint inner lines, sharp
    # corners). Set by the real-car preset; the simulator's round, always visible bends do better without.
    real_course: bool = False
    hop_guard_frames: int = 6         # a clearly seen lane rules out a sideways jump for this many frames
    learn_max_lean: float = 0.25      # no width learning while the lane ahead leans off a straight by this
    bend_lean: float = 0.45           # ... and by this the dashes show a bend, also without a corner cue
    near_row: float = 0.85            # row of "offset" (fraction of the ROI)
    far_row: float = 0.20             # row whose straight-lane ground distance sets "lookahead"
    faint_contrast: float = 6.0       # black-hat level of a faint sideways line (and 3x sheet noise)
    sweep_sheet_rel: float = 0.65     # a turning line needs sheet this bright above and below it
    # Corner cue: depth ratio q of the inner apex (0 = horizon, 1 = bottom row) -> cue turn_min .. 1
    turn_far_q: float = 0.40
    turn_near_q: float = 0.65
    turn_min: float = 0.20
    wall_q: float = 0.60              # inner-wall guard: cue capped while that border runs on
    wall_cap: float = 0.35
    hairpin_outer_q: float = 0.70     # ... unless the outer border puts the apex this near
    hairpin_tip_q: float = 0.50
    hairpin_look: float = 0.30
    hairpin_hold_frames: int = 20
    hairpin_settle: float = 0.40
    # Real-car camera preset (physical car + real FPV videos). Horizon and width slope were
    # MEASURED on this car's recordings (runs/20261214_*_web_live_car: 0.517 / 4.0 +- 0.15).
    live_roi_top: float = 0.60
    live_horizon: float = 0.517
    live_width_slope: float = 4.0
    live_line_kernel: int = 21
    live_dash_len_base: float = 4.0
    live_dash_len_quad: float = 0.0095   # measured on the pink course (0.007 - 0.011)
    # The real car's turning circle (1.17 lane widths) is wide: it must turn in at the corner's first
    # sight, also while the inner border still runs beside it.
    live_turn_far_q: float = 0.35
    live_turn_near_q: float = 0.60
    live_wall_cap: float = 1.0


@dataclass
class ControlConfig:
    # RacingController (src/control/controller.py). Its steering math is signed, -100..+100 (100 = full lock),
    # errors are image half-widths; only the output is the 0..100 wheel.
    wheel_min: float = 0.0
    wheel_max: float = 100.0
    # Percent [0, 100] applied to every autonomous speed; 0 stays 0, any motion maps to throttle > 0x80
    autonomous_speed_scale: float = 100.0
    r_near_weight: float = 0.5           # e = w * near offset + (1 - w) * lookahead
    r_kp: float = 58.0
    r_ki: float = 29.0
    r_kd: float = 25.0
    r_prog: float = 0.7                  # progressive P: kp * e * (1 + prog * |e|)
    r_int_zone: float = 0.25             # integrate only while |e| <= zone (straights)
    r_int_max: float = 0.5               # error * seconds
    r_int_bleed_s: float = 0.5
    r_d_alpha: float = 0.7
    r_d_limit: float = 30.0              # D contribution cap
    r_curve_gain: float = 100.0
    r_curve_feed_from: float = 0.40      # below: the cue only brakes; above: turn commit
    r_commit_floor: float = 1.6
    r_commit_slew: float = 2000.0        # per second while committed / locked (~50 ms to full lock)
    r_slew: float = 600.0                # per second otherwise
    r_turn_hold_s: float = 0.2           # keep a committed turn through frames that miss it (0 = off)
    r_turn_hold_exit: float = 0.15       # ... while the lookahead still leans this far into it
    r_turn_veto_side: float = 0.35       # ignore a cue when the lane lies this far the other way
    r_turn_veto_bend: float = 0.30
    r_lock_look: float = 0.45
    r_lock_frames: int = 2
    r_lock_cue: float = 0.15
    r_lock_cue_window_s: float = 0.6
    r_lock_bend: float = 0.30            # lookahead - offset that also counts as seeing the corner
    r_lock_release: float = 0.40
    r_lock_inside: float = 0.33          # share of an inside offset that counts as turn still to do
    r_apex_end: float = 0.0              # a path ending this far to a side can be a sharp apex (0 = rule off)
    r_lock_border_s: float = 0.0         # a way out of the corner seen without dashes must last this long (0 = off)
    r_lock_sure: float = 0.0             # a sighting less confident than this does not end a corner lock (0 = off),
    r_lock_sure_s: float = 2.0           # ... up to this full-lock time
    r_commit_wall_look: float = -1.0     # beside the inner border commit only if the lane ahead leans this far in
    r_lock_facing_s: float = 0.0         # keep the lock at most this long while the car faces the outer border
    r_max_speed: float = 100.0
    r_min_speed: float = 25.0
    r_brake_from: float = 0.25
    r_brake_to: float = 0.60
    r_slow_error: float = 1.2
    r_speed_rise_per_s: float = 150.0
    r_min_conf: float = 0.25
    r_lost_speed: float = 1.0
    r_lost_hold_s: float = 0.4
    r_peak_memory_s: float = 0.0         # a turn's extreme wheel is held if the lane is lost this soon after it
    r_lock_min_s: float = 0.0            # full-lock time before a new corner's lock may let go
    r_int_bend: float = 0.0              # lane beside the car but straight within this: integrate too
    r_straight_calm: float = 0.0         # share of kp taken away at top speed on a straight
    r_start_confirm_frames: int = 3
    # Real-car overrides of any r_* value (None = same as above). The physical car turns twice as wide as the
    # simulator's and answers 0.25 s late: brake early, full lock in the corner, no swing to the outside before
    # it. Checked on its recordings and on src/benchmark/real_car_check.py --real-course.
    live_r_max_speed: Optional[float] = None
    live_r_min_speed: Optional[float] = None
    live_r_kp: Optional[float] = 58.0             # with 40/216 steering bytes: higher weaves on straights (0.25 s delay)
    live_r_prog: Optional[float] = 0.9            # far off the middle still full lock with that gain
    live_r_ki: Optional[float] = None
    live_r_straight_calm: Optional[float] = 0.2
    live_r_curve_gain: Optional[float] = None
    live_r_brake_from: Optional[float] = 0.10     # early: the wheels answer 0.25 s late
    live_r_brake_to: Optional[float] = 0.35
    live_r_lock_min_s: Optional[float] = 0.48
    live_r_peak_memory_s: Optional[float] = 0.5
    live_r_int_bend: Optional[float] = 0.12
    live_r_lock_border_s: Optional[float] = 0.24
    live_r_lock_facing_s: Optional[float] = 1.0
    live_r_lock_sure: Optional[float] = 0.8
    live_r_commit_wall_look: Optional[float] = 0.15
    live_r_apex_end: Optional[float] = 0.85
    # OPTIONAL lost-lane reverse recovery. Keep OFF for official forward-only grading: with False the
    # autonomous throttle byte is never below 0x80.
    reverse_recovery_enabled: bool = False
    reverse_recovery_speed: float = 25.0   # %, mapped like manual reverse, never below byte 0x6C
    reverse_recovery_max_s: float = 0.7    # hard cap (larger values are ignored)
    reverse_recovery_pause_s: float = 0.12
    reverse_recovery_steer: float = 40.0   # counter-steer away from the last turn (signed scale)


@dataclass
class RecordingConfig:
    output_root: str = "runs"
    codec_preference: list[str] = field(default_factory=lambda: ["avc1", "H264", "mp4v"])
    overlay_centerline_color_bgr: list[int] = field(default_factory=lambda: [0, 255, 255])
    overlay_boundary_color_bgr: list[int] = field(default_factory=lambda: [255, 190, 0])
    overlay_target_color_bgr: list[int] = field(default_factory=lambda: [0, 140, 255])
    centerline_thickness: int = 4
    show_roi_frame: bool = True  # mark the road band the detector reads on the overlay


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
    # Safe indoor throttle window (raise live from the web UI once verified on the mat, e.g. 0xA0)
    throttle_min_move_byte: int = 0x94   # 148
    throttle_max_byte: int = 0x98        # 152
    manual_power_pct: float = 16.0       # manual-drive slider: motor power % (0 = stop 0x80, 100 = 0xFF)
    steer_throttle_boost: int = 4        # extra throttle bytes at full lock (0..0x20)
    steer_deadzone: int = 0              # servo deadband compensation (bytes past centre)
    pulse_test_duration_sec: float = 1.0  # calibration buttons (at most 1 s); shorter is lost in the car's own delay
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
    camera_forward_m: float = 0.0      # camera ahead of the rear axle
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
