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
    # --- Perspective 3-line corridor tracker (src/vision/corridor_tracker.py) ---
    detector: str = "bev"                # "bev" (default) | "corridor" (perspective 3-line, experimental)
    theme: str = "auto"               # "auto" (25-frame on-mat vote) | "dark" | "light" | "pink"
    auto_theme_frames: int = 25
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
    mat_end_max_angle: float = 0.4    # car's angle (image half-widths) up to which the mat's end ahead is read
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
    # --- Racing controller (src/control/controller.py RacingController). All steering values are on
    # the signed -100..+100 scale (100 = full lock), errors in image half-widths.
    controller: str = "classic"          # "classic" (BEV PD) | "racing" (corridor signals)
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
    r_turn_hold_exit_s: float = 0.0      # ... for longer than this (0 = one frame ends the turn)
    r_turn_hold_far: float = 0.0         # ... minus this part of the near offset (the car's own angle)
    r_turn_veto_side: float = 0.35       # ignore a cue when the lane lies this far the other way
    r_turn_veto_bend: float = 0.30
    r_lock_look: float = 0.45
    # A mat that ends ahead times the lock: not while its end is farther than this many lane widths, and at
    # once below that for a car already r_lock_outside (near offset, without its angle) outside (0 = off)
    r_lock_edge: float = 0.0
    r_lock_outside: float = 0.3
    r_lock_frames: int = 2
    r_lock_cue: float = 0.15
    r_lock_cue_window_s: float = 0.6
    r_lock_bend: float = 0.30            # lookahead - offset that also counts as seeing the corner
    r_lock_release: float = 0.40
    r_lock_lean: float = 0.0             # ... nor while the lane leans this far into the corner (0 = off)
    r_lock_inside: float = 0.33          # share of an inside offset that counts as turn still to do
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
    # Before a corner: line shifted to its outside (the turning circle is wider than a hairpin)
    r_approach_outside: float = 0.0      # how far, in units of the near offset (0 = off: a car that turns tightly)
    r_approach_clear: float = 0.0        # only while the outer border is seen at least this many half-lanes away
    r_approach_keep: float = 0.0         # between two bends, nearer than "clear": hold the line
    r_approach_limit: float = 100.0      # most wheel (0..100) toward the outside
    r_approach_ramp_s: float = 0.0       # the shift builds up over this time (no kick from the D term)
    r_recenter_s: float = 0.0            # after a corner: back to the middle first, for at most this long
    r_recenter_to: float = 0.15          # ... or until this near the middle
    r_approach_edge: float = 0.0         # also started by the mat's end this many lane widths ahead (0 = off)
    r_approach_far: float = 0.0          # beyond this the lane up to the mat's end is still straight
    r_approach_cue: float = 0.08         # corner cue that starts it (from r_curve_feed_from on the car turns in)
    r_approach_hold_s: float = 0.4
    r_approach_counter_s: float = 0.0    # after a bend against the course's direction: line for the next turn
    r_approach_counter_outside: float = 0.0
    r_loop_outside: float = 0.0          # permanent shift to the outside of the loop's turning direction
    # In a turn the inner border is this many half-lanes away: do not steer against the turn (0 = off)
    r_turn_near_clear: float = 0.0
    r_turn_near_share: float = 1.0       # ... share of a near offset against the turn that still counts
    r_lock_wall: float = 0.0             # no full lock toward a border closer than this (half-lanes; 0 = off)
    r_start_confirm_frames: int = 3
    # Real-car overrides of any r_* value (None = same as above). The physical car steers 2.5 times less
    # than the simulator's: tuned on the emulated one (src/benchmark/real_car_check.py, PINK_COURSE_CAR).
    live_r_max_speed: Optional[float] = None
    live_r_min_speed: Optional[float] = None
    live_r_kp: Optional[float] = 200.0
    live_r_ki: Optional[float] = None
    live_r_kd: Optional[float] = 50.0
    live_r_d_limit: Optional[float] = 60.0
    live_r_near_weight: Optional[float] = 0.35
    live_r_straight_calm: Optional[float] = 0.35
    live_r_curve_gain: Optional[float] = None
    live_r_commit_floor: Optional[float] = 2.5
    live_r_brake_from: Optional[float] = 0.18
    live_r_brake_to: Optional[float] = 0.50
    live_r_turn_hold_s: Optional[float] = 0.5
    live_r_turn_hold_exit: Optional[float] = -0.05
    live_r_turn_hold_exit_s: Optional[float] = 0.07
    live_r_turn_hold_far: Optional[float] = 0.4
    live_r_lock_edge: Optional[float] = 2.2
    live_r_lock_lean: Optional[float] = 0.18
    live_r_lock_min_s: Optional[float] = 0.48
    live_r_peak_memory_s: Optional[float] = 0.5
    live_r_int_bend: Optional[float] = 0.12
    live_r_lost_hold_s: Optional[float] = 1.0
    live_r_approach_outside: Optional[float] = 0.7
    live_r_approach_edge: Optional[float] = 4.6
    live_r_approach_far: Optional[float] = 2.2
    live_r_approach_clear: Optional[float] = 0.3
    live_r_approach_counter_s: Optional[float] = 3.0
    live_r_approach_counter_outside: Optional[float] = 0.8
    live_r_approach_keep: Optional[float] = 0.15
    live_r_approach_limit: Optional[float] = 50.0
    live_r_approach_ramp_s: Optional[float] = 0.3
    live_r_recenter_to: Optional[float] = 0.6
    live_r_recenter_s: Optional[float] = 1.0
    live_r_loop_outside: Optional[float] = 0.0      # straights are driven in the middle of the lane
    live_r_turn_near_clear: Optional[float] = 0.35
    live_r_turn_near_share: Optional[float] = 0.25
    live_r_lock_wall: Optional[float] = 0.15
    live_r_turn_veto_side: Optional[float] = 0.65   # on that outside line the lane is always off to one side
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
    # Safe indoor throttle window (raise live from the web UI once verified on the mat, e.g. 0xA0)
    throttle_min_move_byte: int = 0x94   # 148
    throttle_max_byte: int = 0x98        # 152
    manual_power_pct: float = 16.0       # manual-drive slider: motor power % (0 = stop 0x80, 100 = 0xFF)
    steer_throttle_boost: int = 4        # extra throttle bytes at full lock (0..0x20)
    steer_deadzone: int = 0              # servo deadband compensation (bytes past centre)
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
