"""Unified CLI entry point for Ex4: The Amazing Race Autonomous RC Car Framework."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.config import AppConfig, load_config, resolve_repo_path
from src.control.controller import build_controller
from src.pipeline import AutonomousPipeline, PipelineSummary
from src.realtime import full_speed
from src.sim.simulator import FPVSimulator, SimMetrics
from src.video_source import NoOpActuator, VideoFileSource
from src.vision.corridor_tracker import build_lane_detector

MATS = ["auto", "dark", "light", "pink"]  # vision.theme


def run_video_file(
    video_path: Path,
    cfg: AppConfig,
    max_frames: int | None = None,
    output_dir: Path | None = None,
    record: bool = True,
) -> PipelineSummary:
    source = VideoFileSource(video_path, max_frames=max_frames)
    detector = build_lane_detector(cfg.vision, live=True)  # real FPV footage: real-car camera preset
    controller = build_controller(cfg.control, live=True)
    actuator = NoOpActuator()

    pipeline = AutonomousPipeline(
        source=source,
        detector=detector,
        controller=controller,
        actuator=actuator,
        config=cfg,
        mode_label="VIDEO",
        record=record,
        run_name=f"video_{video_path.stem}",
        output_dir=output_dir,
    )
    return pipeline.run()


def run_simulation(
    track_path: Path,
    cfg: AppConfig,
    duration_sec: float = 60.0,
    theme_override: str | None = None,
    seed: int = 1234,
    output_dir: Path | None = None,
    record: bool = True,
) -> tuple[PipelineSummary, SimMetrics]:
    """Run strict vision-only closed-loop autonomous race in FPVSimulator."""
    sim = FPVSimulator(
        track=str(track_path),
        config=cfg.simulator,
        duration_sec=duration_sec,
        theme_override=theme_override,
        seed=seed,
    )
    detector = build_lane_detector(cfg.vision)
    controller = build_controller(cfg.control)

    pipeline = AutonomousPipeline(
        source=sim,
        detector=detector,
        controller=controller,
        actuator=sim,
        config=cfg,
        mode_label=f"SIM:{sim.track.name.upper()}",
        record=record,
        run_name=f"sim_{sim.track.name}_{sim.track.theme}",
        output_dir=output_dir,
    )
    summary = pipeline.run()
    sim_metrics = sim.get_metrics()
    summary.laps_completed = sim_metrics.laps_completed
    summary.lane_violations = sim_metrics.lane_violations
    summary.extra["lane_stay_pct"] = sim_metrics.lane_stay_pct
    summary.extra["cte_rmse_m"] = sim_metrics.cte_rmse_m
    summary.extra["max_abs_cte_m"] = sim_metrics.max_abs_cte_m
    summary.extra["total_distance_m"] = sim_metrics.total_distance_m
    return summary, sim_metrics


def run_live_car(
    cfg: AppConfig,
    mock: bool | None = None,
    allow_fallback: bool = True,
    duration_sec: float = 60.0,
    mock_track: str = "config/tracks/oval.yaml",
    mock_theme: str | None = None,
    output_dir: Path | None = None,
    record: bool = True,
) -> PipelineSummary:
    """Run live Wi-Fi RC car autonomy (or byte-accurate mock hardware loop)."""
    from src.hardware.rc_car_adapter import build_live_stack

    use_mock = cfg.hardware.mock_mode if mock is None else bool(mock)
    source, adapter, is_mock = build_live_stack(
        hw_cfg=cfg.hardware,
        sim_cfg=cfg.simulator,
        mock=use_mock,
        allow_fallback=allow_fallback,
        mock_track=mock_track,
        mock_theme=mock_theme,
    )
    detector = build_lane_detector(cfg.vision, live=not is_mock)
    controller = build_controller(cfg.control, live=not is_mock)
    mode_label = "LIVE:MOCK" if is_mock else "LIVE:CAR"
    run_name = "live_mock" if is_mock else "live_car"

    pipeline = AutonomousPipeline(
        source=source,
        detector=detector,
        controller=controller,
        actuator=adapter,
        config=cfg,
        mode_label=mode_label,
        record=record,
        run_name=run_name,
        output_dir=output_dir,
    )
    try:
        return pipeline.run(max_duration_sec=duration_sec)
    except KeyboardInterrupt:
        print("\n[live] Ctrl-C received — triggering E-STOP burst...")
        adapter.emergency_stop()
        raise
    finally:
        adapter.close()


def run_unified(
    cfg: AppConfig,
    mode: str | None = None,
    track_path: Path | None = None,
    theme_override: str | None = None,
    duration_sec: float = 60.0,
    seed: int = 1234,
    allow_fallback: bool = False,
    output_dir: Path | None = None,
    record: bool = True,
) -> tuple[PipelineSummary, SimMetrics | None]:
    """Run the unified autonomous pipeline in MODE=SIMULATION, REAL_CAR, or MOCK_HARDWARE."""
    from src.hardware.factory import create_car_backend

    backend = create_car_backend(
        cfg=cfg,
        mode=mode,
        track_path=track_path,
        theme_override=theme_override,
        duration_sec=duration_sec,
        seed=seed,
        allow_fallback=allow_fallback,
    )
    real = backend.mode_label == "LIVE:CAR"
    detector = build_lane_detector(cfg.vision, live=real)
    controller = build_controller(cfg.control, live=real)
    pipeline = AutonomousPipeline(
        source=backend.source,
        detector=detector,
        controller=controller,
        actuator=backend.actuator,
        config=cfg,
        mode_label=backend.mode_label,
        record=record,
        run_name=backend.run_name,
        output_dir=output_dir,
    )
    try:
        summary = pipeline.run(max_duration_sec=duration_sec)
        sim_metrics: SimMetrics | None = None
        if backend.simulator is not None:
            sim_metrics = backend.simulator.get_metrics()
            summary.laps_completed = sim_metrics.laps_completed
            summary.lane_violations = sim_metrics.lane_violations
            summary.extra["lane_stay_pct"] = sim_metrics.lane_stay_pct
            summary.extra["cte_rmse_m"] = sim_metrics.cte_rmse_m
            summary.extra["max_abs_cte_m"] = sim_metrics.max_abs_cte_m
            summary.extra["total_distance_m"] = sim_metrics.total_distance_m
        return summary, sim_metrics
    except KeyboardInterrupt:
        print(f"\n[{backend.mode.lower()}] Ctrl-C received — triggering E-STOP...")
        backend.emergency_stop()
        raise
    finally:
        backend.close()


def _print_summary(title: str, s: PipelineSummary, sim_m: SimMetrics | None = None) -> None:
    print(f"\n=== {title} ===")
    print(f"  Frames processed : {s.frames_processed} (source {s.source_fps:.2f} FPS)")
    print(
        f"  Core Vision+Ctrl : {s.processing_fps:.1f} FPS "
        f"(vision mean={s.mean_vision_ms:.2f} ms, P95={s.p95_vision_ms:.2f} ms)"
    )
    print(f"  End-to-End (w/IO): {s.end_to_end_fps:.1f} FPS")
    print(f"  Mat              : {s.detected_theme}")
    print(f"  Detection Conf   : mean={s.mean_confidence:.2f}, valid_rate={s.valid_detection_rate * 100:.1f}%")
    print(
        f"  Steering (Wheel) : mean={s.mean_wheel:.1f}%, std={s.std_wheel:.1f}%, "
        f"smoothness(mean|dW|)={s.mean_abs_wheel_delta:.2f}%"
    )
    print(f"  Forward Speed    : mean={s.mean_speed:.1f}%")
    if sim_m is not None:
        print(
            f"  Sim Race Result  : laps={sim_m.laps_completed}, violations={sim_m.lane_violations}, "
            f"lane_stay={sim_m.lane_stay_pct:.2f}%, dist={sim_m.total_distance_m:.2f}m "
            f"(track={sim_m.track_length_m:.2f}m)"
        )
        print(
            f"  Sim CTE Metrics  : RMSE={sim_m.cte_rmse_m * 100:.2f} cm, "
            f"max|CTE|={sim_m.max_abs_cte_m * 100:.2f} cm / half-width={sim_m.lane_half_width_m * 100:.1f} cm"
        )
    if s.recording is not None:
        print(f"  Bundle saved to  : {s.recording.bundle_dir}")
        print(f"    codec={s.recording.codec_used}, frames={s.recording.frame_count}, fps={s.recording.fps:.2f}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="race-rc",
        description="Ex4: The Amazing Race — Real-Time Autonomous RC Car CLI",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file (default: config/default.yaml)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # unified run subcommand (MODE=SIMULATION | REAL_CAR | MOCK_HARDWARE)
    p_run = sub.add_parser(
        "run",
        help="Run unified autonomous pipeline driven by MODE (SIMULATION | REAL_CAR | MOCK_HARDWARE)",
    )
    p_run.add_argument(
        "--mode",
        type=str,
        default=None,
        help="Override MODE env/config: SIMULATION, REAL_CAR, or MOCK_HARDWARE",
    )
    p_run.add_argument("--track", type=str, default=None, help="Track YAML for SIMULATION/MOCK_HARDWARE")
    p_run.add_argument("--theme", choices=["dark_mat", "white_board", "pink_mat"], default=None)
    p_run.add_argument("--mat", choices=MATS, default=None, help="Mat the detector expects (default: auto)")
    p_run.add_argument("--duration", type=float, default=60.0, help="Race duration in seconds (default: 60)")
    p_run.add_argument("--seed", type=int, default=1234, help="Simulator random seed")
    p_run.add_argument(
        "--allow-fallback",
        action="store_true",
        help="In REAL_CAR mode, fall back to MOCK_HARDWARE if the car is unreachable",
    )
    p_run.add_argument("--output-dir", type=str, default=None, help="Optional explicit output directory")
    p_run.add_argument("--no-record", action="store_true", help="Skip writing MP4/CSV outputs")

    # manual starter subcommand (naomital/my-car-control keyboard controller)
    sub.add_parser(
        "manual",
        help="Launch official starter manual keyboard controller (car_control/beginner_car_control.py)",
    )

    # video subcommand (Phase 2)
    p_vid = sub.add_parser("video", help="Run vision + control + yellow overlay on FPV video(s)")
    p_vid.add_argument("--input", type=str, default=None, help="Path to a single input MP4 video")
    p_vid.add_argument("--batch", action="store_true", help="Process all MP4 files under data/raw_videos/")
    p_vid.add_argument("--mat", choices=MATS, default=None, help="Mat the detector expects (default: auto)")
    p_vid.add_argument("--max-frames", type=int, default=None, help="Optional limit on frames to process")
    p_vid.add_argument("--output-dir", type=str, default=None, help="Optional explicit output directory")
    p_vid.add_argument("--no-record", action="store_true", help="Skip writing MP4/CSV outputs")

    # sim subcommand (Phase 3)
    p_sim = sub.add_parser("sim", help="Run closed-loop autonomous FPV racing simulation")
    p_sim.add_argument(
        "--track",
        type=str,
        default=None,
        help="Path to track YAML config (default: config/tracks/oval.yaml)",
    )
    p_sim.add_argument("--all-tracks", action="store_true", help="Run all tracks in config/tracks/")
    p_sim.add_argument("--theme", choices=["dark_mat", "white_board", "pink_mat"], default=None)
    p_sim.add_argument("--duration", type=float, default=60.0, help="Race duration in seconds (default: 60)")
    p_sim.add_argument("--seed", type=int, default=1234, help="Random seed for camera/lighting realism")
    p_sim.add_argument("--output-dir", type=str, default=None, help="Optional explicit output directory")
    p_sim.add_argument("--no-record", action="store_true", help="Skip writing MP4/CSV outputs")

    # live subcommand (Phase 4)
    p_live = sub.add_parser("live", help="Run real-time autonomy on physical Wi-Fi RC car (or mock hardware)")
    m_grp = p_live.add_mutually_exclusive_group()
    m_grp.add_argument("--mock", action="store_true", help="Force mock hardware mode (no physical car required)")
    m_grp.add_argument("--real", action="store_true", help="Connect to physical car RTSP + UDP (172.16.11.1)")
    p_live.add_argument("--no-fallback", action="store_true", help="Do not fall back to mock if car is unreachable")
    p_live.add_argument("--duration", type=float, default=60.0, help="Race duration in seconds (default: 60)")
    p_live.add_argument("--mat", choices=MATS, default=None, help="Mat the detector expects (default: auto)")
    p_live.add_argument("--track", type=str, default="config/tracks/oval.yaml", help="Track for mock hardware mode")
    p_live.add_argument("--theme", choices=["dark_mat", "white_board", "pink_mat"], default=None)
    p_live.add_argument("--output-dir", type=str, default=None, help="Optional explicit output directory")
    p_live.add_argument("--no-record", action="store_true", help="Skip writing MP4/CSV outputs")

    # web subcommand (Phase 4)
    p_web = sub.add_parser("web", help="Launch KISS smartphone web app with LAN URL + ASCII QR code")
    p_web.add_argument("--host", type=str, default=None, help="Bind host (default from config: 0.0.0.0)")
    p_web.add_argument("--port", type=int, default=None, help="Bind port (default from config: 8000)")
    p_web.add_argument("--hotspot", action="store_true",
                       help="Open the laptop's own Wi-Fi for the phone (the car's Wi-Fi accepts one device only; Windows)")

    # tune subcommand (Phase 5)
    p_tune = sub.add_parser("tune", help="Run bounded closed-loop controller auto-tuner in simulation")
    p_tune.add_argument("--max-candidates", type=int, default=12, help="Bounded candidate budget (default: 12)")
    p_tune.add_argument("--short-sec", type=float, default=20.0, help="Stage 1 screening rollout duration (s)")
    p_tune.add_argument("--full-sec", type=float, default=60.0, help="Stage 2 validation full race duration (s)")
    p_tune.add_argument("--seed", type=int, default=42, help="Deterministic simulator seed")
    p_tune.add_argument("--workers", type=int, default=None, help="Parallel worker processes")
    p_tune.add_argument("--apply", action="store_true", help="Write improved gains to YAML config if validated")
    p_tune.add_argument("--output-dir", type=str, default=None, help="Optional output directory for tuning JSON")

    # benchmark subcommand (Phase 5)
    p_bench = sub.add_parser("benchmark", help="Benchmark the real videos and every simulator track, update docs/")
    p_bench.add_argument("--duration", type=float, default=60.0, help="Sim race duration in seconds (default: 60)")
    p_bench.add_argument("--seed", type=int, default=42, help="Deterministic simulator seed")
    p_bench.add_argument("--workers", type=int, default=None, help="Parallel worker processes")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    full_speed()
    cfg = load_config(args.config)

    if args.command == "run":
        if args.mat:
            cfg.vision.theme = args.mat
        tp = resolve_repo_path(args.track) if args.track else None
        out_dir = Path(args.output_dir) if args.output_dir else None
        summary, sim_m = run_unified(
            cfg=cfg,
            mode=args.mode,
            track_path=tp,
            theme_override=args.theme,
            duration_sec=args.duration,
            seed=args.seed,
            allow_fallback=args.allow_fallback,
            output_dir=out_dir,
            record=not args.no_record,
        )
        _print_summary(summary.mode, summary, sim_m)
        if sim_m is not None:
            return 0 if (sim_m.laps_completed >= 1 and sim_m.lane_violations == 0) else 1
        return 0

    if args.command == "manual":
        from car_control.beginner_car_control import main as manual_main

        manual_main()
        return 0

    if args.command == "video":
        if args.mat:
            cfg.vision.theme = args.mat

        if args.batch:
            raw_dir = resolve_repo_path("data/raw_videos")
            videos = sorted(raw_dir.rglob("*.mp4"))
            if not videos:
                print(f"No MP4 videos found under {raw_dir}")
                return 1
            for vp in videos:
                summary = run_video_file(
                    vp,
                    cfg,
                    max_frames=args.max_frames,
                    record=not args.no_record,
                )
                _print_summary(vp.name, summary)
            return 0

        if not args.input:
            parser.error("Provide --input <video.mp4> or --batch")

        vp = resolve_repo_path(args.input)
        out_dir = Path(args.output_dir) if args.output_dir else None
        summary = run_video_file(
            vp,
            cfg,
            max_frames=args.max_frames,
            output_dir=out_dir,
            record=not args.no_record,
        )
        _print_summary(vp.name, summary)
        return 0

    if args.command == "sim":
        if args.all_tracks:
            tracks_dir = resolve_repo_path("config/tracks")
            tracks = sorted(tracks_dir.glob("*.yaml"))
            if not tracks:
                print(f"No track configs found under {tracks_dir}")
                return 1
            failed = False
            for tp in tracks:
                summary, sim_m = run_simulation(
                    tp,
                    cfg,
                    duration_sec=args.duration,
                    theme_override=args.theme,
                    seed=args.seed,
                    record=not args.no_record,
                )
                _print_summary(f"SIM {sim_m.track_name} ({sim_m.theme})", summary, sim_m)
                if sim_m.laps_completed < 1 or sim_m.lane_violations > 0:
                    failed = True
            return 1 if failed else 0

        tp = resolve_repo_path(args.track or cfg.simulator.default_track)
        out_dir = Path(args.output_dir) if args.output_dir else None
        summary, sim_m = run_simulation(
            tp,
            cfg,
            duration_sec=args.duration,
            theme_override=args.theme,
            seed=args.seed,
            output_dir=out_dir,
            record=not args.no_record,
        )
        _print_summary(f"SIM {sim_m.track_name} ({sim_m.theme})", summary, sim_m)
        return 0 if (sim_m.laps_completed >= 1 and sim_m.lane_violations == 0) else 1

    if args.command == "live":
        if args.mat:
            cfg.vision.theme = args.mat
        mock_flag: bool | None = True if args.mock else (False if args.real else None)
        out_dir = Path(args.output_dir) if args.output_dir else None
        summary = run_live_car(
            cfg=cfg,
            mock=mock_flag,
            allow_fallback=not args.no_fallback,
            duration_sec=args.duration,
            mock_track=args.track,
            mock_theme=args.theme,
            output_dir=out_dir,
            record=not args.no_record,
        )
        _print_summary(summary.mode, summary)
        return 0

    if args.command == "web":
        from web.server import run_server

        run_server(cfg=cfg, host=args.host, port=args.port, hotspot=args.hotspot)
        return 0

    if args.command == "tune":
        from src.benchmark.tuner import run_tuning

        out_dir = Path(args.output_dir) if args.output_dir else None
        run_tuning(
            config_path=args.config,
            max_candidates=args.max_candidates,
            short_sec=args.short_sec,
            full_sec=args.full_sec,
            seed=args.seed,
            workers=args.workers,
            apply=args.apply,
            out_dir=out_dir,
        )
        return 0

    if args.command == "benchmark":
        from src.benchmark.evaluator import run_benchmark

        summary = run_benchmark(
            config_path=args.config,
            duration_sec=args.duration,
            seed=args.seed,
            workers=args.workers,
        )
        failed = any(s["laps"] < 1 or s["violations"] > 0 for s in summary["sims"])
        return 1 if failed else 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
