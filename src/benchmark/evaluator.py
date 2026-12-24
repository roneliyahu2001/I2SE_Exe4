"""Full benchmark: real FPV videos + every simulator track (``python -m src.cli benchmark``).

One stack everywhere: ``CorridorLaneDetector`` + ``RacingController`` inside ``AutonomousPipeline``.

- Videos: ``data/raw_videos/**/*.mp4`` and the real-track recordings of ``REAL_RUNS`` found in ``runs/``.
- Simulator: three tracks with the simulator's car, and the two measured pink mats with a car that has the
  real one's turning circle, camera, loop delay and steering pull (``real_car_check.PINK_COURSE_CAR``).

Writes ``runs/benchmark/`` (full traces, CSV), ``docs/assets/`` (summary JSON, charts, contact sheets) and the
generated part of ``docs/RESULTS.md`` (between its two markers; the text around them is written by hand).
"""

from __future__ import annotations

import csv
import json
import os
import platform
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Optional

import numpy as np

from src.config import load_config, resolve_repo_path
from src.realtime import full_speed

TRACKS = ["config/tracks/oval.yaml", "config/tracks/s_curve.yaml", "config/tracks/hairpin.yaml",
          "config/tracks/pink_course.yaml", "config/tracks/pink_loop.yaml"]
# Clean real-track runs recorded with the car itself (absent ones are skipped)
REAL_RUNS = ("20261223_184441", "20261223_184814", "20261223_191953", "20261223_192821", "20261224_210751")
CONTACT_SHEETS = {"8": "contact_sheet_fpv_video.jpg", "20261223_191953": "contact_sheet_real_car.jpg",
                  "20261224_210751": "contact_sheet_pink_mat.jpg"}
NO_TRACK = {"20260629103348"}  # a bare laboratory floor: every lane found there is a false one
MARK_START, MARK_END = "<!-- benchmark:start -->", "<!-- benchmark:end -->"


def _mpl():
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mpl"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


# ----------------------------------------------------------------------
# Workers (top-level for spawn-safe multiprocessing)
# ----------------------------------------------------------------------


def _video_worker(args: tuple[str, Optional[str]]) -> dict[str, Any]:
    video_rel, config_path = args
    from src.control.controller import build_controller
    from src.pipeline import AutonomousPipeline
    from src.video_source import NoOpActuator, VideoFileSource
    from src.vision.corridor_tracker import build_lane_detector

    cfg = load_config(config_path)
    trace: dict[str, list[float]] = {"t": [], "wheel": [], "speed": [], "conf": []}

    def on_frame(pkt, overlay, det, cmd) -> None:
        trace["t"].append(round(pkt.timestamp_sec, 3))
        trace["wheel"].append(round(cmd.wheel, 2))
        trace["speed"].append(round(cmd.speed, 2))
        trace["conf"].append(round(det.confidence, 3))
        if sheet is not None:
            sheet.add(overlay)

    vp = resolve_repo_path(video_rel)
    name = vp.parent.name[:15] if vp.name == "original.mp4" else vp.stem
    sheet = _ContactSheet(vp) if name in CONTACT_SHEETS else None
    pipe = AutonomousPipeline(
        source=VideoFileSource(vp), detector=build_lane_detector(cfg.vision, live=True),
        controller=build_controller(cfg.control, live=True), actuator=NoOpActuator(), config=cfg,
        mode_label="BENCH", record=False, run_name=f"bench_{vp.stem}", on_frame=on_frame,
    )
    s = pipe.run()
    if sheet is not None:
        sheet.save(resolve_repo_path("docs/assets") / CONTACT_SHEETS[name])
    w = np.asarray(trace["wheel"], dtype=np.float64)
    dw = np.abs(np.diff(w)) if w.size > 1 else np.zeros(1)
    return {
        "video": video_rel,
        "name": name,
        "track_in_view": name not in NO_TRACK,
        "frames": s.frames_processed,
        "source_fps": round(s.source_fps, 2),
        "core_fps": round(s.processing_fps, 1),
        "vision_mean_ms": round(s.mean_vision_ms, 2),
        "vision_p95_ms": round(s.p95_vision_ms, 2),
        "mat": s.detected_theme,
        "mean_conf": round(s.mean_confidence, 3),
        "valid_pct": round(s.valid_detection_rate * 100.0, 1),
        "mean_abs_dwheel": round(float(np.mean(dw)), 2),
        "max_abs_dwheel": round(float(np.max(dw)), 2),
        "mean_wheel": round(s.mean_wheel, 1),
        "mean_speed": round(s.mean_speed, 1),
        "trace": trace,
    }


def _sim_worker(args: tuple[str, float, int, Optional[str]]) -> dict[str, Any]:
    track_rel, duration, seed, config_path = args
    from src.control.controller import build_controller
    from src.pipeline import AutonomousPipeline
    from src.benchmark.real_car_check import CHECK_THROTTLE, PINK_COURSE_CAR, PINK_COURSES, REAL_PACE, RealCarEmulator
    from src.sim.simulator import FPVSimulator
    from src.vision.corridor_tracker import build_lane_detector

    cfg = load_config(config_path)
    track = Path(track_rel).stem
    real = track in PINK_COURSES
    detector, controller = build_lane_detector(cfg.vision, live=real), build_controller(cfg.control, live=real)
    if real:
        hw = cfg.hardware
        hw.steering_trim = PINK_COURSE_CAR.steering_trim
        hw.throttle_min_move_byte, hw.throttle_max_byte = CHECK_THROTTLE if track == "pink_course" else REAL_PACE
        car = RealCarEmulator(cfg, track, None, duration, seed, PINK_COURSE_CAR)
        car.speed_span = controller.speed_range
        sim = car.sim
    else:
        car = sim = FPVSimulator(str(resolve_repo_path(track_rel)), config=cfg.simulator, duration_sec=duration, seed=seed)
    trace: dict[str, list[float]] = {"t": [], "wheel": [], "speed": [], "cte_cm": [], "laps": []}

    def on_frame(pkt, _overlay, _det, cmd) -> None:
        gt = sim.ground_truth
        trace["t"].append(round(pkt.timestamp_sec, 3))
        trace["wheel"].append(round(cmd.wheel, 2))
        trace["speed"].append(round(cmd.speed, 2))
        trace["cte_cm"].append(round((gt.lateral_error_m if gt else 0.0) * 100.0, 2))
        trace["laps"].append(pkt.lap_count)

    pipe = AutonomousPipeline(
        source=car, detector=detector, controller=controller, actuator=car, config=cfg,
        mode_label="BENCH", record=False, run_name="bench_sim", on_frame=on_frame,
    )
    s = pipe.run()
    m = sim.get_metrics()
    w = np.asarray(trace["wheel"], dtype=np.float64)
    dw = np.abs(np.diff(w)) if w.size > 1 else np.zeros(1)
    return {
        "track": m.track_name,
        "car": "measured real car" if real else "simulator car",
        "theme": m.theme,
        "duration_sec": round(m.duration_sec, 1),
        "frames": s.frames_processed,
        "core_fps": round(s.processing_fps, 1),
        "mat": s.detected_theme,
        "laps": m.laps_completed,
        "violations": m.lane_violations,
        "lane_stay_pct": round(m.lane_stay_pct, 2),
        "distance_m": round(m.total_distance_m, 2),
        "track_length_m": round(m.track_length_m, 2),
        "cte_rmse_cm": round(m.cte_rmse_m * 100.0, 2),
        "max_cte_cm": round(m.max_abs_cte_m * 100.0, 2),
        "lane_half_width_cm": round(m.lane_half_width_m * 100.0, 1),
        "mean_abs_dwheel": round(float(np.mean(dw)), 2),
        "mean_speed": round(s.mean_speed, 1),
        "trace": trace,
    }


class _ContactSheet:
    """12 evenly spaced overlay frames of one video, as a 4 x 3 JPEG."""

    def __init__(self, video: Path, cols: int = 4, rows: int = 3, width: int = 400) -> None:
        import cv2

        cap = cv2.VideoCapture(str(video))
        total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        cap.release()
        self.cols, self.width, self.index, self.tiles = cols, width, 0, []
        self.wanted = {int((i + 0.5) * total / (cols * rows)) for i in range(cols * rows)}

    def add(self, overlay: np.ndarray) -> None:
        if self.index in self.wanted:
            import cv2

            h, w = overlay.shape[:2]
            self.tiles.append(cv2.resize(overlay, (self.width, round(self.width * h / w)), interpolation=cv2.INTER_AREA))
        self.index += 1

    def save(self, path: Path) -> None:
        import cv2

        tiles = self.tiles + [np.zeros_like(self.tiles[0])] * (-len(self.tiles) % self.cols)
        rows = [np.hstack(tiles[i:i + self.cols]) for i in range(0, len(tiles), self.cols)]
        cv2.imwrite(str(path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])


# ----------------------------------------------------------------------
# Charts
# ----------------------------------------------------------------------


MAT_COLORS = {"dark": "#37474f", "light": "#90caf9", "pink": "#f48fb1"}


def _plot_video_fps(videos: list[dict], path: Path) -> None:
    plt = _mpl()
    names = [v["name"] for v in videos]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(10, 4.2))
    colors = [MAT_COLORS.get(v["mat"], "#bdbdbd") for v in videos]
    bars = ax.bar(x, [v["core_fps"] for v in videos], color=colors, edgecolor="black", linewidth=0.5)
    ax.axhline(30, color="#c62828", ls="--", lw=1.5, label="30 FPS real-time requirement")
    for b, v in zip(bars, videos):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{v['core_fps']:.0f}", ha="center", fontsize=9)
    ax.set_xticks(x, names, rotation=20, ha="right")
    ax.set_ylabel("Core vision + control FPS")
    ax.set_title("Real FPV videos — processing throughput (bar colour = mat)")
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_video_quality(videos: list[dict], path: Path) -> None:
    plt = _mpl()
    names = [v["name"] for v in videos]
    x = np.arange(len(names))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))
    a1.bar(x - 0.2, [v["valid_pct"] for v in videos], 0.4, label="Valid detection %", color="#2e7d32")
    a1.bar(x + 0.2, [v["mean_conf"] * 100 for v in videos], 0.4, label="Mean confidence %", color="#f9a825")
    a1.set_ylim(0, 105)
    a1.set_xticks(x, names, rotation=25, ha="right")
    a1.set_title("Detection validity & confidence")
    a1.legend(loc="lower right", fontsize=8)
    a1.grid(axis="y", alpha=0.3)
    a2.bar(x - 0.2, [v["mean_abs_dwheel"] for v in videos], 0.4, label="mean |Δwheel| %", color="#1565c0")
    a2.bar(x + 0.2, [v["max_abs_dwheel"] for v in videos], 0.4, label="max |Δwheel| %", color="#90caf9")
    a2.set_xticks(x, names, rotation=25, ha="right")
    a2.set_title("Steering smoothness (per-frame wheel change)")
    a2.legend(loc="upper right", fontsize=8)
    a2.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_video_traces(videos: list[dict], path: Path) -> None:
    plt = _mpl()
    n = len(videos)
    cols = 2
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(12, 2.1 * rows), sharey=True, squeeze=False)
    for ax, v in zip(axes.flat, videos):
        t = v["trace"]
        ax.plot(t["t"], t["wheel"], color="#f9a825", lw=1.0, label="wheel %")
        ax.plot(t["t"], t["speed"], color="#2e7d32", lw=0.8, alpha=0.8, label="speed %")
        ax.axhline(50, color="gray", lw=0.6, ls=":")
        ax.set_title(f"{v['name']} ({v['mat']})", fontsize=9)
        ax.set_ylim(0, 100)
        ax.grid(alpha=0.25)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    axes.flat[0].legend(loc="upper right", fontsize=7)
    fig.supxlabel("time (s)")
    fig.suptitle("Real FPV videos — commanded wheel & speed traces", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _plot_sim_traces(sims: list[dict], path: Path) -> None:
    plt = _mpl()
    fig, axes = plt.subplots(len(sims), 2, figsize=(12, 2.6 * len(sims)), squeeze=False)
    for row, s in zip(axes, sims):
        t = s["trace"]
        hw = s["lane_half_width_cm"]
        row[0].plot(t["t"], t["cte_cm"], color="#1565c0", lw=1.0)
        row[0].axhspan(-hw, hw, color="#c8e6c9", alpha=0.5, label=f"lane (±{hw:.0f} cm)")
        row[0].axhline(0, color="gray", lw=0.6)
        row[0].set_ylim(-hw * 1.3, hw * 1.3)
        row[0].set_ylabel("CTE (cm)")
        row[0].set_title(f"{s['track']} ({s['theme']}) — laps={s['laps']}, violations={s['violations']}, "
                         f"CTE RMSE={s['cte_rmse_cm']:.1f} cm", fontsize=9)
        row[0].legend(loc="upper right", fontsize=7)
        row[0].grid(alpha=0.25)
        row[1].plot(t["t"], t["wheel"], color="#f9a825", lw=1.0, label="wheel %")
        row[1].plot(t["t"], t["speed"], color="#2e7d32", lw=1.0, label="speed %")
        ax2 = row[1].twinx()
        ax2.step(t["t"], t["laps"], color="#6a1b9a", lw=1.2, where="post", label="laps")
        ax2.set_ylabel("laps", color="#6a1b9a")
        row[1].set_ylim(0, 100)
        row[1].axhline(50, color="gray", lw=0.6, ls=":")
        row[1].legend(loc="upper left", fontsize=7)
        row[1].grid(alpha=0.25)
        row[1].set_title("wheel / speed commands + lap counter", fontsize=9)
    axes[-1][0].set_xlabel("time (s)")
    axes[-1][1].set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ----------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join(":---" if i == 0 else "---:" for i in range(len(headers))) + " |"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def results_section(summary: dict[str, Any]) -> str:
    """The generated part of docs/RESULTS.md."""
    videos, sims = [v for v in summary["videos"] if v["track_in_view"]], summary["sims"]
    empty = [v for v in summary["videos"] if not v["track_in_view"]]
    tuning_path = resolve_repo_path("docs/assets/tuning_results.json")
    tuning = json.loads(tuning_path.read_text(encoding="utf-8")) if tuning_path.exists() else None

    v_rows = [[f"`{v['name']}`", v["mat"], v["frames"], f"{v['core_fps']:.0f}",
               f"{v['vision_mean_ms']:.1f} / {v['vision_p95_ms']:.1f}", f"{v['valid_pct']:.1f}%",
               f"{v['mean_conf']:.2f}", f"{v['mean_abs_dwheel']:.2f}"] for v in videos]
    s_rows = [[f"`{s['track']}`", s["theme"], s["car"], f"**{s['laps']}**", f"**{s['violations']}**",
               f"{s['distance_m']:.1f} / {s['track_length_m']:.1f}",
               f"{s['cte_rmse_cm']:.1f}", f"{s['max_cte_cm']:.1f} / {s['lane_half_width_cm']:.0f}",
               f"{s['core_fps']:.0f}"] for s in sims]
    head = [
        ["Real FPV videos with a track in view", f"**{len(videos)}**", "—"],
        ["Slowest vision + control rate on them", f"**{min(v['core_fps'] for v in videos):.0f} FPS**", "≥ 30 FPS"],
        ["Mean share of frames with a usable lane", f"**{float(np.mean([v['valid_pct'] for v in videos])):.1f}%**", "—"],
        ["Simulator tracks", f"**{len(sims)}**", "—"],
        [f"Fewest laps in {sims[0]['duration_sec']:.0f} s", f"**{min(s['laps'] for s in sims)}**", "≥ 1"],
        ["Times off the lane, all tracks", f"**{sum(s['violations'] for s in sims)}**", "0"],
    ]
    note = "".join(f"\n`{v['name']}` shows a bare floor without a track. The detector falsely reported a lane on "
                   f"{v['valid_pct']:.1f}% of its {v['frames']} frames (see the limits above). It is left out of the "
                   "averages.\n" for v in empty)
    sheets = "\n\n".join(f"![Overlay frames of {name}](assets/{f})" for name, f in CONTACT_SHEETS.items()
                         if (resolve_repo_path("docs/assets") / f).exists())
    tuning_md = "_The tuner has not been run yet (`python -m src.cli tune`)._"
    if tuning:
        t_rows = [[("**" + c["name"] + "**") if c["name"] == tuning["recommended"] else c["name"],
                   "left the lane" if c["disqualified"] else "clean", f"{c['laps_per_min']:.2f}", f"{c['cte_rmse_cm']:.2f}"]
                  for c in tuning["stage1"]]
        v2 = [[r["candidate"], r["track"], r["laps"], r["violations"], f"{r['distance_m']:.2f}",
               f"{r['cte_rmse_cm']:.2f}"] for r in tuning["stage2"]]
        tuning_md = (
            f"{len(tuning['stage1'])} candidates x {len(tuning['tracks'])} tracks x {tuning['short_rollout_sec']:.0f} s, "
            f"then the best one against the current gains in full {tuning['full_race_sec']:.0f} s races "
            f"({tuning['runtime_sec']:.0f} s in total). Only the simulator car's gains are tuned, never `live_r_*`.\n\n"
            + _md_table(["Candidate", "Status", "Laps/min (projected)", "CTE RMSE (cm)"], t_rows)
            + "\n\n" + _md_table(["Full race", "Track", "Laps", "Off the lane", "Distance (m)", "CTE RMSE (cm)"], v2)
            + f"\n\nRecommendation: `{tuning['recommended']}` "
            + (f"{tuning['recommended_overrides']}" if tuning["recommended_overrides"] else "(keep the current gains)")
            + f"; written to the config: {'yes' if tuning['applied_to_config'] else 'no'}.\n\n"
            + "![Tuner screening](assets/tuning_candidates.png)"
        )
    return f"""_Generated by `python -m src.cli benchmark` on {summary['generated_at']} ({summary['platform']}), {summary['workers']}
processes at once, so a single run is faster than the FPS shown._

{_md_table(["Metric", "Result", "Required"], head)}

### Real FPV videos

{_md_table(["Video", "Mat", "Frames", "Vision + control FPS", "Vision ms (mean / P95)", "Usable lane", "Mean confidence", "Mean wheel change per frame (%)"], v_rows)}
{note}
Overlay frames (yellow = detected centreline, cyan = lane borders, orange = the point the driver aims at):

{sheets}

![Throughput](assets/bench_video_fps.png)

![Detection quality](assets/bench_video_quality.png)

![Wheel and speed](assets/bench_video_wheel_traces.png)

### Closed-loop simulator races, camera only

{_md_table(["Track", "Mat", "Car", "Laps", "Off the lane", "Distance / lap (m)", "CTE RMSE (cm)", "Worst CTE / half lane (cm)", "Vision + control FPS"], s_rows)}

![Simulator races](assets/bench_sim_traces.png)

### Tuner

{tuning_md}
"""


def update_results_md(summary: dict[str, Any], path: Path) -> None:
    """Replace the text between the two markers; a file without them gets the section appended."""
    text = path.read_text(encoding="utf-8") if path.exists() else "# Results\n"
    if MARK_START not in text or MARK_END not in text:
        text = f"{text.rstrip()}\n\n{MARK_START}\n{MARK_END}\n"
    before, rest = text.split(MARK_START, 1)
    path.write_text(f"{before}{MARK_START}\n{results_section(summary)}{MARK_END}{rest.split(MARK_END, 1)[1]}", encoding="utf-8")


# ----------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------


def find_videos() -> list[str]:
    root = resolve_repo_path(".")
    videos = sorted(resolve_repo_path("data/raw_videos").rglob("*.mp4"))
    videos += [p for run in REAL_RUNS for p in sorted(resolve_repo_path("runs").glob(f"{run}*/original.mp4"))]
    return [p.relative_to(root).as_posix() for p in videos]


def run_benchmark(
    config_path: Optional[str] = None,
    duration_sec: float = 60.0,
    seed: int = 42,
    workers: Optional[int] = None,
    log=print,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    workers = workers or max(1, min(6, (os.cpu_count() or 2) // 2))
    videos = find_videos()
    log(f"[benchmark] {len(videos)} videos + {len(TRACKS)} sim tracks with {workers} workers ...")
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mpl"))
    resolve_repo_path("docs/assets").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"), initializer=full_speed) as ex:
        sim_futs = [ex.submit(_sim_worker, (t, duration_sec, seed, config_path)) for t in TRACKS]
        vid_futs = [ex.submit(_video_worker, (v, config_path)) for v in videos]
        sims = [f.result() for f in sim_futs]
        vids = [f.result() for f in vid_futs]

    for v in vids:
        log(f"  VIDEO {v['name']:16s} {v['mat']:6s} fps={v['core_fps']:6.1f} valid={v['valid_pct']:5.1f}% "
            f"|dW| mean={v['mean_abs_dwheel']:.2f} max={v['max_abs_dwheel']:.2f}")
    for s in sims:
        log(f"  SIM   {s['track']:8s} laps={s['laps']} viol={s['violations']} cte_rmse={s['cte_rmse_cm']:.2f}cm "
            f"fps={s['core_fps']:.1f}")

    summary = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "platform": f"{platform.system()} {platform.machine()}, Python {platform.python_version()}",
        "workers": workers,
        "runtime_sec": round(time.perf_counter() - t0, 1),
        "videos": vids,
        "sims": sims,
    }

    out = resolve_repo_path("runs/benchmark")
    out.mkdir(parents=True, exist_ok=True)
    assets = resolve_repo_path("docs/assets")
    assets.mkdir(parents=True, exist_ok=True)
    (out / "benchmark_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    slim = {**summary, "videos": [{k: v for k, v in x.items() if k != "trace"} for x in vids],
            "sims": [{k: v for k, v in x.items() if k != "trace"} for x in sims]}
    (assets / "benchmark_summary.json").write_text(json.dumps(slim, indent=2), encoding="utf-8")
    for name, rows in (("video_results.csv", slim["videos"]), ("sim_results.csv", slim["sims"])):
        with (out / name).open("w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)

    _plot_video_fps(vids, assets / "bench_video_fps.png")
    _plot_video_quality(vids, assets / "bench_video_quality.png")
    _plot_video_traces(vids, assets / "bench_video_wheel_traces.png")
    _plot_sim_traces(sims, assets / "bench_sim_traces.png")
    update_results_md(summary, resolve_repo_path("docs/RESULTS.md"))
    log(f"[benchmark] Done in {summary['runtime_sec']:.1f}s -> {out} , docs/RESULTS.md")
    return summary
