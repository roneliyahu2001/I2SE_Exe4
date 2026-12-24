"""Bounded, reproducible controller auto-tuner (``python3 -m src.cli tune``).

Method (documented in docs/BENCHMARK.md):
1. **Candidate set** — a strictly bounded one-at-a-time coordinate search around the current
   ``RacingController`` config (12 candidates by default: the baseline + steps on 6 key gains).
   Vision is not tuned, and neither are the real car's own ``live_r_*`` values: the simulator's car
   says nothing about them.
2. **Stage 1 (screening)** — every candidate drives a short closed-loop rollout (default 20 s) on
   all 3 simulator tracks (oval/dark mat, s_curve/white board, hairpin/dark mat). Any out-of-lane
   violation disqualifies the candidate. Survivors are ranked by projected laps per minute.
3. **Stage 2 (validation)** — the top-1 candidate and the baseline both run the full 60 s race on
   all 3 tracks. The candidate is only recommended if it has 0 violations everywhere AND completes
   at least as many laps as the baseline with a higher laps/minute rate.

All rollouts are vision-only (detector sees only rendered FPV pixels), use fixed seeds and run in
a bounded process pool, so the full tune finishes in roughly 1-2 minutes on a laptop.
"""

from __future__ import annotations

import copy
import json
import os
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Optional

from src.config import AppConfig, ControlConfig, load_config, resolve_repo_path
from src.realtime import full_speed

TRACKS = ["config/tracks/oval.yaml", "config/tracks/s_curve.yaml", "config/tracks/hairpin.yaml"]
TUNED_KEYS = ["r_kp", "r_kd", "r_near_weight", "r_max_speed", "r_min_speed", "r_brake_from"]


@dataclass
class Candidate:
    name: str
    overrides: dict[str, float]


@dataclass
class RolloutResult:
    candidate: str
    track: str
    duration_sec: float
    laps: int
    distance_m: float
    track_length_m: float
    violations: int
    cte_rmse_cm: float
    max_cte_cm: float
    laps_per_min: float


@dataclass
class CandidateScore:
    name: str
    overrides: dict[str, float]
    disqualified: bool
    laps_per_min: float
    cte_rmse_cm: float
    rollouts: list[RolloutResult] = field(default_factory=list)


def build_candidates(base: ControlConfig, limit: int = 12) -> list[Candidate]:
    """Deterministic one-at-a-time coordinate-search candidates around the baseline."""
    # Every gain once first, so that a small budget still tries them all; then the opposite steps.
    steps: list[tuple[str, str, float]] = [
        ("r_kp", "mul", 1.2), ("r_kd", "mul", 1.5), ("r_near_weight", "add", -0.1),
        ("r_max_speed", "add", 10.0), ("r_min_speed", "add", 5.0), ("r_brake_from", "add", 0.1),
        ("r_kp", "mul", 0.8), ("r_kd", "mul", 0.5), ("r_near_weight", "add", 0.1),
        ("r_max_speed", "add", -10.0), ("r_brake_from", "add", -0.1),
    ]
    cands = [Candidate("baseline", {})]
    for key, op, val in steps:
        cur = float(getattr(base, key))
        new = cur * val if op == "mul" else cur + val
        new = round(min(100.0, max(0.0, new)), 2)
        label = f"{key} x{val:g}" if op == "mul" else f"{key} {val:+g}"
        cands.append(Candidate(label, {key: new}))
    return cands[: max(1, int(limit))]


def _apply(cfg: AppConfig, overrides: dict[str, float]) -> AppConfig:
    c = copy.deepcopy(cfg)
    for k, v in overrides.items():
        setattr(c.control, k, type(getattr(c.control, k))(v))
    return c


def _rollout(args: tuple[str, dict[str, float], str, float, int, Optional[str]]) -> RolloutResult:
    """Worker: one vision-only closed-loop sim rollout (no recording)."""
    name, overrides, track, duration, seed, config_path = args
    from src.cli import run_simulation

    cfg = _apply(load_config(config_path), overrides)
    _, m = run_simulation(
        track_path=resolve_repo_path(track), cfg=cfg, duration_sec=duration, record=False, seed=seed,
    )
    progress_laps = m.total_distance_m / max(1e-6, m.track_length_m)
    return RolloutResult(
        candidate=name, track=m.track_name, duration_sec=duration, laps=m.laps_completed,
        distance_m=round(m.total_distance_m, 3), track_length_m=round(m.track_length_m, 3),
        violations=m.lane_violations, cte_rmse_cm=round(m.cte_rmse_m * 100.0, 2),
        max_cte_cm=round(m.max_abs_cte_m * 100.0, 2),
        laps_per_min=round(progress_laps * 60.0 / max(1e-6, duration), 3),
    )


def _score(name: str, overrides: dict[str, float], results: list[RolloutResult]) -> CandidateScore:
    mine = [r for r in results if r.candidate == name]
    dq = any(r.violations > 0 for r in mine) or len(mine) < len(TRACKS)
    lpm = sum(r.laps_per_min for r in mine) / max(1, len(mine))
    cte = sum(r.cte_rmse_cm for r in mine) / max(1, len(mine))
    return CandidateScore(name, overrides, dq, round(lpm, 3), round(cte, 2), mine)


def _run_pool(jobs: list[tuple], workers: int) -> list[RolloutResult]:
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mpl"))
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"), initializer=full_speed) as ex:
        return list(ex.map(_rollout, jobs))


def run_tuning(
    config_path: Optional[str] = None,
    max_candidates: int = 12,
    short_sec: float = 20.0,
    full_sec: float = 60.0,
    seed: int = 42,
    workers: Optional[int] = None,
    apply: bool = False,
    out_dir: Optional[Path] = None,
    log=print,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg = load_config(config_path)
    workers = workers or max(1, min(6, (os.cpu_count() or 2) - 2))
    cands = build_candidates(cfg.control, max_candidates)
    log(f"[tune] Stage 1: {len(cands)} candidates x {len(TRACKS)} tracks x {short_sec:.0f}s rollouts "
        f"({workers} workers)")

    jobs = [(c.name, c.overrides, t, short_sec, seed, config_path) for c in cands for t in TRACKS]
    stage1 = _run_pool(jobs, workers)
    scores = [_score(c.name, c.overrides, stage1) for c in cands]
    ranked = sorted(scores, key=lambda s: (s.disqualified, -s.laps_per_min, s.cte_rmse_cm))
    for s in ranked:
        tag = "DQ " if s.disqualified else "ok "
        log(f"  {tag} {s.name:32s} laps/min={s.laps_per_min:5.2f}  cte_rmse={s.cte_rmse_cm:5.2f} cm")

    best = next((s for s in ranked if not s.disqualified), None)
    stage2: list[RolloutResult] = []
    recommended = "baseline"
    if best is not None:
        names = [best.name] if best.name == "baseline" else [best.name, "baseline"]
        log(f"[tune] Stage 2: validating {names} on full {full_sec:.0f}s races")
        ov = {s.name: s.overrides for s in scores}
        jobs2 = [(n, ov[n], t, full_sec, seed, config_path) for n in names for t in TRACKS]
        stage2 = _run_pool(jobs2, workers)
        v_best = _score(best.name, best.overrides, stage2)
        v_base = _score("baseline", {}, stage2)
        laps_best = sum(r.laps for r in v_best.rollouts)
        laps_base = sum(r.laps for r in v_base.rollouts)
        if (
            best.name != "baseline"
            and not v_best.disqualified
            and laps_best >= laps_base
            and v_best.laps_per_min > v_base.laps_per_min
        ):
            recommended = best.name
        for r in stage2:
            log(f"  {r.candidate:32s} {r.track:8s} laps={r.laps} viol={r.violations} "
                f"dist={r.distance_m:.2f}m cte_rmse={r.cte_rmse_cm:.2f}cm")

    rec_overrides = next((s.overrides for s in scores if s.name == recommended), {})
    applied = False
    if apply and recommended != "baseline":
        _save_control_overrides(resolve_repo_path(config_path) if config_path else None, rec_overrides)
        applied = True

    result = {
        "method": "bounded one-at-a-time coordinate search + top-1 full-race validation",
        "seed": seed,
        "short_rollout_sec": short_sec,
        "full_race_sec": full_sec,
        "tracks": [Path(t).stem for t in TRACKS],
        "tuned_keys": TUNED_KEYS,
        "baseline_control": {k: getattr(cfg.control, k) for k in TUNED_KEYS},
        "stage1": [
            {k: v for k, v in asdict(s).items() if k != "rollouts"} | {"rollouts": [asdict(r) for r in s.rollouts]}
            for s in ranked
        ],
        "stage2": [asdict(r) for r in stage2],
        "recommended": recommended,
        "recommended_overrides": rec_overrides,
        "applied_to_config": applied,
        "runtime_sec": round(time.perf_counter() - t0, 1),
    }
    out = Path(out_dir) if out_dir else resolve_repo_path("runs/tuning")
    out.mkdir(parents=True, exist_ok=True)
    (out / "tuning_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    assets = resolve_repo_path("docs/assets")
    assets.mkdir(parents=True, exist_ok=True)
    (assets / "tuning_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    _plot_candidates(ranked, assets / "tuning_candidates.png")
    log(f"[tune] Recommended: {recommended} {rec_overrides or ''} (applied={applied}) "
        f"in {result['runtime_sec']:.1f}s -> {out / 'tuning_results.json'}")
    return result


def _save_control_overrides(path: Optional[Path], overrides: dict[str, float]) -> None:
    """Write tuned control gains into the YAML config while preserving comments."""
    import re

    from src.config import DEFAULT_CONFIG_PATH

    p = path or DEFAULT_CONFIG_PATH
    text = p.read_text(encoding="utf-8")
    for key, value in overrides.items():
        pat = re.compile(rf"^(\s+{re.escape(key)}:\s*)([^#\n]*?)(\s*#.*)?$", re.MULTILINE)
        text = pat.sub(lambda m: f"{m.group(1)}{value}{m.group(3) or ''}", text, count=1)
    p.write_text(text, encoding="utf-8")


def _plot_candidates(ranked: list[CandidateScore], path: Path) -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mpl"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [s.name for s in ranked][::-1]
    vals = [s.laps_per_min for s in ranked][::-1]
    colors = ["#c62828" if s.disqualified else ("#1565c0" if s.name == "baseline" else "#2e7d32")
              for s in ranked][::-1]
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(names) + 1.2))
    ax.barh(names, vals, color=colors)
    for i, v in enumerate(vals):
        ax.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=8)
    ax.set_xlabel("Projected laps / minute (mean over 3 tracks, short rollouts)")
    ax.set_title("Auto-tuner Stage 1 screening (red = disqualified by lane violation, blue = baseline)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
