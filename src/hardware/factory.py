"""Unified backend factory switching cleanly between SIMULATION, REAL_CAR, and MOCK_HARDWARE.

Allows the exact same AutonomousPipeline (vision + controller + recorder) to drive either the
3D FPV simulator or the physical Wi-Fi RC car (naomital/my-car-control protocol) via a single
MODE flag without code duplication.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Optional

from src.config import AppConfig, normalize_mode, resolve_repo_path
from src.hardware.rc_car_adapter import RCCarAdapter, build_live_stack
from src.interfaces import CarActuator, FrameSource

if TYPE_CHECKING:
    from src.sim.simulator import FPVSimulator


@dataclass
class CarBackend:
    """Paired FrameSource + CarActuator for the selected runtime mode."""

    mode: str
    source: FrameSource
    actuator: CarActuator
    mode_label: str
    run_name: str
    is_mock: bool = False
    simulator: Optional["FPVSimulator"] = None
    adapter: Optional[RCCarAdapter] = None

    def emergency_stop(self) -> None:
        self.actuator.emergency_stop()

    def close(self) -> None:
        if self.adapter is not None:
            self.adapter.close()
        else:
            self.actuator.close()


def create_car_backend(
    cfg: AppConfig,
    mode: Optional[str] = None,
    *,
    track_path: str | Path | None = None,
    theme_override: Optional[str] = None,
    duration_sec: float = 60.0,
    seed: int = 1234,
    allow_fallback: bool = False,
    log: Callable[[str], None] = print,
) -> CarBackend:
    """Build a unified CarBackend for MODE=SIMULATION | REAL_CAR | MOCK_HARDWARE."""
    resolved_mode = normalize_mode(mode if mode is not None else cfg.mode)
    track = str(resolve_repo_path(track_path or cfg.simulator.default_track))

    if resolved_mode == "SIMULATION":
        from src.sim.simulator import FPVSimulator

        sim = FPVSimulator(
            track=track,
            config=cfg.simulator,
            duration_sec=duration_sec,
            theme_override=theme_override,
            seed=seed,
        )
        return CarBackend(
            mode="SIMULATION",
            source=sim,
            actuator=sim,
            mode_label=f"SIM:{sim.track.name.upper()}",
            run_name=f"sim_{sim.track.name}_{sim.track.theme}",
            is_mock=False,
            simulator=sim,
        )

    use_mock = resolved_mode == "MOCK_HARDWARE"
    source, adapter, is_mock = build_live_stack(
        hw_cfg=cfg.hardware,
        sim_cfg=cfg.simulator,
        mock=use_mock,
        allow_fallback=allow_fallback,
        mock_track=track,
        mock_theme=theme_override,
        log=log,
    )
    effective_mode = "MOCK_HARDWARE" if is_mock else "REAL_CAR"
    return CarBackend(
        mode=effective_mode,
        source=source,
        actuator=adapter,
        mode_label="LIVE:MOCK" if is_mock else "LIVE:CAR",
        run_name="live_mock" if is_mock else "live_car",
        is_mock=is_mock,
        adapter=adapter,
    )
