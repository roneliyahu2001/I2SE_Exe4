"""RacingController: steering 0-100 % (50 = straight), forward-only speed 0-100 %."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import NamedTuple

import pytest

from src.config import ControlConfig, load_config
from src.control.controller import RacingController, build_controller
from src.interfaces import ControlCommand, LaneDetection

DT = 1 / 30.0


def _det(offset: float = 0.0, look: float = 0.0, turn: float = 0.0, end: float = 0.0, conf: float = 0.9,
         found: bool = True, wall: bool = False) -> LaneDetection:
    return LaneDetection(lateral_offset=offset, lookahead=look, turn=turn, path_end_x=end,
                         inner_wall_left=wall, inner_wall_right=wall,
                         confidence=conf if found else 0.0, found=found, detection_mode="dash" if found else "none")


def _drive(ctrl: RacingController, det: LaneDetection, n: int = 30) -> ControlCommand:
    for _ in range(n):
        cmd = ctrl.compute(det, DT)
    return cmd


def test_straight_lane_keeps_wheel_centered() -> None:
    cmd = _drive(build_controller(ControlConfig()), _det())
    assert abs(cmd.wheel - 50.0) < 1.0
    assert 50.0 < cmd.speed <= 100.0
    assert not cmd.safety_stop


@pytest.mark.parametrize("side", [1, -1])
def test_steers_towards_the_lane(side: int) -> None:
    cmd = _drive(build_controller(ControlConfig()), _det(offset=0.35 * side, look=0.25 * side))
    assert (cmd.wheel - 50.0) * side > 2.0
    assert 0.0 <= cmd.wheel <= 100.0 and 0.0 < cmd.speed <= 100.0


def test_a_bend_ahead_slows_the_car_before_it_steers_hard() -> None:
    straight = _drive(build_controller(ControlConfig()), _det())
    approach = _drive(build_controller(ControlConfig()), _det(turn=0.38))  # seen, still below the steering threshold
    corner = _drive(build_controller(ControlConfig()), _det(0.2, 0.8, 0.8))
    assert 0.0 < corner.speed < approach.speed < straight.speed
    assert abs(approach.wheel - 50.0) < 10.0 and corner.wheel > 90.0


def test_brakes_at_once_and_speeds_up_gradually() -> None:
    cfg, corner = ControlConfig(), _det(0.2, 0.8, 0.8)
    ctrl = build_controller(cfg)
    fast = _drive(ctrl, _det()).speed
    slow = _drive(ctrl, corner, 3).speed
    assert slow <= cfg.r_min_speed + 1.0 < fast
    speeds = [ctrl.compute(_det(), DT).speed for _ in range(60)]
    assert all(b - a <= cfg.r_speed_rise_per_s * DT + 1e-6 for a, b in zip([slow] + speeds, speeds))
    assert speeds[-1] == pytest.approx(fast, abs=0.5)


def test_lost_lane_holds_briefly_then_stops() -> None:
    cfg = ControlConfig()
    ctrl = build_controller(cfg)
    held = _drive(ctrl, _det(0.3, 0.3)).wheel
    lost = [ctrl.compute(_det(found=False), DT) for _ in range(int(cfg.r_lost_hold_s / DT) + 3)]
    assert not lost[0].safety_stop and lost[0].wheel > 50.0 and held > 50.0
    assert lost[-1].safety_stop and lost[-1].speed == 0.0
    # a lane seen with too little confidence is no lane
    ctrl = build_controller(cfg)
    assert _drive(ctrl, _det(conf=cfg.r_min_conf - 0.05), 30).speed == 0.0


def test_slew_limits_a_single_frame_spike() -> None:
    cfg = ControlConfig()
    ctrl = build_controller(cfg)
    _drive(ctrl, _det())
    cmd = ctrl.compute(_det(1.0, 1.0), DT)
    assert cmd.wheel <= 50.0 + 0.5 * cfg.r_slew * DT + 0.5  # signed scale -> wheel %


def test_alternating_noise_never_locks_the_wheel() -> None:
    ctrl = build_controller(ControlConfig(), live=True)
    _drive(ctrl, _det())
    for k in range(40):
        s = 1 if k % 2 else -1
        ctrl.compute(_det(0.05 * s, 0.05 * s, 0.3 * s, 0.9 * s), DT)
        assert ctrl.state != "LOCK"


def test_speed_scale_applies_live_and_never_reverses() -> None:
    cfg = ControlConfig()
    ctrl = build_controller(cfg)
    full = _drive(ctrl, _det(), 60).speed
    cfg.autonomous_speed_scale = 50.0
    assert _drive(ctrl, _det(), 60).speed == pytest.approx(0.5 * full, rel=0.03)
    for bad in (-50.0, float("nan"), 500.0):
        cfg.autonomous_speed_scale = bad
        assert 0.0 <= ctrl.compute(_det(), DT).speed <= 100.0


# ---------------------------------------------------------------- recorded corners (runs of 23 Dec 2026, evening)


class Frame(NamedTuple):
    wheel: float
    state: str
    lock: int            # side of the lock
    early: bool          # lock taken by the sharp-apex rule, not yet confirmed
    walls: dict[int, bool]
    stable: float        # wheel of the version that drove these tracks for a minute without leaving the lane


def _recorded(run: str) -> dict[int, Frame]:
    """The detector's signals of a real run through the real car's driver."""
    ctrl, out = build_controller(load_config().control, live=True), {}
    with (Path(__file__).parent / "data" / "corner_signals.csv").open(newline="") as fh:
        for r in csv.DictReader(fh):
            if r["run"] == run:
                walls = {-1: r["inner_left"] == "1", 1: r["inner_right"] == "1"}
                det = LaneDetection(lateral_offset=float(r["offset"]), lookahead=float(r["lookahead"]),
                                    turn=float(r["turn"]), path_end_x=float(r["path_end_x"]),
                                    inner_wall_left=walls[-1], inner_wall_right=walls[1], detection_mode=r["mode"],
                                    outer_ahead_left=r["ahead_left"] == "1", outer_ahead_right=r["ahead_right"] == "1",
                                    confidence=float(r["confidence"]), found=r["found"] == "1")
                cmd = ctrl.compute(det, float(r["dt"]))
                out[int(r["frame"])] = Frame(cmd.wheel, ctrl.state, ctrl._lock_dir, ctrl._lock_early, walls,
                                             float(r["stable_wheel"]))
    assert out
    return out


@pytest.mark.parametrize("run,first,last", [
    ("214223_a", 165, 200),  # f181: the inner border has just left the picture, the corner is still ahead
    ("214223_b", 560, 626),  # f610: the lock ends at f607 and must not come back
    ("214321", 440, 530),    # f478: not before f482; f509: released, not held on until the car is across the lane
])
def test_approach_and_exit_drive_like_the_stable_version(run: str, first: int, last: int) -> None:
    out = _recorded(run)
    for f in range(first, last + 1):
        assert out[f].wheel == pytest.approx(out[f].stable, abs=1.0), f"frame {f}"


def test_no_full_lock_before_the_corner_and_prompt_release_after_it() -> None:
    assert not any(q.lock for q in _recorded("214223_a").values())
    late = _recorded("214223_b")
    assert late[606].lock == 1 and not any(late[f].lock for f in range(607, 627))
    out = _recorded("214321")
    assert [f for f in range(470, 531) if out[f].lock] == list(range(482, 508))
    assert max(out[f].wheel for f in range(509, 517)) < 60.0


@pytest.mark.parametrize("run", ["192342", "192520", "192650", "192821", "214223_a", "214223_b", "214321", "214016"])
def test_no_early_lock_while_the_inner_border_runs_beside_the_car(run: str) -> None:
    out = _recorded(run)
    assert not [f for f, q in out.items() if q.lock and q.early and q.walls[q.lock]]


def test_early_lock_ends_when_the_inner_border_comes_back() -> None:
    out = _recorded("214016")
    assert [f for f in range(2585, 2601) if out[f].lock] == [2593, 2594, 2595, 2596]


def test_sharp_corner_met_on_its_inside_locks_at_the_apex() -> None:
    out = _recorded("192342")
    assert all(out[f].wheel >= 50.0 for f in range(290, 297))
    assert [f for f in range(280, 297) if out[f].lock] == list(range(293, 297))
    assert out[293].wheel > out[293].stable + 15.0  # one frame before the stable version
    out = _recorded("192821")
    assert out[1550].lock == 1 and out[1550].stable < 60.0


def test_faint_line_the_other_way_does_not_turn_the_car_out_of_the_corner() -> None:
    out = _recorded("192650")
    assert out[257].stable < 30.0  # what the unchecked cue did
    assert all(out[f].wheel >= 50.0 for f in range(256, 262))


@pytest.mark.parametrize("run", ["184441", "184814", "191953", "192821"])
def test_recorded_straights_stay_calm(run: str) -> None:
    out = _recorded(f"{run}_straight")
    assert not any(q.lock for q in out.values())
    assert max(abs(q.wheel - 50.0) for q in list(out.values())[5:]) < 20.0


def _apex(live: bool = True, wall: bool = False, step: float = 0.08, near: float = -0.3) -> RacingController:
    """Reach a sharp right corner on its inside; the lane ahead ends at 0.40, below the normal lock's 0.45."""
    ctrl = build_controller(ControlConfig(), live=live)
    _drive(ctrl, _det(near, 0.40 - 5 * step))
    for k in range(5, -1, -1):
        ctrl.compute(_det(near, 0.40 - k * step, 0.0, 0.95, wall=wall), DT)
    return ctrl


def test_sharp_apex_lock_needs_every_condition() -> None:
    assert _apex()._lock_dir == 1
    assert _apex(wall=True)._lock_dir == 0    # the inner border is still beside the car
    assert _apex(step=0.01)._lock_dir == 0    # a wide curve: the lane ahead hardly moves
    assert _apex(near=0.0)._lock_dir == 0     # centred: only the lane ahead itself counts, as ever
    assert _apex(live=False)._lock_dir == 0   # off for the simulator's car


def test_does_not_steer_out_of_a_sharp_apex() -> None:
    ctrl = build_controller(ControlConfig(), live=True)
    _drive(ctrl, _det())
    for look in (-0.3, -0.2, -0.1, 0.0):
        cmd = ctrl.compute(_det(-0.7, look, 0.0, 0.95), DT)
    assert ctrl._lock_dir == 0 and cmd.wheel >= 50.0
