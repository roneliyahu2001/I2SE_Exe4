"""RacingController: steering 0-100 % (50 = straight), forward-only speed 0-100 %."""

from __future__ import annotations

import ast
import csv
import math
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


def _recorded(run: str, kp: float | None = None) -> dict[int, Frame]:
    """The detector's signals of a real run through the real car's driver."""
    cfg = load_config().control
    if kp is not None:
        cfg.live_r_kp, cfg.live_r_prog = kp, 0.7
    ctrl, out = build_controller(cfg, live=True), {}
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


@pytest.mark.parametrize("run,first,last,early", [
    ("214223_a", 165, 200, {170, 171}),  # f181: the inner border has just left the picture, the corner is still ahead
    ("214223_b", 560, 626, set()),  # f610: the lock ends at f607 and must not come back
    ("214321", 440, 530, {475, 476, *range(517, 525)}),    # f478: not before f482; f509: released, not held on until the car is across the lane
])
def test_approach_and_exit_drive_like_the_stable_version(run: str, first: int, last: int, early: set[int]) -> None:
    """``early``: there it steered right beside the inner border with the lane still straight on or to the left."""
    out = _recorded(run, kp=75.0)  # the gain the stable wheel was recorded with: this compares the corner logic
    for f in range(first, last + 1):
        if f in early:
            assert out[f].wheel < out[f].stable, f"frame {f}"
        else:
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


# ---------------------------------------------------------------- steady straights, unbroken hairpins (28 Dec 2026)


def _weave(gain: float, delay_s: float, kp: float | None = None) -> float:
    """A car 28 mm off the middle of a straight lane, its wheels answering ``delay_s`` late: how far the wheel
    (signed %) still swings after four seconds. ``gain`` scales the steering bytes (1 = 40..216)."""
    cfg = load_config().control
    if kp is not None:
        cfg.live_r_kp, cfg.live_r_prog = kp, 0.7
    ctrl, y, heading, late = build_controller(cfg, live=True), 0.028, 0.0, []
    queue = [0.0] * round(delay_s / 0.04)
    for i in range(225):
        near = max(-1.0, min(1.0, -(y / 0.045 + 0.9 * heading)))
        look = max(-1.0, min(1.0, -(0.4 * y / 0.045 + heading)))
        signed = (ctrl.compute(_det(near, look), 0.04).wheel - 50.0) * 2.0
        queue.append(max(-1.0, min(1.0, signed / 100.0 * gain)))
        wheel = queue.pop(0)
        for _ in range(4):  # 25 cm/s, full lock = 11.5 cm radius
            heading += 0.25 * wheel / 0.115 * 0.01
            y += 0.25 * math.sin(heading) * 0.01
        if i >= 100:
            late.append(abs(signed))
    return max(late)


@pytest.mark.parametrize("delay_s", [0.24, 0.28, 0.32])
def test_no_weaving_on_a_straight_with_the_cars_delay(delay_s: float) -> None:
    assert _weave(1.0, delay_s) < 5.0  # (percent of full lock, and still fading)


def test_steering_range_and_gain_that_made_the_car_weave() -> None:
    hw = load_config().hardware
    assert (hw.steering_min_byte, hw.steering_max_byte) == (40, 216)
    assert _weave(1.45, 0.24, kp=75.0) > 50.0  # 0..255 with the old gain: from lock to lock


def _in_right_lock() -> RacingController:
    ctrl = build_controller(ControlConfig(), live=True)
    _drive(ctrl, _det(), 5)
    _drive(ctrl, _det(0.5, 0.9, 0.8), 30)  # 1 s: past the least time of a lock
    assert ctrl._lock_dir == 1
    return ctrl


def test_doubtful_sighting_neither_ends_a_hairpin_nor_turns_the_car_the_other_way() -> None:
    ctrl = _in_right_lock()
    for _ in range(6):
        assert ctrl.compute(_det(-0.8, -0.75, conf=0.35), DT).wheel == pytest.approx(100.0)
        assert ctrl._lock_dir == 1
    _drive(ctrl, _det(-0.1, 0.0, conf=1.0), 3)  # a clear straight lane ends it at once
    assert ctrl._lock_dir == 0


def test_doubtful_sightings_cannot_hold_a_lock_for_ever() -> None:
    ctrl = _in_right_lock()
    _drive(ctrl, _det(0.0, 0.0, conf=0.35), 50)
    assert ctrl._lock_dir == 0


def test_lane_lost_in_a_lock_stops_after_the_short_hold() -> None:
    ctrl = _in_right_lock()
    assert _drive(ctrl, _det(found=False), 11).speed > 0.0
    assert _drive(ctrl, _det(found=False), 3).speed == 0.0


def test_no_commit_beside_the_inner_border_before_the_lane_leans_in() -> None:
    for look, wall, commits in ((-0.05, True, False), (0.20, True, True), (-0.05, False, True)):
        ctrl = build_controller(ControlConfig(), live=True)
        _drive(ctrl, _det(-0.1, look), 5)
        ctrl.compute(_det(-0.1, look, 0.5, wall=wall), DT)
        assert (ctrl.state == "COMMIT") is commits


def test_every_mode_builds_the_same_driver() -> None:
    """The CLI and the web app must not differ in what they hand to the driver."""
    root, seen = Path(__file__).parents[1], {}
    for name in ("web/server.py", "src/cli.py"):
        for node in ast.walk(ast.parse((root / name).read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "build_controller":
                assert [ast.unparse(a) for a in node.args] == ["cfg.control"]
                assert {k.arg for k in node.keywords} <= {"live"}
                seen[name] = seen.get(name, 0) + 1
    assert seen.keys() == {"web/server.py", "src/cli.py"}
