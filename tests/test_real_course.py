"""Regression tests for the failures of the physical runs of 21 Dec 2026 on the pink course."""

from __future__ import annotations

import math
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.benchmark.real_car_check import PINK_COURSE_CAR, run_check
from src.config import ControlConfig, HardwareConfig, SimulatorConfig, VisionConfig, load_config
from src.control.controller import RacingController
from src.hardware.rc_car_adapter import wheel_to_steering_byte
from src.interfaces import CarActuator, ControlCommand, Controller, FramePacket, FrameSource, LaneDetection, LaneDetector
from src.sim.simulator import FPVSimulator
from src.sim.track import load_track
from src.vision.corridor_trace import DASH, SOLID, CorridorGeometry, CorridorTracker, Sweep, Trace, TraceRow
from src.vision.corridor_tracker import CorridorLaneDetector, build_lane_detector

DT = 1.0 / 30.0


def _d(offset: float = 0.0, look: float = 0.0, turn: float = 0.0, found: bool = True) -> LaneDetection:
    return LaneDetection(confidence=0.9 if found else 0.0, found=found, lateral_offset=offset, lookahead=look, turn=turn)


def _drive(c: RacingController, d: LaneDetection, n: int) -> ControlCommand:
    for _ in range(n):
        cmd = c.compute(d, DT)
    return cmd


def _detector(center: float = 160.0) -> CorridorLaneDetector:
    det = CorridorLaneDetector(VisionConfig(real_course=True))
    det._geometry(640, 360)
    det._tracker = CorridorTracker(CorridorGeometry.prior(100.0 / 80.0, -10.0), real_course=True)
    det._line = np.array([(r, center) for r in range(70, 8, -2)], float)
    det._age = 0
    return det


# ---------------------------------------------------------------- vision


def _sweep(side: str, direction: int, row: float, faint: bool) -> Sweep:
    return Sweep(direction, row, 60.0, side, np.zeros((0, 2)), faint)


def test_faint_inner_line_does_not_silence_the_solid_outer_border() -> None:
    det = _detector()
    trace = Trace([TraceRow(float(r), 160.0, dash=160.0, dash_kind=DASH) for r in range(70, 20, -2)])
    outer, faint = _sweep("left", 1, 45.0, False), _sweep("right", 1, 8.0, True)
    alone = det._turn_signal([outer], trace, 0.2, 72)[0]
    both = det._turn_signal([outer, faint], trace, 0.2, 72)[0]
    assert alone > 0.4 and both >= alone
    solid = _sweep("right", 1, 8.0, False)  # a really seen inner apex still decides alone
    assert det._turn_signal([outer, solid], trace, 0.2, 72)[0] < alone


def test_lane_widths_are_not_learned_in_a_bend() -> None:
    det = _detector()
    assert not det._in_bend()
    det.f_offset.update(0.5), det.f_look.update(0.2)  # beside a straight lane: still a straight
    assert not det._in_bend()
    det = _detector()
    det.f_offset.update(0.2), det.f_look.update(0.7)
    assert det._in_bend()
    det = _detector()
    det._bend_dir = -1
    assert det._in_bend()


def _walls(border: np.ndarray, h: int = 100, w: int = 320) -> tuple[np.ndarray, np.ndarray]:
    """Label image with one solid border (label 1) along the given (x, row) points."""
    labels = np.zeros((h, w), np.int32)
    img = np.zeros((h, w), np.uint8)
    cv2.polylines(img, [border.astype(np.int32)], False, 1, 2)
    labels[img > 0] = 1
    return labels, np.array([0, SOLID], np.uint8)


def test_solid_border_hides_the_neighbour_lanes_dashes() -> None:
    det = _detector()
    # own dashes run up the image; the right border next to them, the neighbour lane's dashes behind it
    labels, kinds = _walls(np.array([(260, 99), (215, 50), (172, 19)]))
    own, other = [(158.0, 40.0), (157.0, 30.0), (156.0, 22.0)], [(190.0, 14.0), (212.0, 10.0), (230.0, 7.0)]
    cents = np.array([(0.0, 0.0), (0.0, 0.0), *other])
    accepted = np.array([False, False, True, True, True])
    kinds = np.append(kinds, [DASH] * 3)
    start = [(160.0, 60.0), (160.0, 52.0), (160.0, 44.0)]
    walls = det._wall_shadow(labels, kinds)
    assert det._follow_dashes(start, {99}, labels, cents, accepted) != []  # (without it: hops across)
    assert det._behind_wall(np.array(start[-1]), np.array(other), walls).all()
    assert det._follow_dashes(start, {99}, labels, cents, accepted, walls) == []
    cents[2:] = own
    assert len(det._follow_dashes(start, {99}, labels, cents, accepted, walls)) == 3  # its own lane goes on


def test_wall_shadow_leaves_the_border_itself_and_the_lane_round_the_corner() -> None:
    labels, kinds = _walls(np.array([(230, 99), (200, 50), (319, 44)]))  # inner border of a right corner
    solid, shadow = CorridorLaneDetector._wall_shadow(labels, kinds)
    assert not (solid & shadow).any() and solid.any()  # the corner ridge the sweeps look for stays
    assert shadow[20, 260] and not shadow[80, 260] and not shadow[:, 100].any()
    around = np.array([(230.0, 34.0), (262.0, 32.0)])  # the own lane's dashes past the apex ...
    behind = CorridorLaneDetector._behind_wall
    assert not behind(np.array([190.0, 38.0]), around, (solid, shadow)).any()  # ... are reached round it
    assert behind(np.array([260.0, 90.0]), around, (solid, shadow)).all()
    t0 = time.perf_counter()
    for _ in range(50):
        CorridorLaneDetector._wall_shadow(labels, kinds)
    assert (time.perf_counter() - t0) / 50 < 0.002  # (0.1 ms; generous for a busy test machine)


# -- the line beside the lane taken for its center (runs of 23 Dec 2026)

_DATA = Path(__file__).parent / "data"


def _replay(run: str, frames: tuple[int, ...], repeat: int = 4) -> tuple[CorridorLaneDetector, LaneDetection]:
    """Real camera frames (road band only), each shown a few times."""
    det = build_lane_detector(load_config().vision, live=True)
    for f in frames:
        img = cv2.imread(str(_DATA / f"real_{run}_f{f}.jpg"))
        for _ in range(repeat):
            out = det.detect(img)
    return det, out


@pytest.mark.parametrize("run,frames", [("153544", (100, 130, 160, 195)), ("152816", (178, 185, 200))])
def test_edge_of_the_mat_is_never_the_dashed_center(run: str, frames: tuple[int, ...]) -> None:
    """The car stood at the mat's edge: its shadow became the "dashes" and the outer border the right one."""
    det, out = _replay(run, frames)
    trace = det.debug_state["trace"]
    assert out.found and trace.n_left >= 25 and trace.n_right <= 6  # the solid line is the LEFT border
    assert out.lateral_offset > 0.8 and out.lookahead > 0.4  # the lane lies to the right
    s = det.debug_state
    for t in trace.rows:  # no center dash with the floor beside it
        if t.dash_kind == DASH:
            assert not det._off_mat(t.dash, t.row)
    assert s["kinds"][s["labels"][60, 170:200]].tolist().count(DASH) == 0


@pytest.mark.parametrize("run,frame", [("153421", 440), ("153624", 155), ("153624", 335)])
def test_center_and_drawn_line_are_on_the_dashes(run: str, frame: int) -> None:
    det, out = _replay(run, (frame,), 6)
    trace = det.debug_state["trace"]
    assert trace.n_true_dash_rows >= 8 and trace.mismatches <= 2 and not trace.shifted
    pts, w = np.array(out.centerline_points, float), 640.0
    pts = pts[np.argsort(pts[:, 1])]
    dash = np.array([p for p in out.dash_points if pts[0, 1] <= p[1] <= pts[-1, 1]], float)
    assert np.median(abs(np.interp(dash[:, 1], pts[:, 1], pts[:, 0]) - dash[:, 0])) < 0.02 * w


def test_drawn_line_does_not_trail_behind_a_turning_car() -> None:
    """153421 f440: the overlay showed the line beside the dashes it was really measured on."""
    det = build_lane_detector(load_config().vision, live=True)
    a = cv2.imread(str(_DATA / "real_153421_f440.jpg"))
    for _ in range(6):
        det.detect(a)
    for shift in (30, 60, 90):
        out = det.detect(np.roll(a, shift, axis=1))
    pts = np.array(out.centerline_points, float)
    pts = pts[np.argsort(pts[:, 1])]
    near = [p for p in out.dash_points if p[1] > 290]
    assert near and all(abs(np.interp(y, pts[:, 1], pts[:, 0]) - x) < 15 for x, y in near)


@pytest.mark.parametrize("gap", [False, True])
def test_solid_center_counts_as_mismatch_and_is_left_for_the_dashes(gap: bool) -> None:
    det = _detector(center=100.0)
    det._mat, det._trust, det._acquired = None, 6, True  # even while a sideways hop is ruled out
    geo, rows = det._tracker.geometry, np.arange(70, 8, -2)
    crossings = []
    for r in rows.tolist():
        dash = 100.0 + geo.hl(r)
        line = [(100.0, SOLID, 1), (dash + geo.hr(r), SOLID, 2)]
        if (r // 10) % 2 == 0 and not (gap and r > 40):
            line.insert(1, (dash, DASH, 3 + r // 20))
        crossings.append(tuple(list(v) for v in zip(*line)))
    stuck = Trace([TraceRow(float(r), 100.0, dash=100.0, dash_kind=SOLID) for r in rows[:6]])
    assert stuck.mismatches == 6 and stuck.near_mismatches(0.0) == 6 and not stuck.consistent()
    trace = det._trace_corridor(rows, crossings, fresh=False)
    assert trace is not None and trace.n_true_dash_rows >= 6 and trace.mismatches == 0
    assert not trace.shifted and trace.rows[-1].center == pytest.approx(100.0 + geo.hl(trace.rows[-1].row), abs=6.0)


@pytest.mark.parametrize("bend", [1, -1])
def test_outer_border_of_a_bend_never_becomes_the_inner_one(bend: int) -> None:
    """151436 f999-1025, 151059 f248-266: the only line in view, across the image, changed its side."""
    det = _detector()
    det._mat, det._acquired, det._trust, det._bend_dir = None, True, 6, bend
    geo, rows = det._tracker.geometry, np.arange(70, 8, -2)
    line = np.interp(rows, [8, 70], [160.0 + 150.0 * bend, 160.0 - 50.0 * bend])  # near: on the outer side
    crossings = [([float(x)], [SOLID], [1]) for x in line]
    side = [geo.hr(r) if bend > 0 else -geo.hl(r) for r in rows.tolist()]  # as if it were the inner border
    det._line = np.column_stack([rows, line - side]).astype(float)
    trace = det._trace_corridor(rows, crossings, fresh=False)
    outer, inner = (trace.n_left, trace.n_right) if bend > 0 else (trace.n_right, trace.n_left)
    assert outer >= 4 and inner == 0
    assert (trace.rows[0].center - line[0]) * bend > 0.0  # the lane is on the inside of that line


def test_corner_is_seen_although_dashes_take_the_borders_place_past_it() -> None:
    """The left border turns left; round the bend the scanlines meet the centre dashes instead of it."""
    labels = np.zeros((80, 320), np.int32)
    labels[40:80, 99:102] = 1  # the border comes up ...
    labels[38:41, 20:102] = 1  # ... and turns left
    kinds = np.array([0, SOLID, DASH])
    solid = [TraceRow(float(r), 160.0, left=100.0, left_kind=SOLID, left_label=1) for r in range(78, 40, -2)]
    past = [TraceRow(float(r), 160.0, left=70.0, left_kind=DASH, left_label=2) for r in (34, 32, 30)]
    tracker = CorridorTracker(CorridorGeometry.prior(100.0 / 80.0, -10.0), real_course=True)
    for rows in (solid, solid + past):
        found = tracker.sweeps(Trace(rows), labels, kinds)
        assert [(s.side, s.direction) for s in found] == [("left", -1)]


@pytest.mark.parametrize("bend,side", [(1, "left"), (-1, "right")])
def test_lane_out_of_view_is_picked_up_from_the_outer_border_of_the_bend(bend: int, side: str) -> None:
    """Only one long line is left, too far from last frame's lane to continue it."""
    rows = np.arange(70, 8, -2)
    crossings = [([160.0 + bend * (70 - r) * 0.5], [SOLID], [1]) for r in rows.tolist()]
    det = _detector(center=160.0 + bend * 400.0)
    assert det._trace_corridor(rows, crossings, fresh=False) is None  # no bend known
    det._bend_dir = bend
    assert det._trace_corridor(rows, crossings, fresh=False) is None  # lane never acquired: a floor edge
    det._acquired = True
    trace = det._trace_corridor(rows, crossings, fresh=False)
    assert trace is not None and getattr(trace, f"n_{side}") >= 4
    assert (trace.rows[0].center - 160.0) * bend > 30.0
    assert det._on_outer_border(trace)


def test_real_car_presets_apply_only_to_the_real_car() -> None:
    cfg = load_config()
    sim, real = build_lane_detector(cfg.vision), build_lane_detector(cfg.vision, live=True)
    assert (sim.cfg.turn_far_q, sim.cfg.wall_cap) == (cfg.vision.turn_far_q, cfg.vision.wall_cap)
    assert (real.cfg.turn_far_q, real.cfg.wall_cap) == (cfg.vision.live_turn_far_q, cfg.vision.live_wall_cap)
    a, b = RacingController(cfg.control), RacingController(cfg.control, live=True)
    assert a._p("r_kp", 0) == cfg.control.r_kp and b._p("r_kp", 0) == cfg.control.live_r_kp
    assert not sim.cfg.real_course and real.cfg.real_course
    assert b._p("r_lock_min_s", 0) == 0.48


# ---------------------------------------------------------------- controller


def test_corner_lock_keeps_full_lock_for_its_minimum_time() -> None:
    cfg = ControlConfig()
    c = RacingController(cfg, live=True)
    _drive(c, _d(), 10)
    _drive(c, _d(0.2, 0.8, 0.6), 5)
    assert c.state == "LOCK"
    dashes = replace(_d(0.0, 0.1, 0.0), detection_mode="dash")
    cmd = _drive(c, dashes, 4)  # the first dashes past the apex already look like the exit
    assert c.state == "LOCK" and cmd.wheel == 100.0
    _drive(c, dashes, math.ceil(cfg.live_r_lock_min_s / DT))
    assert c.state != "LOCK"
    # ... but a corner the other way takes over at once
    c = RacingController(cfg, live=True)
    _drive(c, _d(), 10)
    _drive(c, _d(0.2, 0.8, 0.6), 5)
    cmd = _drive(c, _d(-0.2, -0.8, -0.6), 5)
    assert cmd.wheel == 0.0


def test_lane_lost_in_a_turn_holds_that_turns_extreme_wheel() -> None:
    cfg = ControlConfig()
    for sign, wheel in ((1, 100.0), (-1, 0.0)):
        c = RacingController(cfg, live=True)
        _drive(c, _d(), 10)
        _drive(c, _d(0.2 * sign, 0.8 * sign, 0.6 * sign), 25)
        _drive(c, _d(0.0, 0.0, 0.0), 5)  # unwinding when the lane disappears
        cmd = _drive(c, _d(found=False), 4)
        assert cmd.wheel == wheel and cmd.speed == cfg.r_lost_speed and c.state == "LOST_HOLD"
        cmd = _drive(c, _d(found=False), math.ceil(cfg.r_lost_hold_s / DT) + 1)
        assert cmd.speed == 0.0 and cmd.safety_stop and c._peak == 0.0 and c._lock_dir == 0


def test_lane_lost_on_a_straight_never_yanks_the_wheel() -> None:
    c = RacingController(ControlConfig(), live=True)
    _drive(c, _d(0.2, 0.8, 0.6), 25)
    _drive(c, _d(), 30)  # one second of straight: that turn is forgotten
    before = c.compute(_d(), DT).wheel
    assert abs(_drive(c, _d(found=False), 8).wheel - before) < 1.0


# -- straights, corners and their exits (runs of 23 Dec 2026)


def test_no_outside_swing_before_a_corner() -> None:
    """23 Dec: the car swung to W = 25 % / 0 % on straights to set up the next corner, and left the mat."""
    names = [f for f in ControlConfig.__dataclass_fields__]
    assert not [n for n in names if "approach" in n or "outside" in n or "lock_edge" in n or "recenter" in n]
    for cue in (0.0, 0.1, 0.2, 0.35):  # a right corner coming nearer, the car in the middle of the lane
        c = RacingController(ControlConfig(), live=True)
        wheels = [c.compute(_d(0.0, 0.25 * cue, cue), DT).wheel for _ in range(45)]
        assert min(wheels) >= 49.5  # never to the left first
    c = RacingController(ControlConfig(), live=True)
    fast = _drive(c, _d(), 45).speed
    assert _drive(c, _d(0.0, 0.05, 0.25), 3).speed < 0.7 * fast  # it brakes instead


def test_straight_steering_is_calm() -> None:
    c = RacingController(ControlConfig(), live=True)
    _drive(c, _d(), 45)
    for i in range(90):  # an offset of a quarter lane, noisy as on the car
        noise = 0.04 * (-1) ** i
        w = c.compute(_d(0.2 + noise, 0.08 + noise), DT).wheel
        assert 50.0 <= w <= 72.0
        assert abs(c.terms["d"]) <= 30.0


def test_corner_gets_full_lock_and_lets_go_on_the_straight() -> None:
    c = RacingController(ControlConfig(), live=True)
    _drive(c, _d(), 45)
    _drive(c, _d(0.1, 0.5, 0.6), 4)
    assert c.state == "LOCK" and c._wheel_signed == pytest.approx(100.0)
    _drive(c, _d(0.6, 0.9, 0.4), 30)
    assert c.state == "LOCK"
    assert _drive(c, replace(_d(0.4, 0.15), detection_mode="dash"), 6).wheel < 75.0 and c.state == "TRACK"


def test_lost_lane_stops_after_the_short_hold_and_forgets_the_lock() -> None:
    """151219 f1985-2010: the wheel stayed at 100 % for a second after the lane had gone."""
    c = RacingController(ControlConfig(), live=True)
    _drive(c, _d(), 10)
    _drive(c, _d(0.6, 0.9, 0.9), 20)
    held = _drive(c, _d(found=False), 11)
    assert held.wheel == pytest.approx(100.0) and 0.0 < held.speed <= 5.0
    cmd = _drive(c, _d(found=False), 3)
    assert cmd.safety_stop and cmd.speed == 0.0 and c._lock_dir == 0
    assert _drive(c, _d(found=False), 10).wheel == pytest.approx(50.0)


# ---------------------------------------------------------------- hardware, loop timing, recorder


@pytest.mark.parametrize("trim", [-12.0, -8.0, 0.0, 10.0])
def test_trim_keeps_both_full_locks(trim: float) -> None:
    cfg = HardwareConfig(steering_trim=trim)
    assert wheel_to_steering_byte(0.0, cfg) == 0x40 and wheel_to_steering_byte(100.0, cfg) == 0xC0
    assert wheel_to_steering_byte(50.0, cfg) == round(128 + trim * 64 / 50)
    b = [wheel_to_steering_byte(w, cfg) for w in range(101)]
    assert b == sorted(b)


def test_process_opts_out_of_windows_power_throttling() -> None:
    from src import realtime

    old = sys.getswitchinterval()
    try:
        assert realtime.boost_process() is (sys.platform == "win32")
        assert sys.getswitchinterval() == pytest.approx(realtime.SWITCH_INTERVAL_S)
    finally:
        sys.setswitchinterval(old)
    status = realtime.power_status()
    assert status is None or set(status) == {"on_battery", "charge_pct"}


class _PacedSource(FrameSource):
    def __init__(self, gaps: list[float]) -> None:
        self.gaps, self.i = gaps, 0

    def open(self) -> None: ...

    def close(self) -> None: ...

    def read(self):
        if self.i >= len(self.gaps):
            return None
        time.sleep(self.gaps[self.i])
        self.i += 1
        return FramePacket(np.zeros((90, 160, 3), np.uint8), self.i - 1, self.i / 25.0, 25.0,
                           received=time.perf_counter())

    @property
    def fps(self) -> float:
        return 25.0

    @property
    def frame_size(self) -> tuple[int, int]:
        return 160, 90


def test_live_loop_integrates_the_time_that_really_passed(monkeypatch) -> None:
    import src.pipeline as pipeline

    monkeypatch.setattr(pipeline, "boost_process", lambda: False)
    monkeypatch.setattr(pipeline, "boost_thread", lambda: False)
    dts: list[float] = []

    class Det(LaneDetector):
        def detect(self, frame):
            return _d()

        def reset(self) -> None: ...

    class Ctl(Controller):
        def compute(self, detection, dt):
            dts.append(dt)
            return ControlCommand(50.0, 0.0)

        def reset(self) -> None: ...

    class Act(CarActuator):
        def send(self, command) -> None: ...

        def stop(self) -> None: ...

    pipeline.AutonomousPipeline(source=_PacedSource([0.0, 0.03, 0.12, 0.5]), detector=Det(), controller=Ctl(),
                                actuator=Act(), config=load_config(), record=False, async_post=True).run()
    assert dts[2] == pytest.approx(0.12, abs=0.04)     # a slow camera frame counts fully
    assert dts[3] == pipeline.MAX_LIVE_DT_S            # a stall does not


def test_overlay_is_never_older_than_its_limit(monkeypatch) -> None:
    """Runs of 21 Dec: with a steady backlog the overlay froze on its first picture for minutes."""
    import src.pipeline as pipeline

    drawn: list[int] = []

    def render(packet, *_a):
        drawn.append(packet.frame_index)
        time.sleep(0.03)
        return packet.frame

    post = pipeline._PostProcessor(render, None, None, max_queue=0, reuse_overlays=True, max_backlog=1,
                                   max_redraw_hz=0.0)
    frame = np.zeros((4, 4, 3), np.uint8)
    for i in range(400):
        post.submit(FramePacket(frame, i, i / 25.0, 25.0), _d(), ControlCommand(50.0, 0.0), {})
        time.sleep(0.002)
    post.close()
    assert len(drawn) >= 3  # 0.8 s of permanent backlog: redrawn at least every 0.2 s


def test_recording_is_h264_downscaled_and_frame_exact(tmp_path: Path) -> None:
    from src.recording.video_writer import H264PipeWriter, ffmpeg_available, output_size

    assert output_size((1280, 720)) == (960, 540) and output_size((640, 360)) == (640, 360)
    if not ffmpeg_available():
        pytest.skip("no bundled ffmpeg")
    w = H264PipeWriter(tmp_path / "v.mp4", 25.0, output_size((1280, 720)))
    for i in range(37):
        w.write(np.full((720, 1280, 3), 5 * i, np.uint8))
    w.release()
    cap = cv2.VideoCapture(str(tmp_path / "v.mp4"))
    assert int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == 960 and cap.get(cv2.CAP_PROP_FPS) == pytest.approx(25.0)
    assert int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little") in (b"avc1", b"h264", b"H264")
    n = 0
    while cap.read()[0]:
        n += 1
    cap.release()
    assert n == 37


# ---------------------------------------------------------------- the course itself


@pytest.mark.parametrize("track,pace,delay,metres", [("pink_course", (148, 152), 7, 4.6),
                                                     ("pink_loop", (148, 164), 7, 5.6)])
def test_emulated_real_car_laps_without_swerving(track: str, pace: tuple[int, int], delay: int, metres: float) -> None:
    """Real mats, measured turning circle, 0.24 s of delay: inside the lane, calm on the straights."""
    seen: list[tuple[float, float, float]] = []
    r = run_check(load_config(), track, None, replace(PINK_COURSE_CAR, delay_frames=delay),
                  duration_sec=23.0, seed=4, throttle=pace, live_camera=True,
                  on_step=lambda emu, det, ctl, d, c: seen.append((c.wheel, d.lookahead, d.turn)))
    assert r.off_track == 0 and r.longest_halt_s == 0.0 and r.progress_m > metres
    first = [w for w, look, turn in seen[10:45]]  # the first straight, up to its corner
    assert max(first[:20]) - min(first[:20]) < 12.0 and min(first) > 35.0


def _drive_clip(name: str) -> list[tuple]:
    detector, driver = build_lane_detector(VisionConfig(), live=True), RacingController(ControlConfig(), live=True)
    video, out = cv2.VideoCapture(str(_DATA / name)), []
    while (got := video.read())[0]:
        det = detector.detect(got[1])
        out.append((det, driver.compute(det, 0.04).wheel))
    video.release()
    return out


@pytest.mark.parametrize("clip,start", [("hairpin_right_side.mp4", 33), ("hairpin_left_side.mp4", 28)])
def test_one_border_across_the_picture_keeps_full_lock_round_the_hairpin(clip: str, start: int) -> None:
    """Half way round, the outer border is the only line in view and crosses the whole picture. It was taken
    for both borders of a lane straight ahead: the wheel opened, or even turned left, and the car ran off."""
    run = _drive_clip(clip)
    assert len(run) >= 50
    assert min(wheel for _, wheel in run[start:]) >= 95.0
    seen = [det for det, _ in run[start:] if det.found]
    assert sum(det.outer_ahead_right for det in seen) >= 5
    assert all(det.lookahead > 0.2 for det in seen)


@pytest.mark.parametrize("d", [1, -1])
def test_lock_is_kept_while_the_car_faces_the_outer_border(d: int) -> None:
    def frames(facing: bool, n: int) -> list[float]:
        driver = RacingController(ControlConfig(), live=True)
        for _ in range(25):
            driver.compute(LaneDetection(found=True, confidence=1.0, lookahead=0.9 * d, lateral_offset=0.4 * d,
                                         turn=0.8 * d, detection_mode="dash"), 0.04)
        side = {"outer_ahead_right" if d > 0 else "outer_ahead_left": facing}
        out = LaneDetection(found=True, confidence=1.0, lookahead=0.1 * d, lateral_offset=0.0, detection_mode="dash",
                            **side)
        return [(driver.compute(out, 0.04).wheel - 50.0) * d for _ in range(n)]

    assert min(frames(True, 15)) >= 45.0
    assert frames(True, 40)[-1] < 30.0  # (never for good)
    assert frames(False, 15)[-1] < 30.0


def test_track_with_drawn_borders_is_judged_by_those_borders() -> None:
    track = load_track("config/tracks/pink_hairpins.yaml")
    assert track.borders_m is not None
    sim = FPVSimulator("config/tracks/pink_hairpins.yaml", SimulatorConfig(), duration_sec=2.0, theme_override="pink")
    sim.open()
    packet = sim.read()
    sim.close()
    assert packet is not None and build_lane_detector(VisionConfig()).detect(packet.frame) is not None
    middle = track.centerline_m[::20]
    inside = [track.in_lane(float(x), float(y), 0.0) for x, y in middle]
    assert np.mean(inside) > 0.97
    outer = np.asarray(track.borders_m[0], float)
    centre = middle.mean(axis=0)
    away = centre + 1.15 * (outer - centre)
    far = away[np.linalg.norm(outer - centre, axis=1) > 0.9 * np.linalg.norm(outer - centre, axis=1).max()]
    assert len(far) and not any(track.in_lane(float(x), float(y), 0.0) for x, y in far)


def test_a_mark_beside_the_hairpin_does_not_turn_its_outer_border_into_the_inner_one() -> None:
    """28 Dec 2026: a small mark on the mat outside the right hairpin passed for a dash, the outer (left) border
    for the right one, and the car steered left in the middle of the turn."""
    det = build_lane_detector(load_config().vision, live=True)
    det._tracker = SimpleNamespace(geometry=CorridorGeometry.prior(4.0, -10.0))
    rows = range(60, 30, -2)
    det._outer_line = (1, np.array([(float(r), 200.0 - r) for r in reversed(rows)]))

    def seen(shift: float, dashes: int) -> Trace:
        return Trace([TraceRow(float(r), 40.0, right=200.0 - r + shift, right_kind=SOLID, right_label=1, dash=40.0,
                               dash_kind=DASH, dash_label=2 + i % dashes) for i, r in enumerate(rows)])

    assert det._swaps_border(seen(6.0, 1))        # the same line in the other role, one "dash"
    assert not det._swaps_border(seen(6.0, 2))    # two dashes: the lane is back
    assert not det._swaps_border(seen(150.0, 1))  # another line
    det._outer_line = None
    assert not det._swaps_border(seen(6.0, 1))
