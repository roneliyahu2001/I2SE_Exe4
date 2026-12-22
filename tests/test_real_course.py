"""Regression tests for the failures of the physical runs of 21 Dec 2026 on the pink course."""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.benchmark.real_car_check import PINK_COURSE, PINK_COURSE_CAR, run_check, with_stack
from src.config import ControlConfig, HardwareConfig, VisionConfig, load_config
from src.control.controller import RacingController
from src.hardware.rc_car_adapter import wheel_to_steering_byte
from src.interfaces import CarActuator, ControlCommand, Controller, FramePacket, FrameSource, LaneDetection, LaneDetector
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
    cmd = _drive(c, _d(0.0, 0.1, 0.0), 4)  # the first dashes past the apex already look like the exit
    assert c.state == "LOCK" and cmd.wheel == 100.0
    _drive(c, _d(0.0, 0.1, 0.0), math.ceil(cfg.live_r_lock_min_s / DT))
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
        cmd = _drive(c, _d(found=False), math.ceil(cfg.live_r_lost_hold_s / DT) + 1)
        assert cmd.speed == 0.0 and cmd.safety_stop and c._peak == 0.0 and c._lock_dir == 0


def test_lane_lost_on_a_straight_never_yanks_the_wheel() -> None:
    c = RacingController(ControlConfig(), live=True)
    _drive(c, _d(0.2, 0.8, 0.6), 25)
    _drive(c, _d(), 30)  # one second of straight: that turn is forgotten
    before = c.compute(_d(), DT).wheel
    assert abs(_drive(c, _d(found=False), 8).wheel - before) < 1.0


def test_wide_turning_car_enters_a_hairpin_from_the_outside() -> None:
    straight, corner = RacingController(ControlConfig(), live=True), RacingController(ControlConfig(), live=True)
    a = _drive(straight, _d(), 15).wheel
    b = _drive(corner, _d(0.0, 0.1, 0.2), 15).wheel  # right corner seen, not yet there
    assert b < a - 3.0  # swings out to the left first
    corner = RacingController(ControlConfig(), live=True)
    corner._loop_dir = 2.0  # a clockwise course: on straights the car already keeps to the left
    assert _drive(corner, _d(), 15).wheel < a - 3.0


def test_loop_direction_is_learned_from_full_turns() -> None:
    c = RacingController(ControlConfig(), live=True)
    _drive(c, _d(), 10)
    _drive(c, _d(-0.2, -0.8, -0.6), 30)
    assert c._loop_dir < -0.3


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


def test_emulated_real_car_drives_through_the_hairpin_that_failed() -> None:
    """Real mat, real turning circle, 7 frames of delay: past the first hairpin inside the lane."""
    r = run_check(with_stack(load_config(), "racing"), PINK_COURSE, None, PINK_COURSE_CAR, duration_sec=23.0, seed=4,
                  live_camera=True)
    assert r.off_track == 0 and r.longest_halt_s == 0.0 and r.progress_m > 4.6
