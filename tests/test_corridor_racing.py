"""Corridor tracker, racing controller, actuation upgrades, emulator and CV debug view."""

from __future__ import annotations

import copy
import math
import shutil
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.benchmark.real_car_check import CHECK_THROTTLE, CarModel, CheckResult, RealCarEmulator, run_check, with_stack
from src.config import DEFAULT_CONFIG_PATH, ControlConfig, HardwareConfig, SimulatorConfig, VisionConfig, load_config
from src.control.controller import AutonomousController, RacingController, build_controller
from src.hardware.live_stream import _LatestFrameSource
from src.hardware.rc_car_adapter import (
    MockTransport,
    RCCarAdapter,
    command_to_packet,
    speed_to_throttle_byte,
    validate_throttle_range,
    wheel_to_steering_byte,
)
from src.interfaces import ControlCommand, FramePacket, LaneDetection
from src.sim.simulator import FPVSimulator
from src.vision.corridor_tracker import (
    KIND_DASH,
    KIND_SOLID,
    CorridorLaneDetector,
    SignalFilter,
    _Blob,
    add_faint_dashes,
    build_lane_detector,
    extract_thin_lines,
)
from src.vision.corridor_trace import (
    AMBIGUOUS,
    DASH,
    SOLID,
    CorridorGeometry,
    CorridorTracker,
    Trace,
    TraceRow,
)
from src.vision.cv_debug import render_cv_debug
from src.vision.lane_detector import PolarityAdaptiveLaneDetector
from web.server import create_app

DT = 1.0 / 30.0


def _first_frames(theme: str, n: int = 8, track: str = "oval") -> list[np.ndarray]:
    sim = FPVSimulator(f"config/tracks/{track}.yaml", SimulatorConfig(), duration_sec=5.0, theme_override=theme, seed=3)
    sim.open()
    frames = [sim.read().frame for _ in range(n)]
    sim.close()
    return frames


# ---------------------------------------------------------------- vision


@pytest.mark.parametrize("theme,expected", [("dark_mat", "dark"), ("white_board", "light"), ("pink_mat", "pink")])
def test_tracker_finds_centred_lane_on_every_theme(theme: str, expected: str) -> None:
    det = CorridorLaneDetector(VisionConfig())
    for frame in _first_frames(theme):
        d = det.detect(frame)
    assert d.found and d.theme == expected
    assert d.confidence > 0.4
    assert abs(d.lateral_offset) < 0.3  # the car starts on the centre line
    kinds = det.debug_state["kinds"]
    assert np.count_nonzero(kinds == KIND_DASH) >= 1
    if theme != "dark_mat":  # the dark mat's borders are coloured curbs, not white solid lines
        assert np.count_nonzero(kinds == KIND_SOLID) >= 1


def test_bare_floor_and_hand_are_rejected() -> None:
    rng = np.random.default_rng(0)
    grey = np.clip(rng.normal(95, 8, (360, 640, 1)), 0, 255).astype(np.uint8).repeat(3, axis=2)
    det = CorridorLaneDetector(VisionConfig())
    assert not any(det.detect(grey).found for _ in range(30))
    # skin tones cover the pink hue band widely: hue spread rejects them once the theme is pink
    cfg = VisionConfig(theme="pink")
    hsv = np.zeros((360, 640, 3), np.uint8)
    hsv[..., 0] = np.linspace(-38, 8, 640).astype(int) % 180
    hsv[..., 1], hsv[..., 2] = 120, 170
    det = CorridorLaneDetector(cfg)
    d = det.detect(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))
    assert not d.found and "hue_iqr" in det.debug_state["reject"]


def test_single_edge_never_starts_tracking() -> None:
    """One long edge on a light floor is not a lane (no dashes, no second border)."""
    img = np.full((360, 640, 3), 200, np.uint8)
    cv2.line(img, (200, 359), (330, 190), (20, 20, 20), 7)
    det = CorridorLaneDetector(VisionConfig(theme="light"))
    assert not any(det.detect(img).found for _ in range(10))


def test_thin_line_extractor_keeps_lines_and_drops_blobs() -> None:
    img = np.full((100, 320), 200, np.uint8)
    img[:, 100:105] = 30
    img[20:80, 200:260] = 30
    mask, _, _ = extract_thin_lines(img, 11, 18.0, 0.22)
    assert mask[50, 102] and not mask[50, 230] and not mask[50, 40]


def test_signal_filter_damps_one_frame_spikes() -> None:
    f = SignalFilter(alpha=0.65, gate=0.35)
    for _ in range(10):
        f.update(0.0)
    assert abs(f.update(1.0)) < 0.3


def test_detector_and_controller_factories() -> None:
    assert isinstance(build_lane_detector(VisionConfig(detector="bev")), PolarityAdaptiveLaneDetector)
    live = build_lane_detector(VisionConfig(detector="corridor"), live=True)
    assert isinstance(live, CorridorLaneDetector) and live.cfg.horizon == VisionConfig().live_horizon
    assert isinstance(build_controller(ControlConfig(controller="classic")), AutonomousController)
    assert isinstance(build_controller(ControlConfig(controller="racing")), RacingController)


# ---------------------------------------------------------------- controller


def _d(near: float = 0.0, look: float = 0.0, turn: float = 0.0, found: bool = True) -> LaneDetection:
    return LaneDetection(lateral_offset=near, lookahead=look, turn=turn, found=found, confidence=0.9 if found else 0.0)


def _drive(c: RacingController, det: LaneDetection, n: int) -> ControlCommand:
    for _ in range(n):
        cmd = c.compute(det, DT)
        assert 0.0 <= cmd.wheel <= 100.0 and 0.0 <= cmd.speed <= 100.0
    return cmd


def test_racing_controller_start_confirm_straight_and_direction() -> None:
    c = RacingController(ControlConfig())
    assert c.compute(_d(), DT).speed == 0.0 and c.compute(_d(), DT).speed == 0.0
    cmd = _drive(c, _d(), 40)
    assert cmd.speed == pytest.approx(100.0) and cmd.wheel == pytest.approx(50.0)
    assert _drive(c, _d(0.2, 0.2), 5).wheel > 55.0
    assert _drive(c, _d(-0.3, -0.3), 10).wheel < 45.0


def test_racing_controller_corner_lock_and_brake() -> None:
    cfg = ControlConfig()
    c = RacingController(cfg)
    _drive(c, _d(), 30)
    cmd = _drive(c, _d(0.3, 0.8, 0.6), 6)
    assert c.state == "LOCK" and cmd.wheel == 100.0 and cmd.speed <= cfg.r_min_speed
    _drive(c, _d(0.0, 0.1, 0.0), 4)
    assert c.state != "LOCK"


def test_racing_controller_dropout_holds_then_stops_then_reconfirms() -> None:
    c = RacingController(ControlConfig())
    _drive(c, _d(), 20)
    assert c.compute(_d(found=False), DT).speed == pytest.approx(1.0)
    cmd = _drive(c, _d(found=False), math.ceil(0.4 / DT) + 2)
    assert cmd.speed == 0.0 and cmd.safety_stop
    assert c.compute(_d(), DT).speed == 0.0


def test_live_gains_are_overrides_and_dial_is_live() -> None:
    cfg = ControlConfig(live_r_max_speed=50.0)
    c = RacingController(cfg, live=True)
    assert _drive(c, _d(), 60).speed == pytest.approx(cfg.live_r_max_speed)
    cfg.autonomous_speed_scale = 50.0
    assert c.compute(_d(), DT).speed == pytest.approx(cfg.live_r_max_speed / 2)


# ---------------------------------------------------------------- actuation


def test_steer_boost_deadzone_and_bounds() -> None:
    cfg = HardwareConfig(steer_throttle_boost=4)
    t = cfg.throttle_byte_offset
    base = speed_to_throttle_byte(50, cfg)
    assert command_to_packet(ControlCommand(50, 50), cfg)[t] == base
    assert command_to_packet(ControlCommand(100, 50), cfg)[t] == base + 4
    assert command_to_packet(ControlCommand(25, 50), cfg)[t] == base + 2
    assert command_to_packet(ControlCommand(100, 0), cfg)[t] == cfg.throttle_stop_byte  # never at standstill
    hot = HardwareConfig(throttle_max_byte=0xFF, steer_throttle_boost=0x20)
    assert command_to_packet(ControlCommand(100, 100), hot)[t] == 0xFF
    dz = HardwareConfig(steer_deadzone=10)
    assert wheel_to_steering_byte(50, dz) == dz.steering_center_byte
    assert wheel_to_steering_byte(51, dz) >= dz.steering_center_byte + 10
    assert wheel_to_steering_byte(100, dz) == dz.steering_max_byte


def test_throttle_range_is_validated_and_applies_live() -> None:
    cfg = HardwareConfig()
    assert (cfg.throttle_min_move_byte, cfg.throttle_max_byte) == (0x94, 0x98)
    for lo, hi in ((0x7F, 0x98), (0x94, 0x100), (0x99, 0x98)):
        with pytest.raises(ValueError):
            validate_throttle_range(lo, hi, cfg)
    tr = MockTransport()
    a = RCCarAdapter(cfg, transport=tr)
    a.send(ControlCommand(wheel=50, speed=100))
    assert tr.snapshot()[-1][1][cfg.throttle_byte_offset] == 0x98
    a.set_throttle_range(0x96, 0xA0)
    assert tr.snapshot()[-1][1][cfg.throttle_byte_offset] == 0xA0
    a.emergency_stop()
    a.set_throttle_range(0x96, 0xB0)
    assert tr.snapshot()[-1][1][cfg.throttle_byte_offset] == cfg.throttle_stop_byte


# ---------------------------------------------------------------- latency


def test_read_frame_wakes_on_publish_not_on_a_timer() -> None:
    import inspect

    src = inspect.getsource(_LatestFrameSource.read_frame if hasattr(_LatestFrameSource, "read_frame") else _LatestFrameSource)
    assert "sleep" not in src and "_cond.wait" in src


# ---------------------------------------------------------------- emulator


def test_emulator_models_the_physical_car() -> None:
    cfg = load_config()
    cfg.hardware.throttle_min_move_byte, cfg.hardware.throttle_max_byte = CHECK_THROTTLE
    emu = RealCarEmulator(cfg, "oval", duration_sec=1.0, car=CarModel(delay_frames=0))
    move = lambda w, s: emu.packet_to_motion(command_to_packet(ControlCommand(w, s), cfg.hardware))  # noqa: E731
    assert move(55, 50).wheel == 50.0  # inside the servo deadband
    assert move(100, 50).wheel == 100.0
    assert move(50, 0).speed == 0.0
    assert 0.0 < move(100, 50).speed < move(50, 50).speed  # full lock costs speed
    emu.car.breakaway_byte = 0xA0
    emu.open()
    emu.send(ControlCommand(50, 50))
    assert emu.stalled_frames == 1


@pytest.mark.parametrize("stack", ["classic", "racing"])
def test_clean_run_with_real_car_delay(stack: str) -> None:
    """~200 ms loop delay on the oval: both selectable stacks stay in lane and keep rolling."""
    r = run_check(with_stack(load_config(), stack), "oval", "dark_mat", CarModel(delay_frames=6), duration_sec=12.0)
    assert r.off_track == 0 and r.stalled_frames == 0 and r.progress_m > 2.0


# ---------------------------------------------------------------- CV debug view


def test_cv_debug_renderer_handles_every_state() -> None:
    assert render_cv_debug(None).shape == (160, 320, 3)
    det = CorridorLaneDetector(VisionConfig())
    for f in _first_frames("pink_mat", 5):
        det.detect(f)
    img = render_cv_debug(det.debug_state)
    assert img.shape == (160, 320, 3) and len(np.unique(img.reshape(-1, 3), axis=0)) > 4
    det.detect(np.zeros((360, 640, 3), np.uint8))
    assert render_cv_debug(det.debug_state).shape == (160, 320, 3)


def _app(tmp_path: Path):
    cfg_path = tmp_path / "default.yaml"
    shutil.copy2(DEFAULT_CONFIG_PATH, cfg_path)
    (tmp_path / "runs").mkdir()
    cfg = load_config(cfg_path)
    cfg.hardware.throttle_min_move_byte, cfg.hardware.throttle_max_byte = 0x94, 0x98  # not the live calibration
    cfg.vision.detector, cfg.control.controller = "bev", "classic"
    return create_app(cfg=cfg, config_path=cfg_path, runs_root=tmp_path / "runs")


def _wait(cond, timeout: float = 3.0) -> bool:
    end = time.perf_counter() + timeout
    while time.perf_counter() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


def test_cv_debug_ws_renders_only_while_watched_and_shuts_down(tmp_path: Path) -> None:
    app = _app(tmp_path)
    s = app.state.session
    frame = _first_frames("pink_mat", 1)[0]

    def push(i: int) -> None:
        s._on_frame(FramePacket(frame=frame, frame_index=i, timestamp_sec=i / 30, fps=30.0), frame,
                    LaneDetection(confidence=0.9), ControlCommand())

    with TestClient(app) as client:
        for i in range(5):
            push(i)
        assert s.cv_view.rendered == 0 and s.cv_view._thread is None  # nobody watching: no work at all
        with client.websocket_connect("/ws/stream?view=cv_debug") as ws:
            ws.send_text("next")
            assert _wait(lambda: s.cv_view.active)
            stop = threading.Event()

            def feed() -> None:
                i = 10
                while not stop.is_set():
                    push(i)
                    i += 1
                    time.sleep(0.02)

            th = threading.Thread(target=feed)
            th.start()
            try:
                msg = ws.receive()
                while "bytes" not in msg:  # "nofile" keep-alive until the first image is rendered
                    ws.send_text("next")
                    msg = ws.receive()
                img = cv2.imdecode(np.frombuffer(msg["bytes"], np.uint8), cv2.IMREAD_COLOR)
            finally:
                stop.set()
                th.join()
            assert img.shape == (160, 320, 3)
        assert _wait(lambda: not s.cv_view.active)  # toggle off: rendering stops
        assert _wait(lambda: s.cv_view._thread is None)
        s.cv_view.subscribe()
        worker = s.cv_view._thread
        s.request_shutdown()  # Ctrl+C path
        worker.join(1.0)
        assert not worker.is_alive()


def test_throttle_and_autonomy_endpoints(tmp_path: Path) -> None:
    with TestClient(_app(tmp_path)) as client:
        r = client.post("/api/throttle", json={"max_delta": 2}).json()
        assert (r["min_hex"], r["max_hex"]) == ("0x94", "0x9A")
        assert client.post("/api/throttle", json={"min_byte": 0x70}).status_code == 400
        assert client.post("/api/throttle", json={"min_byte": 0xA0}).status_code == 400  # min > max
        assert client.get("/api/status").json()["throttle_range"]["max_byte"] == 0x9A
        assert client.get("/api/status").json()["autonomy"]["stack"] == "classic"
        r = client.post("/api/autonomy", json={"stack": "racing"}).json()
        assert (r["detector"], r["controller"]) == ("corridor", "racing")
        assert client.post("/api/autonomy", json={"stack": "nope"}).status_code == 400


def test_mock_car_does_not_read_steering_boost_as_speed() -> None:
    from src.hardware.rc_car_adapter import decode_packet

    cfg = HardwareConfig()
    for wheel in (0, 50, 100):
        _, speed, ok = decode_packet(command_to_packet(ControlCommand(wheel, 50), cfg), cfg)
        assert ok and speed == pytest.approx(50.0)


def test_ws_stream_without_frames_waits_instead_of_spinning(tmp_path: Path) -> None:
    app = _app(tmp_path)
    with TestClient(app) as client, client.websocket_connect("/ws/stream?view=overlay") as ws:
        ws.send_text("next")
        assert ws.receive_text() == "nofile"
        t0 = time.perf_counter()
        ws.send_text("next")
        assert ws.receive_text() == "nofile"
        assert time.perf_counter() - t0 > 1.0


# ---------------------------------------------------------------- signed steering scale


def test_racing_steering_math_is_on_the_signed_scale() -> None:
    """P alone: kp * e * (1 + prog * |e|) is in -100..+100 and reaches the wheel at half that."""
    cfg = ControlConfig(r_ki=0.0, r_kd=0.0)
    c = RacingController(cfg)
    e = 0.2
    cmd = _drive(c, _d(e, e), 30)
    signed = cfg.r_kp * e * (1 + cfg.r_prog * e)
    assert c.terms["p"] == pytest.approx(signed)
    assert cmd.wheel == pytest.approx(50.0 + 0.5 * signed)
    left = _drive(RacingController(cfg), _d(-e, -e), 30)
    assert left.wheel == pytest.approx(100.0 - cmd.wheel)


def test_racing_slew_limits_are_per_second_of_full_lock() -> None:
    c = RacingController(ControlConfig())
    _drive(c, _d(), 20)
    cmd = c.compute(_d(0.9, 0.9), DT)
    cmd = c.compute(_d(0.9, 0.9), DT)
    assert cmd.wheel - 50.0 <= 0.5 * 2 * 600.0 * DT + 1e-6


def test_racing_d_term_has_its_full_size() -> None:
    cfg = ControlConfig()
    c = RacingController(cfg)
    _drive(c, _d(), 10)
    e = 0.0
    for _ in range(12):  # a steady drift of 0.9 half-widths per second
        e += 0.03
        c.compute(_d(e, e), DT)
    assert c.terms["d"] == pytest.approx(cfg.r_kd * 0.03 / DT, rel=0.02)  # 22.5, not 0.75
    for _ in range(3):
        e += 0.2
        c.compute(_d(min(e, 1.0), min(e, 1.0)), DT)
    assert abs(c.terms["d"]) <= cfg.r_d_limit


def test_held_curvature_bridges_missed_frames_and_ends() -> None:
    cfg = ControlConfig(r_turn_hold_s=0.2)
    c = RacingController(cfg)
    assert c._held_curvature(0.7, 0.3, DT) == 0.7
    assert c._held_curvature(0.0, 0.3, DT) == 0.7  # the corner is not seen on this frame
    assert c._held_curvature(0.0, 0.1, DT) == 0.0  # the lane ahead is straight again
    c._held_curvature(0.7, 0.3, DT)
    held = [c._held_curvature(0.0, 0.3, DT) for _ in range(10)]
    assert held[0] == 0.7 and held[-1] == 0.0  # times out after 0.2 s
    off = RacingController(ControlConfig(r_turn_hold_s=0.0))
    off._held_curvature(0.7, 0.3, DT)
    assert off._held_curvature(0.0, 0.3, DT) == 0.0


def test_turn_cue_against_the_lane_is_ignored() -> None:
    c = RacingController(ControlConfig())
    _drive(c, _d(), 10)
    cmd = _drive(c, _d(0.4, 0.4, -0.8), 5)  # cue says left, the lane lies to the right
    assert cmd.wheel > 50.0


# ---------------------------------------------------------------- trace building blocks


def _tracker() -> CorridorTracker:
    # half-width 50 px at row 70, horizon at row -10
    return CorridorTracker(CorridorGeometry.prior(2 * 50 / 80.0, -10.0))


def test_first_outward_takes_the_nearest_line_not_the_better_fitting_one() -> None:
    xs, kinds = [100.0, 140.0, 175.0], [DASH, SOLID, SOLID]
    pick = CorridorTracker._first_outward(xs, kinds, 115.0, +1, pred=170.0, gate=60.0, exclude=0)
    assert pick == 1  # 175 fits the prediction better but belongs to the neighbouring leg
    assert CorridorTracker._first_outward(xs, kinds, 115.0, +1, pred=175.0, gate=10.0, exclude=0) == -1


def test_border_trend_is_extrapolated_per_side() -> None:
    t = _tracker()
    rows = [TraceRow(70.0 - 2 * i, 100.0, right=150.0 - 2 * i) for i in range(4)]
    x, tracked = t._side_prediction(rows, "right", 62.0, fallback=0.0)
    assert tracked and x == pytest.approx(142.0)
    assert t._side_prediction(rows, "left", 62.0, fallback=7.0) == (7.0, False)


def _corridor_state(det: CorridorLaneDetector, center: float) -> None:
    det._geometry(640, 360)
    det._tracker = _tracker()
    det._line = np.array([(r, center) for r in range(70, 8, -2)], float)
    det._age = 0


def test_last_frames_line_beats_a_rival_lane() -> None:
    """Two complete lanes side by side (hairpin legs): the trace stays on last frame's lane."""
    det = CorridorLaneDetector(VisionConfig())
    rows = np.arange(70, 8, -2)
    crossings = []
    for r in rows.tolist():
        h = 50 * (r + 10) / 80.0
        a, b = 90.0, 230.0
        dash_a = r % 16 < 8  # our lane shows fewer dashes than the rival
        xs = [a - h] + ([a] if dash_a else []) + [a + h, b - h, b, b + h]
        ks = [SOLID] + ([DASH] if dash_a else []) + [SOLID, SOLID, DASH, SOLID]
        crossings.append((xs, ks, list(range(1, len(xs) + 1))))
    _corridor_state(det, 92.0)
    ours = det._trace_corridor(rows, crossings, fresh=False)
    assert ours is not None and abs(np.mean([t.center for t in ours.rows]) - 90.0) < 3.0
    _corridor_state(det, 228.0)
    other = det._trace_corridor(rows, crossings, fresh=False)
    assert abs(np.mean([t.center for t in other.rows]) - 230.0) < 3.0


def test_solid_centre_or_dashed_border_counts_as_mismatch() -> None:
    good = Trace([TraceRow(r, 100, 60, 140, 100, DASH, SOLID, SOLID) for r in range(5)])
    shifted = Trace([TraceRow(r, 140, 100, 180, 140, SOLID, DASH, SOLID) for r in range(5)])
    assert good.consistent() and good.mismatches == 0
    assert not shifted.consistent() and shifted.mismatches == 10
    assert good.score() > shifted.score()


def _right_border_corner(faint: bool) -> tuple[Trace, np.ndarray, np.ndarray, np.ndarray]:
    """Right border running up to row 30 and then turning right, as a line mask or a faint ridge."""
    labels = np.zeros((72, 320), np.int32)
    depth = np.zeros((72, 320), np.uint8)
    rows = []
    for r in range(70, 29, -2):
        x = int(200 + (r - 30) * 1.0)
        labels[r - 1:r + 1, x - 1:x + 2] = 1
        depth[r - 1:r + 1, x - 1:x + 2] = 60
        rows.append(TraceRow(float(r), 150.0, None, float(x), 150.0 if r > 40 else None, DASH, 0, SOLID, 0, 1, 2))
    if faint:
        depth[29:31, 200:260] = 12
        for r in range(40, 14, -2):  # the dashes run on past the corner
            rows.append(TraceRow(float(r), 150.0, dash=150.0, dash_kind=DASH, dash_label=2))
        rows = sorted(rows, key=lambda t: -t.row)
    else:
        labels[29:31, 200:260] = 1
        depth[29:31, 200:260] = 60
    return Trace(rows), labels, np.array([0, SOLID, DASH], np.int8), depth


@pytest.mark.parametrize("faint", [False, True])
def test_border_turning_sideways_is_a_sweep(faint: bool) -> None:
    trace, labels, kinds, depth = _right_border_corner(faint)
    sheet = np.ones(labels.shape, bool)
    sweeps = _tracker().sweeps(trace, labels, kinds, depth=depth, sheet=sheet)
    assert [(s.side, s.direction, s.faint) for s in sweeps] == [("right", 1, faint)]
    sheet[:29] = False  # nothing but floor above the line: that is the mat's own edge, not a corner
    assert _tracker().sweeps(trace, labels, kinds, depth=depth, sheet=sheet) == []


def test_signal_filter_confirms_a_real_jump_on_the_second_frame() -> None:
    f = SignalFilter(0.75, 0.30, release=0.30)
    f.update(0.0)
    assert f.update(0.9) < 0.15      # could be a glitch
    assert f.update(0.9) > 0.70      # it is not
    g = SignalFilter(0.75, 0.30, release=0.30)
    for x in (0.0, 0.9, 0.0, 0.0):
        v = g.update(x)
    assert v < 0.1


def test_lookahead_follows_the_path_sideways_without_overshoot() -> None:
    straight = np.array([(160.0, float(r)) for r in range(70, 8, -2)])
    args = (160.0, 60.0, 16.0, -5.0, 123.0, 160.0)
    x, row = CorridorLaneDetector._along_path(straight, *args)
    assert x == pytest.approx(160.0) and row == pytest.approx(16.0, abs=1.5)
    # the lane turns right at row 30 and runs sideways
    bend = np.vstack([straight[straight[:, 1] >= 30], [(x, 29.0) for x in np.arange(165.0, 290.0, 5.0)]])
    x, _ = CorridorLaneDetector._along_path(bend, *args)
    assert 200.0 < x <= 285.0  # swings out into the turn, never past the last point seen


def test_faint_dash_is_added_but_borders_keep_their_shape() -> None:
    val = np.full((72, 320), 200, np.uint8)
    val[20:28, 150:170] = 170   # blurred dash: 15 % contrast
    val[:, 60:63] = 40          # border
    strict, bh, bg = extract_thin_lines(val, 21)
    assert strict[24, 160] == 0 and strict[24, 61]
    out = add_faint_dashes(strict, bh, bg, 0.10, 14.0, 18, 54.0)
    assert out[24, 160] and np.array_equal(out[:, :100], strict[:, :100])


def test_floor_strip_above_the_mat_is_not_a_line() -> None:
    val = np.full((72, 320), 200, np.uint8)
    val[:6] = 90  # floor between the mat's far edge and the crop
    strict, _, _ = extract_thin_lines(val, 21)
    assert not strict.any()


def test_signals_are_normalised_by_the_image_half_width() -> None:
    det = CorridorLaneDetector(VisionConfig())
    for f in _first_frames("pink_mat", 6):
        d = det.detect(f)
    st = det.debug_state
    assert st["offset_raw"] == pytest.approx((st["near"][0] - 160.0) / 160.0)
    assert -1.0 <= d.lateral_offset <= 1.0 and -1.0 <= d.lookahead <= 1.0


# ---------------------------------------------------------------- optional reverse recovery


def _run_recovery(cfg: ControlConfig, n_lost: int, then_found: int = 0) -> list[tuple[ControlCommand, int]]:
    hw = HardwareConfig()
    c = RacingController(cfg)
    _drive(c, _d(0.3, 0.3), 20)  # driving, steering right
    out = []
    for i in range(n_lost + then_found):
        cmd = c.compute(_d(0.1, 0.1, found=i >= n_lost), DT)
        out.append((cmd, command_to_packet(cmd, hw)[hw.throttle_byte_offset]))
    return out


def test_reverse_is_impossible_by_default() -> None:
    assert ControlConfig().reverse_recovery_enabled is False
    assert load_config().control.reverse_recovery_enabled is False
    for cmd, byte in _run_recovery(ControlConfig(), 120, 30):
        assert cmd.speed >= 0.0 and byte >= 0x80
    hw = HardwareConfig()
    sneaky = ControlCommand(wheel=50, speed=-50)  # negative speed without the explicit opt-in
    assert sneaky.clamped().speed == 0.0
    assert command_to_packet(sneaky, hw)[hw.throttle_byte_offset] == 0x80


def test_reverse_recovery_is_bounded_and_tried_once() -> None:
    out = _run_recovery(ControlConfig(reverse_recovery_enabled=True, reverse_recovery_max_s=9.0), 300)
    rev = [i for i, (cmd, byte) in enumerate(out) if byte < 0x80]
    assert rev and len(rev) * DT <= 0.7 + 1e-6 and rev == list(range(rev[0], rev[-1] + 1))
    assert all(byte >= 0x6C for _, byte in out)
    assert all(out[i][0].wheel < 50.0 for i in rev)  # counter-steers: the last turn was right
    before = [byte for _, byte in out[rev[0] - 3:rev[0]]]
    assert before == [0x80] * 3  # brake pause first
    assert all(byte == 0x80 for _, byte in out[rev[-1] + 1:])  # then a hard stop, no second try


def test_reverse_recovery_stops_reversing_when_the_lane_is_back_and_drives_on() -> None:
    cfg = ControlConfig(reverse_recovery_enabled=True)
    lost = int(0.4 / DT) + 10
    out = _run_recovery(cfg, lost, 40)
    back = [byte for _, byte in out[lost:]]
    assert out[lost - 1][1] < 0x80          # still reversing when the lane re-appears
    assert all(b >= 0x80 for b in back[1:])  # at most one more frame: two valid frames end it
    assert back[1:4] == [0x80] * 3           # pause
    assert back[-1] > 0x80                   # driving forward again


def test_reverse_recovery_toggle_is_session_only(tmp_path: Path) -> None:
    app = _app(tmp_path)
    with TestClient(app) as client:
        assert client.get("/api/calibration").json()["reverse_recovery_enabled"] is False
        r = client.post("/api/calibration", json={"reverse_recovery_enabled": True}).json()
        assert r["reverse_recovery_enabled"] is True
        client.post("/api/config/save")
    assert load_config(tmp_path / "default.yaml").control.reverse_recovery_enabled is False


# ---------------------------------------------------------------- tight bends


def test_lone_solid_line_in_a_bend_is_the_outer_border_not_the_centre() -> None:
    """Tight right bend: only the outer border is left, in the middle of the image."""
    rows = np.arange(70, 8, -2)
    crossings = [([160.0], [SOLID], [1]) for _ in rows]
    for bend, side in ((1, "left"), (-1, "right")):
        det = CorridorLaneDetector(VisionConfig())
        _corridor_state(det, 160.0)
        wrong = det._trace_corridor(rows, crossings, fresh=False)
        assert wrong.n_dash_rows > 0  # the raw trace follows it as if it were the dashes
        assert det._outer_border_trace(wrong, rows, crossings) is wrong  # no bend known: unchanged
        det._bend_dir = bend
        fixed = det._outer_border_trace(wrong, rows, crossings)
        assert fixed.n_dash_rows == 0 and getattr(fixed, f"n_{side}") >= 4
        assert (fixed.rows[0].center - 160.0) * bend > 30.0  # the lane lies to the inside of the bend


def test_inner_wall_ignores_rows_where_the_border_is_out_of_view() -> None:
    t = _tracker()
    # lane centred at 290 of a 320 px image: the right border can only be seen far ahead
    rows = [TraceRow(float(r), 290.0, right=(290.0 + t.geometry.hr(r)) if 290.0 + t.geometry.hr(r) < 319 else None)
            for r in range(70, 8, -2)]
    trace = Trace(rows)
    assert not t.inner_wall(trace, 1, 72, 0.6)
    assert t.inner_wall(trace, 1, 72, 0.6, width=320)


def test_fork_of_two_borders_is_not_a_dash() -> None:
    img = np.zeros((72, 320), np.uint8)
    cv2.line(img, (60, 20), (120, 30), 255, 3)   # V: the inner apex of a hairpin
    cv2.line(img, (60, 20), (110, 55), 255, 3)
    cv2.ellipse(img, (260, 60), (40, 40), 0, 180, 235, 255, 10)  # one fat curved dash
    _, labels, stats, cents = cv2.connectedComponentsWithStats(img, connectivity=8)
    forked = [CorridorLaneDetector._forked(labels, _Blob(i, *(int(v) for v in stats[i]), *map(float, cents[i])))
              for i in (int(labels[20, 60]), int(labels[labels.shape[0] - 14, 222]))]
    assert forked == [True, False]


def test_emulator_check_fails_a_car_that_stops_for_good() -> None:
    ok = CheckResult("hairpin", "dark_mat", 6, 0.0, 1, 14.0, 0, 0, 0.3)
    assert ok.clean
    assert not CheckResult("hairpin", "dark_mat", 6, 0.0, 0, 6.1, 0, 0, 20.0).clean


def test_save_config_keeps_the_chosen_driver(tmp_path: Path) -> None:
    app = _app(tmp_path)
    with TestClient(app) as client:
        assert client.post("/api/autonomy", json={"stack": "racing"}).status_code == 200
        client.post("/api/config/save")
    cfg = load_config(tmp_path / "default.yaml")
    assert (cfg.vision.detector, cfg.control.controller) == ("corridor", "racing")
    assert cfg.control.reverse_recovery_enabled is False



# ---------------------------------------------------------------- one speed window


def test_drivers_speed_range_fills_the_whole_throttle_window() -> None:
    from src.hardware.rc_car_adapter import speed_to_throttle_byte

    hw = HardwareConfig(throttle_min_move_byte=0x94, throttle_max_byte=0xA0)
    for name in ("classic", "racing"):
        c = build_controller(ControlConfig(controller=name, r_max_speed=60.0))
        lo, hi = c.speed_range()
        assert 0.0 < lo < hi <= 100.0
        assert speed_to_throttle_byte(lo, hw, (lo, hi)) == 0x94   # tightest corner: the minimum
        assert speed_to_throttle_byte(hi, hw, (lo, hi)) == 0xA0   # straight: the maximum
        assert speed_to_throttle_byte(0.5 * (lo + hi), hw, (lo, hi)) == 0x9A
        assert speed_to_throttle_byte(1.0, hw, (lo, hi)) == 0x94  # crawl below the range still moves
        assert speed_to_throttle_byte(0.0, hw, (lo, hi)) == 0x80  # a stop stays a stop
    # a wider window really changes the speed (the old dial inside a 4-byte window did not)
    narrow, wide = HardwareConfig(throttle_min_move_byte=0x94, throttle_max_byte=0x98), hw
    assert speed_to_throttle_byte(60.0, wide, (25.0, 60.0)) - speed_to_throttle_byte(60.0, narrow, (25.0, 60.0)) == 8


def test_manual_power_is_its_own_scale() -> None:
    from src.hardware.rc_car_adapter import RCCarAdapter, byte_to_power, power_to_byte

    hw = HardwareConfig(throttle_min_move_byte=0x94, throttle_max_byte=0x98)
    assert power_to_byte(0, hw) == 0x80 and power_to_byte(100, hw) == 0xFF
    assert power_to_byte(16, hw) == 0x94 and byte_to_power(0x94, hw) == pytest.approx(15.7, abs=0.1)
    adapter = RCCarAdapter(hw, transport=MockTransport())
    adapter.send_manual(50.0, 25.0)
    assert adapter.status().last_packet_hex.split()[hw.throttle_byte_offset].upper() == f"{power_to_byte(25, hw):02X}"
    adapter.send_manual(50.0, 25.0, reverse=True)  # mirrored around the stop byte
    assert int(adapter.status().last_packet_hex.split()[hw.throttle_byte_offset], 16) == 2 * 0x80 - power_to_byte(25, hw)
    adapter.set_throttle_range(0x94, 0xA0)  # the autonomous window never re-encodes a manual packet
    assert int(adapter.status().last_packet_hex.split()[hw.throttle_byte_offset], 16) == 2 * 0x80 - power_to_byte(25, hw)


def test_simulator_feels_the_throttle_window() -> None:
    from src.benchmark.real_car_check import ThrottleWindowSim

    sent = []

    class Sim:
        def send(self, c):
            sent.append(c.speed)

    hw = HardwareConfig(throttle_min_move_byte=0x94, throttle_max_byte=0x98)
    act = ThrottleWindowSim(Sim(), hw, lambda: (25.0, 60.0))
    for s in (60.0, 25.0, 0.0):
        act.send(ControlCommand(wheel=50.0, speed=s))
    hw.throttle_max_byte = 0xA0  # the slider moved: straights get faster at once
    act.send(ControlCommand(wheel=50.0, speed=60.0))
    assert sent[1] < sent[0] < sent[3] and sent[2] == 0.0
