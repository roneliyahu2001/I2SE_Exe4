"""Extreme situations: broken pictures, impossible signals, lost Wi-Fi, damaged files, wrong input.

One rule for all of them: never an exception in the control loop, never a value outside 0-100 %, never a
throttle byte below 0x80, and no driving without a lane.
"""

from __future__ import annotations

import csv
import math
import random
import shutil
import socket
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.config import DEFAULT_CONFIG_PATH, HardwareConfig, SimulatorConfig, load_config
from src.control.controller import build_controller
from src.hardware.rc_car_adapter import MockTransport, RCCarAdapter, UdpTransport, command_to_packet
from src.interfaces import ControlCommand, FramePacket, LaneDetection
from src.recording.overlay_and_recorder import RaceRecorder, render_hud_overlay
from src.sim.simulator import FPVSimulator
from src.video_source import VideoFileSource
from src.vision.corridor_tracker import build_lane_detector
from web.server import create_app

DATA = Path(__file__).parent / "data"
CFG = load_config()
DT = 0.04


def _real_frame(name: str = "real_153544_f100.jpg") -> np.ndarray:
    frame = cv2.imread(str(DATA / name))
    assert frame is not None
    return cv2.resize(frame, (1280, 720))


def _clip(name: str = "hairpin_right_side.mp4") -> list[np.ndarray]:
    cap, out = cv2.VideoCapture(str(DATA / name)), []
    while True:
        ok, frame = cap.read()
        if not ok:
            return out
        out.append(frame)


def _drive(frames: list[np.ndarray]) -> list[tuple[LaneDetection, ControlCommand]]:
    """Frames through the real car's detector and driver; every single output is checked."""
    det, ctrl = build_lane_detector(CFG.vision, live=True), build_controller(CFG.control, live=True)
    out = []
    for frame in frames:
        d = det.detect(frame)
        c = ctrl.compute(d, DT)
        _check(d, c)
        out.append((d, c))
    return out


def _check(d: LaneDetection, c: ControlCommand) -> None:
    assert all(math.isfinite(v) for v in (d.lateral_offset, d.lookahead, d.turn, d.path_end_x, d.confidence))
    assert 0.0 <= d.confidence <= 1.0
    assert math.isfinite(c.wheel) and 0.0 <= c.wheel <= 100.0
    assert math.isfinite(c.speed) and 0.0 <= c.speed <= 100.0
    assert command_to_packet(c, CFG.hardware)[10] >= 0x80


# ---------------------------------------------------------------- camera pictures

_rng = np.random.default_rng(1)
NO_LANE = {
    "black": np.zeros((720, 1280, 3), np.uint8),
    "white": np.full((720, 1280, 3), 255, np.uint8),
    "grey": np.full((720, 1280, 3), 128, np.uint8),
    "pink without lines": np.full((720, 1280, 3), (180, 120, 235), np.uint8),
    "static noise": _rng.integers(0, 256, (720, 1280, 3), dtype=np.uint8),
    "checkerboard": np.kron(np.indices((18, 32)).sum(0) % 2, np.ones((40, 40)))[..., None].repeat(3, 2).astype(np.uint8) * 255,
    "horizontal stripes": np.tile(((np.arange(720) // 12 % 2) * 255).astype(np.uint8)[:, None, None], (1, 1280, 3)),
}


@pytest.mark.parametrize("name", NO_LANE)
def test_picture_without_a_lane_never_moves_the_car(name: str) -> None:
    out = _drive([NO_LANE[name]] * 25)
    assert all(c.speed == 0.0 for _, c in out)


@pytest.mark.parametrize("size", [(160, 90), (320, 240), (848, 478), (641, 361), (1920, 1080), (3840, 2160), (464, 832)])
def test_any_picture_size_is_accepted(size: tuple[int, int]) -> None:
    _drive([cv2.resize(_real_frame(), size)] * 6)


@pytest.mark.parametrize("change", ["dark", "bright", "noise", "motion blur", "low contrast", "jpeg", "glare", "tilted"])
def test_bad_light_and_bad_pictures_keep_the_outputs_valid(change: str) -> None:
    frames = _clip()[:40]
    rng = np.random.default_rng(2)
    h, w = frames[0].shape[:2]

    def edit(f: np.ndarray) -> np.ndarray:
        if change == "dark":
            return (f * 0.25).astype(np.uint8)
        if change == "bright":
            return np.clip(f * 1.8 + 30, 0, 255).astype(np.uint8)
        if change == "noise":
            return np.clip(f + rng.normal(0, 25, f.shape), 0, 255).astype(np.uint8)
        if change == "motion blur":
            return cv2.blur(f, (31, 1))
        if change == "low contrast":
            return (f * 0.3 + 90).astype(np.uint8)
        if change == "jpeg":
            return cv2.imdecode(cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 5])[1], cv2.IMREAD_COLOR)
        if change == "glare":
            return cv2.circle(f.copy(), (w // 2, int(h * 0.8)), h // 6, (255, 255, 255), -1)
        return cv2.warpAffine(f, cv2.getRotationMatrix2D((w / 2, h / 2), 12, 1), (w, h))

    _drive([edit(f) for f in frames])


@pytest.mark.parametrize("bad", ["black", "white", "static noise"])
def test_one_broken_frame_does_not_stop_or_turn_the_car(bad: str) -> None:
    good = _real_frame("real_153544_f100.jpg")
    out = _drive([good] * 12 + [cv2.resize(NO_LANE[bad], (1280, 720))] + [good] * 4)
    before, during, after = out[11][1], out[12][1], out[13][1]
    assert before.speed > 0.0, "the car must be driving on the good frames"
    assert during.speed > 0.0 and after.speed > 0.0
    assert abs(during.wheel - before.wheel) <= 15.0


def test_camera_covered_during_a_race_stops_the_car_and_uncovering_starts_it_again() -> None:
    good = _real_frame("real_153544_f100.jpg")
    out = _drive([good] * 12 + [NO_LANE["black"]] * 25 + [good] * 25)
    speeds = [c.speed for _, c in out]
    assert speeds[11] > 0.0
    hold = int(round(0.4 / DT)) + 1
    assert all(s == 0.0 for s in speeds[12 + hold:37])
    assert speeds[-1] > 0.0


def test_camera_that_changes_its_size_in_the_middle_of_a_race() -> None:
    f = _real_frame()
    _drive([f] * 8 + [cv2.resize(f, (640, 360))] * 8 + [f] * 8)


# ---------------------------------------------------------------- driver

@pytest.mark.parametrize("live", [False, True])
@pytest.mark.parametrize("seed", range(4))
def test_random_signals_never_break_the_driver(live: bool, seed: int) -> None:
    rnd = random.Random(seed)
    ctrl = build_controller(CFG.control, live=live)
    for _ in range(3000):
        found = rnd.random() > 0.2
        d = LaneDetection(
            lateral_offset=rnd.choice([0, 1e-9, rnd.uniform(-1, 1), rnd.uniform(-50, 50)]),
            lookahead=rnd.choice([0, rnd.uniform(-1, 1), rnd.uniform(-50, 50)]),
            turn=rnd.uniform(-3, 3), path_end_x=rnd.uniform(-3, 3), confidence=rnd.random() if found else 0.0,
            found=found, detection_mode=rnd.choice(["dash", "boundary", "hold", "none"]),
            inner_wall_left=rnd.random() < 0.3, inner_wall_right=rnd.random() < 0.3,
            outer_ahead_left=rnd.random() < 0.3, outer_ahead_right=rnd.random() < 0.3)
        c = ctrl.compute(d, rnd.choice([0.0, 1e-6, 0.02, 0.04, 0.2, 5.0]))
        _check(d, c)
        assert c.allow_reverse is False


@pytest.mark.parametrize("side", [1, -1])
def test_far_beyond_full_scale_is_full_lock_to_that_side(side: int) -> None:
    ctrl = build_controller(CFG.control, live=True)
    for _ in range(30):
        c = ctrl.compute(LaneDetection(lateral_offset=9.0 * side, lookahead=9.0 * side, confidence=1.0,
                                       detection_mode="dash"), DT)
    assert c.wheel == (100.0 if side > 0 else 0.0)


def test_car_does_not_start_on_a_lane_that_flickers() -> None:
    ctrl = build_controller(CFG.control, live=True)
    lane = LaneDetection(confidence=1.0, detection_mode="dash")
    none = LaneDetection(found=False, confidence=0.0)
    for i in range(60):
        assert ctrl.compute(none if i % 3 == 2 else lane, DT).speed == 0.0


def test_confidence_just_below_the_limit_does_not_drive() -> None:
    ctrl = build_controller(CFG.control, live=True)
    limit = float(CFG.control.r_min_conf)
    assert all(ctrl.compute(LaneDetection(confidence=limit - 1e-6), DT).speed == 0.0 for _ in range(20))
    for _ in range(20):
        c = ctrl.compute(LaneDetection(confidence=limit), DT)
    assert c.speed > 0.0


# ---------------------------------------------------------------- packets, Wi-Fi, safety

@pytest.mark.parametrize("wheel", [-1e9, -0.01, 0, 49.999, 50, 50.001, 100, 100.01, 1e9])
@pytest.mark.parametrize("speed", [-1e9, -1, 0, 1e-9, 50, 100, 1e9])
def test_packet_bytes_stay_in_their_limits(wheel: float, speed: float) -> None:
    hw = CFG.hardware
    pkt = command_to_packet(ControlCommand(wheel=wheel, speed=speed), hw)
    assert len(pkt) == 16
    assert hw.steering_min_byte <= pkt[9] <= hw.steering_max_byte
    assert 0x80 <= pkt[10] <= hw.throttle_max_byte + int(hw.steer_throttle_boost)
    assert (pkt[10] == 0x80) == (speed <= 0)
    assert pkt[14] == pkt[9] ^ pkt[10] ^ pkt[11]


@pytest.mark.parametrize("trim", [-1000.0, -50.0, 50.0, 1000.0])
def test_extreme_trim_never_leaves_the_steering_limits(trim: float) -> None:
    hw = HardwareConfig(steering_trim=trim)
    for wheel in range(0, 101, 5):
        assert hw.steering_min_byte <= command_to_packet(ControlCommand(wheel=wheel, speed=0), hw)[9] <= hw.steering_max_byte


def test_lost_wifi_is_not_an_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    class DeadSocket:
        def setblocking(self, _flag): ...
        def close(self): ...
        def sendto(self, *_args):
            raise OSError("network is unreachable")

    monkeypatch.setattr(socket, "socket", lambda *_a, **_k: DeadSocket())
    adapter = RCCarAdapter(HardwareConfig(), transport=UdpTransport("172.16.11.1", 23458), mock=False,
                           burst_duration_sec=0.0)
    adapter.start()
    adapter.send(ControlCommand(wheel=70, speed=50))
    adapter.emergency_stop()
    adapter.close()


def test_silent_control_loop_stops_the_car_by_itself() -> None:
    hw = HardwareConfig(watchdog_timeout_sec=0.15)
    bus = MockTransport()
    adapter = RCCarAdapter(hw, transport=bus, mock=True, burst_duration_sec=0.0)
    adapter.start()
    try:
        adapter.send(ControlCommand(wheel=100, speed=100))
        assert bus.snapshot()[-1][1][10] > 0x80
        time.sleep(0.5)  # frozen video / crashed program: no further command
        last = bus.snapshot()[-1][1]
        assert (last[9], last[10]) == (0x80, 0x80) and adapter.status().watchdog_tripped
    finally:
        adapter.close()


def test_estop_wins_against_commands_sent_at_the_same_time() -> None:
    import threading

    bus = MockTransport(history=100_000)
    adapter = RCCarAdapter(HardwareConfig(), transport=bus, mock=True, burst_duration_sec=0.0)
    adapter.start()
    stop = threading.Event()

    def spam() -> None:
        while not stop.is_set():
            adapter.send(ControlCommand(wheel=100, speed=100))

    threads = [threading.Thread(target=spam) for _ in range(3)]
    try:
        [t.start() for t in threads]
        time.sleep(0.05)
        adapter.emergency_stop()
        n = len(bus.snapshot())
        time.sleep(0.15)
        assert all(p[10] == 0x80 for _, p in bus.snapshot()[n:])
    finally:
        stop.set()
        [t.join() for t in threads]
        adapter.close()


# ---------------------------------------------------------------- video files and recordings

def test_missing_and_damaged_video_files_give_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        VideoFileSource(tmp_path / "missing.mp4").open()
    for name, body in (("empty.mp4", b""), ("text.mp4", b"no video" * 50)):
        (tmp_path / name).write_bytes(body)
        with pytest.raises(RuntimeError):
            VideoFileSource(tmp_path / name).open()


def test_reading_past_the_end_of_a_video_is_safe() -> None:
    src = VideoFileSource(DATA / "hairpin_left_side.mp4")
    src.open()
    while src.read() is not None:
        pass
    assert src.read() is None
    src.close()
    src.close()


@pytest.mark.parametrize("fps", [5.0, 24.98, 29.97, 60.0])
@pytest.mark.parametrize("n", [1, 2, 7])
def test_very_short_races_and_odd_frame_rates_stay_frame_exact(tmp_path: Path, fps: float, n: int) -> None:
    frame = np.full((361, 641, 3), 90, np.uint8)  # odd size: H.264 needs even numbers
    with RaceRecorder("t", fps=fps, frame_size=(641, 361), output_dir=tmp_path / "b") as rec:
        for i in range(n):
            pkt = FramePacket(frame=frame, frame_index=i, timestamp_sec=i / fps, fps=fps)
            cmd = ControlCommand(wheel=50, speed=0)
            rec.write(pkt, render_hud_overlay(frame, LaneDetection(found=False), cmd, 25.0, i / fps), cmd)
    with (tmp_path / "b" / "telemetry.csv").open() as fh:
        assert len(list(csv.DictReader(fh))) == n
    for name in ("original.mp4", "overlay.mp4"):
        cap, frames = cv2.VideoCapture(str(tmp_path / "b" / name)), 0
        assert abs(cap.get(cv2.CAP_PROP_FPS) - fps) < 0.05
        while cap.read()[0]:
            frames += 1
        cap.release()
        assert frames == n


@pytest.mark.parametrize("det", [
    LaneDetection(found=False),
    LaneDetection(centerline_points=[(5, 5)], confidence=0.5),
    LaneDetection(centerline_points=[(-500, -500), (9000, 9000), (0, 0)], target_point=(99999, -99999), confidence=1.0),
    LaneDetection(centerline_points=[(100, 100)] * 10, left_boundary_points=[(1, 1), (1, 1)], confidence=1.0),
])
def test_overlay_draws_any_detection(det: LaneDetection) -> None:
    frame = np.zeros((360, 640, 3), np.uint8)
    out = render_hud_overlay(frame, det, ControlCommand(wheel=0, speed=100), fps_actual=0.0, elapsed_sec=1e6)
    assert out.shape == frame.shape and out.any() and not frame.any()  # the original picture is never drawn on


# ---------------------------------------------------------------- simulator

@pytest.mark.parametrize("offset,yaw,mat", [
    (0.08, 0.0, "dark_mat"), (-0.08, 0.0, "white_board"), (0.0, 0.35, "pink_mat"), (0.05, -0.35, "dark_mat"),
])
def test_car_started_badly_returns_to_the_lane(offset: float, yaw: float, mat: str) -> None:
    sim = FPVSimulator("config/tracks/oval.yaml", SimulatorConfig(), duration_sec=8.0, theme_override=mat,
                       start_offset_m=offset, start_yaw_offset_rad=yaw)
    det, ctrl = build_lane_detector(CFG.vision), build_controller(CFG.control)
    sim.open()
    errors = []
    while (pkt := sim.read()) is not None:
        sim.send(ctrl.compute(det.detect(pkt.frame), 1 / 30))
        errors.append(abs(sim.ground_truth.lateral_error_m))
    m = sim.get_metrics()
    sim.close()
    assert m.total_distance_m > 1.0
    assert max(errors[-60:]) < 0.06


@pytest.mark.parametrize("offset,yaw", [(0.9, math.pi / 2), (0.9, 0.0), (-0.9, 0.0)])
def test_car_placed_off_the_track_does_not_drive_away(offset: float, yaw: float) -> None:
    sim = FPVSimulator("config/tracks/oval.yaml", SimulatorConfig(), duration_sec=2.0, start_yaw_offset_rad=yaw,
                       start_offset_m=offset)
    det, ctrl = build_lane_detector(CFG.vision), build_controller(CFG.control)
    sim.open()
    while (pkt := sim.read()) is not None:
        c = ctrl.compute(det.detect(pkt.frame), 1 / 30)
        assert c.speed == 0.0
        sim.send(c)
    sim.close()


# ---------------------------------------------------------------- web app

@pytest.fixture()
def client(tmp_path: Path):
    cfg_path = tmp_path / "default.yaml"
    shutil.copy2(DEFAULT_CONFIG_PATH, cfg_path)
    with TestClient(create_app(load_config(cfg_path), cfg_path, tmp_path / "runs", tmp_path / "up")) as c:
        yield c


def test_buttons_pressed_at_the_wrong_moment(client: TestClient) -> None:
    assert client.post("/api/race/stop").status_code == 200           # nothing is running
    assert client.post("/api/manual/stop").status_code == 200
    assert client.post("/api/estop/clear").status_code == 200         # not latched
    assert client.post("/api/estop").status_code == 200
    assert client.post("/api/estop").status_code == 200               # twice
    assert client.post("/api/race/start", json={}).status_code == 409
    client.post("/api/estop/clear")
    client.post("/api/mode", json={"mode": "sim"})
    assert client.post("/api/race/start", json={"duration": 20, "record": False}).status_code == 200
    assert client.post("/api/race/start", json={"duration": 20, "record": False}).status_code == 409  # double tap
    assert client.post("/api/manual/control", json={"wheel": 0, "speed": 100}).status_code == 409
    assert client.post("/api/race/stop").json()["running"] is False


@pytest.mark.parametrize("path,body", [
    ("/api/mode", {"mode": "fly"}), ("/api/mode", {}), ("/api/mode", {"mode": "sim", "track": "../x.yaml"}),
    ("/api/mode", {"mode": "sim", "theme": "lava"}), ("/api/race/start", {"duration": "long"}),
    ("/api/throttle", {"min_byte": 10}), ("/api/throttle", {"max_byte": 999}),
    ("/api/throttle", {"min_byte": 200, "max_byte": 150}), ("/api/calibration", {"theme": "lava"}),
    ("/api/pulse/backflip", None),
])
def test_wrong_requests_are_refused_not_crashed(client: TestClient, path: str, body: dict | None) -> None:
    assert client.post(path, json=body).status_code in (400, 422)


@pytest.mark.parametrize("name", ["nope", "..", "%2e%2e", "..%2f..%2fconfig"])
def test_zip_download_never_leaves_the_runs_folder(client: TestClient, name: str) -> None:
    assert client.get(f"/api/recordings/{name}/zip").status_code == 404


@pytest.mark.parametrize("duration", [-5, 0, 0.001])
def test_senseless_duration_still_ends(client: TestClient, duration: float) -> None:
    client.post("/api/mode", json={"mode": "sim"})
    client.post("/api/race/start", json={"duration": duration, "record": False, "realtime": False})
    end = time.monotonic() + 20
    while client.get("/api/status").json()["running"] and time.monotonic() < end:
        time.sleep(0.05)
    st = client.get("/api/status").json()
    assert not st["running"] and st["last_error"] is None
