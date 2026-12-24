"""Live-loop stress test without the car: the REAL web server on a recorded run paced like the camera.

    python -m src.benchmark.live_stress [--input runs/<run>/original.mp4] [--duration 25]

ffmpeg replays the recording in real time, the race runs through ``RaceSession`` exactly as in Live RC
Car mode (control, recording, overlay, CV view, UI), UDP goes to 127.0.0.1, and a second process plays the
browser (overlay + CV view + telemetry sockets). Prints the per-stage latencies of ``diagnostics.csv`` and
fails if a camera frame was skipped, the overlay froze, or the recorded files are out of sync.
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

STARTUP_FRAMES = 10  # connecting: ffmpeg delivers its first frames in a burst


def force_eco_mode() -> None:
    """Windows' battery behaviour for a background process (EcoQoS: slow cores, low clock)."""
    import ctypes

    class State(ctypes.Structure):
        _fields_ = [("Version", ctypes.c_ulong), ("ControlMask", ctypes.c_ulong), ("StateMask", ctypes.c_ulong)]

    k32 = ctypes.WinDLL("kernel32")
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
    s = State(1, 1, 1)
    if not k32.SetProcessInformation(k32.GetCurrentProcess(), 4, ctypes.byref(s), ctypes.sizeof(s)):
        raise OSError("SetProcessInformation failed")
    k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    k32.SetPriorityClass(k32.GetCurrentProcess(), 0x4000)  # below normal


def _browser(port: int, stop) -> None:
    """What the web page keeps open: two one-frame-in-flight streams and the telemetry socket."""
    from websockets.sync.client import connect

    def stream(view: str) -> None:
        with connect(f"ws://127.0.0.1:{port}/ws/stream?view={view}", max_size=None) as ws:
            while not stop.is_set():
                ws.send("next")
                ws.recv(timeout=5)

    def telemetry() -> None:
        with connect(f"ws://127.0.0.1:{port}/ws/telemetry?hz=15") as ws:
            while not stop.is_set():
                ws.recv(timeout=5)

    def guarded(fn, *a) -> None:
        try:
            fn(*a)
        except Exception:  # noqa: BLE001 - the server went away: done
            pass

    jobs = [threading.Thread(target=guarded, args=a, daemon=True)
            for a in ((stream, "overlay"), (stream, "cv_debug"), (telemetry,))]
    for t in jobs:
        t.start()
    stop.wait()


def _frames(path: Path) -> int:
    import cv2

    cap, n = cv2.VideoCapture(str(path)), 0
    while cap.grab():
        n += 1
    cap.release()
    return n


def camera_copy(video: Path, seconds: float, folder: Path) -> Path:
    """The recording as 1280x720 pictures like the camera's, in a format ffmpeg replays without a slow start."""
    import imageio_ffmpeg

    out = folder / "camera.mp4"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-t", str(seconds), "-i", str(video), "-an",
                    "-vf", "scale=1280:720", "-c:v", "mpeg4", "-q:v", "3", "-fps_mode", "passthrough", str(out)], check=True)
    return out


def run_stress(video: Path, duration: float, out_root: Path) -> dict:
    import uvicorn

    import web.server as server
    from src.config import load_config

    cfg = load_config()
    cfg.hardware.rtsp_url, cfg.hardware.car_ip = str(Path(video).resolve()), "127.0.0.1"
    server.check_car_reachable = lambda hw, timeout_sec=1.2: (True, "stress test")
    app = server.create_app(cfg, runs_root=out_root)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    uv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    threading.Thread(target=uv.run, daemon=True).start()
    while not uv.started:
        time.sleep(0.05)
    session = app.state.session
    session.set_mode(server.ModeRequest(mode="live", mock=False))
    stop = mp.get_context("spawn").Event()
    browser = mp.get_context("spawn").Process(target=_browser, args=(port, stop), daemon=True)
    browser.start()
    time.sleep(2.5)
    session.start_race(server.StartRequest(duration=duration, record=True))
    deadline = time.time() + duration + 60.0
    time.sleep(1.0)
    while session.running and time.time() < deadline:
        time.sleep(0.2)
    stop.set()
    browser.join(5)
    if session.last_error:
        raise RuntimeError(session.last_error)
    uv.should_exit = True
    bundle = out_root / session.last_recording
    rows = list(csv.DictReader(open(bundle / "diagnostics.csv", encoding="utf-8")))
    telemetry_rows = sum(1 for _ in open(bundle / "telemetry.csv", encoding="utf-8")) - 1
    col = lambda k: np.array([float(r[k] or 0) for r in rows[STARTUP_FRAMES:]])  # noqa: E731
    vis, pc, skip, back = col("vision_ms"), col("pc_latency_ms"), col("skipped"), col("post_backlog")
    out = {"frames": len(rows), "telemetry_rows": telemetry_rows,
           "original_frames": _frames(bundle / "original.mp4"), "overlay_frames": _frames(bundle / "overlay.mp4"),
           "vision_mean": vis.mean(), "vision_p95": np.percentile(vis, 95), "vision_max": vis.max(),
           "pc_mean": pc.mean(), "pc_p95": np.percentile(pc, 95), "post_mean": col("post_ms").mean(),
           "skipped": int(skip[-1] - skip[0]), "max_backlog": int(back.max()),
           "overlays_reused": int(col("overlay_reused").sum())}
    return {k: round(float(v), 2) if isinstance(v, (float, np.floating)) else v for k, v in out.items()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=Path("runs/20261221_144029_web_live_car/original.mp4"))
    ap.add_argument("--duration", type=float, default=25.0)
    ap.add_argument("--out", type=Path, help="keep the recorded bundle here (default: a temporary folder)")
    ap.add_argument("--eco", action="store_true", help="start throttled like a background process on battery (Windows)")
    a = ap.parse_args()
    if a.eco:
        force_eco_mode()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        r = run_stress(camera_copy(a.input, a.duration + 15.0, Path(tmp)), a.duration, a.out or Path(tmp))
    print(json.dumps(r))
    synced = r["frames"] == r["telemetry_rows"] == r["original_frames"] == r["overlay_frames"]
    ok = synced and r["skipped"] == 0 and r["vision_mean"] <= 5 and r["vision_p95"] <= 10 and r["overlays_reused"] == 0
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
