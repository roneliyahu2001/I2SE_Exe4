"""Video Replay: uploading a video in the web app, from good files to broken, huge and hostile ones."""

from __future__ import annotations

import csv
import shutil
import time
from pathlib import Path

import cv2
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from src.config import DEFAULT_CONFIG_PATH, load_config
from web import uploads
from web.server import create_app

CLIP = Path(__file__).parent / "data" / "hairpin_right_side.mp4"


@pytest.fixture()
def client(tmp_path: Path):
    cfg_path = tmp_path / "default.yaml"
    shutil.copy2(DEFAULT_CONFIG_PATH, cfg_path)
    app = create_app(load_config(cfg_path), cfg_path, tmp_path / "runs", tmp_path / "uploads")
    with TestClient(app) as c:
        c.folder = tmp_path / "uploads"
        c.runs = tmp_path / "runs"
        yield c


def _upload(client: TestClient, name: str, body: bytes):
    return client.post("/api/videos/upload", params={"name": name}, content=body)


def _left(client: TestClient) -> list[str]:
    return sorted(p.name for p in client.folder.iterdir()) if client.folder.exists() else []


def _wait(client: TestClient, seconds: float = 40.0) -> dict:
    end = time.monotonic() + seconds
    st = client.get("/api/status").json()
    while st["running"] and time.monotonic() < end:
        time.sleep(0.05)
        st = client.get("/api/status").json()
    assert not st["running"]
    return st


def test_uploaded_video_is_listed_replayed_and_recorded_frame_by_frame(client: TestClient) -> None:
    r = _upload(client, "my race.mp4", CLIP.read_bytes())
    assert r.status_code == 200, r.text
    video = r.json()
    assert video["name"] == "my_race.mp4" and video["fps"] > 1 and video["seconds"] > 0
    opts = client.get("/api/options").json()
    assert video["id"] in opts["videos"] and opts["video_labels"][video["id"]] == "My upload: my_race.mp4"

    assert client.post("/api/mode", json={"mode": "video", "video": video["id"]}).status_code == 200
    assert client.post("/api/race/start", json={"duration": 60, "record": True, "realtime": False}).status_code == 200
    st = _wait(client)
    assert st["last_error"] is None and st["last_recording"].endswith("web_video_my_race")

    cap = cv2.VideoCapture(str(CLIP))
    frames = 0
    while cap.read()[0]:
        frames += 1
    cap.release()
    bundle = client.runs / st["last_recording"]
    with (bundle / "telemetry.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == frames == st["last_summary"]["frames"]
    assert list(rows[0]) == ["time", "frame", "wheel", "speed"]
    assert (bundle / "overlay.mp4").stat().st_size > 1000


def test_same_name_twice_keeps_both_videos(client: TestClient) -> None:
    body = CLIP.read_bytes()
    names = [_upload(client, "a.mp4", body).json()["name"] for _ in range(3)]
    assert names == ["a.mp4", "a_2.mp4", "a_3.mp4"] == _left(client)


@pytest.mark.parametrize("name,body,status", [
    ("empty.mp4", b"", 400),
    ("text.mp4", b"this is not a video" * 100, 400),
    ("cut.mp4", "cut", 400),                      # only the first part of a real file arrived
    ("notes.txt", b"hello", 400),
    ("page.html", b"<script>1</script>", 400),
    ("noextension", b"x", 400),
    ("", b"x", 400),
])
def test_broken_uploads_are_refused_and_leave_nothing_behind(client: TestClient, name, body, status) -> None:
    body = CLIP.read_bytes()[:20_000] if body == "cut" else body
    r = _upload(client, name, body)
    assert r.status_code == status and r.json()["detail"]
    assert _left(client) == []


@pytest.mark.parametrize("name", ["../../evil.mp4", "..\\..\\evil.mp4", "/etc/evil.mp4", "C:\\Windows\\evil.mp4"])
def test_a_file_name_can_never_leave_the_upload_folder(client: TestClient, name: str) -> None:
    r = _upload(client, name, CLIP.read_bytes())
    assert r.status_code == 200 and r.json()["name"] == "evil.mp4"
    assert _left(client) == ["evil.mp4"]


@pytest.mark.parametrize("given,kept", [
    ("מסלול ורוד.mp4", "מסלול_ורוד.mp4"), ("a b?c*.MOV", "a_b_c.mov"), ("....mp4", "video.mp4"),
    ("x" * 300 + ".mp4", "x" * 60 + ".mp4"), ("original.mp4", "my_original.mp4"), ("CON.mp4", "my_CON.mp4"),
])
def test_file_names_are_cleaned(given: str, kept: str) -> None:
    assert uploads.safe_name(given) == kept


def test_hebrew_file_name_plays(client: TestClient) -> None:
    video = _upload(client, "מסלול.mp4", CLIP.read_bytes()).json()
    client.post("/api/mode", json={"mode": "video", "video": video["id"]})
    client.post("/api/race/start", json={"duration": 1, "record": False, "realtime": False})
    st = _wait(client)
    assert st["last_error"] is None and st["last_summary"]["frames"] > 0


def test_too_large_upload_stops_early(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("web.server.MAX_UPLOAD_MB", 0)
    assert _upload(client, "big.mp4", CLIP.read_bytes()).status_code == 413
    assert _left(client) == []


def test_size_limit_also_holds_without_a_declared_length(tmp_path: Path) -> None:
    import asyncio

    async def endless():
        while True:
            yield b"0" * 1000

    with pytest.raises(HTTPException) as err:
        asyncio.run(uploads.save_upload(tmp_path, "x.mp4", endless(), max_bytes=10_000))
    assert err.value.status_code == 413 and list(tmp_path.iterdir()) == []


def test_no_upload_while_a_race_is_running(client: TestClient) -> None:
    client.post("/api/mode", json={"mode": "sim", "track": "config/tracks/oval.yaml"})
    client.post("/api/race/start", json={"duration": 30, "record": False, "realtime": True})
    try:
        r = _upload(client, "a.mp4", CLIP.read_bytes())
        assert r.status_code == 409 and "Stop" in r.json()["detail"]
    finally:
        client.post("/api/race/stop")
    assert _upload(client, "a.mp4", CLIP.read_bytes()).status_code == 200


def test_unknown_video_is_refused(client: TestClient) -> None:
    for video in ("nope.mp4", "../../secret.mp4", str(CLIP)):
        assert client.post("/api/mode", json={"mode": "video", "video": video}).status_code == 400


def test_recorded_races_can_be_replayed_and_keep_their_name() -> None:
    assert uploads.replay_name(Path("runs/20261224_210751_web_live_car/original.mp4")) == "20261224_210751_web_live_car"
    assert uploads.replay_name(Path("data/raw_videos/8.mp4")) == "8"
