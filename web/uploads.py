"""The videos of the Video Replay mode: the course videos, a few recorded races and the user's own uploads."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, AsyncIterator

import cv2
from fastapi import HTTPException
from fastapi.concurrency import run_in_threadpool

from src.config import resolve_repo_path

VIDEO_SUFFIXES = (".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm")
MAX_UPLOAD_MB = 500
# Recorded races of the real car that can be replayed without uploading anything
SAMPLE_RUNS = (
    ("20261223_191953_web_live_car", "White board race"),
    ("20261224_210751_web_live_car", "Pink mat race"),
    ("20261223_184441_web_live_car", "Pink mat, easy course"),
)


def uploads_dir() -> Path:
    return resolve_repo_path("data/raw_videos/uploads")


def video_id(path: Path) -> str:
    """Path relative to the repository (absolute for a folder outside it)."""
    root = resolve_repo_path(".").resolve()
    path = path.resolve()
    return (path.relative_to(root) if path.is_relative_to(root) else path).as_posix()


def list_videos(uploads: Path) -> list[dict[str, str]]:
    """``[{"id": path, "label": name shown in the app}]``: course videos, recorded races, own uploads."""
    raw = resolve_repo_path("data/raw_videos")
    course = [p for p in sorted(raw.rglob("*")) if p.suffix.lower() in VIDEO_SUFFIXES
              and not p.is_relative_to(uploads) and not p.is_relative_to(uploads_dir())]
    out = [{"id": video_id(p), "label": p.name} for p in course]
    for run, label in SAMPLE_RUNS:
        path = resolve_repo_path(f"runs/{run}/original.mp4")
        if path.exists():
            out.append({"id": video_id(path), "label": f"{label} ({run[:15]})"})
    if uploads.exists():
        mine = [p for p in uploads.iterdir() if p.suffix.lower() in VIDEO_SUFFIXES]
        out += [{"id": video_id(p), "label": f"My upload: {p.name}"} for p in sorted(mine)]
    return out


def replay_name(path: Path) -> str:
    """Name of a replay's recording folder: a race is called after its folder, not ``original``."""
    return path.parent.name if path.stem in ("original", "overlay") else path.stem


def safe_name(filename: str) -> str:
    """File name without folders or special characters; 400 for a type that is not a video."""
    name = re.split(r"[\\/]", filename or "")[-1].strip()
    stem, suffix = Path(name).stem, Path(name).suffix.lower()
    if suffix not in VIDEO_SUFFIXES:
        raise HTTPException(400, f"Not a video file: choose one of {', '.join(VIDEO_SUFFIXES)}")
    stem = re.sub(r"[^\w\-]+", "_", stem).strip("_.")[:60] or "video"
    if stem.lower() in ("original", "overlay") or re.fullmatch(r"(?i)con|prn|aux|nul|(com|lpt)\d", stem):
        stem = f"my_{stem}"
    return stem + suffix


def probe(path: Path) -> dict[str, Any]:
    """Open the file the way the replay does; ``ValueError`` when no frame can be read from it."""
    cap = cv2.VideoCapture(str(path))
    try:
        ok, frame = cap.read() if cap.isOpened() else (False, None)
        if not ok or frame is None:
            raise ValueError("no readable video in this file")
        fps, frames = float(cap.get(cv2.CAP_PROP_FPS)), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()
    fps = fps if fps > 1.0 else 25.0
    return {"width": frame.shape[1], "height": frame.shape[0], "fps": round(fps, 2),
            "seconds": round(max(0, frames) / fps, 1)}


async def save_upload(folder: Path, filename: str, chunks: AsyncIterator[bytes],
                      max_bytes: int = MAX_UPLOAD_MB * 1_000_000) -> dict[str, Any]:
    """Stream an upload to ``folder``. Only a file that really plays is kept; none is ever overwritten."""
    name = safe_name(filename)
    folder.mkdir(parents=True, exist_ok=True)
    target, n = folder / name, 2
    while True:
        part = target.with_name(target.stem + ".part" + target.suffix + ".tmp")
        if not target.exists() and not part.exists():
            break
        target, n = folder / f"{Path(name).stem}_{n}{Path(name).suffix}", n + 1
    size = 0
    try:
        with part.open("wb") as fh:
            async for chunk in chunks:
                size += len(chunk)
                if size > max_bytes:
                    raise HTTPException(413, f"The video is larger than {max_bytes // 1_000_000} MB")
                await run_in_threadpool(fh.write, chunk)
        if size == 0:
            raise HTTPException(400, "The file is empty")
        try:
            info = await run_in_threadpool(probe, part)
        except (ValueError, cv2.error) as exc:
            raise HTTPException(400, f"This file cannot be played: {exc}") from exc
        part.rename(target)
    finally:
        part.unlink(missing_ok=True)  # refused, broken or cancelled: nothing is left behind
    return {"id": video_id(target), "name": target.name, "size_mb": round(size / 1e6, 1), **info}
