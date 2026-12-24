"""Laps of the real car, measured from a video taken above the mat (``python -m src.benchmark.topdown``).

The software on the car cannot count laps: it only sees the lane in front of it. This tool measures them from
outside, so the result does not depend on the driver that is being judged:

1. the mat's four corners give a first straightened view of the mat; the median of many such views is the
   empty mat, because the car is somewhere else in each of them;
2. every frame is aligned to the empty mat by its printed lines (the phone is held by hand);
3. the car is the largest difference to the empty mat;
4. a lap ends whenever the car drives up through a gate across the lane on the left side of the mat.

The car stands a few cm above the mat, so near the edges it appears shifted away from the camera by about 1 cm.
Whether a wheel touched a line has to be judged by eye.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from src.config import resolve_repo_path

VIDEOS = {"white": "docs/videos/white_board_race_topdown.mp4", "pink": "docs/videos/pink_mat_race_topdown.mp4"}
SIZE = {"white": (400, 1000), "pink": (700, 1000)}  # straightened mat (px); the pink mat is 70 x 100 cm: 1 px = 1 mm
OUT = "docs/assets"
SCALE = 0.5       # alignment works on half that size
SAMPLE_HZ = 10.0


def mat_corners(frame: np.ndarray, mat: str) -> Optional[np.ndarray]:
    """Top left, top right, bottom right, bottom left corner of the mat."""
    if mat == "pink":
        mask = cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), (150, 60, 90), (178, 255, 255))
    else:
        grey = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        mask = cv2.threshold(grey, 0, 255, cv2.THRESH_OTSU)[1]
    k = np.ones((15, 15), np.uint8)
    mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k), cv2.MORPH_OPEN, k)
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not contours:
        return None
    hull = cv2.convexHull(max(contours, key=cv2.contourArea))
    for eps in np.arange(0.01, 0.12, 0.005):
        quad = cv2.approxPolyDP(hull, eps * cv2.arcLength(hull, True), True).reshape(-1, 2).astype(np.float32)
        if len(quad) == 4:
            s, d = quad.sum(1), quad[:, 0] - quad[:, 1]
            return np.float32([quad[s.argmin()], quad[d.argmax()], quad[s.argmax()], quad[d.argmin()]])
    return None


def _first_view(frame: np.ndarray, mat: str) -> Optional[np.ndarray]:
    corners = mat_corners(frame, mat)
    w, h = SIZE[mat]
    return None if corners is None else cv2.getPerspectiveTransform(corners, np.float32([[0, 0], [w, 0], [w, h], [0, h]]))


def _lines(image: np.ndarray) -> np.ndarray:
    """Printed lines only: brightness without its slow changes (shadows, light)."""
    g = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(g, (5, 5), 0).astype(np.float32)
    return g - cv2.GaussianBlur(g, (0, 0), 9)


def empty_mat(path: Path, mat: str, views: int = 60) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    step = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) // views)
    out, i = [], 0
    while cap.grab():
        if i % step == 0:
            frame = cap.retrieve()[1]
            m = _first_view(frame, mat)
            if m is not None:
                out.append(cv2.warpPerspective(frame, m, SIZE[mat]))
        i += 1
    cap.release()
    if len(out) < 10:
        raise RuntimeError(f"no {mat} mat found in {path}")
    return np.median(np.stack(out), axis=0).astype(np.uint8)


def track_car(path: Path, mat: str) -> tuple[np.ndarray, np.ndarray]:
    """``(empty mat, rows of time, x, y)`` of the car on the straightened mat; x, y are NaN where it is not seen."""
    empty = empty_mat(path, mat)
    size = SIZE[mat]
    template = _lines(empty)
    k = np.ones((15, 15), np.uint8)  # the lines may be off by a few px: compare with the local range
    low, high = cv2.erode(empty, k).astype(np.int16), cv2.dilate(empty, k).astype(np.int16)
    mean = np.median(empty[::4, ::4].reshape(-1, 3), axis=0)
    s = np.diag([SCALE, SCALE, 1.0])
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    step, view, last, rows, i = max(1, round(fps / SAMPLE_HZ)), None, None, [], -1

    def align(frame: np.ndarray, m: np.ndarray) -> tuple[float, np.ndarray]:
        straight = _lines(cv2.warpPerspective(frame, m, size, borderValue=(128, 128, 128)))
        try:
            score, fix = cv2.findTransformECC(template, straight, np.eye(3, dtype=np.float32), cv2.MOTION_HOMOGRAPHY,
                                              (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 40, 1e-5), None, 5)
        except cv2.error:
            return -1.0, m
        return score, np.linalg.inv(np.linalg.inv(s) @ fix.astype(float) @ s) @ m

    while cap.grab():
        i += 1
        if i % step:
            continue
        frame = cap.retrieve()[1]
        tries = [align(frame, view)] if view is not None else []
        if not tries or tries[0][0] < 0.6:
            first = _first_view(frame, mat)
            if first is not None:
                tries.append(align(frame, first))
        if not tries:
            rows.append((i / fps, np.nan, np.nan))
            continue
        view = max(tries, key=lambda t: t[0])[1]
        img = cv2.warpPerspective(frame, view, size).astype(np.int16)
        img -= (np.median(img[::4, ::4].reshape(-1, 3), axis=0) - mean).astype(np.int16)
        diff = np.maximum(low - img, img - high).max(axis=2)
        mask = cv2.morphologyEx((diff > 28).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))
        n, _, stats, centres = cv2.connectedComponentsWithStats(mask)
        best = None
        for c in range(1, n):
            area = stats[c, cv2.CC_STAT_AREA]
            if 300 < area < 9000:
                jump = 0.0 if last is None else float(np.hypot(*(centres[c] - last)))
                score = area - 20.0 * max(0.0, jump - 60.0)
                if score > -3000 and (best is None or score > best[0]):
                    best = (score, centres[c])
        if best is not None:
            last = best[1]
        rows.append((i / fps, *(best[1] if best is not None else (np.nan, np.nan))))
    cap.release()
    return empty, np.array(rows)


def lap_times(rows: np.ndarray, size: tuple[int, int], gate: float = 0.5) -> list[float]:
    """Times at which the car drives up through the gate at height ``gate`` on the left side of the mat."""
    y0, x_max = gate * size[1], 0.42 * size[0]
    seen = rows[~np.isnan(rows[:, 1])]
    out: list[float] = []
    for a, b in zip(seen[:-1], seen[1:]):
        if a[1] < x_max and b[1] < x_max and a[2] > y0 >= b[2]:
            t = float(a[0] + (y0 - a[2]) / (b[2] - a[2]) * (b[0] - a[0]))
            if not out or t - out[-1] > 5.0:
                out.append(t)
    return out


def measure(mat: str, path: Path) -> tuple[dict[str, Any], np.ndarray]:
    empty, rows = track_car(path, mat)
    # three gates: a lap is only as good as their agreement
    gates = [lap_times(rows, SIZE[mat], g) for g in (0.3, 0.5, 0.7)]
    n = min(len(g) for g in gates)
    laps = np.array([np.diff(g[:n]) for g in gates])
    seen = rows[~np.isnan(rows[:, 1])]
    image = empty.copy()
    pts = np.round(seen[:, 1:3]).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(image, [pts], False, (0, 130, 0), 3, cv2.LINE_AA)
    return {
        "video": path.name, "mat": mat, "seconds": round(float(rows[-1, 0]), 1),
        "frames_checked": len(rows), "car_seen_pct": round(100.0 * len(seen) / len(rows), 1),
        "laps": int(laps.shape[1]), "lap_times_s": [round(float(v), 1) for v in laps.mean(axis=0)],
        "all_laps_s": round(float(laps.mean(axis=0).sum()), 1), "gates_differ_by_s": round(float(np.ptp(laps, axis=0).max()), 2),
        "laps_per_minute": round(60.0 / float(laps.mean()), 2),
    }, image


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--video", help="one video (default: the two races in docs/videos)")
    ap.add_argument("--mat", choices=sorted(SIZE), help="mat of --video")
    args = ap.parse_args()
    if args.video and not args.mat:
        ap.error("--video needs --mat")
    jobs = {args.mat: args.video} if args.video else VIDEOS
    with ProcessPoolExecutor(max_workers=len(jobs)) as ex:
        results = list(ex.map(measure, jobs, [resolve_repo_path(p) for p in jobs.values()]))
    for result, _ in results:
        print(json.dumps(result))
    if not args.video:
        out = resolve_repo_path(OUT)
        gap = np.full((1000, 40, 3), 255, np.uint8)
        cv2.imwrite(str(out / "topdown_paths.jpg"), np.hstack([results[0][1], gap, results[1][1]]), [cv2.IMWRITE_JPEG_QUALITY, 88])
        (out / "topdown_laps.json").write_text(json.dumps([r for r, _ in results], indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
