"""Fast perspective 3-line corridor tracker (CPU only, ~2-3 ms per frame).

The frame is downscaled to ``process_width`` (320 px) and only the road band below the horizon
(``roi_top``) is analysed, directly in perspective (no bird's-eye warp):

1. **Sheet mask + line-contrast image** per mat theme:

   - ``light`` (white sheet, thin black lines): HSV white ``(0,0,110)..(179,70,255)`` (from a lower V
     in a dim room) AND ``V >= 0.75 * p90`` (a light-grey classroom floor is not bright enough to pass).
   - ``pink`` (pink foam, black OR white ink): hue-wrapping mask ``H in 140..179 | 0..8``,
     ``S >= 50``, ``V >= 60``; line contrast ``min(V, chroma)`` with ``chroma = S*V/(V+60)``
     scaled to the sheet level, so both black and white ink are dark in it.
   - ``dark`` (dark/navy mat, light lines): charcoal / navy mask, inverted brightness so light
     lines become "ink" and the rest of the pipeline is shared.
   - ``auto``: majority vote over the last ``auto_theme_frames`` frames that show a mat, locked once a
     lane has been traced on it. Grey mats are told apart by their ink (darker or lighter than the
     sheet), not by brightness: a white sheet in a dim room is as dark as a dark mat in a bright one.

2. **Strict off-mat rejection** (``found=False``, confidence 0): too little sheet, a hue spread
   (IQR) wider than a printed mat on pink (hands/skin), or a line density of a textured floor.

3. **Black-hat thin-line extraction** (:func:`extract_thin_lines`): wide dark areas, shadows and
   straight sheet edges give ~0, only thin lines survive.

4. **Ground-length blob classification** into ``DASH`` / ``SOLID`` / ``AMBIGUOUS`` and a
   **bottom-up 3-role trace** (``corridor_trace.py``) that continues last frame's whole line first;
   dash-seeded alternatives are tried only when that line is lost or its roles look wrong, so a
   neighbouring hairpin leg cannot steal the trace.

5. **Path**: traced centre rows plus a 2D dash-to-dash chain beyond them; the lookahead point is
   taken ALONG that path at a fixed ground distance (no polynomial extrapolation).

6. **Border sweeps -> early corner cue** in ``[-1, +1]``, rated by the inner apex' depth, with an
   inner-wall guard, a hairpin release and a hairpin hold; then confirmed-jump filters.


The detector keeps a cheap ``debug_state`` snapshot (references to the per-frame arrays it built
anyway); :func:`src.vision.cv_debug.render_cv_debug` turns it into the sidebar mini-screen on
the post-processing thread only.
"""

from __future__ import annotations

import math
import time
from collections import Counter, deque
from dataclasses import dataclass, replace
from typing import Any, Optional

import cv2
import numpy as np

from src.config import VisionConfig
from src.interfaces import LaneDetection, LaneDetector
from src.vision.corridor_trace import (
    AMBIGUOUS,
    DASH,
    NONE,
    SOLID,
    CorridorGeometry,
    CorridorTracker,
    SignalFilter,
    Sweep,
    Trace,
    TraceRow,
    fit_line,
)

THEMES = ("dark", "light", "pink")
KIND_NONE, KIND_DASH, KIND_SOLID, KIND_AMBIG = NONE, DASH, SOLID, AMBIGUOUS
KIND_NAMES = {KIND_DASH: "DASH", KIND_SOLID: "SOLID", KIND_AMBIG: "AMBIGUOUS"}


# ----------------------------------------------------------------------
# Building blocks
# ----------------------------------------------------------------------


def percentile_u8(a: np.ndarray, q: float) -> float:
    """``np.percentile(a, q)`` of a uint8 array from its histogram (several times faster)."""
    cum = np.cumsum(np.bincount(a.ravel(), minlength=256))
    pos = q / 100.0 * (int(cum[-1]) - 1)
    lo = int(pos)
    v0, v1 = np.searchsorted(cum, [lo, min(lo + 1, int(cum[-1]) - 1)], side="right")
    return float(v0 + (pos - lo) * (int(v1) - int(v0)))


def _threshold_table(min_contrast: float, rel_contrast: float) -> np.ndarray:
    """uint8 table background -> smallest black-hat value that counts as a line."""
    thr = np.maximum(min_contrast, rel_contrast * np.arange(256.0))
    return np.clip(np.ceil(np.float32(thr)), 0, 255).astype(np.uint8)


def extract_thin_lines(
    val: np.ndarray,
    kernel: int = 11,
    min_contrast: float = 18.0,
    rel_contrast: float = 0.22,
    bg_rel: float = 0.55,
    valid: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Black-hat thin-line extractor on a "brightness" image where ink is dark.

    ``bh = MORPH_CLOSE(k x k) - val``: lines thinner than ``k`` light up, wide dark areas (floor,
    shadow, the region beyond a straight sheet edge) stay ~0. A pixel is a line pixel when
    ``bh >= max(min_contrast, rel_contrast * background)`` and its local background is at least
    ``bg_rel * p90(background)`` (a line must sit ON the bright sheet).

    Returns ``(line_mask uint8 0/255, black_hat uint8, background uint8)``.
    """
    k = max(3, int(kernel) | 1)
    se = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    # Dark rows above the crop: otherwise a strip of floor between the sheet's far edge and the crop
    # edge is "thin" and comes out as a line.
    bg = cv2.morphologyEx(cv2.copyMakeBorder(val, k, 0, 0, 0, cv2.BORDER_CONSTANT, value=0), cv2.MORPH_CLOSE, se)[k:]
    bh = cv2.subtract(bg, val)
    sample = bg[valid > 0] if valid is not None and np.any(valid) else bg
    p90 = percentile_u8(sample, 90) if sample.size else 255.0
    on_sheet = cv2.inRange(bg, int(math.ceil(bg_rel * p90)), 255)
    bh = cv2.bitwise_and(bh, on_sheet)
    lines = cv2.compare(bh, cv2.LUT(bg, _threshold_table(min_contrast, rel_contrast)), cv2.CMP_GE)
    return cv2.bitwise_and(lines, on_sheet), bh, bg


def add_faint_dashes(mask: np.ndarray, bh: np.ndarray, bg: np.ndarray, rel_contrast: float, min_contrast: float,
                     min_area: int, max_extent: float) -> np.ndarray:
    """Add blurred dashes to a strict line mask: blobs at a lower contrast that are NOT strict
    line pixels yet and at most ``max_extent`` px long. Borders keep their thin, strict shape (a lower
    threshold for everything fattens them and hides their corners)."""
    weak = cv2.compare(bh, cv2.LUT(bg, _threshold_table(min_contrast, rel_contrast)), cv2.CMP_GE)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(weak, connectivity=8)
    if n <= 1:
        return mask
    ok = (stats[:, cv2.CC_STAT_AREA] >= min_area) & (
        np.hypot(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) <= max_extent)
    left = stats[:, cv2.CC_STAT_LEFT]
    ok &= (left > 0) & (left + stats[:, cv2.CC_STAT_WIDTH] < mask.shape[1])  # lens vignette at the edges
    ok[0] = False
    strict = np.bincount(labels[mask > 0], minlength=n)  # a real line already (or a border tip): keep it
    ok &= strict < 0.25 * stats[:, cv2.CC_STAT_AREA]
    return mask | (ok[labels].astype(np.uint8) * 255) if ok.any() else mask


@dataclass
class _Blob:
    label: int
    x0: int
    y0: int
    w: int
    h: int
    area: int
    cx: float
    cy: float
    kind: int = KIND_AMBIG


class CorridorLaneDetector(LaneDetector):
    """Perspective three-line corridor tracker; drop-in :class:`LaneDetector`."""

    def __init__(self, config: VisionConfig | None = None, live: bool = False) -> None:
        self.cfg = config or VisionConfig()
        self.live = bool(live)
        self._real = bool(getattr(self.cfg, "real_course", False))
        threads = int(getattr(self.cfg, "opencv_threads", 1) or 0)
        if threads > 0:
            cv2.setNumThreads(threads)
        self.debug_enabled = True  # snapshot is cheap (references); rendering is elsewhere
        self.debug_state: Optional[dict[str, Any]] = None
        self.reset()

    # ------------------------------------------------------------------
    def reset(self) -> None:
        c = self.cfg
        forced = str(getattr(c, "theme", "auto") or "auto").lower()
        self._forced_theme = forced in THEMES
        self._theme: Optional[str] = forced if forced in THEMES else None
        self._theme_votes: deque[str] = deque(maxlen=max(1, int(getattr(c, "auto_theme_frames", 25))))
        self._theme_locked = self._theme is not None      # (a forced theme never changes)
        self._tracker: Optional[CorridorTracker] = None   # lane half-widths, learned online
        self._line: Optional[np.ndarray] = None           # last trace (row, centre x), bottom -> top
        self._age = 10**6                                 # frames since the lane was last traced
        self._coasted = 0
        self._last_det: Optional[LaneDetection] = None
        self.f_offset = SignalFilter(0.65, 0.35)
        self.f_look = SignalFilter(0.55, 0.35)
        self.f_curv = SignalFilter(0.75, 0.30, release=0.30)
        self._outer_line: Optional[tuple[int, np.ndarray]] = None  # outer border followed last: (bend, (row, x))
        self._bend_dir = 0      # bend the car is in (last clear turn cue), forgotten when dashes are followed
        self._uturn_dir = 0
        self._uturn_left = 0
        self._uturn_level = 0.0
        self._uturn_lead = 0.0
        self._display_pts: Optional[np.ndarray] = None
        self._mat: Optional[np.ndarray] = None  # this frame's pink sheet mask (real course)
        self._strong_streak = 0
        self._weak_frames = 0
        self._bend_frames = 0
        self._trust = 0              # frames for which the last clearly seen lane still rules out a hop
        self._acquired = False
        self._speed_hint = 0.0
        self.last_latency_ms = 0.0

    def set_speed_hint(self, speed_pct: float) -> None:
        self._speed_hint = float(speed_pct)

    # ------------------------------------------------------------------
    # Geometry helpers (processing-image coordinates, full frame height)
    # ------------------------------------------------------------------
    def _geometry(self, w: int, h: int) -> None:
        c = self.cfg
        pw = int(getattr(c, "process_width", 320))
        ph = max(8, int(round(pw * h / float(w))))
        self.pw, self.ph = pw, ph
        self.y_h = float(getattr(c, "horizon", 0.524)) * ph
        self.y0 = int(round(float(getattr(c, "roi_top", 0.55)) * ph))
        self.y1 = ph
        self.d_bottom = max(1.0, (ph - 1) - self.y_h)
        self.cx = 0.5 * (pw - 1)
        hfov = math.radians(float(getattr(c, "camera_hfov_deg", 105.0)))
        self.focal = (0.5 * pw) / math.tan(0.5 * hfov)

    def _depth(self, y: float) -> float:
        return max(0.5, y - self.y_h)

    # ------------------------------------------------------------------
    # 1. Theme masks
    # ------------------------------------------------------------------
    @staticmethod
    def _theme_fractions(hsv: np.ndarray) -> dict[str, float]:
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        n = float(h.size) or 1.0
        white = (s <= 70) & (v >= 110)
        pink = ((h >= 140) | (h <= 8)) & (s >= 50) & (v >= 60)
        dark = ((v <= 110) & (s <= 90)) | ((h >= 95) & (h <= 135) & (s >= 50) & (v <= 170))
        return {"light": float(np.count_nonzero(white)) / n, "pink": float(np.count_nonzero(pink)) / n,
                "dark": float(np.count_nonzero(dark)) / n}

    @staticmethod
    def _grey_theme(near: np.ndarray) -> Optional[str]:
        """``light`` / ``dark`` for a grey surface from its ink; None without any (bare floor, desk)."""
        v = near[..., 2][near[..., 1] <= 90]
        if v.size < 0.45 * near[..., 2].size:
            return None
        sheet = percentile_u8(v, 50)
        dark_ink, light_ink = np.count_nonzero(v < 0.55 * sheet), np.count_nonzero(v > 1.7 * sheet)
        if max(dark_ink, light_ink) < 0.01 * v.size:
            return None
        return "light" if dark_ink > light_ink else "dark"

    def _vote_theme(self, hsv: np.ndarray) -> Optional[str]:
        if self._theme_locked:
            return self._theme
        # Vote on the near half of the ROI only (that is where the mat is under the car)
        near = hsv[hsv.shape[0] // 2:]
        fr = self._theme_fractions(near)
        best: Optional[str] = max(fr, key=fr.get)
        if best != "pink":
            best = self._grey_theme(near)
        elif fr["pink"] < 0.30:
            best = None
        if best is not None:  # off-mat frames (floor, hand, wall) abstain
            self._theme_votes.append(best)
        if not self._theme_votes:
            return None
        self._theme = Counter(self._theme_votes).most_common(1)[0][0]
        self._theme_locked = self._acquired and len(self._theme_votes) == self._theme_votes.maxlen
        return self._theme

    def _sheet_and_val(self, roi: np.ndarray, hsv: np.ndarray, theme: str) -> tuple[np.ndarray, np.ndarray, float]:
        """Return (sheet mask 0/255, line-contrast image with dark ink, hue IQR)."""
        h, s, v = cv2.split(hsv)
        hue_iqr = 0.0
        if theme == "light":
            grey = v[::2, ::2][s[::2, ::2] <= 70]
            dim = 0.75 * percentile_u8(grey, 90) if grey.size else 110.0
            white = cv2.inRange(hsv, (0, 0, int(min(max(dim, 70.0), 110.0))), (179, 70, 255))
            cand = v[white > 0]
            if cand.size:
                p90 = percentile_u8(cand, 90)
                white &= ((v >= 0.75 * p90).astype(np.uint8) * 255)
            return white, v, hue_iqr
        if theme == "pink":
            m1 = cv2.inRange(hsv, (140, 50, 60), (179, 255, 255))
            m2 = cv2.inRange(hsv, (0, 50, 60), (8, 255, 255))
            sheet = cv2.bitwise_or(m1, m2)
            level = np.arange(256, dtype=np.float32)
            vf = v.astype(np.float32)
            chroma = cv2.multiply(s.astype(np.float32), cv2.LUT(v, level / (level + 60.0)))
            sel = sheet[::2, ::2] > 0  # a quarter of the pixels is plenty for medians
            if np.count_nonzero(sel) >= 30:
                hs = h[::2, ::2][sel]
                hs = np.where(hs >= 90, hs - 90, hs + 90).astype(np.uint8)  # red/pink wraps around 0: centre it
                hue_iqr = percentile_u8(hs, 75) - percentile_u8(hs, 25)
                c_med = max(1.0, float(np.median(chroma[::2, ::2][sel])))
                v_med = percentile_u8(v[::2, ::2][sel], 50)
                chroma *= v_med / c_med
            return sheet, cv2.min(vf, chroma).astype(np.uint8), hue_iqr
        # dark mat: charcoal or navy; light lines become dark ink in the inverted brightness
        m1 = cv2.inRange(hsv, (0, 0, 0), (179, 90, 110))
        m2 = cv2.inRange(hsv, (95, 50, 0), (135, 255, 170))
        sheet = cv2.bitwise_or(m1, m2)
        return sheet, cv2.bitwise_not(v), hue_iqr

    # ------------------------------------------------------------------
    # 2. Blob classification
    # ------------------------------------------------------------------
    def _classify(self, lines: np.ndarray, sheet: np.ndarray, theme: str) -> tuple[np.ndarray, list[_Blob], np.ndarray]:
        n, labels, stats, cents = cv2.connectedComponentsWithStats(lines, connectivity=8)
        blobs: list[_Blob] = []
        kinds = np.zeros(n, dtype=np.uint8)
        rh, rw = lines.shape
        min_area = int(getattr(self.cfg, "min_line_area", 6))
        perp = bool(getattr(self.cfg, "light_perpendicular_dash_test", True))
        self._mat = cv2.bitwise_or(sheet, lines) if self._real and theme == "pink" else None  # with its ink
        for i in range(1, n):
            x0, y0, w, h, area = (int(v) for v in stats[i])
            if area < min_area:
                continue
            b = _Blob(i, x0, y0, w, h, area, float(cents[i][0]), float(cents[i][1]))
            yt, yb = y0 + self.y0, y0 + h - 1 + self.y0
            d_top, d_bot = self._depth(yt), self._depth(yb)
            extent = math.hypot(w, h)
            # Ground length in dash lengths. dash_len(d) = base + quad * d^2 is the image length
            # of one dash at depth d, i.e. a ground span of 1/d_top - 1/d_bot = quad per dash;
            # the lateral extent converts with the focal length (x_ground = x * h / d).
            quad = max(1e-6, float(getattr(self.cfg, "dash_len_quad", 0.0055)))
            along = (1.0 / d_top - 1.0 / d_bot) / quad
            lateral = w / (0.5 * (d_top + d_bot) * self.focal * quad)
            n_dash = math.hypot(along, lateral)
            if n_dash >= 3.0 and extent >= 20.0:
                kind = KIND_SOLID
            elif n_dash <= (1.8 if extent < 20.0 else 1.5):  # 1 px matters on small far blobs only
                kind = KIND_DASH
            else:
                kind = KIND_AMBIG
            if kind == KIND_DASH and extent >= 40.0 and self._forked(labels, b):
                kind = KIND_SOLID  # two borders meeting (inner apex of a hairpin), not a dash
            if kind == KIND_DASH and theme == "pink" and (x0 <= 0 or x0 + w >= rw):
                kind = KIND_AMBIG  # clipped border tips at the image edge never masquerade as dashes
            if kind == KIND_DASH and perp and not self._sheet_both_sides(labels, i, b, sheet):
                kind = KIND_AMBIG
            if kind == KIND_DASH and self._mat is not None and self._off_mat(b.cx, b.cy):
                kind = KIND_AMBIG  # the mat's own edge or its outer border, broken into pieces
            b.kind = kind
            kinds[i] = kind
            blobs.append(b)
        # Crossing patterns (checkered start/finish, zebra): >= 3 "dashes" side by side at the
        # same depth are never a centre line
        dashes = [b for b in blobs if b.kind == KIND_DASH]
        for b in dashes:
            side = [o for o in dashes if o is not b and o.y0 < b.y0 + b.h and b.y0 < o.y0 + o.h
                    and abs(o.cx - b.cx) > 0.5 * (o.w + b.w)]
            if len(side) >= 2:
                b.kind = KIND_AMBIG
                kinds[b.label] = KIND_AMBIG
        return labels, blobs, kinds

    def _off_mat(self, x: float, row: float) -> bool:
        """This point cannot be on the lane's centre line. The whole lane is printed on the mat, so
        whatever is less than half a lane beside its centre is mat as well (or outside the image)."""
        mat = self._mat
        rh, rw = mat.shape
        reach = 0.35 * float(getattr(self.cfg, "width_slope", 4.0)) * max(row + self.y0 - self.y_h, 1.0)
        y = min(max(round(row), 0), rh - 1)
        for c in (round(x - reach), round(x + reach)):
            # (three samples: a speck of glare is not the floor)
            if 3 <= c < rw - 3 and not mat[y, c] and not mat[y, c - 3] and not mat[y, c + 3]:
                return True
        return False

    @staticmethod
    def _forked(labels: np.ndarray, b: _Blob) -> bool:
        """A dash fills its convex hull, also when curved; the V / X of two lines meeting does not."""
        pts = cv2.findNonZero((labels[b.y0:b.y0 + b.h, b.x0:b.x0 + b.w] == b.label).astype(np.uint8))
        return b.area < 0.6 * (cv2.contourArea(cv2.convexHull(pts)) + 1.0)

    def _sheet_both_sides(self, labels: np.ndarray, lab: int, b: _Blob, sheet: np.ndarray) -> bool:
        """A centre dash has sheet on BOTH sides perpendicular to its orientation."""
        sub = (labels[b.y0:b.y0 + b.h, b.x0:b.x0 + b.w] == lab).astype(np.uint8)
        m = cv2.moments(sub, binaryImage=True)
        if m["m00"] <= 0:
            return False
        mu20, mu02, mu11 = m["mu20"] / m["m00"], m["mu02"] / m["m00"], m["mu11"] / m["m00"]
        theta = 0.5 * math.atan2(2.0 * mu11, mu20 - mu02)  # major axis angle
        lam_minor = 0.5 * (mu20 + mu02) - 0.5 * math.sqrt(4 * mu11 * mu11 + (mu20 - mu02) ** 2)
        half_thick = 2.0 * math.sqrt(max(0.0, lam_minor)) + 1.0
        nx, ny = -math.sin(theta), math.cos(theta)
        cx = b.x0 + m["m10"] / m["m00"]
        cy = b.y0 + m["m01"] / m["m00"]
        hh, ww = sheet.shape
        ok = 0
        for sgn in (-1.0, 1.0):
            hit = False
            for dist in (half_thick + 2.0, half_thick + 5.0, half_thick + 9.0):
                px, py = int(round(cx + sgn * nx * dist)), int(round(cy + sgn * ny * dist))
                if 0 <= px < ww and 0 <= py < hh and sheet[py, px]:
                    hit = True
                    break
            ok += hit
        return ok == 2

    # ------------------------------------------------------------------
    # 3. Trace
    # ------------------------------------------------------------------
    def _crossings(self, lines: np.ndarray, labels: np.ndarray, kinds: np.ndarray, rows: np.ndarray) -> list:
        """Per scanline ``(xs, kinds, labels)`` of short runs; sideways lines (long runs) are left
        to the sweep and dash-chain steps. One vectorized pass over all rows."""
        out: list = [([], [], []) for _ in rows]
        m = (lines[rows] > 0).astype(np.int8)
        pad = np.zeros((len(rows), 1), np.int8)
        d = np.diff(np.hstack([pad, m, pad]), axis=1)
        sr, sc = np.nonzero(d == 1)
        ec = np.nonzero(d == -1)[1]
        if sr.size == 0:
            return out
        geo = self._tracker.geometry
        max_run = np.array([max(6.0, 0.6 * min(geo.hl(r), geo.hr(r))) for r in rows.tolist()])
        labs = labels[rows[sr], (sc + ec - 1) // 2]
        ks = kinds[labs]
        keep = (ks != KIND_NONE) & (ec - sc <= max_run[sr])
        for i, x, k, lab in zip(sr[keep].tolist(), (0.5 * (sc + ec - 1))[keep].tolist(), ks[keep].tolist(),
                                labs[keep].tolist()):
            xs, kk, ll = out[i]
            xs.append(x)
            kk.append(k)
            ll.append(lab)
        return out

    def _trace_corridor(self, rows: np.ndarray, crossings: list, fresh: bool) -> Optional[Trace]:
        """Continue last frame's line; dash-seeded alternatives only if it is lost or inconsistent."""
        tracker = self._tracker
        tried: list[Trace] = []
        if not fresh:
            prev = self._line
            start = np.interp(rows, prev[::-1, 0], prev[::-1, 1])
            trace = self._on_mat(tracker.trace(rows.tolist(), crossings, start.tolist()))
            # (a lane seen between both its borders needs no dash: the only one in view may be smeared)
            framed = self._real and min(trace.n_left, trace.n_right) >= 8 and trace.mismatches <= 2
            if self._trace_ok(trace, False) and (trace.consistent() or framed):
                self._trust = int(getattr(self.cfg, "hop_guard_frames", 6))
                return trace
            self._trust -= 1
            tried.append(trace)
        ref = float(self._line[0, 1]) if not fresh else 0.5 * self.pw
        if not self._real:
            xs_seen: list[float] = []
            for xs, ks, _ in crossings[: max(1, int(0.7 * len(crossings)))]:
                for x, k in zip(xs, ks):
                    if k == KIND_DASH and all(abs(x - o) > 10.0 for o in xs_seen):
                        xs_seen.append(x)
            for x in sorted(xs_seen, key=lambda x: abs(x - ref))[:4]:
                tried.append(tracker.trace(rows.tolist(), crossings, [x] * len(rows)))
            good = [t for t in tried if self._trace_ok(t, fresh)]
            return max(good, key=Trace.score) if good else None
        seeds: dict[int, tuple[int, float]] = {}  # nearest crossing of every dash
        for i, (xs, ks, labs) in enumerate(crossings[: max(1, int(0.7 * len(crossings)))]):
            for x, k, lab in zip(xs, ks, labs):
                if k == KIND_DASH and lab not in seeds:
                    seeds[lab] = (i, x)
        row_list = rows.tolist()
        for i, x in sorted(seeds.values(), key=lambda s: abs(s[1] - ref) + 2.0 * s[0])[:4]:
            tried.append(self._on_mat(tracker.trace_from(row_list, crossings, i, x)))
        good = [t for t in tried if self._trace_ok(t, fresh) and (fresh or not self._swaps_border(t))]
        if not fresh and self._trust > 0:  # the lane cannot jump sideways: that is a neighbour, or a fork
            near = [t for t in good if t is tried[0] or abs(
                t.rows[0].center - float(np.interp(t.rows[0].row, prev[::-1, 0], prev[::-1, 1]))
            ) <= 0.6 * tracker.geometry.hl(t.rows[0].row)]
            if near and max(t.score() for t in near) > 0.0:  # (a solid line as the center is no lane to protect)
                good = near
        if good:
            return max(good, key=Trace.score)
        return None if fresh else self._border_of_bend(row_list, crossings)

    def _border_of_bend(self, rows: list, crossings: list) -> Optional[Trace]:
        """In a tight bend the lane itself leaves the image sideways and only the outer border still
        crosses it, far from where the lane was: pick the lane up from that border (the nearest long
        line). Only for an acquired lane that is known to bend, or whose border shows it: running up
        across the middle of the image to the other side, as no border of a straight lane does."""
        if not self._acquired:
            return None
        lines: dict[int, list[tuple[int, float]]] = {}
        for i, (xs, ks, labs) in enumerate(crossings):
            for x, k, lab in zip(xs, ks, labs):
                if k in (KIND_SOLID, KIND_AMBIG):
                    lines.setdefault(lab, []).append((i, x))
        lines = {lab: pts for lab, pts in lines.items() if len(pts) >= 6}
        if not lines:
            return None
        pts = min(lines.values(), key=lambda q: q[0][0])
        d, x0, x1 = self._bend_dir, pts[0][1], pts[-1][1]
        if not d and abs(x1 - x0) >= 0.4 * self.pw and (x0 - 0.5 * self.pw) * (x1 - 0.5 * self.pw) < 0.0:
            d = self._bend_dir = 1 if x1 > x0 else -1
        if not d:
            return None
        geo, k = self._tracker.geometry, pts[0][0]
        x = np.interp(np.arange(k, len(rows)), [i for i, _ in pts], [v for _, v in pts])
        start = [float(v + (geo.hl(r) if d > 0 else -geo.hr(r))) for v, r in zip(x, rows[k:])]
        trace = self._on_mat(self._tracker.trace(rows[k:], crossings[k:], start))
        border = trace.n_left if d > 0 else trace.n_right
        return trace if border >= 4 and self._trace_ok(trace, False) else None

    def _outer_border_trace(self, trace: Trace, rows: np.ndarray, crossings: list) -> Trace:
        """In a tight bend the dashes leave the image and the outer border slides to its middle. A
        long solid line near the car is never the dashed centre: re-trace with it as the border on
        the outside of the bend the car is in. Without a recent bend the trace stays as it is."""
        horizon = self._tracker.geometry.horizon_row
        near = horizon + 0.5 * (rows[0] - horizon)
        solid = [t for t in trace.rows if t.row >= near and t.dash_kind == KIND_SOLID]
        if trace.n_true_dash_rows or len(solid) < 4 or not self._bend_dir:
            return trace
        geo, d = self._tracker.geometry, self._bend_dir
        line = np.array([(t.row, t.dash) for t in solid])[::-1]
        x = np.interp(rows, line[:, 0], line[:, 1])
        start = [float(v + (geo.hl(r) if d > 0 else -geo.hr(r))) for v, r in zip(x, rows.tolist())]
        alt = self._on_mat(self._tracker.trace(rows.tolist(), crossings, start))
        border = alt.n_left if d > 0 else alt.n_right
        return alt if border >= 4 and self._trace_ok(alt, False) and alt.mismatches < trace.mismatches else trace

    def _one_line_trace(self, trace: Trace, rows: np.ndarray, labels: np.ndarray) -> Trace:
        """Half way round a hairpin the car looks straight at the corner's outer border: one line across the
        whole picture. Its two halves are not the two borders of a lane that runs straight on. Follow only the
        part that climbs towards the corner's side, as the border on the outside."""
        both = {t.left_label for t in trace.rows} & {t.right_label for t in trace.rows} - {0}
        if not both or trace.n_true_dash_rows >= 3:
            return trace
        lean = self._lean()
        d = self._bend_dir or (0 if abs(lean) < 0.25 else 1 if lean > 0 else -1)
        if not d:
            return trace
        ys, xs = np.nonzero(np.isin(labels, list(both)))
        count = np.bincount(xs, minlength=self.pw)
        cols = np.nonzero(count)[0]
        y = (np.bincount(xs, weights=ys, minlength=self.pw)[cols] / count[cols])[::d]  # along the way, side d last
        x = cols[::d]
        # the stretch that climbs most (rows count downwards)
        low = np.maximum.accumulate(y)
        end = int(np.argmax(low - y))
        begin = int(np.argmax(y[:end + 1]))
        geo, out = self._tracker.geometry, []
        for r in rows.tolist():
            if end > begin and y[end] <= r <= y[begin]:
                i = begin + int(np.argmin(np.abs(y[begin:end + 1] - r)))
                line = float(x[i])
                centre = line + (geo.hl(r) if d > 0 else -geo.hr(r))
                out.append(TraceRow(row=float(r), center=centre, **{
                    "left" if d > 0 else "right": line, "left_kind" if d > 0 else "right_kind": KIND_SOLID,
                    "left_label" if d > 0 else "right_label": min(both)}))
        if len(out) < 4:  # it lies level: the lane leaves the picture beside the car
            side = 0.5 * self.pw * (1.0 + 0.9 * d)
            out = [TraceRow(row=float(r), center=side) for r in rows[:6].tolist()]
        self._bend_dir = d
        return Trace(out)

    def _outer_ahead(self, blobs: list[_Blob], labels: np.ndarray, d: int) -> bool:
        """Does one line cross the whole picture less than ``outer_ahead_lanes`` lane widths in front of the car,
        all the way to side ``d``? Then the car still faces the outer border of a corner to that side."""
        if not self._real:
            return False
        geo, reach = self._tracker.geometry, float(getattr(self.cfg, "outer_ahead_lanes", 1.4))
        for b in blobs:
            if b.w < 0.85 * self.pw or b.kind not in (KIND_SOLID, KIND_AMBIG):
                continue
            half = labels[:, self.pw // 2:] if d > 0 else labels[:, : self.pw // 2]
            ys = np.nonzero((half == b.label).any(axis=1))[0]
            # (a lane width is ``focal / distance`` lane widths wide in the picture)
            if len(ys) and geo.hl(float(ys[0])) + geo.hr(float(ys[0])) >= self.focal / reach:
                return True
        return False

    def _swaps_border(self, trace: Trace) -> bool:
        """Is the outer border of the present bend, followed until now, suddenly the lane's inner one? It cannot be:
        a mark printed on the mat outside the lane passed for a dash. Two dashes in a row are a lane again."""
        if self._outer_line is None or len(trace.dash_labels) >= 2:
            return False
        d, line = self._outer_line
        inner = [(t.row, x) for t in trace.rows for x in ((t.right if d > 0 else t.left),) if x is not None]
        if not inner:
            return False
        geo = self._tracker.geometry
        off = [abs(x - float(np.interp(r, line[:, 0], line[:, 1]))) / max(24.0, geo.hl(r)) for r, x in inner]
        return float(np.median(off)) <= 0.5

    def _on_outer_border(self, trace: Optional[Trace]) -> bool:
        """The acquired lane is followed along the long border on the outside of the present bend."""
        if trace is None or not self._bend_dir or not self._acquired:
            return False
        side = "left_kind" if self._bend_dir > 0 else "right_kind"
        return sum(getattr(t, side) in (KIND_SOLID, KIND_AMBIG) for t in trace.rows) >= 4

    def _on_mat(self, trace: Trace) -> Trace:
        """The trace up to where it leaves the mat: beside its center line the mat cannot end."""
        if self._mat is not None and trace.rows:
            run = 0
            for i, t in enumerate(trace.rows):
                run = run + 1 if self._off_mat(t.center, t.row) else 0
                if run == 3:
                    del trace.rows[i - 2 if i >= 12 else 0:]  # (a stub at the mat's edge is no lane)
                    break
        return trace

    def _inside_out(self, trace: Trace) -> bool:
        """In a bend, the only line in view taken for the border on its inside although it starts on the
        far side of the image: it is the outer one, and the lane lies on its other side."""
        d = self._bend_dir
        inner, outer = (trace.n_right, trace.n_left) if d > 0 else (trace.n_left, trace.n_right)
        if not d or outer or inner < 4 or trace.n_true_dash_rows:
            return False
        near = next(x for t in trace.rows for x in ((t.right if d > 0 else t.left),) if x is not None)
        return (near - 0.5 * self.pw) * d < 0.0

    def _trace_ok(self, trace: Trace, fresh: bool) -> bool:
        """A fresh start needs real dashes with every line in its role; a tracked lane may bridge a
        dash gap or a bend on its borders alone."""
        if len(trace.rows) < int(getattr(self.cfg, "trace_min_rows", 4)):
            return False
        if self._real and (trace.shifted or not fresh and self._inside_out(trace)):
            return False
        if not fresh:
            dash = trace.n_true_dash_rows or trace.n_dash_rows >= (3 if self._real else 1)
            return bool(dash) or trace.n_left >= 3 or trace.n_right >= 3
        horizon = self._tracker.geometry.horizon_row
        if trace.near_mismatches(horizon + 0.35 * (trace.rows[0].row - horizon)) > 2:
            return False
        dashes = len(trace.dash_labels)
        return dashes >= 2 or (dashes >= 1 and trace.n_left + trace.n_right >= 6)

    # ------------------------------------------------------------------
    # 4. Path beyond the trace + lookahead
    # ------------------------------------------------------------------
    @staticmethod
    def _blob_axes(labels: np.ndarray, cents: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Main axis direction and elongation of every blob (second moments)."""
        n = len(cents)
        flat = np.flatnonzero(labels)
        lab = labels.ravel()[flat]
        rows, cols = np.divmod(flat, labels.shape[1])
        count = np.maximum(np.bincount(lab, minlength=n), 1)
        mx = np.bincount(lab, cols, n) / count
        my = np.bincount(lab, rows, n) / count
        dx, dy = cols - mx[lab], rows - my[lab]
        sxx = np.bincount(lab, dx * dx, n) / count
        syy = np.bincount(lab, dy * dy, n) / count
        sxy = np.bincount(lab, dx * dy, n) / count
        angle = 0.5 * np.arctan2(2 * sxy, sxx - syy)
        root = np.sqrt(((sxx - syy) / 2) ** 2 + sxy**2)
        minor = np.maximum((sxx + syy) / 2 - root, 1e-3)
        major = np.maximum((sxx + syy) / 2 + root, 0.0)
        return np.column_stack([np.cos(angle), np.sin(angle)]), np.sqrt(major / minor)

    @staticmethod
    def _wall_shadow(labels: np.ndarray, kinds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(solid, shadow)`` masks: pixels of solid borders, and every pixel straight beyond (above) one.
        A dash in the shadow may belong to a neighbour lane; the border itself is not part of it."""
        solid = (kinds == KIND_SOLID)[labels]
        return solid, np.maximum.accumulate(solid[::-1], axis=0)[::-1] & ~solid

    @staticmethod
    def _behind_wall(pos: np.ndarray, cands: np.ndarray, walls: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        """Candidates in a border's shadow that ``pos`` can only reach across that border. (Seen from inside
        a lane its borders lean outward, so all beyond them is in their shadow. Round a corner so are the lane's
        own dashes, but there no border lies between one dash and the next.)"""
        solid, shadow = walls
        h, w = solid.shape
        at = np.round(cands).astype(int)
        out = shadow[np.clip(at[:, 1], 0, h - 1), np.clip(at[:, 0], 0, w - 1)].copy()
        for i in np.flatnonzero(out):
            vec = cands[i] - pos
            n = int(np.abs(vec).max()) - 3  # one sample per pixel, without both dashes' own ends
            if n <= 2:
                out[i] = False
                continue
            line = np.round(pos + np.linspace(0.0, 1.0, n + 4)[2:-2, None] * vec).astype(int)
            x, y = np.clip(line[:, 0], 0, w - 2), np.clip(line[:, 1], 0, h - 1)
            out[i] = bool((solid[y, x] | solid[y, x + 1]).any())
        return out

    def _follow_dashes(self, centers: list[tuple[float, float]], used: set, labels: np.ndarray, cents: np.ndarray,
                       accepted: np.ndarray, walls: Optional[tuple[np.ndarray, np.ndarray]] = None,
                       ) -> list[tuple[float, float]]:
        """Hop from dash to dash past the last traced dash (sideways lane in a bend). The first hop
        may follow the trace or the last dash's own axis; the longest chain wins. With ``walls``
        (``_wall_shadow``) no hop crosses a solid border into a neighbour lane."""
        ids = np.array([i for i in np.flatnonzero(accepted) if int(i) not in used], int)
        if ids.size == 0 or not centers:
            return []
        all_axes, elong = self._blob_axes(labels, cents)
        cands, axes, long_ = cents[ids].astype(float), all_axes[ids], elong[ids] >= 1.8
        tail = centers[-5:]
        pos = np.array(tail[-1], float)
        trace = pos - np.array(tail[0], float)
        norm = float(np.hypot(*trace))
        starts = [trace / norm if norm > 1e-6 else np.array([0.0, -1.0])]
        rh, w = labels.shape
        last = int(labels[min(max(int(round(pos[1])), 0), rh - 1), min(max(int(round(pos[0])), 0), w - 1)])
        if last and elong[last] >= 1.8:
            axis = all_axes[last] if all_axes[last] @ starts[0] >= 0 else -all_axes[last]
            starts.append(axis)
            if axis @ starts[0] < 0.25:  # dash across the trace: the lane may turn either way
                starts.append(-axis)
        free = cands[:, 1] < pos[1] + 4.0
        chains = [[] if d[1] > 0.5 else self._hop(cands, axes, long_, free.copy(), pos, d, walls) for d in starts]
        if len(chains) == 3 and len(chains[1]) >= 2 and len(chains[2]) >= 2:
            chains = chains[:1]  # dashes both ways: a junction, don't turn
        return max(chains, key=self._chain_score)

    def _chain_score(self, chain: list[tuple[float, float]]) -> float:
        """Longer chains win; one that stays near last frame's line wins a close call."""
        if not chain or self._display_pts is None:
            return float(len(chain))
        pts = np.asarray(chain)
        old = self._display_pts - np.array([0.0, self.y0])
        d = np.hypot(pts[:, None, 0] - old[None, :, 0], pts[:, None, 1] - old[None, :, 1]).min(axis=1)
        return len(chain) - float(np.mean(d)) / (0.05 * self.pw)

    def _hop(self, cands, axes, long_, free, pos, direction, walls=None) -> list[tuple[float, float]]:
        """Greedy dash-to-dash walk: max 50 deg per hop, 100 deg in total, never back to the car.
        A hop's angle may pass in the image OR on the ground: perspective makes the first dash of a
        bend look like a 60-70 deg kink although the lane turns by ~30 deg there."""
        cos_hop, cos_axis, cos_total = (math.cos(math.radians(a)) for a in (50, 35, 100))
        slope = float(getattr(self.cfg, "width_slope", 5.09))
        horizon = self.y_h - self.y0
        initial = direction
        half = 0.5 * self.pw

        def ground(q: np.ndarray) -> np.ndarray:
            """Image points -> ground (X right, Y toward the car), camera heights."""
            d = np.maximum(q[..., 1] - horizon, 2.0)
            out = np.empty(q.shape)
            out[..., 0] = (q[..., 0] - half) / d
            out[..., 1] = -self.focal / d
            return out

        gcands = ground(cands)
        ga = ground(cands + axes) - ground(cands - axes)
        ga /= np.maximum(np.linalg.norm(ga, axis=1, keepdims=True), 1e-9)
        gdir = ground(pos + 2.0 * direction) - ground(pos - 2.0 * direction)
        gdir = gdir / max(float(np.linalg.norm(gdir)), 1e-9)
        ginit = gdir
        chain: list[tuple[float, float]] = []
        while len(chain) < 8 and free.any():
            max_gap = max(8.0, 1.1 * slope * max(pos[1] - horizon, 1.0))
            vec = cands - pos
            dist = np.maximum(np.hypot(vec[:, 0], vec[:, 1]), 1e-6)
            cos = (vec @ direction) / dist
            along = np.abs(np.einsum("ij,ij->i", vec, axes)) / dist
            gvec = gcands - ground(pos)
            gdist = np.maximum(np.hypot(gvec[:, 0], gvec[:, 1]), 1e-9)
            gcos = (gvec @ gdir) / gdist
            galong = np.abs(np.einsum("ij,ij->i", gvec, ga)) / gdist
            # 1 px is a large ground angle near the horizon: ground angles count from 10 rows below it
            near = cands[:, 1] - horizon >= 10.0
            in_image = (cos >= cos_hop) & (~long_ | (along >= cos_axis)) & ((vec @ initial) / dist >= cos_total)
            on_ground = (near & (gcos >= cos_hop) & (~long_ | (galong >= cos_axis))
                         & ((gvec @ ginit) / gdist >= cos_total) & (gdist <= 1.1 * slope))
            ok = free & (dist >= 1.0) & (dist <= max_gap) & (vec[:, 1] <= 0.25 * dist) & (in_image | on_ground)
            cos = np.where(on_ground, np.maximum(cos, gcos), cos)
            if walls is not None and ok.any():
                ok[ok] = ~self._behind_wall(pos, cands[ok], walls)
            if not ok.any():
                break
            k = int(np.argmin(np.where(ok, dist / max_gap + 2.0 * (1.0 - cos), np.inf)))
            step = vec[k] / dist[k]
            if long_[k]:
                step = 0.5 * step + 0.5 * (axes[k] if axes[k] @ step >= 0 else -axes[k])
            direction = 0.4 * direction + 0.6 * step
            direction = direction / np.linalg.norm(direction)
            gstep = gvec[k] / gdist[k]
            if long_[k]:
                gstep = 0.5 * gstep + 0.5 * (ga[k] if ga[k] @ gstep >= 0 else -ga[k])
            gdir = 0.4 * gdir + 0.6 * gstep
            gdir = gdir / max(float(np.linalg.norm(gdir)), 1e-9)
            pos = cands[k]
            free[k] = False
            chain.append((float(pos[0]), float(pos[1])))
        return chain

    @staticmethod
    def _forward_only(path: np.ndarray, slack: float = 4.0) -> np.ndarray:
        """Cut the path where it comes back toward the car (a hairpin's return leg)."""
        if len(path) < 2:
            return path
        top = np.minimum.accumulate(path[:, 1])
        back = np.nonzero(path[:, 1] > top + slack)[0]
        return path[: back[0]] if len(back) and back[0] >= 2 else path

    @staticmethod
    def _near_x(trace: Trace, y_near: float) -> float:
        pts = trace.rows[:8]
        rows = np.array([t.row for t in pts])
        xs = np.array([t.center for t in pts])
        if len(pts) == 1:
            return float(xs[0])
        slope, icpt = fit_line(rows, xs)
        return slope * float(np.clip(y_near, rows.min(), rows.max())) + icpt

    @staticmethod
    def _along_path(path: np.ndarray, near_x: float, y_near: float, y_far: float, horizon_row: float, focal: float,
                    cx: float) -> tuple[float, float]:
        """Path point ``(x, row)`` as far along the GROUND from the near row as a straight lane's
        ``y_far`` row is (the path's end if it is shorter): Z = f / d, X = (x - cx) / d."""
        start = [near_x, min(y_near, float(path[0, 1])) if len(path) else y_near]
        pts = np.vstack([[start], path[path[:, 1] < y_near - 1e-6]]) if len(path) else np.array([start])
        if len(pts) < 2:
            return float(pts[-1, 0]), float(pts[-1, 1])
        d = np.maximum(pts[:, 1] - horizon_row, 2.0)
        gx, gz = (pts[:, 0] - cx) / d, focal / d
        cum = np.concatenate(([0.0], np.cumsum(np.hypot(np.diff(gx), np.diff(gz)))))
        target = focal / max(y_far - horizon_row, 2.0) - focal / max(pts[0, 1] - horizon_row, 2.0)
        t = min(max(target, 0.0), cum[-1])
        return float(np.interp(t, cum, pts[:, 0])), float(np.interp(t, cum, pts[:, 1]))

    @staticmethod
    def _arc_smooth(path: np.ndarray, n_out: int = 24, step: float = 3.0, sigma: float = 2.5) -> np.ndarray:
        """Gaussian smoothing along the path, resampled to ``n_out`` points (display only)."""
        length = lambda q: np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(q, axis=0).T))))  # noqa: E731
        if len(path) < 2 or length(path)[-1] < 1e-6:
            return np.repeat(path[:1], n_out, axis=0)
        cum = length(path)
        s = np.linspace(0.0, cum[-1], max(int(cum[-1] / step) + 1, 3))
        pts = np.column_stack([np.interp(s, cum, path[:, 0]), np.interp(s, cum, path[:, 1])])
        k = int(3 * sigma)
        g = np.exp(-0.5 * (np.arange(-k, k + 1) / sigma) ** 2)
        g /= g.sum()
        padded = np.vstack([pts[0] + np.outer(np.arange(k, 0, -1), pts[0] - pts[1]), pts,
                            pts[-1] + np.outer(np.arange(1, k + 1), pts[-1] - pts[-2])])
        pts = np.column_stack([np.convolve(padded[:, 0], g, "valid"), np.convolve(padded[:, 1], g, "valid")])
        cum = length(pts)
        t = np.linspace(0.0, cum[-1], n_out)
        return np.column_stack([np.interp(t, cum, pts[:, 0]), np.interp(t, cum, pts[:, 1])])

    # ------------------------------------------------------------------
    # 5. Corner cue from border sweeps
    # ------------------------------------------------------------------
    def _turn_signal(self, sweeps: list[Sweep], trace: Trace, look: float, rh: int) -> tuple[float, int, dict]:
        """``(cue -1..+1, hairpin direction, debug info)``, stronger the nearer the inner apex."""
        c, tracker = self.cfg, self._tracker
        width = float(getattr(c, "width_slope", 5.09))
        far, near = float(getattr(c, "turn_far_q", 0.4)), float(getattr(c, "turn_near_q", 0.65))
        lo, wall_q = float(getattr(c, "turn_min", 0.2)), float(getattr(c, "wall_q", 0.6))
        info: dict[str, Any] = {"apex_q": None, "state": ""}
        if not sweeps:
            return 0.0, 0, info
        apex = {id(s): tracker.apex_ratio(s, rh, self.focal, width) for s in sweeps}
        info["apex_q"] = max(apex.values())
        outer_q = {d: max((apex[id(s)] for s in sweeps if s.direction == d and not tracker.is_inner(s)), default=0.0)
                   for d in (1, -1)}
        inner = {d: [s for s in sweeps if s.direction == d and tracker.is_inner(s)] for d in (1, -1)}
        miss = {1: 1.0, -1: 1.0}
        for s in sweeps:
            # The inner apex itself is seen: the outer border adds nothing. A faint ridge far away is no
            # such apex and may not silence the solid border that crosses the lane right here.
            rivals = inner[s.direction]
            if not tracker.is_inner(s) and rivals and (
                    not self._real or s.faint or not all(q.faint for q in rivals)):
                continue
            u = lo + (1.0 - lo) * float(np.clip((apex[id(s)] - far) / max(near - far, 1e-6), 0.0, 1.0))
            miss[s.direction] *= 1.0 - (0.85 if s.faint else 1.0) * u
        side = {d: 1.0 - m for d, m in miss.items()}
        hairpin = 0
        holding = self._uturn_dir if self._uturn_left > 0 else 0
        cap = float(getattr(c, "wall_cap", 0.35))
        for d in (1, -1):
            if side[d] > cap and tracker.inner_wall(trace, d, rh, wall_q, width=self.pw):
                attr = "right" if d > 0 else "left"
                seen = [t.row for t in trace.rows if getattr(t, attr) is not None]
                tip_q = tracker.depth_ratio(min(seen), rh) if seen else 0.0
                if (outer_q[d] >= float(getattr(c, "hairpin_outer_q", 0.7)) and holding != -d
                        and look * d >= float(getattr(c, "hairpin_look", 0.3))
                        and tip_q >= float(getattr(c, "hairpin_tip_q", 0.5))):
                    hairpin = d
                    info["state"] = "RELEASE"
                else:
                    side[d] = cap
                    info["state"] = "GUARD"
        return side[1] - side[-1], hairpin, info

    def _hairpin_hold(self, turn: float, hairpin: int, offset: float, look: float) -> float:
        """Hold a committed hairpin's cue at its peak until the lane ahead swings back."""
        frames = int(getattr(self.cfg, "hairpin_hold_frames", 20))
        if frames <= 0:
            return turn
        arm = 0.4
        if hairpin and turn * hairpin >= arm:
            if hairpin != self._uturn_dir or self._uturn_left <= 0:
                self._uturn_level = self._uturn_lead = 0.0
            self._uturn_dir, self._uturn_left = hairpin, frames
            self._uturn_level = max(self._uturn_level, abs(turn))
            self._uturn_lead = max(self._uturn_lead, look * hairpin)
            return turn
        if self._uturn_left <= 0:
            return turn
        self._uturn_left -= 1
        d = self._uturn_dir
        self._uturn_lead = max(self._uturn_lead, look * d)
        settled = self._uturn_lead - look * d > float(getattr(self.cfg, "hairpin_settle", 0.4))
        if look * d < -0.15 or offset * d < -0.35 or turn * d <= -arm or settled:
            self._uturn_left = 0
            return turn
        return d * max(turn * d, self._uturn_level)

    # ------------------------------------------------------------------
    # 6. Main entry
    # ------------------------------------------------------------------
    def detect(self, frame: np.ndarray) -> LaneDetection:
        t0 = time.perf_counter()
        H, W = frame.shape[:2]
        self._geometry(W, H)
        c = self.cfg
        # Crop the road band FIRST (zero-copy view), resize only that band
        oy0 = int(math.floor(self.y0 * H / float(self.ph)))
        band = frame[oy0:H]
        rh = self.y1 - self.y0
        roi = cv2.resize(band, (self.pw, rh), interpolation=cv2.INTER_AREA) if band.shape[1] != self.pw or band.shape[0] != rh else band
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        theme = self._vote_theme(hsv)
        debug: dict[str, Any] = {"roi_y0": self.y0, "proc_size": (self.pw, self.ph), "scale": (W / self.pw, H / self.ph),
                                 "roi": roi, "theme": theme or "?", "flags": []}
        reject = None
        hue_iqr = 0.0
        if theme is None:
            reject = "no_mat"
            sheet = np.zeros(roi.shape[:2], np.uint8)
            lines = sheet
            labels = np.zeros(roi.shape[:2], np.int32)
            blobs, kinds = [], np.zeros(1, np.uint8)
            val = bh = sheet
        else:
            sheet, val, hue_iqr = self._sheet_and_val(roi, hsv, theme)
            sheet_frac = float(np.count_nonzero(sheet)) / float(sheet.size)
            k = int(getattr(c, "line_kernel", 11))
            lines, bh, _bg = extract_thin_lines(
                val, k, float(getattr(c, "line_min_contrast", 18.0)), float(getattr(c, "line_rel_contrast", 0.22)),
                valid=sheet,
            )
            faint_rel = float(getattr(c, "faint_dash_contrast", 0.10))
            if theme != "dark" and faint_rel > 0.0:
                lines = add_faint_dashes(lines, bh, _bg, faint_rel, 14.0, 3 * int(getattr(c, "min_line_area", 6)),
                                         0.17 * self.pw)
            if theme == "dark":
                # dark mat: a line is a NEUTRAL pixel >= 2.3x the road brightness (sand runoff,
                # turf and red curbs are coloured; the far mat band is not bright enough)
                v = hsv[..., 2]
                road_v = float(np.median(v[sheet > 0])) if np.any(sheet) else 60.0
                bright = (v >= max(90.0, float(getattr(c, "dark_dash_rel", 2.3)) * road_v)) & (hsv[..., 1] <= 70)
                lines = cv2.bitwise_and(lines, bright.astype(np.uint8) * 255)
            # line pixels must touch the sheet neighbourhood (ink printed ON the mat)
            near_sheet = cv2.dilate(sheet, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
            lines = cv2.bitwise_and(lines, near_sheet)
            # texture test on the FAR half of the ROI: track lines are thin there, a carpet or
            # floor texture is not (the near dash under the bumper would inflate the near half)
            far = lines[: max(1, lines.shape[0] // 2)]
            density = float(np.count_nonzero(far)) / float(far.size)
            min_frac = {"light": 0.45, "pink": 0.10, "dark": 0.25}[theme]
            min_frac = float(getattr(c, f"{theme}_sheet_min_fraction", min_frac))
            if theme == "dark" and self._acquired and self._age <= int(getattr(c, "trace_memory_frames", 8)):
                min_frac *= 0.5  # tight bend: kerb and grass fill the view while the car turns back in
            if sheet_frac < min_frac:
                reject = f"sheet {sheet_frac:.2f}<{min_frac:.2f}"
            elif theme == "pink" and hue_iqr > float(getattr(c, "pink_max_hue_iqr", 14.0)):
                reject = f"hue_iqr {hue_iqr:.1f}"
            labels, blobs, kinds = self._classify(lines, sheet, theme)
            if reject is None:
                # texture (carpet / floor grain): line pixels on the far half that belong to no
                # DASH / SOLID blob (track lines are classified; speckle is not)
                fl = labels[: far.shape[0]]
                good = np.isin(fl, [b.label for b in blobs if b.kind in (KIND_DASH, KIND_SOLID)])
                density = float(np.count_nonzero((far > 0) & ~good)) / float(far.size)
                if density > float(getattr(c, "corridor_max_line_density", 0.15)):
                    reject = f"line_density {density:.2f}"
            debug.update(sheet_frac=sheet_frac, density=density)
        debug.update(sheet=sheet, lines=lines, labels=labels, kinds=kinds, hue_iqr=hue_iqr, reject=reject)

        debug["y_h"] = self.y_h
        trace = None
        if reject is None:
            if self._tracker is None:
                self._tracker = CorridorTracker(real_course=self._real, geometry=CorridorGeometry.prior(
                    float(getattr(c, "width_slope", 5.09)), self.y_h - self.y0,
                    rate=float(getattr(c, "geometry_rate", 0.3))))
            rows = np.arange(rh - 1, -1, -max(1, int(getattr(c, "trace_step", 2))))
            crossings = self._crossings(lines, labels, kinds, rows)
            fresh = self._line is None or self._age > int(getattr(c, "trace_memory_frames", 8))
            trace = self._trace_corridor(rows, crossings, fresh)
            if trace is not None and not fresh:
                trace = self._outer_border_trace(trace, rows, crossings)
                if self._real:
                    trace = self._one_line_trace(trace, rows, labels)
        strong = trace is not None and (trace.n_true_dash_rows >= 3 or sum(
            1 for t in trace.rows if t.left is not None and t.right is not None) >= 4)
        # Lane evidence: a single edge (bare floor, mat border) can never START tracking and can only
        # carry an acquired lane for weak_max_frames.
        self._strong_streak = self._strong_streak + 1 if strong else 0
        self._weak_frames = 0 if strong else self._weak_frames + 1
        # A tight bend shows nothing but its outer border for seconds: that border is lane evidence
        along = self._real and self._on_outer_border(trace)
        self._bend_frames = self._bend_frames + 1 if along else 0
        if trace is not None:
            side = "left" if self._bend_dir > 0 else "right"
            self._outer_line = (self._bend_dir, np.array(
                [(t.row, getattr(t, side)) for t in reversed(trace.rows) if getattr(t, side) is not None]
            )) if along and not trace.n_true_dash_rows else None
        if 0 < self._bend_frames <= int(getattr(c, "weak_bend_frames", 150)):
            self._weak_frames = 0
        if self._strong_streak >= 3:
            self._acquired = True
        if self._weak_frames > int(getattr(c, "weak_max_frames", 45)):
            self._acquired = False
        if trace is not None and not self._acquired and not strong:
            trace, reject = None, "no_lane_evidence"
            debug["reject"] = reject
        if trace is None:
            return self._finish_lost(theme, reject, debug, t0)
        return self._finish(trace, theme, debug, val, bh, labels, kinds, blobs, rh, W, H, t0)

    def _finish_lost(self, theme, reject, debug, t0) -> LaneDetection:
        """No lane this frame. A missed frame right after a steady lane repeats the last result;
        off the mat (``reject``) the lane is lost at once."""
        c = self.cfg
        self._age += 1
        self._uturn_left = max(self._uturn_left - 1, 0)
        coast = int(getattr(c, "coast_frames", 2))
        last = self._last_det
        repeat = reject is None and last is not None and self._coasted < coast and last.confidence >= 0.5
        if self._age > int(getattr(c, "trace_memory_frames", 8)):
            for f in (self.f_offset, self.f_look, self.f_curv):
                f.reset()
            self._uturn_left = self._bend_dir = 0
            self._tracker = None  # widths learned elsewhere must not lock a new lane out
            if self._age > 25 and self._theme_locked and not self._forced_theme:
                self._theme_locked = False  # no lane for a second: the mat may be another one now
                self._theme_votes.clear()
            self._display_pts = None
        lat = (time.perf_counter() - t0) * 1000.0
        self.last_latency_ms = lat
        state = "COAST" if repeat else ("LOST" if reject is None else "OFF-MAT")
        debug.update(rows=[], centers=[], sweeps=[], curv_state=state, found=bool(repeat), near=None, target=None,
                     offset=self.f_offset.value or 0.0, lookahead=self.f_look.value or 0.0,
                     curvature=last.turn if repeat else 0.0, latency_ms=lat)
        self.debug_state = debug
        if repeat:
            self._coasted += 1
            return replace(last, confidence=last.confidence * 0.7, latency_ms=lat, detection_mode="hold",
                           curve_state=state)
        self._last_det = None
        return LaneDetection(confidence=0.0, detection_mode="none" if reject is None else "off_mat",
                             latency_ms=lat, found=False, theme=theme or "auto")

    def _in_bend(self) -> bool:
        """Last frame showed a corner. Scanlines cut a bent lane obliquely, so its widths look too
        large: learned there, they push the borders out of reach when the corner ends."""
        if not self._real:
            return False
        if self._bend_dir or abs(self.f_curv.value or 0.0) >= float(getattr(self.cfg, "turn_min", 0.20)):
            return True
        return abs(self._lean()) >= float(getattr(self.cfg, "learn_max_lean", 0.25))

    def _lean(self) -> float:
        """How far the lane ahead leans right (+) / left (-) of a straight one; 0 on a straight, wherever
        the car is on it."""
        return (self.f_look.value or 0.0) - 0.4 * (self.f_offset.value or 0.0)

    def _finish(self, trace: Trace, theme, debug, val, bh, labels, kinds, blobs, rh, W, H, t0) -> LaneDetection:
        c, tracker = self.cfg, self._tracker
        geo = tracker.geometry
        sxf, syf = W / float(self.pw), H / float(self.ph)
        if (debug.get("sheet_frac", 0.0) >= 0.45 and not bool(getattr(c, "fixed_width", False))
                and not self._in_bend()):
            tracker.learn(trace, straight_from_dashes=True)

        # Path: traced rows up to the last dash, then the 2D dash chain
        cents = np.zeros((len(kinds), 2))
        accepted = np.zeros(len(kinds), bool)
        for b in blobs:
            cents[b.label] = (b.cx, b.cy)
            accepted[b.label] = b.kind in (KIND_DASH, KIND_AMBIG) and math.hypot(b.w, b.h) <= 0.17 * self.pw
        centers = [(t.center, t.row) for t in trace.rows]
        last_dash = max((i for i, t in enumerate(trace.rows) if t.dash is not None), default=len(centers) - 1)
        used = {t.dash_label for t in trace.rows if t.dash_label}
        walls = self._wall_shadow(labels, kinds) if self._real and used else None
        chain = self._follow_dashes(centers[: last_dash + 1], used, labels, cents, accepted, walls) if used else []
        noise = percentile_u8(bh[::2, ::2], 50)
        # (paper / foam mats only: the dark mat's borders have a kerb, not asphalt, on their outside)
        sheet_like = None if theme == "dark" else (
            val >= float(getattr(c, "sweep_sheet_rel", 0.65)) * percentile_u8(val[::2, ::2], 90))
        sweeps = tracker.sweeps(trace, labels, kinds, depth=bh, sheet=sheet_like,
                                faint_level=max(float(getattr(c, "faint_contrast", 6.0)), 3.0 * noise))
        path = (centers[: last_dash + 1] if chain else centers) + chain
        if not chain and sweeps:  # no dashes past the bend: run on parallel to the border that turns
            sw = max(sweeps, key=lambda q: q.extent)
            if len(sw.points):
                path = path + [tuple(q) for q in (sw.points - sw.points[0] + np.array(path[-1])
                                                  + np.array([3.0 * sw.direction, 0.0])).tolist()]
        path_arr = self._forward_only(np.array(path, float))

        # Control signals, in image half-widths
        wall_q = float(getattr(c, "wall_q", 0.6))
        half = 0.5 * self.pw
        y_near = float(getattr(c, "near_row", 0.85)) * (rh - 1)
        y_far = float(getattr(c, "far_row", 0.20)) * (rh - 1)
        near_x = self._near_x(trace, y_near)
        far_x, far_row = self._along_path(path_arr, near_x, y_near, y_far, geo.horizon_row, self.focal, half)
        off_raw = float(np.clip((near_x - half) / half, -1.0, 1.0))
        look_raw = float(np.clip((far_x - half) / half, -1.0, 1.0))
        offset, look = self.f_offset.update(off_raw), self.f_look.update(look_raw)
        turn_raw, hairpin, info = self._turn_signal(sweeps, trace, look, rh)
        turn = float(np.clip(self.f_curv.update(turn_raw), -1.0, 1.0))
        held = self._hairpin_hold(turn, hairpin, offset, look)
        state = "HOLD" if held != turn else info["state"]
        turn = float(held)
        if abs(turn) >= 0.35 and (not self._real or self._lean() * turn > -0.25 * abs(turn)):  # not against the lane itself
            self._bend_dir = 1 if turn > 0 else -1
        elif trace.n_true_dash_rows >= 3:  # the dashes themselves show the bend, or its end
            lean = self._lean() if self._real else 0.0
            if abs(lean) >= float(getattr(c, "bend_lean", 0.45)):
                self._bend_dir = 1 if lean > 0 else -1
            elif lean * self._bend_dir < float(getattr(c, "learn_max_lean", 0.25)):
                self._bend_dir = 0

        self._line = np.array([(t.row, t.center) for t in trace.rows], float)
        self._age = self._coasted = 0
        n_rows = max(1, int(math.ceil(rh / max(1, int(getattr(c, "trace_step", 2))))))
        conf = float(min(1.0, sum(1.0 if t.dash is not None else 0.6 for t in trace.rows) / (0.4 * n_rows)))

        # display polyline: own EMA (never fed to the controller)
        pts = self._arc_smooth(path_arr) + np.array([0.0, self.y0])
        if self._display_pts is not None and self._display_pts.shape == pts.shape:
            jump = float(np.median(np.abs(pts[:, 0] - self._display_pts[:, 0])))
            # (the car: the line as it is measured now; a smoothed one trails beside the dashes in a turn)
            a = 1.0 if self._real else (0.85 if jump < 6 else (0.55 if jump < 25 else 0.25))
            pts = a * pts + (1.0 - a) * self._display_pts
        self._display_pts = pts
        px = lambda x, row: (int(round(x * sxf)), int(round((row + self.y0) * syf)))  # noqa: E731
        left = [(t.left, t.row) for t in trace.rows if t.left is not None]
        right = [(t.right, t.row) for t in trace.rows if t.right is not None]
        dash = [(t.dash, t.row) for t in trace.rows if t.dash is not None]
        for sw in sweeps:
            (left if sw.side == "left" else right).extend((float(x), float(y)) for x, y in sw.points)
        lat = (time.perf_counter() - t0) * 1000.0
        debug.update(
            rows=[(t.row + self.y0, t.left, t.dash, t.right, 1.0) for t in trace.rows],
            centers=[(x, r + self.y0) for x, r in centers], chain=[(x, r + self.y0) for x, r in chain],
            shadow=walls[1] if walls else None, path=path_arr, sweeps=sweeps, curv_state=state,
            offset=offset, lookahead=look, curvature=turn,
            offset_raw=off_raw, lookahead_raw=look_raw, curvature_raw=turn_raw, found=True, trace=trace,
            apex_q=info["apex_q"], wall_q=wall_q, near=(near_x, y_near + self.y0),
            target=(far_x, far_row + self.y0), n_dash=int(np.count_nonzero(kinds == KIND_DASH)), latency_ms=lat,
            half_widths=(geo.pl, geo.ql, geo.pr, geo.qr),
        )
        self.debug_state = debug
        self.last_latency_ms = lat
        det = LaneDetection(
            centerline_points=[(int(round(x * sxf)), int(round(y * syf))) for x, y in pts],
            left_boundary_points=[px(*q) for q in left],
            right_boundary_points=[px(*q) for q in right],
            dash_points=[px(*q) for q in dash],
            target_point=px(far_x, far_row),
            lateral_offset=offset,
            lane_width_px=(geo.hl(y_near) + geo.hr(y_near)) * sxf,
            confidence=conf,
            detection_mode="dash" if len(dash) >= 3 else "boundary",
            latency_ms=lat,
            lookahead=look,
            turn=turn,
            path_end_x=float(np.clip((path_arr[-1, 0] - half) / half, -1.0, 1.0)),
            inner_wall_left=tracker.inner_wall(trace, -1, rh, wall_q, width=self.pw),
            inner_wall_right=tracker.inner_wall(trace, 1, rh, wall_q, width=self.pw),
            outer_ahead_left=self._outer_ahead(blobs, labels, -1),
            outer_ahead_right=self._outer_ahead(blobs, labels, 1),
            found=True,
            theme=theme or "auto",
            curve_state=state,
        )
        self._last_det = det
        return det


def roi_geometry(cfg: VisionConfig) -> tuple[float, float]:
    """``(top, bottom)`` of the road band the detector reads (fractions of the frame height), for the overlay."""
    return float(np.clip(cfg.roi_top, 0.0, 0.95)), 1.0


def build_lane_detector(cfg: VisionConfig, live: bool = False) -> LaneDetector:
    """The lane detector of every mode; ``live=True`` applies the real camera's preset."""
    if live:
        cfg = apply_live_vision_preset(cfg)
    return CorridorLaneDetector(cfg, live=live)


def apply_live_vision_preset(cfg: VisionConfig) -> VisionConfig:
    """Real-car camera preset (``vision.live_*``): geometry measured on this car's recordings
    (horizon 0.517, lane width 4.0 px per px below the horizon); half-widths still learn online."""
    return replace(
        cfg,
        roi_top=float(getattr(cfg, "live_roi_top", 0.60)),
        horizon=float(getattr(cfg, "live_horizon", 0.517)),
        width_slope=float(getattr(cfg, "live_width_slope", 4.0)),
        line_kernel=int(getattr(cfg, "live_line_kernel", 21)),
        dash_len_base=float(getattr(cfg, "live_dash_len_base", 4.0)),
        dash_len_quad=float(getattr(cfg, "live_dash_len_quad", 0.0055)),
        light_perpendicular_dash_test=True,
        turn_far_q=float(getattr(cfg, "live_turn_far_q", 0.35)),
        turn_near_q=float(getattr(cfg, "live_turn_near_q", 0.60)),
        wall_cap=float(getattr(cfg, "live_wall_cap", 1.0)),
        real_course=True,
    )
