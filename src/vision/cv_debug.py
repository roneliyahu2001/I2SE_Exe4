"""'What the Computer Sees' mini-screen: renders a corridor tracker ``debug_state`` snapshot.

Runs ONLY on the post-processing thread and only while a viewer is subscribed; the control path
never calls it. Colour code:

- dark slate ``#121620``  : rejected / off-mat pixels (floor, wall, hand)
- soft tint               : accepted sheet / road mask
- yellow                  : accepted DASH centre-line blobs
- cyan / lime             : tracked LEFT / RIGHT solid border crossings (and their rail)
- grey                    : AMBIGUOUS / ignored lines (neighbouring loops, edge-cut blobs)
- orange line             : 2D dash chain beyond the trace
- magenta / red           : border sweep (solid = L-shaped blob, red = faint ridge) + arrow
- dashed lines            : inner-apex row (q) and inner-wall guard threshold (wall_q)
- orange / white dots     : near-offset point and lookahead target; centre trace in white
"""

from __future__ import annotations

from typing import Any, Optional

import cv2
import numpy as np

from src.vision.corridor_tracker import KIND_AMBIG, KIND_DASH, KIND_SOLID

SLATE = (32, 22, 18)          # BGR of #121620
SHEET_TINT = {"pink": (120, 80, 150), "light": (95, 95, 95), "dark": (95, 70, 45)}
YELLOW = (0, 230, 255)
CYAN = (255, 220, 0)
LIME = (40, 255, 120)
GREY = (120, 120, 120)
MAGENTA = (255, 0, 255)
RED = (40, 40, 255)
ORANGE = (0, 150, 255)
WHITE = (255, 255, 255)


def _dashed_hline(img: np.ndarray, y: int, color, dash: int = 6) -> None:
    w = img.shape[1]
    for x in range(0, w, dash * 2):
        cv2.line(img, (x, y), (min(w - 1, x + dash), y), color, 1)


def render_cv_debug(state: Optional[dict[str, Any]], out_w: int = 320, out_h: int = 160) -> np.ndarray:
    """Compact BGR visualisation (``out_w x out_h``) of one tracker frame."""
    canvas = np.full((out_h, out_w, 3), SLATE, np.uint8)
    if not state:
        cv2.putText(canvas, "NO VISION DATA", (8, out_h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, GREY, 1, cv2.LINE_AA)
        return canvas
    sheet = state.get("sheet")
    roi_y0 = int(state.get("roi_y0", 0))
    theme = str(state.get("theme", "?"))
    if sheet is None:
        return canvas
    rh, rw = sheet.shape[:2]
    img = np.full((rh, rw, 3), SLATE, np.uint8)
    img[sheet > 0] = SHEET_TINT.get(theme, (90, 90, 90))
    labels = state.get("labels")
    kinds = state.get("kinds")
    if labels is not None and kinds is not None and len(kinds) > 1:
        lut = np.zeros((len(kinds), 3), np.uint8)
        lut[np.asarray(kinds) == KIND_DASH] = YELLOW
        lut[np.asarray(kinds) == KIND_SOLID] = (150, 150, 150)
        lut[np.asarray(kinds) == KIND_AMBIG] = GREY
        lab = np.clip(labels, 0, len(kinds) - 1)
        colored = lut[lab]
        m = (labels > 0) & (np.asarray(kinds)[lab] > 0)
        img[m] = colored[m]

    shadow = state.get("shadow")
    if shadow is not None and shadow.shape == img.shape[:2]:  # beyond a solid border: dimmed
        img[shadow] = img[shadow] // 2

    def p(x: float, y: float) -> tuple[int, int]:
        return int(round(x)), int(round(y - roi_y0))

    rows = state.get("rows") or []
    for y, xl, xc, xr, _w in rows:
        if xl is not None:
            cv2.circle(img, p(xl, y), 2, CYAN, -1)
        if xr is not None:
            cv2.circle(img, p(xr, y), 2, LIME, -1)
    for side, col in (("L", 1), ("R", 3)):
        pts = [p(r[col], r[0]) for r in rows if r[col] is not None]
        if len(pts) >= 2:
            cv2.polylines(img, [np.array(pts, np.int32)], False, CYAN if side == "L" else LIME, 1, cv2.LINE_AA)
    centers = state.get("centers") or []
    if len(centers) >= 2:
        cv2.polylines(img, [np.array([p(x, y) for x, y in centers], np.int32)], False, WHITE, 1, cv2.LINE_AA)
    chain = state.get("chain") or []
    if chain:  # 2D dash chain beyond the last traced row
        pts = [p(*q) for q in (centers[-1:] + list(chain))]
        cv2.polylines(img, [np.array(pts, np.int32)], False, ORANGE, 1, cv2.LINE_AA)
        for q in chain:
            cv2.circle(img, p(*q), 2, ORANGE, 1)
    for sw in state.get("sweeps") or []:
        if len(sw.points) == 0:
            continue
        col = RED if sw.faint else MAGENTA
        pts = np.round(sw.points).astype(np.int32)  # already ROI rows
        cv2.polylines(img, [pts], False, col, 2, cv2.LINE_AA)
        tip = (int(pts[-1][0]), int(pts[-1][1]))
        cv2.arrowedLine(img, (tip[0] - 10 * sw.direction, tip[1]), tip, col, 1, cv2.LINE_AA, tipLength=0.5)
    y_h = state.get("y_h")
    proc_h = (state.get("proc_size") or (rw, rh + roi_y0))[1]
    if y_h is not None:
        d_bot = (proc_h - 1) - y_h
        for qv, col in ((state.get("apex_q"), MAGENTA), (state.get("wall_q"), (180, 180, 255))):
            if qv is not None:
                yy = int(round(y_h + qv * d_bot - roi_y0))
                if 0 <= yy < rh:
                    _dashed_hline(img, yy, col)
    near, target = state.get("near"), state.get("target")
    if near is not None:
        cv2.circle(img, p(*near), 3, ORANGE, -1)
    if target is not None:
        cv2.circle(img, p(*target), 3, WHITE, -1)
        cv2.circle(img, p(*target), 4, CYAN, 1)

    # fit into the output canvas under a 14-px status bar
    bar = 14
    avail_h = out_h - bar
    # the road band is wide and flat: stretch it to fill the panel (rows are easier to read)
    canvas[bar:] = cv2.resize(img, (out_w, avail_h), interpolation=cv2.INTER_NEAREST)
    curv = float(state.get("curvature") or 0.0)
    flag = state.get("curv_state") or ""
    reject = state.get("reject")
    lat = float(state.get("latency_ms") or 0.0)
    if reject:
        text = f"{theme.upper()} | OFF-MAT: {reject} | {lat:.1f}ms"
        color = RED
    else:
        n_dash = int(state.get("n_dash") or 0)
        tag = f" [{flag}]" if flag else ""
        text = f"{theme.upper()} | DASH:{n_dash} | CURV:{curv:+.2f}{tag} | IQR:{float(state.get('hue_iqr') or 0):.1f} | {lat:.1f}ms"
        color = WHITE
    cv2.rectangle(canvas, (0, 0), (out_w - 1, bar - 1), (20, 14, 12), -1)
    cv2.putText(canvas, text, (4, bar - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.32, color, 1, cv2.LINE_AA)
    return canvas
