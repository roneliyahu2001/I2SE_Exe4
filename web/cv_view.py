"""CV debug mini-screen worker: renders "what the computer sees" off every control path.

The race / manual loops only hand over a frame reference (``submit``: one lock, no copy, no work).
A daemon thread, alive only while somebody watches, renders the newest one at ``max_hz``:

- corridor tracker driving: its own ``debug_state`` snapshot is drawn (exactly what drove the car);
- any other detector driving: a private corridor tracker runs on the same frames ("SHADOW"), so the
  new tracker can be judged on the real car while the proven detector does the driving.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, Optional

import cv2
import numpy as np

from src.config import VisionConfig
from src.vision.corridor_tracker import CorridorLaneDetector, apply_live_vision_preset
from src.vision.cv_debug import render_cv_debug


class CvDebugWorker:
    def __init__(self, vision_cfg: VisionConfig, publish: Callable[[np.ndarray], None], max_hz: float = 15.0) -> None:
        self.vision_cfg = vision_cfg
        self.publish = publish
        self.min_period = 1.0 / max(1.0, max_hz)
        self.rendered = 0
        self._cond = threading.Condition()
        self._viewers = 0
        self._closed = False
        self._thread: Optional[threading.Thread] = None
        self._item: Optional[tuple[np.ndarray, Optional[dict[str, Any]], bool]] = None
        self._shadow: Optional[CorridorLaneDetector] = None
        self._shadow_real: Optional[bool] = None

    @property
    def active(self) -> bool:
        return self._viewers > 0 and not self._closed

    def subscribe(self) -> None:
        with self._cond:
            self._viewers += 1
            if not self._closed and (self._thread is None or not self._thread.is_alive()):
                self._thread = threading.Thread(target=self._loop, name="cv-debug", daemon=True)
                self._thread.start()

    def unsubscribe(self) -> None:
        with self._cond:
            self._viewers = max(0, self._viewers - 1)
            self._cond.notify_all()

    def submit(self, frame: np.ndarray, detector: Any, real_camera: bool) -> None:
        if not self.active:
            return
        state = getattr(detector, "debug_state", None) if isinstance(detector, CorridorLaneDetector) else None
        with self._cond:
            self._item = (frame, state, bool(real_camera))  # newest wins, nothing queues up
            self._cond.notify_all()

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    def _loop(self) -> None:
        while True:
            with self._cond:
                self._cond.wait_for(lambda: self._item is not None or not self.active)
                if not self.active:
                    self._item = None
                    self._thread = None
                    return
                frame, state, real = self._item
                self._item = None
            t0 = time.perf_counter()
            try:
                self.publish(self._render(frame, state, real))
                self.rendered += 1
            except Exception as exc:  # noqa: BLE001 - a debug view must never take anything down
                img = render_cv_debug(None)
                cv2.putText(img, type(exc).__name__, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (60, 60, 255), 1)
                self.publish(img)
            rest = self.min_period - (time.perf_counter() - t0)
            if rest > 0:
                with self._cond:
                    self._cond.wait_for(lambda: not self.active, timeout=rest)

    def _render(self, frame: np.ndarray, state: Optional[dict[str, Any]], real: bool) -> np.ndarray:
        if state is not None:
            return render_cv_debug(state)
        if self._shadow is None or self._shadow_real != real:
            cfg = apply_live_vision_preset(self.vision_cfg) if real else self.vision_cfg
            self._shadow, self._shadow_real = CorridorLaneDetector(cfg, live=real), real
        self._shadow.detect(frame)
        img = render_cv_debug(self._shadow.debug_state)
        cv2.putText(img, "SHADOW - not driving", (6, img.shape[0] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.36,
                    (170, 170, 170), 1, cv2.LINE_AA)
        return img
