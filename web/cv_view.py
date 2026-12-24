"""CV debug mini-screen worker: renders "what the computer sees" off every control path.

The race / manual loops only hand over the detector's ``debug_state`` snapshot (``submit``: one lock, no
copy, no work). A daemon thread, alive only while somebody watches, draws the newest one at ``max_hz``:
exactly what drove the car.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, Optional

import cv2
import numpy as np

from src.vision.cv_debug import render_cv_debug


class CvDebugWorker:
    def __init__(self, publish: Callable[[np.ndarray], None], max_hz: float = 15.0) -> None:
        self.publish = publish
        self.min_period = 1.0 / max(1.0, max_hz)
        self.rendered = 0
        self._cond = threading.Condition()
        self._viewers = 0
        self._closed = False
        self._thread: Optional[threading.Thread] = None
        self._item: Optional[tuple[Optional[dict[str, Any]]]] = None  # (snapshot,) or None = nothing new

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

    def submit(self, detector: Any) -> None:
        if not self.active:
            return
        with self._cond:
            self._item = (getattr(detector, "debug_state", None),)  # newest wins, nothing queues up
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
                (state,) = self._item
                self._item = None
            t0 = time.perf_counter()
            try:
                self.publish(render_cv_debug(state))
                self.rendered += 1
            except Exception as exc:  # noqa: BLE001 - a debug view must never take anything down
                img = render_cv_debug(None)
                cv2.putText(img, type(exc).__name__, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (60, 60, 255), 1)
                self.publish(img)
            rest = self.min_period - (time.perf_counter() - t0)
            if rest > 0:
                with self._cond:
                    self._cond.wait_for(lambda: not self.active, timeout=rest)
