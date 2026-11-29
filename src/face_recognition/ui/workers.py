"""Qt worker threads used by the desktop UI.

Camera discovery and frame capture live off the UI thread so the window stays
responsive while camera drivers probe indexes and deliver frames.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import NamedTuple

import numpy as np
from PySide6.QtCore import QThread, Signal

from ..services.camera import CameraManager

log = logging.getLogger(__name__)


class CameraProbe(QThread):
    """Enumerate cameras off the UI thread — probing every index blocks seconds."""
    found = Signal(list)

    def __init__(self, max_index: int = 6):
        super().__init__()
        self.max_index = max_index

    def run(self):
        try:
            cams = CameraManager.detect_cameras(self.max_index)
        except Exception as e:  # noqa: BLE001 - backend drivers raise arbitrary errors
            log.warning("camera probe failed: %s", e)
            cams = []
        self.found.emit(cams)


class CameraWorker(QThread):
    frame_ready = Signal(object)

    def __init__(self, manager: CameraManager):
        super().__init__()
        self.manager = manager
        # Drop frames while the UI is still busy: without this the Qt event
        # queue grows without bound and labels lag seconds behind the camera.
        self._busy = False
        self._busy_lock = threading.Lock()

    def run(self):
        self.manager.start_capture(self._submit)
        self.exec()

    def _submit(self, frame):
        with self._busy_lock:
            if self._busy:
                return
            self._busy = True
        self.frame_ready.emit(frame)

    def release(self):
        with self._busy_lock:
            self._busy = False

    def stop(self):
        self.manager.stop()
        self.quit()
        self.wait(2000)


class InferenceContext(NamedTuple):
    """Everything a submitted frame needs besides the pixel data itself.

    ``frame_no`` counts submitted frames and is diagnostic only; the processor
    receives the worker's processed-frame counter instead (dropped submissions
    must not advance detection/gender/recognition intervals).
    """

    frame_no: int
    bright_mode: bool
    gender_on: bool
    recognition_on: bool
    generation: int


class InferenceWorker(QThread):
    """Run frame processing off the UI thread with latest-frame-wins backpressure.

    The UI submits every captured frame; the worker only ever keeps the newest
    one, so a slow processor cannot build a backlog that lags seconds behind the
    camera. Results carry the generation they were produced for so the window
    can ignore results from an outdated camera/mode configuration.
    """

    result_ready = Signal(object, float, int)  # FrameResult, fps, generation
    error = Signal(str)

    def __init__(self, processor):
        super().__init__()
        self.processor = processor
        self._cond = threading.Condition()
        self._pending: tuple[np.ndarray, InferenceContext] | None = None
        self._stopping = False
        self._dropped = 0
        self._processed = 0
        # Frames actually handed to ``processor.process``. This — not the
        # submitted ``frame_no`` — drives interval scheduling, otherwise a
        # dropped frame would satisfy an interval without any work being done.
        self._processed_frames = 0
        self._error_logged = False

    @property
    def dropped(self) -> int:
        with self._cond:
            return self._dropped

    @property
    def processed(self) -> int:
        with self._cond:
            return self._processed

    def submit(self, frame: np.ndarray, ctx: InferenceContext) -> None:
        with self._cond:
            if self._stopping:
                return
            if self._pending is not None:
                self._dropped += 1
            self._pending = (frame, ctx)
            self._cond.notify()

    def stop(self) -> None:
        with self._cond:
            self._stopping = True
            self._cond.notify_all()
        self.wait(2000)

    def run(self):
        while True:
            with self._cond:
                while self._pending is None and not self._stopping:
                    self._cond.wait()
                # A frame already in flight finishes; the one pending frame
                # submitted last is still processed before exiting.
                if self._pending is None:
                    return
                frame, ctx = self._pending
                self._pending = None
            self._processed_frames += 1
            cur = self._processed_frames
            start = time.perf_counter()
            try:
                result = self.processor.process(
                    frame, cur, ctx.bright_mode, ctx.gender_on,
                    recognition_on=ctx.recognition_on,
                )
            except Exception as e:  # noqa: BLE001 - processor backends raise arbitrary errors
                if not self._error_logged:
                    log.warning("inference failed: %s", e)
                    self._error_logged = True
                self.error.emit(str(e))
                continue
            elapsed = max(time.perf_counter() - start, 1e-6)
            with self._cond:
                self._processed += 1
            self.result_ready.emit(result, 1.0 / elapsed, ctx.generation)
