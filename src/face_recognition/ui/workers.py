"""Qt worker threads used by the desktop UI.

Camera discovery and frame capture live off the UI thread so the window stays
responsive while camera drivers probe indexes and deliver frames.
"""
from __future__ import annotations

import logging
import threading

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
