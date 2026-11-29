# tests/test_ssd_haar.py
"""Thread-safety of the shared SSD/Haar detector instances.

The pipeline (inference thread) and the enrollment dialog (UI thread) share one
detector, so the stateful cv2 objects behind ``detect`` must be serialised.
"""
import threading
import time

import numpy as np

from face_recognition.detectors.ssd_haar import SsdFaceDetector


class RecordingNet:
    """Stub for ``cv2.dnn.Net``: records how many detects overlap inside it."""

    def __init__(self, hold=0.25):
        self._guard = threading.Lock()
        self._hold = hold
        self.active = 0
        self.max_active = 0
        self.calls = 0

    def setInput(self, blob):
        with self._guard:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        # Without the detector lock a second thread gets here immediately and
        # raises ``active`` to 2 before this one leaves.
        time.sleep(self._hold)
        self.calls += 1

    def forward(self):
        try:
            time.sleep(0.01)
            return np.zeros((1, 1, 1, 7), np.float32)
        finally:
            with self._guard:
                self.active -= 1


def _detector_with(net):
    # Missing model paths leave ``_net`` None, then the stub is installed; the
    # production ``__init__`` still creates the lock under test.
    det = SsdFaceDetector("missing.caffemodel", "missing.prototxt")
    det._net = net
    return det


def test_ssd_detect_is_mutually_exclusive_between_threads():
    net = RecordingNet()
    det = _detector_with(net)
    frame = np.zeros((60, 80, 3), np.uint8)
    start = threading.Barrier(2)
    failures = []

    def run():
        start.wait()
        try:
            det.detect(frame)
        except Exception as exc:  # noqa: BLE001 - fail the test with the reason
            failures.append(exc)

    threads = [threading.Thread(target=run) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(5.0)

    assert not failures
    assert net.calls == 2
    assert net.max_active == 1
