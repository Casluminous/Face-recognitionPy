# tests/test_ui_responsiveness.py
import time
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QTimer
from PySide6.QtTest import QTest

from face_recognition.config import AppConfig
from face_recognition.processing.frames import FrameResult
from face_recognition.settings import DEFAULTS
from face_recognition.ui.controller import AppController


class FakeCamera:
    status = "Fake"

    def __init__(self):
        self.handler = None

    def open(self, index):
        return True

    def close(self):
        pass

    def stop(self):
        pass

    def set_adaptive(self, enabled):
        pass

    def start_capture(self, handler):
        self.handler = handler
        return True

    def emit(self, n):
        for _ in range(n):
            self.handler(np.zeros((120, 160, 3), np.uint8))


class SlowProcessor:
    def __init__(self, delay=0.25, fail=False):
        self.delay = delay
        self.fail = fail

    def reset(self):
        pass

    def process(self, frame, cur, bright_mode, gender_on, static=False, recognition_on=True):
        if self.fail:
            raise RuntimeError("boom")
        time.sleep(self.delay)
        return FrameResult(frame, frame.copy(), "", "", False, [])


@pytest.fixture
def ctrl(qapp):
    c = AppController(AppConfig.reset_for_tests(dict(DEFAULTS)))
    c.processor = SlowProcessor()
    c.camera = FakeCamera()
    return c


def _wait_for_capture(camera, timeout=2.0):
    """``start_capture`` runs on the capture thread; wait until it is installed."""
    deadline = time.monotonic() + timeout
    while camera.handler is None and time.monotonic() < deadline:
        QTest.qWait(5)
    assert camera.handler is not None, "camera capture thread did not start"


def _pump_until(qapp, condition, timeout=2.0):
    """Deliver queued cross-thread signals; ``qWait`` does not deliver them here."""
    deadline = time.monotonic() + timeout
    while not condition() and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.01)


def test_ui_stays_responsive_when_processor_is_slow(ctrl):
    assert ctrl.start_camera(0) is True
    _wait_for_capture(ctrl.camera)
    ctrl.camera.emit(3)
    ticks = []
    timer = QTimer()
    timer.timeout.connect(lambda: ticks.append(1))
    timer.start(16)
    QTest.qWait(900)
    timer.stop()
    ctrl.stop_camera()
    ctrl.close()
    assert len(ticks) >= 20  # UI vẫn chạy timer trong lúc inference bận


def test_camera_state_signals(ctrl):
    states = []
    ctrl.camera_state.connect(states.append)
    assert ctrl.start_camera(0) is True
    ctrl.stop_camera()
    assert states == [True, False]
    ctrl.close()


def test_stale_generation_results_are_ignored(ctrl):
    seen = []
    ctrl.result_ready.connect(lambda r, fps, gen: seen.append(gen))
    ctrl._on_worker_result(None, 0.0, ctrl.generation - 1)
    assert seen == []
    ctrl._on_worker_result(None, 0.0, ctrl.generation)
    assert seen == [ctrl.generation]
    ctrl.close()


def test_worker_failure_is_reported(ctrl, qapp):
    statuses = []
    ctrl.status_changed.connect(statuses.append)
    ctrl.processor = SlowProcessor(fail=True)
    ctrl.start_camera(0)
    _wait_for_capture(ctrl.camera)
    ctrl.camera.emit(1)
    _pump_until(qapp, lambda: any("error" in s.lower() for s in statuses))
    assert any("error" in s.lower() for s in statuses)
    ctrl.close()


def test_worker_finished_reports_status(ctrl):
    statuses = []
    ctrl.status_changed.connect(statuses.append)
    ctrl._on_worker_finished()
    assert any("Inference stopped" in s for s in statuses)
    ctrl.close()


def test_close_stops_worker_and_camera(ctrl):
    ctrl.start_camera(0)
    ctrl.close()
    assert ctrl.worker is None or ctrl.worker.isFinished()


def test_close_reaps_retained_inference_before_pipeline_close(ctrl, monkeypatch):
    """A worker retained by stop() must be reaped before pipeline/embedder close."""
    order = []
    monkeypatch.setattr(
        ctrl, "_reap_retained_inference",
        lambda *args, **kwargs: order.append("reap") or True)
    monkeypatch.setattr(ctrl.pipeline, "close", lambda: order.append("pipeline.close"))
    ctrl.close()
    assert order == ["reap", "pipeline.close"]


class _RetainedBusyWorker:
    """Stand-in for an inference thread whose bounded ``stop()`` timed out."""

    def isFinished(self):
        return False

    def isRunning(self):
        return True

    def wait(self, ms=None):
        return False


class _RetainedFinishedWorker:
    """Stand-in for a retained inference thread that has since finished."""

    def isFinished(self):
        return True

    def isRunning(self):
        return False


def test_retained_inference_worker_blocks_new_work(ctrl):
    from face_recognition.ui import controller as controller_module

    busy = _RetainedBusyWorker()
    statuses = []
    ctrl.status_changed.connect(statuses.append)
    controller_module._LIVE_WORKERS.append(busy)
    try:
        assert ctrl.start_camera(0) is False
        assert ctrl.camera_on is False
        assert ctrl.worker is None
        assert ctrl.process_image(Path("missing.jpg")) is False
    finally:
        controller_module._LIVE_WORKERS.remove(busy)
    assert len(statuses) == 2
    assert all("still busy" in s for s in statuses)
    ctrl.close()


def test_retained_finished_worker_is_reaped(ctrl):
    from face_recognition.ui import controller as controller_module

    finished = _RetainedFinishedWorker()
    controller_module._LIVE_WORKERS.append(finished)
    try:
        assert ctrl._reap_retained_inference(0) is True
        assert finished not in controller_module._LIVE_WORKERS
    finally:
        if finished in controller_module._LIVE_WORKERS:
            controller_module._LIVE_WORKERS.remove(finished)
    ctrl.close()
