import time

import numpy as np
import pytest

from face_recognition.config import AppConfig
from face_recognition.settings import DEFAULTS
from face_recognition.ui.controller import AppController


def _pump_until(qapp, condition, timeout=5.0):
    """Deliver queued cross-thread signals; tests run no main event loop."""
    deadline = time.time() + timeout
    while not condition() and time.time() < deadline:
        qapp.processEvents()
        time.sleep(0.01)


@pytest.fixture
def ctrl(qapp):
    return AppController(AppConfig.reset_for_tests(dict(DEFAULTS)))


def test_handle_frame_emits_result_with_generation(ctrl, qapp):
    from face_recognition.ui.workers import InferenceWorker

    got = []
    ctrl.result_ready.connect(lambda res, fps, gen: got.append((res, gen)))
    ctrl.worker = InferenceWorker(ctrl.processor)
    ctrl.worker.result_ready.connect(ctrl._on_worker_result)
    ctrl.worker.start()
    try:
        ctrl.handle_frame(np.zeros((240, 320, 3), np.uint8))
        _pump_until(qapp, lambda: got)
    finally:
        ctrl.worker.stop()
        ctrl.worker = None
    assert len(got) == 1
    assert got[0][1] == ctrl.generation


def test_process_image_missing_file_returns_false(ctrl, tmp_path):
    assert ctrl.process_image(tmp_path / "khong-co.jpg") is False


def test_snapshot_supports_unicode_path(ctrl, tmp_path):
    from face_recognition.processing.frames import FrameResult

    frame = np.zeros((120, 160, 3), np.uint8)
    ctrl.last_result = FrameResult(frame, frame.copy(), "", "", False, [])
    out = tmp_path / "ảnh chụp.jpg"
    assert ctrl.snapshot(out) is True
    assert out.is_file()


def test_export_csv_without_faces_returns_false(ctrl, tmp_path):
    assert ctrl.export_csv(tmp_path / "a.csv") is False


def test_controller_starts_without_models(monkeypatch, qapp, tmp_path):
    from face_recognition import model_paths

    monkeypatch.setattr(
        model_paths.ModelPaths, "resolve",
        classmethod(lambda cls, yolo_file=None: cls(tmp_path)))
    c = AppController(AppConfig.reset_for_tests(dict(DEFAULTS)))
    assert c.pipeline.yolo is None and c.pipeline.ssd is None
    c.close()


def test_main_window_uses_controller(qapp):
    from face_recognition.ui.main_window import MainWindow

    w = MainWindow()
    assert isinstance(w.controller, AppController)
    assert not hasattr(w, "yolo")      # service creation đã rời khỏi window
    w.close()


# ---- fix round 1 regressions ----
def test_service_accessors_are_read_only_methods(ctrl):
    for name in ("people_repo", "recognition", "enrollment"):
        assert callable(getattr(ctrl, name)), f"{name} must be a method"
    assert ctrl.people_repo() is ctrl._people_repo
    assert ctrl.recognition() is ctrl._recognition_service
    assert ctrl.enrollment() is ctrl._enrollment


def test_close_stays_bounded_and_keeps_a_running_probe_alive(monkeypatch, ctrl):
    from PySide6.QtCore import QThread

    from face_recognition.ui import controller as controller_module

    class SlowProbe(QThread):
        def run(self):
            time.sleep(1.0)

    probe = SlowProbe()
    probe.start()
    deadline = time.monotonic() + 5
    while not probe.isRunning() and time.monotonic() < deadline:
        time.sleep(0.005)
    assert probe.isRunning()
    ctrl._probe = probe
    monkeypatch.setattr(controller_module, "_PROBE_WAIT_MS", 10)
    started = time.monotonic()
    try:
        ctrl.close()
        elapsed = time.monotonic() - started
        assert elapsed < 0.5                      # no second/grace wait: close is bounded
        assert probe in controller_module._LIVE_PROBES   # running QThread kept referenced
    finally:
        probe.wait(5000)
        if probe in controller_module._LIVE_PROBES:
            controller_module._LIVE_PROBES.remove(probe)


def test_stale_queued_frame_releases_its_own_worker(ctrl):
    from face_recognition.ui.workers import CameraWorker

    class DummyManager:
        def start_capture(self, handler):
            return True

        def stop(self):
            pass

    class TrackingWorker(CameraWorker):
        def __init__(self):
            super().__init__(DummyManager())
            self.releases = 0

        def release(self):
            self.releases += 1
            super().release()

    ctrl.camera_on = True
    old_worker = TrackingWorker()
    new_worker = TrackingWorker()
    ctrl.worker = new_worker
    old_worker.frame_ready.connect(ctrl._on_camera_frame)
    old_worker.frame_ready.emit(np.zeros((60, 80, 3), np.uint8))
    assert old_worker.releases == 1     # the emitting worker clears its own busy flag
    assert new_worker.releases == 0     # the restarted worker is not touched
