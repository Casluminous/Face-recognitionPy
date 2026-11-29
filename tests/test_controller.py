import numpy as np
import pytest

from face_recognition.config import AppConfig
from face_recognition.settings import DEFAULTS
from face_recognition.ui.controller import AppController


@pytest.fixture
def ctrl(qapp):
    return AppController(AppConfig.reset_for_tests(dict(DEFAULTS)))


def test_handle_frame_emits_result_with_generation(ctrl):
    got = []
    ctrl.result_ready.connect(lambda res, fps, gen: got.append((res, gen)))
    ctrl.handle_frame(np.zeros((240, 320, 3), np.uint8))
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
