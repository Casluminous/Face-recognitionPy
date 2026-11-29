# tests/test_workers_import.py
from PySide6.QtCore import QThread

from face_recognition.ui import workers


def test_workers_module_owns_camera_threads():
    assert issubclass(workers.CameraWorker, QThread)
    assert issubclass(workers.CameraProbe, QThread)
    assert workers.CameraWorker is not None
