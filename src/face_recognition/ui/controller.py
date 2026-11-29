"""AppController — application logic extracted from the desktop window.

The controller owns the detectors, the recognition stack, the detection
pipeline, the camera manager and the Qt camera threads. It imports only
``QtCore`` so the window stays a thin widget/signal shell and this module can
be driven headless by tests.
"""
from __future__ import annotations

import logging
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, Signal

from ..config import AppConfig
from ..detectors.ssd_haar import HaarFaceDetector, SsdFaceDetector
from ..detectors.yolo import YoloFaceDetector
from ..image_io import imread, imwrite
from ..model_paths import ModelPaths
from ..processing.export import write_faces_csv
from ..processing.frames import FrameProcessor, FrameResult
from ..processing.vision_fps import FpsCalculator
from ..services.camera import CameraManager
from ..services.embedding import FaceEmbeddingService
from ..services.enrollment import EnrollmentService
from ..services.face_service import FaceDetectorService
from ..services.person_repository import PersonRepository
from ..services.pipeline import DetectionPipeline
from ..services.recognition import RecognitionService
from ..services.update_security import UpdateService
from .workers import CameraProbe, CameraWorker

log = logging.getLogger(__name__)

# ``close`` waits for camera discovery before letting the process exit: a
# QThread still running when the interpreter tears down aborts the process.
_PROBE_WAIT_MS = 3000
_PROBE_GRACE_MS = 7000


class AppController(QObject):
    """Services, camera I/O and frame processing for the main window.

    Widgets stay in :class:`~face_recognition.ui.main_window.MainWindow`; this
    object reports through signals: processed frames (``result_ready``), user
    facing text (``status_changed``), camera start/stop (``camera_state``),
    discovery results (``cameras_found``) and processing failures (``error``).
    """

    result_ready = Signal(object, float, int)
    status_changed = Signal(str)
    camera_state = Signal(bool)
    cameras_found = Signal(list)
    error = Signal(str)

    def __init__(self, config: AppConfig) -> None:
        super().__init__()
        self.cfg = config
        self._closed = False
        self.generation = 0
        self.camera_on = False
        self.last_result: FrameResult | None = None
        self._frame_no = 0
        self._frame_errors = 0
        self._bright = False
        self._gender = False
        self._recognition = True
        self._adaptive = True
        self.worker: CameraWorker | None = None
        self._probe: CameraProbe | None = None

        self.mp = ModelPaths.resolve(self.cfg.yolo_model_file)
        self.yolo = YoloFaceDetector(self.mp.yolo_path, self.cfg.yolo_confidence, self.cfg.yolo_nms) if self.mp.has_yolo() else None
        if self.yolo is not None and not self.yolo.is_available():
            self.yolo = None
        self.ssd = SsdFaceDetector(self.mp.ssd_model_path, self.mp.ssd_config_path, self.cfg.ssd_confidence) if self.mp.has_ssd() else None
        if self.ssd is not None and not self.ssd.is_available():
            self.ssd = None
        self.haar = HaarFaceDetector(self.mp.haar_path, self.cfg.haar_default_confidence,
                                     self.cfg.haar_scale_factor, self.cfg.haar_min_neighbors,
                                     self.cfg.haar_min_face_size) if self.mp.has_haar() else None
        self.face_service = None
        if self.mp.has_ssd() and self.mp.has_gender():
            try:
                self.face_service = FaceDetectorService(
                    str(self.mp.ssd_model_path), str(self.mp.ssd_config_path),
                    str(self.mp.gender_model_path), self.cfg)
            except Exception:  # noqa: BLE001 - keep app usable when the model cannot load
                self.face_service = None

        # Optional recognition stack: YOLO/SSD detection + SFace embedding + SQLite.
        self.embedder: FaceEmbeddingService | None = None
        self.people_repo: PersonRepository | None = None
        self.recognition: RecognitionService | None = None
        self.enrollment: EnrollmentService | None = None
        if self.cfg.recognition_enabled and self.mp.has_sface():
            try:
                self.embedder = FaceEmbeddingService(self.mp.sface_path, self.cfg)
                if self.embedder.available:
                    db_path = self._runtime_path(self.cfg.recognition_db_path)
                    people_dir = self._runtime_path(self.cfg.recognition_people_dir)
                    self.people_repo = PersonRepository(db_path, people_dir)
                    self.recognition = RecognitionService(self.embedder, self.people_repo, self.cfg)
                    detector = self.yolo or self.ssd or self.haar
                    self.enrollment = EnrollmentService(
                        self.people_repo, self.embedder, detector, self.cfg)
            except Exception as e:  # noqa: BLE001 - keep app usable when a model/backend is missing
                log.warning("recognition disabled: %s", e)
                self.embedder = None
                self.people_repo = None
                self.recognition = None
                self.enrollment = None

        self.pipeline = DetectionPipeline(self.yolo, self.ssd, self.haar, cfg=self.cfg)
        self.processor = FrameProcessor(self.pipeline, self.face_service, self.cfg,
                                        recognition=self.recognition)
        self.camera = CameraManager(self.cfg)
        self.fps = FpsCalculator(self.cfg.fps_smoothing)
        self.updater = UpdateService(self.cfg)

    # ---- options ----
    def set_options(self, bright: bool, gender: bool, recognition: bool) -> None:
        """Store the checkbox state used by :meth:`handle_frame`."""
        self._bright = bright
        self._gender = gender
        self._recognition = recognition
        self.pipeline.set_bright_light_mode(bright)
        if not recognition and self.recognition is not None:
            self.recognition.invalidate()

    def set_adaptive(self, enabled: bool) -> None:
        """Keep the exposure-assist flag for the next camera start."""
        self._adaptive = enabled
        self.camera.set_adaptive(enabled)

    # ---- camera discovery ----
    @property
    def camera_probe_running(self) -> bool:
        return self._probe is not None and self._probe.isRunning()

    def refresh_cameras(self) -> None:
        """Start background camera discovery; the window stays responsive."""
        if self.camera_probe_running:
            return
        self._probe = CameraProbe()
        self._probe.found.connect(self.cameras_found.emit)
        self._probe.start()

    # ---- camera capture ----
    def start_camera(self, index: int) -> bool:
        """Open ``index`` and start the capture worker. False when it fails."""
        if self.camera_on:
            return True
        if not self.camera.open(index):
            self.status_changed.emit("Failed to open camera")
            return False
        self.processor.reset()
        self.fps.reset()
        self.camera.set_adaptive(self._adaptive)
        worker = CameraWorker(self.camera)
        worker.frame_ready.connect(self._on_camera_frame)
        self.worker = worker
        worker.start()
        self.camera_on = True
        self._frame_no = 0
        self._frame_errors = 0
        self.camera_state.emit(True)
        return True

    def stop_camera(self) -> None:
        """Stop capture, release the device and retire the current generation."""
        self.camera_on = False
        worker, self.worker = self.worker, None
        if worker is not None:
            worker.stop()
        self.camera.close()
        self.generation += 1
        self.camera_state.emit(False)

    def _on_camera_frame(self, frame: np.ndarray) -> None:
        """Process one live frame; frames queued after ``stop_camera`` are dropped."""
        try:
            if self.camera_on:
                self.handle_frame(frame)
        finally:
            worker = self.worker
            if worker is not None:
                worker.release()

    def handle_frame(self, frame: np.ndarray) -> None:
        """Process one frame synchronously on the UI thread and publish it."""
        try:
            self._frame_no += 1
            fps = self.fps.update()
            result = self.processor.process(frame, self._frame_no, self._bright, self._gender,
                                            recognition_on=self._recognition)
            self.last_result = result
            self.result_ready.emit(result, fps, self.generation)
        except Exception as e:
            # One bad frame must not flood stderr every frame or freeze the UI.
            self._frame_errors += 1
            if self._frame_errors == 1:
                log.exception("frame processing failed")
            self.error.emit(f"Processing error: {e}")

    # ---- one-shot operations ----
    def process_image(self, path: Path) -> bool:
        """Process a still image. False when the file cannot be decoded."""
        if self.camera_on:
            self.stop_camera()
        self._frame_errors = 0
        img = imread(path)
        if img is None:
            return False
        self.processor.reset()
        result = self.processor.process(img, 1, self._bright, self._gender, static=True,
                                        recognition_on=self._recognition)
        self.last_result = result
        self.result_ready.emit(result, 0.0, self.generation)
        return True

    def snapshot(self, path: Path) -> bool:
        """Write the last processed frame to ``path`` (unicode-safe)."""
        result = self.last_result
        if result is None:
            return False
        return imwrite(path, result.processed)

    def export_csv(self, path: Path) -> bool:
        """Export the last result's catalog rows; False when there is nothing to write."""
        result = self.last_result
        if result is None or not result.faces:
            return False
        ts = datetime.now(UTC).astimezone().isoformat(timespec="seconds")
        write_faces_csv(path, result.faces, result.engine_label, ts)
        return True

    # ---- lifecycle ----
    def _runtime_path(self, value: str) -> Path:
        path = Path(value)
        if path.is_absolute():
            return path
        if getattr(sys, "frozen", False):
            root = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "FaceRecognition"
        else:
            root = self.mp.base.parent
        return root / path

    def close(self) -> None:
        """Release camera, models and the probe thread so the process can exit."""
        if self._closed:
            return
        self._closed = True
        self.camera_on = False
        worker, self.worker = self.worker, None
        if worker is not None:
            worker.stop()
        if self.camera_probe_running:
            self._probe.wait(_PROBE_WAIT_MS)
            if self._probe.isRunning():
                # Camera enumeration can exceed the nominal bound (driver
                # timeouts); a QThread still running at interpreter exit aborts
                # the process, so give the probe a bounded grace period.
                log.warning("camera probe still running after %d ms", _PROBE_WAIT_MS)
                self._probe.wait(_PROBE_GRACE_MS)
        self._probe = None
        self.camera.close()
        self.pipeline.close()
        if self.embedder is not None:
            self.embedder.close()
