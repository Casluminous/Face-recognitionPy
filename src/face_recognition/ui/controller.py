"""AppController — application logic extracted from the desktop window.

The controller owns the detectors, the recognition stack, the detection
pipeline, the camera manager and the Qt camera/inference threads. It imports
only ``QtCore`` so the window stays a thin widget/signal shell and this module
can be driven headless by tests.
"""
from __future__ import annotations

import atexit
import logging
import os
import sys
import time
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
from ..services.camera import CameraManager
from ..services.embedding import FaceEmbeddingService
from ..services.enrollment import EnrollmentService
from ..services.face_service import FaceDetectorService
from ..services.person_repository import PersonRepository
from ..services.pipeline import DetectionPipeline
from ..services.recognition import RecognitionService
from ..services.update_security import UpdateService
from .workers import CameraProbe, CameraWorker, InferenceContext, InferenceWorker

log = logging.getLogger(__name__)

# ``close`` waits for camera discovery before letting the process exit: a
# QThread still running when the interpreter tears down aborts the process.
_PROBE_WAIT_MS = 3000
# Probes that outlived the bounded wait. They are kept referenced here so a
# running QThread is never destroyed mid-run (that is what aborts the process).
_LIVE_PROBES: list[CameraProbe] = []
# Capture/inference workers whose ``stop()`` was bounded and returned while the
# thread was still finishing. Same rule as probes: never drop the last reference
# to a running QThread.
_LIVE_WORKERS: list[CameraWorker | InferenceWorker] = []
# Shown when a retired inference thread still owns the processor.
_INFERENCE_BUSY = "Inference still busy — try again in a moment"
# Last-chance, exit-time bound for those threads. Python clears module globals
# before Qt destroys its wrappers, so a module-level reference alone is not
# enough; this hook runs early enough to let them finish first.
_EXIT_WAIT_MS = 5000


def _join_live_threads() -> None:
    """Wait (bounded) for threads that outlived :meth:`AppController.close`."""
    for thread in (*_LIVE_WORKERS, *_LIVE_PROBES):
        if thread.isRunning():
            thread.wait(_EXIT_WAIT_MS)


atexit.register(_join_live_threads)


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
        self._bright = False
        self._gender = False
        self._recognition = True
        self._adaptive = True
        # Set while stop_camera() retires the current inference session, so the
        # worker's own ``finished`` signal is not reported as a spontaneous stop.
        self._stop_requested = False
        self.worker: InferenceWorker | None = None
        self._camera_worker: CameraWorker | None = None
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
        # The service instances are private; ``people_repo()``, ``recognition()``
        # and ``enrollment()`` below are the read-only accessors.
        self.embedder: FaceEmbeddingService | None = None
        self._people_repo: PersonRepository | None = None
        self._recognition_service: RecognitionService | None = None
        self._enrollment: EnrollmentService | None = None
        if self.cfg.recognition_enabled and self.mp.has_sface():
            try:
                self.embedder = FaceEmbeddingService(self.mp.sface_path, self.cfg)
                if self.embedder.available:
                    db_path = self._runtime_path(self.cfg.recognition_db_path)
                    people_dir = self._runtime_path(self.cfg.recognition_people_dir)
                    self._people_repo = PersonRepository(db_path, people_dir)
                    self._recognition_service = RecognitionService(
                        self.embedder, self._people_repo, self.cfg)
                    detector = self.yolo or self.ssd or self.haar
                    self._enrollment = EnrollmentService(
                        self._people_repo, self.embedder, detector, self.cfg)
            except Exception as e:  # noqa: BLE001 - keep app usable when a model/backend is missing
                log.warning("recognition disabled: %s", e)
                self.embedder = None
                self._people_repo = None
                self._recognition_service = None
                self._enrollment = None

        self.pipeline = DetectionPipeline(self.yolo, self.ssd, self.haar, cfg=self.cfg)
        self.processor = FrameProcessor(self.pipeline, self.face_service, self.cfg,
                                        recognition=self._recognition_service)
        self.camera = CameraManager(self.cfg)
        self.updater = UpdateService(self.cfg)

    # ---- service accessors ----
    def people_repo(self) -> PersonRepository | None:
        """Enrolled-people repository, or None when recognition is unavailable."""
        return self._people_repo

    def recognition(self) -> RecognitionService | None:
        """1:N recognition service, or None when recognition is unavailable."""
        return self._recognition_service

    def enrollment(self) -> EnrollmentService | None:
        """Enrollment service, or None when recognition is unavailable."""
        return self._enrollment

    # ---- options ----
    def set_options(self, bright: bool, gender: bool, recognition: bool) -> None:
        """Store the checkbox state used by :meth:`handle_frame`."""
        self._bright = bright
        self._gender = gender
        self._recognition = recognition
        self.pipeline.set_bright_light_mode(bright)
        if not recognition and self._recognition_service is not None:
            self._recognition_service.invalidate()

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
        """Open ``index`` and start capture plus inference. False when it fails."""
        if self.camera_on:
            return True
        if not self._reap_retained_inference():
            self.status_changed.emit(_INFERENCE_BUSY)
            return False
        if not self.camera.open(index):
            self.status_changed.emit("Failed to open camera")
            return False
        # Every start is a new session: results from the previous one must not
        # reach the window after a stop→start cycle.
        self.generation += 1
        self._stop_requested = False
        self.processor.reset()
        self.camera.set_adaptive(self._adaptive)
        inference = InferenceWorker(self.processor)
        inference.result_ready.connect(self._on_worker_result)
        inference.error.connect(self._on_worker_error)
        inference.finished.connect(self._on_worker_finished)
        self.worker = inference
        inference.start()
        self.camera_on = True
        self._frame_no = 0
        capture = CameraWorker(self.camera)
        capture.frame_ready.connect(self._on_camera_frame)
        self._camera_worker = capture
        capture.start()
        self.camera_state.emit(True)
        return True

    def stop_camera(self) -> None:
        """Stop capture, release the device and retire the current generation."""
        self.camera_on = False
        self._stop_requested = True
        capture, self._camera_worker = self._camera_worker, None
        if capture is not None:
            capture.stop()
            self._retire_thread(capture)
        worker = self.worker
        if worker is not None:
            worker.stop()
            self._retire_thread(worker)
        self.worker = None
        self.camera.close()
        self.generation += 1
        self.camera_state.emit(False)

    def _retire_thread(self, thread: CameraWorker | InferenceWorker) -> None:
        """Keep a reference to a thread that outlived its bounded ``stop()``."""
        if thread.isFinished():
            return
        _LIVE_WORKERS.append(thread)
        log.warning("worker still running after stop; keeping it alive")

    def _reap_retained_inference(self, wait_ms: int = 2000) -> bool:
        """Wait (bounded) for retired inference workers; False if one still runs.

        A thread whose ``stop()`` timed out keeps calling ``processor.process``
        until it returns, and ``FrameProcessor`` is not thread-safe. A new
        session (or ``process_image``) must therefore not reuse the processor
        while one of those threads is alive. Finished entries are pruned; only
        inference threads are waited for (capture threads do not own the
        processor).
        """
        deadline = time.monotonic() + wait_ms / 1000.0
        busy = False
        for thread in list(_LIVE_WORKERS):
            if not thread.isFinished() and not isinstance(thread, CameraWorker):
                remaining_ms = int((deadline - time.monotonic()) * 1000)
                if remaining_ms > 0:
                    thread.wait(remaining_ms)
            if thread.isFinished():
                _LIVE_WORKERS.remove(thread)
            elif not isinstance(thread, CameraWorker):
                busy = True
        return not busy

    def _on_camera_frame(self, frame: np.ndarray) -> None:
        """Submit one live frame to inference; frames queued after stop are dropped.

        The busy flag belongs to the worker that emitted the frame. After a
        stop→restart a stale frame must therefore release *that* worker, not the
        current capture worker (``self._camera_worker``); the sender is looked
        up for exactly that reason.
        """
        worker = self.sender()
        try:
            if self.camera_on:
                self.handle_frame(frame)
        finally:
            if isinstance(worker, CameraWorker):
                worker.release()

    def handle_frame(self, frame: np.ndarray) -> None:
        """Submit one frame to the inference worker and return immediately.

        Processing happens on the worker thread; the result arrives through
        ``result_ready`` (``_on_worker_result``) on the UI thread. Without a
        live inference worker (camera off, or a unit test that never started
        one) this is a no-op.
        """
        worker = self.worker
        if not isinstance(worker, InferenceWorker):
            return
        ctx = InferenceContext(self._frame_no, self._bright, self._gender,
                               self._recognition, self.generation)
        worker.submit(frame, ctx)
        self._frame_no += 1

    # ---- inference results (worker thread → UI thread) ----
    def _on_worker_result(self, result: FrameResult | None, fps: float,
                          generation: int) -> None:
        """Publish a result unless its session has already been retired."""
        if generation != self.generation:
            return
        self.last_result = result
        self.result_ready.emit(result, fps, generation)

    def _on_worker_error(self, message: str) -> None:
        """Surface an inference failure; the worker keeps running the next frame."""
        self.status_changed.emit(f"Inference error: {message}")
        self.error.emit(message)

    def _on_worker_finished(self) -> None:
        """Report an inference thread that ended on its own (not via stop_camera)."""
        worker = self.sender()
        if worker is not None and worker is not self.worker:
            return  # a previous session's thread finally finished
        if self._stop_requested:
            return  # stop_camera() asked for it
        self.status_changed.emit("Inference stopped")
        # The thread died unexpectedly: leave the UI in a consistent stopped
        # state instead of submitting frames to a finished worker.
        self.stop_camera()

    # ---- one-shot operations ----
    def process_image(self, path: Path) -> bool:
        """Process a still image synchronously. False when it cannot be decoded."""
        if not self._reap_retained_inference():
            self.status_changed.emit(_INFERENCE_BUSY)
            return False
        if self.camera_on:
            self.stop_camera()
            # stop_camera() may have timed out and retained a busy inference
            # thread; do not touch the processor while it is still running.
            if not self._reap_retained_inference():
                self.status_changed.emit(_INFERENCE_BUSY)
                return False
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
        """Release camera, inference worker, models and the probe thread."""
        if self._closed:
            return
        self._closed = True
        self.stop_camera()
        # A worker retained by stop_camera() (its bounded stop timed out) may
        # still be inside processor.process. Wait for it, bounded, before
        # closing the resources it is using; if it outlives the budget it stays
        # retained (a running QThread must never be dropped) and teardown goes
        # on after the reaper returns rather than blocking forever.
        if not self._reap_retained_inference():
            log.warning("inference worker still running after close reaper budget; "
                        "keeping it retained")
        if self.camera_probe_running:
            probe = self._probe
            if probe is not None and probe.isRunning():
                probe.wait(_PROBE_WAIT_MS)
                if probe.isRunning():
                    # Never drop the last reference to a running QThread: its
                    # destructor while running is what aborts the process.
                    _LIVE_PROBES.append(probe)
                    log.warning("camera probe still running after %d ms; keeping it alive",
                                _PROBE_WAIT_MS)
        self._probe = None
        self.camera.close()
        self.pipeline.close()
        if self.embedder is not None:
            self.embedder.close()
