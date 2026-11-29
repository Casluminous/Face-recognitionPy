"""Desktop UI — PySide6 port of ViewController + UIManager + MainApp.

Light (white) theme, live face catalog table on top, status bar at bottom.
The window owns widgets, dialogs and prefs only; services, camera I/O and
frame processing live in :class:`~face_recognition.ui.controller.AppController`
and report back through signals.
"""
from __future__ import annotations

import sys
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QPushButton,
    QStatusBar,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..config import AppConfig
from ..path_validator import sanitize_filename
from ..processing.export import CSV_HEADER, write_faces_csv
from ..processing.frames import FaceRow, FrameResult
from ..services.prefs import PreferencesService
from .controller import AppController
from .enroll_dialog import EnrollDialog
from .people_dialog import PeopleDialog

__all__ = [
    "CATALOG_COLUMNS",
    "CSV_HEADER",
    "LIGHT_QSS",
    "MainWindow",
    "_to_pixmap",
    "run_app",
    "write_faces_csv",
]

LIGHT_QSS = """
QMainWindow, QWidget { background: #F8FAFC; color: #1E293B; font-size: 13px; }
QPushButton { background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 6px;
    padding: 7px 16px; color: #1E293B; }
QPushButton:hover { background: #F1F5F9; border-color: #94A3B8; }
QPushButton:pressed { background: #E2E8F0; }
QPushButton#primary { background: #16A34A; color: #FFFFFF; border: none; font-weight: 600; }
QPushButton#primary:hover { background: #15803D; }
QComboBox { background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 6px; padding: 5px 10px; }
QTableWidget { background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 6px;
    gridline-color: #E2E8F0; alternate-background-color: #F8FAFC; }
QHeaderView::section { background: #F1F5F9; color: #475569; border: none;
    padding: 5px; font-weight: 600; }
QLabel { color: #1E293B; }
QLabel#videoView { background: #111111; color: #DDDDDD; border-radius: 6px; }
QCheckBox { color: #334155; spacing: 6px; }
QStatusBar { background: #FFFFFF; border-top: 1px solid #E2E8F0; color: #475569; }
QStatusBar::item { border: none; }
"""

CATALOG_COLUMNS = ("ID", "Person", "Gender", "Confidence", "Engine", "Position")


def _to_pixmap(frame: np.ndarray, max_w: int = 640) -> QPixmap:
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888)
    return QPixmap.fromImage(qimg.copy())


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.cfg = AppConfig.get_instance()
        self.prefs = PreferencesService()
        self.setWindowTitle("Face Recognition & Analysis (Python)")
        self.resize(int(self.prefs.get_float("window_width", 1120)),
                    int(self.prefs.get_float("window_height", 720)))
        self.controller = AppController(self.cfg)
        self._catalog_key: tuple = ()

        # ---- widgets ----
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setSpacing(8)
        layout.setContentsMargins(10, 10, 10, 10)

        # catalog table on top
        self.catalog = QTableWidget(0, len(CATALOG_COLUMNS))
        self.catalog.setHorizontalHeaderLabels(list(CATALOG_COLUMNS))
        self.catalog.setEditTriggers(QTableWidget.NoEditTriggers)
        self.catalog.setSelectionBehavior(QTableWidget.SelectRows)
        self.catalog.setSelectionMode(QTableWidget.SingleSelection)
        self.catalog.setAlternatingRowColors(True)
        self.catalog.verticalHeader().setVisible(False)
        self.catalog.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.catalog.setFixedHeight(140)
        layout.addWidget(self.catalog)

        top = QHBoxLayout()
        self.btn_image = QPushButton("Open Image")
        self.btn_camera = QPushButton("Start Camera")
        self.btn_camera.setObjectName("primary")
        self.btn_snapshot = QPushButton("Snapshot")
        self.btn_snapshot.setEnabled(False)
        self.btn_export = QPushButton("Export CSV")
        self.camera_selector = QComboBox()
        self.btn_enroll = QPushButton("Enroll Person")
        self.btn_people = QPushButton("People")
        top.addWidget(self.btn_image)
        top.addWidget(self.btn_camera)
        top.addWidget(self.btn_snapshot)
        top.addWidget(self.btn_export)
        top.addWidget(self.camera_selector)
        top.addWidget(self.btn_enroll)
        top.addWidget(self.btn_people)
        top.addStretch(1)
        layout.addLayout(top)

        views = QHBoxLayout()
        self.source_view = QLabel("Source")
        self.result_view = QLabel("Result")
        for v in (self.source_view, self.result_view):
            v.setObjectName("videoView")
            v.setAlignment(Qt.AlignCenter)
            v.setMinimumSize(480, 360)
        views.addWidget(self.source_view)
        views.addWidget(self.result_view)
        layout.addLayout(views)

        opts = QHBoxLayout()
        self.chk_adaptive = QCheckBox("Adaptive exposure")
        self.chk_bright = QCheckBox("Bright-light mode")
        self.chk_gender = QCheckBox("Gender recognition")
        self.chk_recognition = QCheckBox("Face recognition")
        self.chk_adaptive.setChecked(self.prefs.get_bool("adaptive_exposure_enabled", True))
        self.chk_bright.setChecked(self.prefs.get_bool("bright_light_mode_enabled", True))
        self.chk_gender.setChecked(self.prefs.get_bool("gender_recognition_enabled", False))
        self.chk_recognition.setChecked(
            self.controller.recognition() is not None
            and self.prefs.get_bool("face_recognition_enabled", True))
        self.chk_recognition.setEnabled(self.controller.recognition() is not None)
        enrollment = self.controller.enrollment()
        self.btn_enroll.setEnabled(enrollment is not None and enrollment.available)
        self.btn_people.setEnabled(self.controller.people_repo() is not None)
        for c in (self.chk_adaptive, self.chk_bright, self.chk_gender, self.chk_recognition):
            opts.addWidget(c)
        opts.addStretch(1)
        layout.addLayout(opts)

        # status bar replaces the 4 stacked labels
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.engine_label = QLabel("Engine: --")
        self.fps_label = QLabel("FPS: --")
        self.exposure_label = QLabel("Exposure: Ready")
        for w in (self.engine_label, self.fps_label, self.exposure_label):
            self.status_bar.addPermanentWidget(w)
        self.status_bar.showMessage("Idle")

        # ---- signals ----
        self.btn_image.clicked.connect(self.select_image)
        self.btn_camera.clicked.connect(self.toggle_camera)
        self.btn_snapshot.clicked.connect(self.take_snapshot)
        self.btn_export.clicked.connect(self.export_catalog)
        self.btn_enroll.clicked.connect(self.open_enroll)
        self.btn_people.clicked.connect(self.open_people)
        self.chk_adaptive.toggled.connect(self._on_adaptive)
        self.chk_bright.toggled.connect(self._on_bright)
        self.chk_gender.toggled.connect(self._on_gender)
        self.chk_recognition.toggled.connect(self._on_recognition)
        self.controller.result_ready.connect(self._on_result)
        self.controller.status_changed.connect(self.status_bar.showMessage)
        self.controller.error.connect(self.status_bar.showMessage)
        self.controller.camera_state.connect(self._on_camera_state)
        self.controller.cameras_found.connect(self._on_cameras_found)
        self.refresh_cameras()
        self._sync_options()
        self.controller.set_adaptive(self.chk_adaptive.isChecked())
        self.controller.updater.check_for_updates(self._on_update_found, lambda e: None)

    def refresh_cameras(self) -> None:
        """Show a placeholder while the controller discovers cameras in the background."""
        if self.controller.camera_probe_running:
            return
        self.camera_selector.clear()
        self.camera_selector.addItem("Detecting...")
        self.btn_camera.setEnabled(False)
        self.controller.refresh_cameras()

    def _on_cameras_found(self, cams: list) -> None:
        self.camera_selector.clear()
        if not cams:
            self.camera_selector.addItem("No Camera Found")
            self.btn_camera.setEnabled(False)
            return
        for i in cams:
            self.camera_selector.addItem(f"Camera {i}", i)
        last = self.prefs.get_int("last_camera_index", cams[0])
        idx = cams.index(last) if last in cams else 0
        self.camera_selector.setCurrentIndex(idx)
        self.btn_camera.setEnabled(True)

    def _selected_camera(self) -> int:
        data = self.camera_selector.currentData()
        return int(data) if data is not None else 0

    def _sync_options(self) -> None:
        self.controller.set_options(self.chk_bright.isChecked(),
                                    self.chk_gender.isChecked(),
                                    self.chk_recognition.isChecked())

    def _on_adaptive(self, v: bool) -> None:
        self.prefs.set_bool("adaptive_exposure_enabled", v)
        self.controller.set_adaptive(v)

    def _on_bright(self, v: bool) -> None:
        self.prefs.set_bool("bright_light_mode_enabled", v)
        self._sync_options()

    def _on_gender(self, v: bool) -> None:
        self.prefs.set_bool("gender_recognition_enabled", v)
        self._sync_options()

    def _on_recognition(self, v: bool) -> None:
        self.prefs.set_bool("face_recognition_enabled", v)
        self._sync_options()

    def _on_camera_state(self, running: bool) -> None:
        self.btn_camera.setText("Stop Camera" if running else "Start Camera")

    def open_enroll(self) -> None:
        enrollment = self.controller.enrollment()
        if enrollment is None:
            self.status_bar.showMessage("Face recognition is unavailable (missing SFace model)")
            return
        dialog = EnrollDialog(enrollment, self)
        if dialog.exec():
            recognition = self.controller.recognition()
            if recognition is not None:
                recognition.invalidate()
            self.status_bar.showMessage("Đã lưu người mới")

    def open_people(self) -> None:
        enrollment = self.controller.enrollment()
        if enrollment is None:
            self.status_bar.showMessage("Face recognition is unavailable")
            return
        dialog = PeopleDialog(enrollment, self)
        dialog.exec()
        recognition = self.controller.recognition()
        if recognition is not None and dialog.changed:
            recognition.invalidate()

    def _refresh_catalog(self, rows: list[FaceRow], engine: str) -> None:
        key = tuple((r.track_id, r.person_name, r.person_code, r.gender_label, r.gender_pct,
                     round(r.confidence, 3), r.x, r.y, r.w, r.h) for r in rows) + (engine,)
        if key == self._catalog_key:
            return
        self._catalog_key = key
        self.catalog.setRowCount(len(rows))
        for i, r in enumerate(rows):
            person = f"{r.person_name} ({r.person_code})".strip() if r.person_code else r.person_name
            person = person or "--"
            gender = f"{r.gender_label} {r.gender_pct}".strip() or "--"
            vals = (str(r.track_id), person, gender, f"{r.confidence:.0%}", engine, r.position)
            for j, v in enumerate(vals):
                item = QTableWidgetItem(v)
                item.setTextAlignment(Qt.AlignCenter)
                self.catalog.setItem(i, j, item)

    def _on_result(self, result: FrameResult, fps: float, generation: int) -> None:
        # A result computed for an older camera/mode session must not repaint
        # the window (the controller filters these too; this is the UI guard).
        if generation != self.controller.generation:
            return
        self.source_view.setPixmap(_to_pixmap(result.display))
        self.result_view.setPixmap(_to_pixmap(result.processed))
        self.btn_snapshot.setEnabled(True)
        self._refresh_catalog(result.faces, result.engine_label)
        self.status_bar.showMessage(result.status)
        self.engine_label.setText(f"Engine: {result.engine_label}")
        if self.controller.camera_on:
            self.fps_label.setText(f"FPS: {fps:.1f}")
            self.exposure_label.setText(self.controller.camera.status)
        else:
            self.fps_label.setText("FPS: Static")
            self.exposure_label.setText("Exposure: N/A")

    def select_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select image", "",
                                              "Images (*.png *.jpg *.jpeg *.bmp *.webp)")
        if not path:
            return
        if not self.controller.process_image(Path(path)):
            self.status_bar.showMessage("Failed to read image")

    def toggle_camera(self) -> None:
        if self.controller.camera_on:
            self.controller.stop_camera()
            return
        if self.camera_selector.currentData() is None:
            self.status_bar.showMessage("No camera available")
            return
        if not self.controller.start_camera(self._selected_camera()):
            return  # the controller reported the failure through status_changed
        self.prefs.set_int("last_camera_index", self._selected_camera())

    def take_snapshot(self) -> None:
        if self.controller.last_result is None:
            self.status_bar.showMessage("Nothing to save yet — open an image or start the camera")
            return
        start_dir = self.prefs.get_string("last_snapshot_dir", str(Path.home() / "Documents"))
        stamp = datetime.now(UTC).astimezone().strftime("%Y%m%d_%H%M%S")
        name = sanitize_filename(f"snapshot_{stamp}.jpg")
        path, _ = QFileDialog.getSaveFileName(self, "Save snapshot", str(Path(start_dir) / name),
                                              "JPEG (*.jpg);;PNG (*.png)")
        if not path:
            return
        if self.controller.snapshot(Path(path)):
            self.prefs.set_string("last_snapshot_dir", str(Path(path).parent))
            self.status_bar.showMessage(f"Snapshot saved: {path}")
        else:
            self.status_bar.showMessage(f"Failed to save snapshot: {path}")

    def export_catalog(self) -> None:
        result = self.controller.last_result
        if result is None or not result.faces:
            self.status_bar.showMessage("Catalog is empty — nothing to export")
            return
        start_dir = self.prefs.get_string("last_csv_dir", str(Path.home() / "Documents"))
        stamp = datetime.now(UTC).astimezone().strftime("%Y%m%d_%H%M%S")
        name = sanitize_filename(f"faces_{stamp}.csv")
        path, _ = QFileDialog.getSaveFileName(self, "Export catalog", str(Path(start_dir) / name),
                                              "CSV (*.csv)")
        if not path:
            return
        try:
            ok = self.controller.export_csv(Path(path))
        except OSError as e:
            self.status_bar.showMessage(f"Failed to export CSV: {e}")
            return
        if not ok:
            self.status_bar.showMessage("Catalog is empty — nothing to export")
            return
        self.prefs.set_string("last_csv_dir", str(Path(path).parent))
        rows = len(self.controller.last_result.faces) if self.controller.last_result else 0
        self.status_bar.showMessage(f"Exported {rows} row(s): {path}")

    def _on_update_found(self, url: str) -> None:
        self.status_bar.showMessage(f"New update found: {url}")

    def closeEvent(self, event):
        try:
            self.prefs.set_float("window_width", float(self.width()))
            self.prefs.set_float("window_height", float(self.height()))
            self.controller.close()
        finally:
            super().closeEvent(event)


def run_app() -> None:
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(LIGHT_QSS)
    w = MainWindow()
    w.show()
    sys.exit(app.exec())
