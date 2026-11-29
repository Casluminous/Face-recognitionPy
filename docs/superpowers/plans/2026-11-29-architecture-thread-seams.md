# Nâng cấp kiến trúc Thread + Seams — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Đưa inference ra khỏi UI thread, tách orchestration khỏi `MainWindow`, đưa config thành typed settings có thể tiêm, và thêm CI — không phá vỡ hành vi hiện có.

**Architecture:** UI thread chỉ render; một `InferenceWorker(QThread)` xử lý frame theo cơ chế latest-frame-wins và phát `result_ready(result, fps, generation)`; `AppController` là composition root + orchestration không import widget; `settings.py` chứa dataclass frozen, `config_loader.py` đọc `.properties` hiện tại, `AppConfig` giữ nguyên ~100 getter và uỷ quyền cho settings.

**Tech Stack:** Python 3.13, PySide6 6.12 (Qt Core/Widgets), OpenCV 4.14, pytest 9, ruff 0.17, mypy, GitHub Actions Windows runner.

**Spec:** `docs/superpowers/specs/2026-11-29-architecture-thread-seams-design.md`

## Global Constraints

- Runtime deps không đổi: `opencv-python>=4.9,<5`, `numpy>=1.26`, `onnxruntime>=1.20`, `PySide6>=6.7`, `requests>=2.31`. Không thêm dependency runtime mới.
- Tương thích: giữ nguyên tên key `config/application.properties`, CLI `face-recognition-cli`, `people.sqlite3`, prefs JSON, layout/nhãn UI.
- 62 test hiện có phải pass và **không được sửa** file test cũ. `test_export.py` import `CSV_HEADER, write_faces_csv` từ `face_recognition.ui.main_window` → phải giữ re-export.
- `AppConfig.get_instance()` chỉ được dùng ở entry point (`__main__`, `cli.py`) và test; code mới nhận `config: AppConfig` tường minh.
- Test Qt chạy với `QT_QPA_PLATFORM=offscreen` (đã là mặc định trong các script test hiện có).
- Lint baseline toàn repo: **40 lỗi ruff**. Không được tăng; 4 module mới (`settings.py`, `config_loader.py`, `ui/controller.py`, `ui/workers.py`) phải sạch hoàn toàn.
- Commit: local, **không push**. Nếu chủ repo chưa muốn commit, gộp toàn bộ vào 1 commit ở cuối.
- Mỗi bước chạy từ repo root `D:\FaceRecognize\Face-recognitionPy`, dùng `.\.venv\Scripts\python.exe`.

## Review Focus

Những tình huống spec ngụ ý nhưng test hiện có không chạm tới, xếp theo khả năng gây khó chịu:

1. **Processor chậm hơn 1 frame interval** (ví dụ 250 ms/frame) → UI vẫn phản hồi, không backlog; frame trễ bị bỏ. Test: `test_ui_stays_responsive_when_processor_is_slow` (Task 7).
2. **Stop camera khi worker đang xử lý frame nặng** → không deadlock, app vẫn Start lại được. Test: `test_stop_returns_quickly_while_processing` (Task 6).
3. **Result của phiên camera cũ đến muộn** (Stop → Start lại) → không vẽ đè kết quả phiên mới. Test: `test_stale_generation_results_are_ignored` (Task 7).
4. **Không có model / thiếu model** → app vẫn mở, detector `None`, không exception. Test: `test_controller_starts_without_models` (Task 5).
5. **Đóng app khi camera + worker đang chạy** → thoát sạch, không còn "QThread destroyed while running". Test: `test_close_stops_worker_and_camera` (Task 7).
6. **Đường dẫn snapshot có dấu tiếng Việt** → ghi được ảnh. Test: `test_snapshot_supports_unicode_path` (Task 5).

---

## Phase 1 — Typed settings

### Task 1: `settings.py` — dataclass frozen + build từ mapping

**Files:**
- Create: `src/face_recognition/settings.py`
- Test: `tests/test_settings.py`

**Interfaces:**
- Consumes: không có.
- Produces: `DEFAULTS: dict[str, str]`, `AppSettings`, `CameraSettings`, `DetectionSettings`, `GenderSettings`, `RecognitionSettings`, `UpdateSettings`, `UiSettings`, `build_settings(props: Mapping[str, str]) -> AppSettings`.

- [ ] **Step 1: Viết test fail**

```python
# tests/test_settings.py
from dataclasses import FrozenInstanceError
import pytest
from face_recognition.settings import build_settings, DEFAULTS


def test_defaults_match_current_config_baseline():
    s = build_settings({})
    assert s.camera.frame_interval_ms == 33
    assert s.camera.exposure_target == 165.0
    assert s.detection.interval_frames == 5
    assert s.detection.min_face_size_ratio == 0.07
    assert s.detection.face_input_size == 300
    assert s.detection.yolo_confidence == 0.65
    assert s.detection.tracker_iou == 0.45
    assert s.detection.nms_iou == 0.45
    assert s.detection.fps_smoothing == 0.80
    assert s.gender.input_size == 96
    assert s.gender.input_mean == 0.0
    assert s.gender.input_std == 1.0
    assert s.gender.min_face_px == 56
    assert s.recognition.match_threshold == 0.36
    assert s.recognition.db_path == "data/recognition/people.sqlite3"
    assert s.update.check_timeout == 5
    assert s.update.require_authenticode is False
    assert s.ui.display_max_width == 640


def test_build_settings_applies_overrides_as_typed_values():
    s = build_settings({"camera.frame.interval.ms": "50",
                        "detection.gender.input.size": "112",
                        "yolo.preferred": "false"})
    assert s.camera.frame_interval_ms == 50
    assert s.gender.input_size == 112
    assert s.detection.yolo_preferred is False


def test_settings_are_frozen():
    s = build_settings({})
    with pytest.raises(FrozenInstanceError):
        s.camera.frame_interval_ms = 1  # type: ignore[misc]


def test_defaults_are_strings_for_every_key_used_in_properties():
    # Mọi key trong file cấu hình mẫu phải có default, trừ logger của Java.
    from pathlib import Path
    import re
    text = Path("config/application.properties").read_text(encoding="utf-8")
    keys = {line.split("=", 1)[0].strip() for line in text.splitlines()
            if "=" in line and not line.strip().startswith("#")}
    missing = {k for k in keys if k.startswith("logging.") is False and k not in DEFAULTS}
    assert missing == set()
```

- [ ] **Step 2: Chạy test để chắc chắn fail**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_settings.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'face_recognition.settings'`

- [ ] **Step 3: Viết `settings.py`**

Quy tắc ánh xạ (áp dụng cho **mọi** `@property` getter trong `config.py` hiện tại,
danh sách đầy đủ đã liệt kê ở cuối `config.py`):

- **Bỏ tiền tố section khi có:** `camera_*` → `CameraSettings.<phần còn lại>`
  (`camera_frame_interval_ms` → `frame_interval_ms`); `detection_*` →
  `DetectionSettings` (`detection_interval_frames` → `interval_frames`,
  `detection_nms_iou` → `nms_iou`); `gender_*` → `GenderSettings` bỏ tiền tố;
  `recognition_*` → `RecognitionSettings` bỏ tiền tố (`recognition_db_path` →
  `db_path`); `update_*` → `UpdateSettings` bỏ tiền tố (`update_check_timeout` →
  `check_timeout`, `update_api_url` → `api_url`).
- **Giữ nguyên tên** cho các getter đã đủ rõ hoặc không có tiền tố section:
  `exposure_retune_interval`, `exposure_target`, `exposure_min`, `exposure_drop`,
  `exposure_settle_ms` (→ `CameraSettings`); `min_face_size_ratio`,
  `small_face_ratio`, `min_aspect_ratio`, `max_aspect_ratio`, `face_input_size`,
  `yolo_*`, `ssd_confidence`, `tracker_*`, `haar_*`, `vision_*`, `fps_smoothing`
  (→ `DetectionSettings`); `require_authenticode` (→ `UpdateSettings`);
  `display_max_width` (→ `UiSettings`).

`DEFAULTS` là dict chuyển nguyên văn từ `_DEFAULTS` trong `config.py` (giữ đúng
key/value string). `build_settings(props)` dựng từng section bằng helper
`_int/_float/_bool/_str/_floats/Day:` đọc `props.get(key, DEFAULTS[key])`; list
số (mean, exposure modes) trả `tuple[float, ...]`.

- [ ] **Step 4: Chạy test để chắc pass**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_settings.py -q`
Expected: PASS (4 test)

- [ ] **Step 5: Commit**

```bash
git add src/face_recognition/settings.py tests/test_settings.py
git commit -m "feat: add typed frozen settings built from properties mapping"
```

### Task 2: `config_loader.py` — giữ nguyên thứ tự tìm file

**Files:**
- Create: `src/face_recognition/config_loader.py`
- Modify: `src/face_recognition/config.py:99-155` (chuyển `_candidate_property_files` + `_parse` sang loader; Phase 1 chưa xoá)
- Test: `tests/test_config_loader.py`

**Interfaces:**
- Consumes: `build_settings`, `AppSettings` từ Task 1.
- Produces: `candidate_property_files() -> list[Path]`, `parse_properties(path: Path) -> dict[str, str]`, `load_settings(path: Path | None = None) -> AppSettings`.

- [ ] **Step 1: Viết test fail**

```python
# tests/test_config_loader.py
from pathlib import Path
import pytest
from face_recognition.config_loader import candidate_property_files, load_settings, parse_properties


def test_parse_properties_ignores_comments_and_keeps_equals_in_value(tmp_path):
    p = tmp_path / "application.properties"
    p.write_text("# c\n\n  camera.frame.interval.ms = 50 \nurl=a=b\n", encoding="utf-8")
    assert parse_properties(p) == {"camera.frame.interval.ms": "50", "url": "a=b"}


def test_load_settings_reads_explicit_path(tmp_path):
    p = tmp_path / "application.properties"
    p.write_text("detection.gender.input.size=112\n", encoding="utf-8")
    assert load_settings(p).gender.input_size == 112


def test_load_settings_without_file_returns_defaults(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert load_settings().camera.frame_interval_ms == 33


def test_candidate_order_puts_cwd_config_first(tmp_path, monkeypatch):
    cfg = tmp_path / "config"
    cfg.mkdir()
    (cfg / "application.properties").write_text("", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert candidate_property_files()[0] == tmp_path / "config" / "application.properties"
```

- [ ] **Step 2: Chạy test để chắc fail**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_config_loader.py -q`
Expected: FAIL — module không tồn tại.

- [ ] **Step 3: Cài `config_loader.py`**

Chuyển nguyên logic `_candidate_property_files()` (kể cả `_MEIPASS`, `sys.frozen`,
`Path.cwd()/config`, package parents, đường dẫn Java legacy) và `_parse()` từ
`config.py` sang, đặt tên public `candidate_property_files()` / `parse_properties()`.
`load_settings(path=None)`: nếu có `path` → dùng; nếu không → file đầu tiên tồn tại
trong `candidate_property_files()`; trả `build_settings(props)`.

- [ ] **Step 4: Chạy test để chắc pass**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_config_loader.py tests/test_settings.py -q`
Expected: PASS (8 test)

- [ ] **Step 5: Commit**

```bash
git add src/face_recognition/config_loader.py tests/test_config_loader.py
git commit -m "feat: add properties loader with existing file-resolution order"
```

### Task 3: `AppConfig` giữ getter, uỷ quyền cho settings

**Files:**
- Modify: `src/face_recognition/config.py` (bỏ `_DEFAULTS`, `_candidate_property_files`, `_parse`; thêm `self.settings`; sửa toàn bộ getter)
- Test: `tests/test_config_golden.py`

**Interfaces:**
- Consumes: `DEFAULTS`, `build_settings` (Task 1), `load_settings` (Task 2).
- Produces: `AppConfig.settings: AppSettings`; mọi getter cũ giữ nguyên tên/kiểu; `get_*`/`parse_double_array` giữ nguyên; `reset_for_tests(props)` giữ nguyên.

- [ ] **Step 1: Viết test fail**

```python
# tests/test_config_golden.py
from face_recognition.config import AppConfig
from face_recognition.settings import DEFAULTS


def test_settings_attribute_exists_and_matches_getters():
    cfg = AppConfig.reset_for_tests(dict(DEFAULTS))
    assert cfg.settings.camera.frame_interval_ms == cfg.camera_frame_interval_ms
    assert cfg.settings.detection.min_face_size_ratio == cfg.min_face_size_ratio
    assert cfg.settings.gender.input_std == cfg.gender_input_std
    assert cfg.settings.recognition.match_threshold == cfg.recognition_match_threshold
    assert cfg.settings.update.check_timeout == cfg.update_check_timeout
    assert cfg.settings.update.require_authenticode == cfg.require_authenticode
    assert cfg.settings.ui.display_max_width == cfg.display_max_width


def test_overrides_flow_through_settings(tmp_path, monkeypatch):
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "application.properties").write_text(
        "camera.frame.interval.ms=50\ndetection.gender.input.size=112\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    cfg = AppConfig.reset_for_tests()   # đọc file thật qua load_settings
    assert cfg.camera_frame_interval_ms == 50
    assert cfg.gender_input_size == 112
    assert cfg.settings.camera.frame_interval_ms == 50


def test_generic_accessors_still_work():
    cfg = AppConfig.reset_for_tests({"custom.key": "7"})
    assert cfg.get_int("custom.key", 0) == 7
    assert cfg.parse_double_array("missing", [1.0]) == [1.0]
```

- [ ] **Step 2: Chạy test để chắc fail**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_config_golden.py -q`
Expected: FAIL — `AppConfig` không có attribute `settings` (hoặc `reset_for_tests()` không đọc file).

- [ ] **Step 3: Sửa `config.py`**

- `from .settings import DEFAULTS, AppSettings, build_settings`.
- `__init__`: `self._props = dict(DEFAULTS)`; nếu `props` truyền vào thì update, ngược lại `props = load_settings().` — để giữ tương thích, build từ file qua `load_settings`, rồi `self.settings = build_settings(self._props)`.
- Mỗi `@property` thành một dòng: `def camera_frame_interval_ms(self) -> int: return self.settings.camera.frame_interval_ms`.
- Giữ `get_string/get_int/get_float/get_bool/parse_double_array` đọc `self._props`.
- Xoá `_DEFAULTS`, `_candidate_property_files`, `_parse`.

- [ ] **Step 4: Chạy toàn bộ test**

Run: `.\.venv\Scripts\python.exe -m pytest -q`
Expected: PASS — 62 test cũ + 7 test mới (4 settings + 4 loader − 1? đếm thực tế theo pytest) và không test cũ nào fail.

- [ ] **Step 5: Commit**

```bash
git add src/face_recognition/config.py tests/test_config_golden.py
git commit -m "refactor: AppConfig delegates getters to typed settings"
```

---

## Phase 2 — Controller

### Task 4: chuyển CameraProbe/CameraWorker sang `ui/workers.py`

**Files:**
- Create: `src/face_recognition/ui/workers.py`
- Modify: `src/face_recognition/ui/main_window.py` (xoá 2 class, import từ workers)
- Test: `tests/test_workers_import.py`

**Interfaces:**
- Produces: `face_recognition.ui.workers.CameraProbe`, `face_recognition.ui.workers.CameraWorker` (giữ nguyên cơ chế `_busy`/`release`).

- [ ] **Step 1: Viết test fail**

```python
# tests/test_workers_import.py
from PySide6.QtCore import QThread
from face_recognition.ui import workers


def test_workers_module_owns_camera_threads():
    assert issubclass(workers.CameraWorker, QThread)
    assert issubclass(workers.CameraProbe, QThread)
    assert workers.CameraWorker is not None
```

- [ ] **Step 2: Chạy test fail**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_workers_import.py -q`
Expected: FAIL — `ImportError` (module workers chưa có).

- [ ] **Step 3: Move code**

Cắt nguyên văn `CameraProbe` và `CameraWorker` khỏi `main_window.py`, dán vào
`workers.py` (import `QThread, Signal`, `threading`, `CameraManager`, `log`), rồi
trong `main_window.py` dùng `from .workers import CameraProbe, CameraWorker`.

- [ ] **Step 4: Chạy test + smoke UI**

Run: `.\.venv\Scripts\python.exe -m pytest -q`
Expected: PASS toàn bộ (62 cũ + mới).

- [ ] **Step 5: Commit**

```bash
git add src/face_recognition/ui/workers.py src/face_recognition/ui/main_window.py tests/test_workers_import.py
git commit -m "refactor: move camera Qt threads into ui/workers.py"
```

### Task 5: `AppController` + `MainWindow` mỏng đi + `processing/export.py`

**Files:**
- Create: `src/face_recognition/ui/controller.py`, `src/face_recognition/processing/export.py`, `tests/conftest.py`
- Modify: `src/face_recognition/ui/main_window.py` (xoá tạo service/pipeline/camera, logic snapshot/CSV; giữ widget + dialog)
- Test: `tests/test_controller.py`

**Interfaces:**
- Consumes: `AppConfig` (Task 3), `workers.CameraProbe/CameraWorker` (Task 4).
- Produces:
  ```python
  CSV_HEADER, write_faces_csv(path, rows, engine, timestamp) -> int   # processing/export.py
  class AppController(QObject):
      result_ready = Signal(object, float, int)
      status_changed = Signal(str)
      camera_state = Signal(bool)
      cameras_found = Signal(list)
      error = Signal(str)
      def __init__(self, config: AppConfig) -> None
      def refresh_cameras(self) -> None
      def start_camera(self, index: int) -> bool
      def stop_camera(self) -> None
      def handle_frame(self, frame: np.ndarray) -> None
      def process_image(self, path: Path) -> bool
      def snapshot(self, path: Path) -> bool
      def export_csv(self, path: Path) -> bool
      def set_options(self, bright: bool, gender: bool, recognition: bool) -> None
      def close(self) -> None
      def people_repo(self) / enrollment(self) / recognition(self) -> ... | None
      generation: int; camera_on: bool; last_result: FrameResult | None
  ```
  `main_window.py` phải re-export `CSV_HEADER, write_faces_csv` (test cũ import từ đó).

- [ ] **Step 1: Viết test fail**

`tests/conftest.py` (dùng chung cho các task sau):

```python
# tests/conftest.py
import os
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="session")
def qapp():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])
```

`tests/test_controller.py`:

```python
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
    monkeypatch.setattr(model_paths.ModelPaths, "resolve",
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
```

- [ ] **Step 2: Chạy test fail**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_controller.py -q`
Expected: FAIL — `ModuleNotFoundError: face_recognition.ui.controller`.

- [ ] **Step 3: Cài đặt**

- `processing/export.py`: chuyển `CSV_HEADER` + `write_faces_csv` từ `main_window.py` sang, import `FaceRow`, `sanitize_filename`.
- `ui/controller.py`: chuyển từ `MainWindow.__init__` phần tạo `ModelPaths`, `YoloFaceDetector`, `SsdFaceDetector`, `HaarFaceDetector`, `FaceDetectorService`, `FaceEmbeddingService`, `PersonRepository`, `RecognitionService`, `EnrollmentService`, `DetectionPipeline`, `FrameProcessor`, `CameraManager`, `UpdateService`; chuyển `refresh_cameras`, `_runtime_path`, `toggle_camera` (thành `start_camera/stop_camera`), `on_frame` (⇒ `handle_frame`), `select_image` (⇒ `process_image`), `take_snapshot` (⇒ `snapshot`), `export_catalog` (⇒ `export_csv`), `closeEvent` phần dọn dẹp (⇒ `close`).
- `MainWindow`: giữ widget/layout; tạo `self.controller = AppController(self.cfg)`; nối signal → slot cập nhật UI (chuyển `_show_result`, `_refresh_catalog` thành slot nhận `result`); `open_enroll/open_people` vẫn ở window, dùng `self.controller.enrollment()/people_repo()`; `closeEvent` gọi `self.controller.close()`; checkbox gọi `controller.set_options(...)`.

- [ ] **Step 4: Chạy test + app smoke offscreen**

Run: `.\.venv\Scripts\python.exe -m pytest -q`
Expected: PASS toàn bộ. Run thêm smoke:
`.\.venv\Scripts\python.exe -c "import os; os.environ['QT_QPA_PLATFORM']='offscreen'; from PySide6.QtWidgets import QApplication; from face_recognition.ui.main_window import MainWindow; a=QApplication([]); w=MainWindow(); print(type(w.controller).__name__); w.close()"`
Expected: in `AppController`, không traceback.

- [ ] **Step 5: Commit**

```bash
git add src/face_recognition/ui/controller.py src/face_recognition/processing/export.py src/face_recognition/ui/main_window.py tests/test_controller.py
git commit -m "refactor: extract AppController and slim MainWindow"
```

---

## Phase 3 — InferenceWorker

### Task 6: `InferenceWorker` latest-frame-wins

**Files:**
- Modify: `src/face_recognition/ui/workers.py`
- Test: `tests/test_inference_worker.py`

**Interfaces:**
- Consumes: `FrameProcessor.process(frame, cur, bright_mode, gender_on, static=False, recognition_on=True)`.
- Produces:
  ```python
  class InferenceContext(NamedTuple):
      frame_no: int; bright_mode: bool; gender_on: bool; recognition_on: bool; generation: int
  class InferenceWorker(QThread):
      result_ready = Signal(object, float, int)   # FrameResult, fps, generation
      error = Signal(str)
      def __init__(self, processor) -> None
      def submit(self, frame: np.ndarray, ctx: InferenceContext) -> None
      def stop(self) -> None
      @property
      def dropped(self) -> int
      @property
      def processed(self) -> int
  ```

- [ ] **Step 1: Viết test fail**

```python
# tests/test_inference_worker.py
import time
import numpy as np
from face_recognition.processing.frames import FrameResult
from face_recognition.ui.workers import InferenceContext, InferenceWorker


class SlowProcessor:
    def __init__(self, delay=0.12):
        self.delay = delay; self.seen = []
    def process(self, frame, cur, bright_mode, gender_on, static=False, recognition_on=True):
        self.seen.append(int(frame[0, 0, 0]))
        time.sleep(self.delay)
        res = FrameResult(frame, frame.copy(), "", "", False, [])
        return res


class BoomProcessor:
    def __init__(self): self.calls = 0
    def process(self, *a, **k):
        self.calls += 1
        raise RuntimeError("boom")


def _ctx(n): return InferenceContext(n, False, False, False, generation=7)


def test_latest_frame_wins_and_dropped_counts(qapp):
    proc = SlowProcessor()
    w = InferenceWorker(proc)
    w.start()
    w.submit(np.zeros((10, 10, 3), np.uint8), _ctx(1))
    time.sleep(0.05)                      # worker đang xử lý frame 1
    for marker, n in [(2, 2), (3, 3), (4, 4), (5, 5)]:
        f = np.zeros((10, 10, 3), np.uint8); f[0, 0, 0] = marker
        w.submit(f, _ctx(n))
    w.stop()
    assert proc.seen[0] == 0              # frame 1 (marker 0)
    assert proc.seen[-1] == 5             # chỉ frame mới nhất còn lại
    assert w.dropped == 3                 # 4 lần submit, 1 lần vào slot cuối


def test_stop_returns_quickly_while_processing(qapp):
    w = InferenceWorker(SlowProcessor(0.3))
    w.start(); w.submit(np.zeros((10, 10, 3), np.uint8), _ctx(1))
    time.sleep(0.05)
    t0 = time.perf_counter(); w.stop(); elapsed = time.perf_counter() - t0
    assert elapsed < 2.5
    assert w.isFinished()


def test_processor_error_emits_error_and_keeps_running(qapp):
    boom = BoomProcessor()
    w = InferenceWorker(boom)
    errors = []
    w.error.connect(errors.append)
    w.start(); w.submit(np.zeros((10, 10, 3), np.uint8), _ctx(1))
    time.sleep(0.05); w.stop()
    assert errors and "boom" in errors[0]
    assert boom.calls >= 1
```

- [ ] **Step 2: Chạy test fail**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_inference_worker.py -q`
Expected: FAIL — `ImportError: InferenceWorker`.

- [ ] **Step 3: Cài đặt worker**

`threading.Condition` + slot `_pending: tuple[np.ndarray, InferenceContext] | None`;
`submit` ghi đè slot và tăng `_dropped` nếu slot đang có frame; `run()` chờ có frame
hoặc cờ dừng, lấy frame mới nhất, gọi `processor.process(..., recognition_on=ctx.recognition_on)`,
bọc `try/except Exception` → `error.emit(str(e))`; đo `fps = 1/elapsed` (elapsed ≥ 1e-6)
và `result_ready.emit(result, fps, ctx.generation)`; `stop()` bật cờ, `notify_all()`,
`wait(2000)`.

- [ ] **Step 4: Chạy test pass**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_inference_worker.py -q`
Expected: PASS (3 test)

- [ ] **Step 5: Commit**

```bash
git add src/face_recognition/ui/workers.py tests/test_inference_worker.py
git commit -m "feat: add latest-frame-wins inference worker thread"
```

### Task 7: Nối worker vào controller, UI chỉ render

**Files:**
- Modify: `src/face_recognition/ui/controller.py`, `src/face_recognition/ui/main_window.py`
- Test: `tests/test_controller.py` (bổ sung), `tests/test_ui_responsiveness.py`

**Interfaces:**
- Consumes: `InferenceWorker`, `InferenceContext` (Task 6).
- Produces: `AppController._on_worker_result(result, fps, generation)`, `AppController.set_options()` cập nhật context; `MainWindow._on_result` bỏ qua result có `generation != controller.generation`.

- [ ] **Step 1: Viết test fail**

Lưu ý: sau thay đổi này `handle_frame` là bất đồng bộ, nên sửa
`tests/test_controller.py::test_handle_frame_emits_result_with_generation` để chờ
result: thêm `from PySide6.QtTest import QTest` rồi gọi
`ctrl.handle_frame(...)`; `QTest.qWait(500)` trước `assert`. Các test khác trong
`test_controller.py` giữ nguyên.

```python
# tests/test_ui_responsiveness.py
import time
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
    def __init__(self): self.handler = None
    def open(self, index): return True
    def close(self): pass
    def stop(self): pass
    def set_adaptive(self, enabled): pass
    def start_capture(self, handler): self.handler = handler; return True
    def emit(self, n):
        for _ in range(n):
            self.handler(np.zeros((120, 160, 3), np.uint8))


class SlowProcessor:
    def __init__(self, delay=0.25, fail=False):
        self.delay = delay; self.fail = fail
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


def test_ui_stays_responsive_when_processor_is_slow(ctrl):
    assert ctrl.start_camera(0) is True
    ctrl.camera.emit(3)
    ticks = []
    timer = QTimer(); timer.timeout.connect(lambda: ticks.append(1)); timer.start(16)
    QTest.qWait(900)
    timer.stop()
    ctrl.stop_camera(); ctrl.close()
    assert len(ticks) >= 20          # UI vẫn chạy timer trong lúc inference bận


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


def test_worker_failure_is_reported(ctrl):
    statuses = []
    ctrl.status_changed.connect(statuses.append)
    ctrl.processor = SlowProcessor(fail=True)
    ctrl.start_camera(0)
    ctrl.camera.emit(1)
    QTest.qWait(300)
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
```

- [ ] **Step 2: Chạy test fail**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_ui_responsiveness.py -q`
Expected: FAIL — controller chưa có `worker`, `_on_worker_result`.

- [ ] **Step 3: Cài đặt**

- `start_camera`: tăng `generation`, tạo `InferenceWorker(self.processor)`, nối
  `result_ready` → `_on_worker_result`, `error` → `error` + `status_changed("Inference error: …")`,
  `finished` → `_on_worker_finished`, `start()`; `camera.start_capture(self.handle_frame)`.
- `handle_frame`: `worker.submit(frame, InferenceContext(self._frame_no, self._bright, self._gender, self._recognition, self.generation))`; tăng `_frame_no`.
- `_on_worker_result`: bỏ qua nếu `generation != self.generation`; lưu `last_result`; emit `result_ready`.
- `_on_worker_finished`: nếu không phải do `stop_camera()` chủ động thì `status_changed("Inference stopped")`.
- `stop_camera`: `camera.stop()`, `worker.stop()`, `worker=None`, `generation += 1`, `camera_state(False)`.
- `close`: `stop_camera()` rồi đóng pipeline/camera/embedder.
- `MainWindow`: slot `_on_result` kiểm tra generation trước khi render; FPS lấy từ signal (bỏ `FpsCalculator` trong window).

- [ ] **Step 4: Chạy test + smoke**

Run: `.\.venv\Scripts\python.exe -m pytest -q`
Expected: PASS toàn bộ. Smoke offscreen như Task 5 Step 4.

- [ ] **Step 5: Commit**

```bash
git add src/face_recognition/ui/controller.py src/face_recognition/ui/main_window.py tests/test_ui_responsiveness.py tests/test_controller.py
git commit -m "feat: run inference off the UI thread with generation guard"
```

---

## Phase 4 — Bỏ singleton mặc định

### Task 8: `config` bắt buộc ở 12 service

**Files:**
- Modify: `src/face_recognition/services/pipeline.py:16`, `tracker.py:109`, `camera.py:21`, `face_service.py:98`, `embedding.py:37`, `enrollment.py:36`, `recognition.py:117`, `update_security.py:75,104`, `processing/frames.py:50`, `processing/vision_fps.py:18,35`
- Modify call sites: `ui/controller.py`, `cli.py`
- Test: full suite (không thêm test mới; test cũ đã truyền `cfg`)

**Interfaces:**
- Produces: mọi constructor `(..., cfg: AppConfig)` — không còn `cfg: AppConfig | None = None` và không còn `cfg or AppConfig.get_instance()`.

- [ ] **Step 1: Đổi 12 constructor**

Với mỗi file: `cfg: AppConfig | None = None` → `cfg: AppConfig`; `self.cfg = cfg or AppConfig.get_instance()` → `self.cfg = cfg`; xoá import `AppConfig` nếu chỉ dùng cho fallback (giữ type hint thì import vẫn cần).

- [ ] **Step 2: Sửa call site**

`ui/controller.py` truyền `self.cfg` cho mọi service; `cli.py` truyền `AppConfig.get_instance()`; `run_app`/`MainWindow` truyền config xuống controller.

- [ ] **Step 3: Chạy test**

Run: `.\.venv\Scripts\python.exe -m pytest -q`
Expected: PASS toàn bộ; nếu fail ở test nào thiếu `cfg` thì sửa **call site trong src**, không sửa test.

- [ ] **Step 4: Kiểm lint baseline**

Run: `$c = (.\.venv\Scripts\ruff.exe check src tests --output-format concise 2>&1 | Select-String ': [A-Z]+\d+ ').Count; if ($c -gt 40) { "REGRESSION: $c" } else { "ok: $c" }`
Expected: `ok: <= 40`

- [ ] **Step 5: Commit**

```bash
git add src/face_recognition
git commit -m "refactor: require explicit config in services"
```

---

## Phase 5 — CI & tài liệu

### Task 9: CI, check script, lockfile, docs

**Files:**
- Create: `.github/workflows/ci.yml`, `scripts/check.ps1`, `requirements.lock`
- Modify: `README.md` (mục Kiến trúc), `MEMORY.md` (entry 2026-11-29)

**Interfaces:**
- Produces: `scripts/check.ps1` exit 0 khi ruff ≤ 40, pytest xanh, mypy sạch trên 4 module mới.

- [ ] **Step 1: Tạo `requirements.lock`**

Run: `.\.venv\Scripts\python.exe -m pip freeze | Select-String -NotMatch '^(-e |face-recognition-python)' | Set-Content -Encoding utf8 requirements.lock`
Expected: file có `PySide6==6.12.0`, `opencv-python==4.14.0.94`, `onnxruntime==1.32.0`, `numpy==2.5.5`; không có dòng editable của project.

- [ ] **Step 2: Tạo `scripts/check.ps1`**

```powershell
$ErrorActionPreference = "Stop"
$py = ".\.venv\Scripts\python.exe"
$ruff = ".\.venv\Scripts\ruff.exe"
$baseline = 40
$errs = (& $ruff check src tests --output-format concise 2>&1 | Select-String ': [A-Z]+\d+ ').Count
if ($errs -gt $baseline) { Write-Error "ruff regression: $errs > $baseline"; exit 1 }
& $ruff check src\face_recognition\settings.py src\face_recognition\config_loader.py `
          src\face_recognition\ui\controller.py src\face_recognition\ui\workers.py
& $py -m mypy --ignore-missing-imports src\face_recognition\settings.py src\face_recognition\config_loader.py `
          src\face_recognition\ui\controller.py src\face_recognition\ui\workers.py
& $py -m pytest -q
Write-Output "check.ps1 OK (ruff=$errs)"
```

- [ ] **Step 3: Tạo `.github/workflows/ci.yml`**

```yaml
name: CI
on: [push, pull_request]
jobs:
  test:
    runs-on: windows-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: "3.13" }
      - run: pip install -r requirements.lock
      - run: pip install -e . --no-deps
      - run: ruff check src/face_recognition/settings.py src/face_recognition/config_loader.py src/face_recognition/ui/controller.py src/face_recognition/ui/workers.py
      - run: python -m mypy --ignore-missing-imports src/face_recognition/settings.py src/face_recognition/config_loader.py src/face_recognition/ui/controller.py src/face_recognition/ui/workers.py
      - run: python -m pytest -q
        env: { QT_QPA_PLATFORM: offscreen }
```

- [ ] **Step 4: Chạy kiểm tra local**

Run: `pwsh -File scripts/check.ps1`
Expected: `check.ps1 OK (ruff=<40)` và `pytest` toàn pass; sửa type hint nếu mypy báo lỗi ở 4 module mới.

- [ ] **Step 5: Cập nhật docs**

`README.md`: thêm mục "Kiến trúc" mô tả 3 tầng (capture → InferenceWorker → UI), vị trí `AppController`, `settings.py`, cách chạy `scripts/check.ps1`.
`MEMORY.md`: entry `## 2026-11-29 — Nâng cấp kiến trúc Thread + Seams` ghi kết quả test/lint.

- [ ] **Step 6: Commit**

```bash
git add .github/workflows/ci.yml scripts/check.ps1 requirements.lock README.md MEMORY.md
git commit -m "chore: add CI, lint baseline check and architecture docs"
```

---

## Sau khi hoàn tất

- Chạy app thật: camera mở, FPS/status cập nhật, video không đơ; `Open Image`,
  `Snapshot`, `Export CSV`, `Enroll Person`, `People` hoạt động.
- `pytest -q`: 62 test cũ + test mới, không sửa test cũ.
- Kiểm tra tiêu chí hoàn thành trong spec mục 9.
