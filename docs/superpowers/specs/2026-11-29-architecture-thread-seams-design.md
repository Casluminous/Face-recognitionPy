# Nâng cấp kiến trúc: Thread + Seams

- **Ngày:** 2026-11-29
- **Trạng thái:** chờ review
- **Phạm vi:** refactor kiến trúc code của app PySide6. Không đổi model AI, không đổi UI, không đổi định dạng config/dữ liệu.
- **Người duyệt thiết kế:** chủ repo (duyệt 2026-11-29)

## 1. Bối cảnh

Codebase là bản port từ app Java/JavaFX (3.616 LOC, 30 module). App chạy được nhưng
kiến trúc đã lộ 4 điểm yếu:

1. **Inference chạy trên UI thread.** `MainWindow.on_frame()` là slot Qt gọi thẳng
   `FrameProcessor.process()` (detect + gender + recognize + draw). Trong lúc camera
   bật, event loop bị chặn; chỉ có một cờ `_busy` để bỏ frame.
2. **`MainWindow` là god object (543 dòng).** Nó tạo model, detector, service, dialog,
   quản lý vòng đời camera, snapshot, CSV.
3. **Singleton toàn cục.** `AppConfig.get_instance()` xuất hiện ở 14 chỗ / 12 file,
   thường dưới dạng `cfg or AppConfig.get_instance()` — phụ thuộc ẩn, khó test.
4. **Không có CI, không có lockfile.** Test chỉ chạy tay; version thư viện trôi.

Mục tiêu: app mượt (UI không block), orchestration tách khỏi widget, config typed và
tiêm tường minh, có CI — **không phá vỡ tương thích**.

## 2. Ràng buộc

- `config/application.properties`: giữ nguyên file và tên key. Adapter đọc file này.
- CLI: `face-recognition-cli input.jpg output.jpg` giữ nguyên hành vi và output.
- Dữ liệu: `data/recognition/people.sqlite3`, `data/recognition/people/*`, prefs JSON
  schema giữ nguyên (không migration).
- UI: giữ nguyên layout, nhãn nút, checkbox, bảng catalog, trạng thái statusbar.
- Model/path: không đổi bất kỳ model hay `ModelPaths`.
- API công khai của service hiện có (`predict_gender`, `FrameProcessor.process`,
  `DetectionPipeline.process`...) giữ nguyên chữ ký trừ khi ghi rõ trong spec này.

## 3. Kiến trúc đích

### 3.1 Luồng dữ liệu

```
CaptureThread ──frame──▶ [UI thread] InferenceWorker.submit(frame, ctx)   (non-blocking)
                                    │
                                    ▼
                        [InferenceThread] lấy frame mới nhất trong slot
                                    │  FrameProcessor.process()
                                    ▼
                        result_ready(FrameResult, fps, generation) ──▶ [UI thread] chỉ render
```

Quy tắc:

- **Latest-frame-wins.** Worker giữ tối đa 1 frame chờ. `submit()` khi slot có frame
  thì ghi đè frame cũ và tăng `dropped`. Không có queue tăng vô hạn.
- **Single-consumer.** `DetectionPipeline`, `FaceTracker`, `FrameProcessor` chỉ bị
  inference thread đọc/ghi. Không dùng lock cho các object này.
- **Frame ownership.** Camera trả array mới mỗi frame (`cap.read()`). Worker xử lý
  frame, emit `FrameResult`, rồi chuyển quyền sở hữu các array cho UI — **worker không
  ghi lại** các array đó nữa (nó chuyển sang frame kế tiếp). `FrameResult` là dataclass
  thường, không frozen; quy ước này là "transfer ownership", không phải bất biến cứng.
  UI chuyển sang `QPixmap` bằng `QImage.copy()` ngay trong slot.
- **FPS** đo trong worker trên khoảng thời gian giữa các lần xử lý xong, gửi kèm
  `result_ready`.
- **Generation counter.** Mỗi lần Start/Stop camera hoặc đổi chế độ, `generation`
  tăng. Result mang generation cũ bị UI bỏ qua; controller truyền `generation` kèm
  mỗi result để UI lọc.

### 3.2 Component

| Thành phần | Trách nhiệm | Phụ thuộc |
|---|---|---|
| `settings.py` (mới) | Dataclass frozen chứa mặc định + giá trị cấu hình | không |
| `config_loader.py` (mới) | Tìm và parse `.properties` → `AppSettings` | `settings`, `pathlib` |
| `config.py` (sửa) | `AppConfig` facade: giữ toàn bộ getter cũ, uỷ quyền cho `AppSettings` | `settings`, `config_loader` |
| `ui/workers.py` (mới) | `CameraProbe`, `InferenceWorker(QThread)` | Qt Core, `FrameProcessor` |
| `ui/controller.py` (mới) | Composition root + orchestration, phát signal | services, model_paths, Qt Core |
| `ui/main_window.py` (sửa) | Widget, layout, nối signal, mở dialog | Qt Widgets, `AppController` |
| 12 file service (sửa) | Nhận `config` tường minh, bỏ singleton mặc định | `config` |

### 3.3 Hợp đồng interface

```python
@dataclass(frozen=True)
class AppSettings:
    camera: CameraSettings
    detection: DetectionSettings
    gender: GenderSettings
    recognition: RecognitionSettings
    update: UpdateSettings
    ui: UiSettings

def load_settings(path: Path | None = None) -> AppSettings: ...

class InferenceContext(NamedTuple):
    frame_no: int
    bright_mode: bool
    gender_on: bool
    recognition_on: bool
    generation: int

class InferenceWorker(QThread):
    result_ready = Signal(object, float, int)   # FrameResult, fps, generation
    error = Signal(str)
    def submit(self, frame: np.ndarray, ctx: InferenceContext) -> None: ...
    def stop(self) -> None: ...            # drain + join, <= 2000 ms
    @property
    def dropped(self) -> int: ...
    @property
    def processed(self) -> int: ...

class AppController(QObject):
    result_ready = Signal(object, float, int)   # FrameResult, fps, generation
    status_changed = Signal(str)
    camera_state = Signal(bool)
    cameras_found = Signal(list)
    error = Signal(str)

    def __init__(self, config: AppConfig) -> None: ...
    def refresh_cameras(self) -> None: ...
    def start_camera(self, index: int) -> bool: ...
    def stop_camera(self) -> None: ...
    def process_image(self, path: Path) -> bool: ...
    def snapshot(self, path: Path) -> bool: ...
    def export_csv(self, path: Path) -> bool: ...
    def close(self) -> None: ...           # dừng worker, camera, pipeline, embedder
    # chỉ đọc, dùng cho dialog và nút bấm:
    def people_repo(self) -> PersonRepository | None: ...
    def enrollment(self) -> EnrollmentService | None: ...
    def recognition(self) -> RecognitionService | None: ...
```

`MainWindow` được phép đọc `controller.result_ready` để cập nhật catalog/ảnh, và
mở dialog bằng `controller.enrollment()/people_repo()`. `MainWindow` **không** tự
tạo detector/service/pipeline nữa. Controller giữ `last_result` (FrameResult gần
nhất) để `snapshot()`/`export_csv()` dùng lại.

### 3.4 Ánh xạ cấu hình

- Mỗi getter của `AppConfig` hiện tại ánh xạ 1:1 sang một field của dataclass cùng
  default (default lấy từ `_DEFAULTS` trong `config.py`). Adapter giữ nguyên tên key
  `.properties`.
- Thứ tự tìm file của `load_settings()` giữ y như `_candidate_property_files()` hiện
  tại: `_MEIPASS/config` (frozen) → thư mục exe (frozen) → `cwd/config` → package
  parents → đường dẫn Java legacy.
- `AppConfig` giữ nguyên toàn bộ getter (khoảng 100 property, cùng chữ ký và default)
  để 14 call site và test hiện tại không phải sửa; getter đọc từ `self.settings`.
- `AppConfig.get_instance()` và `reset_for_tests()` vẫn tồn tại cho entry point,
  CLI và test legacy; **code mới không được gọi get_instance()**.
- Phase 4 bỏ dần tham số mặc định `cfg or AppConfig.get_instance()` ở 12 file
  service; constructor yêu cầu `config: AppConfig` tường minh.

## 4. Xử lý lỗi

| Tình huống | Hành vi |
|---|---|
| Exception trong 1 frame | Worker log lần đầu (không flood), emit `error`, tiếp tục frame kế |
| Thiếu model | Giữ nguyên: app mở, detector `None`, checkbox gender/recognition tự tắt |
| Worker chết bất ngờ | Controller nghe `finished` → status `"Inference stopped"`, cho Start lại |
| Result đến sau khi Stop | Bỏ qua theo `generation` |
| Đóng app khi worker đang chạy | `stop_camera()` → `worker.stop()` (join ≤2 s) → đóng camera; không còn cảnh báo QThread destroyed |
| Ảnh tĩnh lỗi đọc | `process_image` trả `False`, status báo lỗi |

## 5. Kiểm thử

**Test mới**

1. `tests/test_settings.py`
   - Default của từng section khớp `_DEFAULTS` trong `config.py` hiện tại.
   - `load_settings()` trên file tạm ghi đè đúng key, giữ default cho key thiếu.
   - Golden test: với `config/application.properties` thật, một mẫu ≥ 20 getter của
     `AppConfig` trả đúng giá trị như trước refactor.
2. `tests/test_inference_worker.py`
   - Submit 5 frame khi worker đang block (fake processor sleep) → chỉ frame cuối
     được xử lý, `dropped == 4`.
   - `stop()` trả về trong thời hạn, không deadlock.
   - Exception trong processor → emit `error`, frame sau vẫn chạy.
3. `tests/test_controller.py` (offscreen, fake processor, không cần model)
   - `start_camera` → có `camera_state(True)`, result được route.
   - `stop_camera` → `camera_state(False)`, result cũ bị bỏ.
   - `snapshot`/`export_csv` dùng kết quả cuối; catalog rỗng báo lỗi như hiện tại.
   - Khi đang xử lý frame nặng, một `QTimer` của UI vẫn phát (chứng minh UI không block).

**Test cũ:** 62 test phải pass **không sửa file test** (trừ khi spec này cho phép).

**CI:** `.github/workflows/ci.yml` chạy `windows-latest`, Python 3.13:
`pip install -r requirements.lock`, `pip install -e . --no-deps`,
`ruff check src tests`, `pytest -q`, `mypy` **chỉ** trên `settings.py`,
`config_loader.py`, `ui/controller.py`, `ui/workers.py`.
`scripts/check.ps1` chạy đúng bộ lệnh đó ở local.

## 6. Phasing

Mỗi phase app chạy được và test xanh; phase sau không sửa interface của phase trước.

1. **Settings + loader + facade.** Thêm `settings.py`, `config_loader.py`; `AppConfig`
   uỷ quyền. Không đổi hành vi. Test parse + golden.
2. **AppController.** Rút orchestration khỏi `MainWindow` (vẫn xử lý trên UI thread).
   UI hoạt động y như cũ. Test controller với fake processor.
3. **InferenceWorker.** UI chỉ còn submit + render; xoá xử lý nặng khỏi `on_frame`.
   Thêm latest-frame/generation. Test worker + test UI-không-block.
4. **Bỏ singleton mặc định** ở 12 service, tiêm tường minh; chạy full test.
5. **CI + check.ps1 + requirements.lock + cập nhật README/MEMORY.**

## 7. Rủi ro

| Rủi ro | Giảm thiểu |
|---|---|
| Race giữa capture/inference/UI | Single-consumer + generation counter + test drop-order |
| QPixmap dùng array đã bị sửa | Copy sang `QImage.copy()` ngay trong slot (đã làm) |
| Snapshot/CSV đọc kết quả đang cập nhật | UI/controller chỉ giữ tham chiếu `FrameResult` của lần emit cuối, không đọc lại array đang được worker xử lý |
| Refactor 12 chữ ký gây sót | Làm cuối, máy móc, full test bắt lỗi |
| Qt test cần display | `QT_QPA_PLATFORM=offscreen` trong test |
| CI đỏ vì nợ mypy cũ | mypy chỉ chạy trên 4 module mới |

## 8. Ngoài phạm vi

- Thay model AI (detector/embedding), đổi ngưỡng/accuracy.
- Thiết kế lại UI, thêm feature mới.
- Đổi định dạng config sang TOML/YAML, đổi CLI flag, đổi schema SQLite.
- Viết lại packaging/PyInstaller, tự động update.

## 9. Tiêu chí hoàn thành

1. `pytest -q` xanh: 62 test cũ + test mới, không sửa test cũ.
2. `ruff check src tests` không tăng số lỗi so với baseline.
3. Chạy app thật: camera mở, FPS/status cập nhật, video không đơ; `Open Image`,
   `Snapshot`, `Export CSV`, `Enroll Person`, `People` hoạt động như trước.
4. Test chứng minh UI không block khi processor chậm.
5. CI xanh trên GitHub Actions; `scripts/check.ps1` chạy được local.
6. `MainWindow` không còn tạo detector/service/pipeline; không còn
   `cfg or AppConfig.get_instance()` trong 12 service.
