# Face Recognition — Python port

Port 100% từ `Face-Recognition` Java (JavaFX + OpenCV + ONNX Runtime) sang Python.

Bản Java gốc: **1.2.4** — SSD ResNet-10 + Haar fallback.
Bản Python: **YOLO11-face** + SSD ResNet-10 + Haar fallback, gender classification
(InsightFace `genderage.onnx`), tracking, adaptive exposure, updater SHA-256/Authenticode.

## Cấu trúc

```text
src/face_recognition/
  config.py            # AppConfig (application.properties)
  model_paths.py       # ModelPaths
  path_validator.py
  models.py            # FaceDetection / TrackedFace / DetectionResult
  detectors/           # yolo.py, ssd_haar.py, base.py
  services/            # pipeline.py, tracker.py, face_service.py, gender.py,
                       # camera.py, prefs.py, update_security.py,
                       # embedding.py, enrollment.py, person_repository.py, recognition.py
  processing/          # frames.py (FrameProcessor), vision_fps.py
  ui/main_window.py    # PySide6 (thay JavaFX)
  ui/enroll_dialog.py  # đăng ký người mới
  ui/people_dialog.py  # quản lý người đã đăng ký
  cli.py               # thay FaceRecognitionCli
config/application.properties  # copy từ bản Java
```

Models dùng chung với bản Java (`C:\Users\steal\Face-Recognition\data` tự nhận qua `ModelPaths.resolve()`) —
trừ `genderage.onnx` và SFace, hai model chỉ bản Python dùng.

## Kiến trúc

Frame đi qua ba tầng; capture và inference chạy trên thread riêng nên UI không bị chặn
trong lúc xử lý frame. UI thread vẫn blocking ở hai thao tác có chủ đích:
`AppController.process_image` xử lý ảnh tĩnh đồng bộ ngay trên UI thread, và
`AppController.close()` có thể chờ tối đa vài giây cho camera/inference worker cùng
probe thread kết thúc (mọi lần chờ đều có giới hạn thời gian):

1. **Capture thread** — `CameraWorker` (`src/face_recognition/ui/workers.py`) đọc frame từ
   `CameraManager` trên thread riêng; `CameraProbe` dò danh sách camera cũng off-thread.
   Mỗi frame chỉ được gửi tiếp khi UI đã xử lý xong frame trước (busy flag), nên hàng đợi
   event của Qt không phình ra và nhãn không trễ vài giây so với camera.
2. **InferenceWorker** — cùng file `ui/workers.py`, nhận frame qua `submit()` kèm
   `InferenceContext` (bright mode, gender, recognition, generation), chỉ giữ frame mới
   nhất (latest-frame-wins) rồi chạy `FrameProcessor` ngoài UI thread; kết quả phát lại qua
   signal `result_ready(result, fps, generation)`.
3. **UI thread** — `MainWindow` (`src/face_recognition/ui/main_window.py`) chỉ là widget +
   signal shell: nối signal, vẽ frame đã xử lý, cập nhật bảng catalog và status bar.
   Generation guard bỏ qua kết quả của phiên camera cũ, nên stop → start không bao giờ vẽ
   frame cũ.

`AppController` (`src/face_recognition/ui/controller.py`) đứng giữa capture/inference và UI:
nó sở hữu detector, pipeline, camera manager cùng hai worker thread, chỉ import `QtCore`
nên chạy headless được trong test. Cấu hình vào qua `AppConfig` (`src/face_recognition/config.py`)
một cách tường minh; `src/face_recognition/config_loader.py` đọc `application.properties`
rồi `src/face_recognition/settings.py` chuẩn hoá thành `AppSettings` bất biến — không
module nào tự đọc file cấu hình.

Kiểm tra chất lượng cục bộ (ruff baseline, ruff + mypy cho 4 module mới, full pytest):

```powershell
powershell -ExecutionPolicy Bypass -File scripts/check.ps1
```

Script tự suy ra repo root từ `$PSScriptRoot` nên chạy được từ bất kỳ thư mục nào; nó ưu
tiên `.\.venv\Scripts\python.exe` (và ruff trong venv) nhưng fallback về `python`/`ruff` trên
PATH khi không có venv; thoát 0 khi ruff ≤ 35 finding, 4 module mới sạch lint + mypy và toàn
bộ test xanh, in ra `check.ps1 OK (ruff=<n>)`. CI (`.github/workflows/ci.yml`) chạy đúng một
bước `powershell -ExecutionPolicy Bypass -File scripts/check.ps1` trên `windows-latest`,
Python 3.13, với `QT_QPA_PLATFORM=offscreen`.

## YOLO11-face

Model phát hiện khuôn mặt là `yolov11n-face.onnx` (YOLO11n, một lớp `face`, train trên WIDER FACE):

```text
https://github.com/akanametov/yolo-face/releases/tag/1.0.0
```

Weights thuộc AGPL-3.0; WIDER FACE là dataset nghiên cứu phi thương mại.

Cấu hình trong `config/application.properties`:

```properties
yolo.model.file=yolov11n-face.onnx
yolo.preferred=true
```

Project chỉ dùng YOLO11-face; SSD ResNet-10 và Haar Cascade là các bước dự phòng.

## Giới tính (InsightFace genderage)

Model gender là `genderage.onnx` (InsightFace, đầu vào 96×96, đầu ra
`[female_logit, male_logit, age/100]`). Model Caffe `gender_net.caffemodel` cũ đã bị
bỏ: nó gán "Male 100%" cho một ảnh chân dung nữ rõ ràng.

Lấy file từ gói `buffalo_l` (chỉ cần `genderage.onnx`, ~1.3 MB):

```text
https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip
```

Đặt tại `data/models/gender/genderage.onnx`. Crop đầu vào theo đúng hình học
InsightFace: vuông tâm box, cạnh = `max(w, h) × 1.5`. Graph đã chứa sẵn lớp chuẩn hoá
nên blob được đưa vào thô:

```properties
detection.gender.input.size=96
detection.gender.input.mean=0.0
detection.gender.input.std=1.0
```

Nếu thay bằng model export không kèm Sub/Mul trong graph thì đổi thành `127.5` / `128.0`.

## Chạy

```bash
pip install -e ".[dev]"
python -m face_recognition            # app desktop PySide6
face-recognition-cli input.jpg output.jpg
pytest -q
```

Theo lựa chọn của anh: full port logic, UI PySide6, chạy bằng pip (không đóng exe installer).
`UpdateService`/`SecurityService` vẫn giữ verify SHA-256 + Authenticode fail-closed.

## Nhận diện khuôn mặt 1:N (YOLO + SFace)

Tính năng enroll không train lại YOLO. YOLO phát hiện khuôn mặt, SFace tạo embedding để so khớp.

1. Tải model SFace 2021dec từ OpenCV Zoo:

```text
https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx
```

Đặt tại:

```text
data/models/recognition/face_recognition_sface_2021dec.onnx
```

2. Mở app, bấm `Enroll Person`, chọn 1-5 ảnh, nhập Tên/Mã/Ghi chú và lưu. Với 1 ảnh, app tự tạo embedding tăng cường (flip/gamma/rotate nhẹ); nên thêm ảnh sau để ổn định hơn.
3. Bật `Face recognition` để nhận diện trên ảnh tĩnh và webcam.
4. Dữ liệu lưu cục bộ:

```text
data/recognition/people.sqlite3
data/recognition/people/<person_id>/*.jpg
```

Nếu model thiếu, app vẫn chạy detect/gender bình thường và nút recognition bị tắt.
