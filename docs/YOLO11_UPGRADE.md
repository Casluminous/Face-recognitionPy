# YOLO11-face upgrade and rollback

## Current default

- Detector: `yolov11n-face.onnx`
- Preference: `yolo.preferred=true` (YOLO11 runs before SSD/Haar on fresh detections)
- Source: https://github.com/akanametov/yolo-face/releases/tag/1.0.0
- Metadata: YOLO11n, one class `face`, trained on WIDER FACE
- Input/output: `[1, 3, 640, 640]` -> `[1, 5, 8400]` (box + confidence)
- The old `yolov8n-face.onnx` is kept in `data/models/face/`.

## Rollback without code changes

Run:

```powershell
powershell -ExecutionPolicy Bypass -File C:\Users\steal\Face-Recognition-Python\tools\rollback_yolo11.ps1
```

Or edit `config/application.properties` manually:

```properties
yolo.model.file=yolov8n-face.onnx
yolo.preferred=false
```

Then restart the app. `ModelPaths` will use YOLOv8 and the engine label/CSV will show `YOLOv8`.
If `yolov11n-face.onnx` is missing, `ModelPaths` automatically falls back to `yolov8n-face.onnx`.

## Rollback code

The pre-upgrade baseline is git commit `77a7cac` (tag `yolo8-baseline`) on branch
`feat/face-recognition-one-shot`.

Use the script with `-RestoreCode`:

```powershell
powershell -ExecutionPolicy Bypass -File C:\Users\steal\Face-Recognition-Python\tools\rollback_yolo11.ps1 -RestoreCode
```

Or restore manually:

```powershell
git -C C:\Users\steal\Face-Recognition-Python status
git -C C:\Users\steal\Face-Recognition-Python diff
git -C C:\Users\steal\Face-Recognition-Python restore --source=77a7cac -- README.md config/application.properties docs/superpowers/specs/2026-11-16-face-recognition-enrollment-design.md face-recognition.spec face-recognition-debug.spec src/face_recognition/config.py src/face_recognition/detectors/yolo.py src/face_recognition/model_paths.py src/face_recognition/services/pipeline.py src/face_recognition/ui/main_window.py tests/test_core.py
```

Do not remove `data/models/face/yolov8n-face.onnx` while testing the fallback.

## Verify after switching

```powershell
cd C:\Users\steal\Face-Recognition-Python
$env:PYTHONPATH="src"
pytest -q
```

Expected engine label:

- `yolov11n-face.onnx` -> `YOLO11`
- `yolov8n-face.onnx` -> `YOLOv8`
