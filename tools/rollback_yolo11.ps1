[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [switch]$RestoreCode
)

$root = Split-Path -Parent $PSScriptRoot
$configPath = Join-Path $root "config\application.properties"

if (-not (Test-Path $configPath)) {
    throw "Config not found: $configPath"
}

if ($PSCmdlet.ShouldProcess($configPath, "switch yolo.model.file to yolov8n-face.onnx")) {
    $text = [System.IO.File]::ReadAllText($configPath)
    $updated = [regex]::Replace(
        $text,
        '(?m)^yolo\.model\.file=.*$',
        'yolo.model.file=yolov8n-face.onnx'
    )
    $updated = [regex]::Replace(
        $updated,
        '(?m)^yolo\.preferred=.*$',
        'yolo.preferred=false'
    )
    if ($updated -eq $text) {
        throw "yolo.model.file was not found in $configPath"
    }
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($configPath, $updated, $utf8NoBom)
    Write-Host "Runtime switched to YOLOv8: yolo.model.file=yolov8n-face.onnx"
}

if ($RestoreCode) {
    $files = @(
        "README.md",
        "config/application.properties",
        "docs/superpowers/specs/2026-11-16-face-recognition-enrollment-design.md",
        "face-recognition-debug.spec",
        "face-recognition.spec",
        "src/face_recognition/config.py",
        "src/face_recognition/detectors/yolo.py",
        "src/face_recognition/model_paths.py",
        "src/face_recognition/services/pipeline.py",
        "src/face_recognition/ui/main_window.py",
        "tests/test_core.py"
    )
    if ($PSCmdlet.ShouldProcess($root, "restore YOLO11 changes from commit 77a7cac")) {
        git -C $root restore --source=77a7cac -- $files
        Write-Host "Source restored from 77a7cac. New model files were kept in data/models/face."
    }
}
