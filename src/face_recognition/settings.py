"""Typed, immutable application settings built from a properties mapping.

Each field mirrors one ``AppConfig`` getter (defaults match ``_DEFAULTS`` in
``config.py``), so the facade can delegate to ``AppSettings`` without changing
any key, type or default.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

# Verbatim copy of the baseline defaults; keys and values stay strings.
DEFAULTS: dict[str, str] = {
    "camera.frame.interval.ms": "33",
    "camera.buffer.size": "1",
    "camera.default.width": "640",
    "camera.default.height": "480",
    "camera.shutdown.timeout.ms": "2000",
    "detection.interval.frames": "5",
    "detection.gender.prediction.interval": "30",
    "detection.gender.warmup.interval": "4",
    "detection.gender.min.votes": "3",
    "detection.gender.min.track.confirm": "2",
    "detection.gender.min.confidence": "0.70",
    "detection.gender.vote.window": "5",
    "detection.gender.min.face.px": "56",
    "detection.gender.min.sharpness": "3.0",
    "detection.gender.min.brightness": "40.0",
    "detection.gender.max.brightness": "225.0",
    "detection.exposure.retune.interval": "120",
    "detection.box.change.threshold": "0.15",
    "detection.min.face.size.ratio": "0.07",
    "detection.small.face.ratio": "0.045",
    "yolo.confidence.threshold": "0.65",
    "yolo.nms.threshold": "0.45",
    "yolo.model.file": "yolov11n-face.onnx",
    "yolo.preferred": "true",
    "yolo.failures.before.cooldown": "3",
    "yolo.cooldown.frames": "24",
    "ssd.confidence.threshold": "0.60",
    "camera.exposure.target.brightness": "165.0",
    "camera.exposure.min.brightness": "70.0",
    "camera.exposure.meaningful.drop": "10.0",
    "camera.exposure.settle.ms": "120",
    "camera.exposure.manual.modes": "1.0,0.25,0.0",
    "camera.exposure.automatic.modes": "3.0,0.75",
    "tracker.iou.threshold": "0.45",
    "tracker.match.threshold": "0.58",
    "tracker.search.expansion": "0.45",
    "tracker.rect.smoothing": "0.60",
    "tracker.max.missed.frames": "6",
    "tracker.tracked.only.grace.frames": "12",
    "tracker.containment.threshold": "0.80",
    "tracker.center.match.ratio": "0.90",
    "tracker.center.merge.ratio": "0.60",
    "tracker.merge.iou": "0.55",
    "tracker.merge.containment": "0.85",
    "recognition.enabled": "true",
    "recognition.detector": "yolo",
    "recognition.embedding.model": "face_recognition_sface_2021dec.onnx",
    "recognition.match.threshold": "0.36",
    "recognition.match.margin": "0.05",
    "recognition.min.votes": "3",
    "recognition.vote.window": "4",
    "recognition.update.interval.frames": "15",
    "recognition.min.face.px": "80",
    "recognition.min.sharpness": "3.0",
    "recognition.min.brightness": "40.0",
    "recognition.max.brightness": "225.0",
    "recognition.enrollment.min.images": "1",
    "recognition.enrollment.max.images": "5",
    "recognition.db.path": "data/recognition/people.sqlite3",
    "recognition.people.dir": "data/recognition/people",
    "image.display.max.width": "640",
    "update.check.timeout.seconds": "5",
    "update.download.timeout.seconds": "600",
    "update.github.api.url": "https://api.github.com/repos/OniAntou/Face-Recognition/releases/latest",
    "update.require.authenticode": "false",
    "update.trusted.signer.subject": "",
    "update.trusted.signer.thumbprint": "",
    "performance.ai.thread.priority": "-1",
    "fps.smoothing.factor": "0.80",
    "vision.brightness.threshold": "190.0",
    "vision.highlight.ratio.threshold": "0.16",
    "vision.aggressive.gamma": "1.35",
    "vision.mild.gamma": "1.10",
    "haar.min.face.size": "40",
    "haar.default.confidence": "0.75",
    "haar.scale.factor": "1.1",
    "haar.min.neighbors": "7",
    "detection.min.aspect.ratio": "0.5",
    "detection.max.aspect.ratio": "1.6",
    "detection.nms.iou": "0.45",
    "detection.nms.containment": "0.85",
    "detection.face.mean": "104.0,177.0,123.0",
    "detection.gender.input.mean": "0.0",
    "detection.gender.input.std": "1.0",
    "detection.face.input.size": "300",
    "detection.gender.input.size": "96",
    "detection.color.box": "0,255,0",
    "detection.color.label": "0,255,255",
}

_TRUE_VALUES = ("true", "1", "yes", "y")


def _raw(props: Mapping[str, str], key: str) -> str:
    """Read a property, falling back to the baseline default when it is missing."""
    value = props.get(key)
    return DEFAULTS[key] if value is None else value


def _int(props: Mapping[str, str], key: str) -> int:
    try:
        return int(float(_raw(props, key)))
    except (TypeError, ValueError):
        return int(float(DEFAULTS[key]))


def _float(props: Mapping[str, str], key: str) -> float:
    try:
        return float(_raw(props, key))
    except (TypeError, ValueError):
        return float(DEFAULTS[key])


def _bool(props: Mapping[str, str], key: str) -> bool:
    return _raw(props, key).strip().lower() in _TRUE_VALUES


def _str(props: Mapping[str, str], key: str) -> str:
    return _raw(props, key)


def _floats(props: Mapping[str, str], key: str) -> tuple[float, ...]:
    raw = _raw(props, key)
    try:
        return tuple(float(part) for part in raw.split(",") if part.strip())
    except (TypeError, ValueError):
        return tuple(float(part) for part in DEFAULTS[key].split(",") if part.strip())


@dataclass(frozen=True)
class CameraSettings:
    frame_interval_ms: int
    default_width: int
    default_height: int
    exposure_target: float
    exposure_min: float
    exposure_drop: float
    exposure_settle_ms: int
    exposure_retune_interval: int
    exposure_manual_modes: tuple[float, ...]
    exposure_automatic_modes: tuple[float, ...]


@dataclass(frozen=True)
class DetectionSettings:
    interval_frames: int
    min_face_size_ratio: float
    small_face_ratio: float
    yolo_confidence: float
    yolo_nms: float
    yolo_model_file: str
    yolo_preferred: bool
    yolo_failures_before_cooldown: int
    yolo_cooldown_frames: int
    ssd_confidence: float
    tracker_iou: float
    tracker_match: float
    tracker_expansion: float
    tracker_smoothing: float
    tracker_max_missed: int
    tracker_tracked_only_grace: int
    tracker_containment: float
    tracker_center_match: float
    tracker_center_merge: float
    tracker_merge_iou: float
    tracker_merge_containment: float
    fps_smoothing: float
    vision_brightness_threshold: float
    vision_highlight_ratio: float
    vision_aggressive_gamma: float
    vision_mild_gamma: float
    haar_min_face_size: int
    haar_default_confidence: float
    haar_scale_factor: float
    haar_min_neighbors: int
    min_aspect_ratio: float
    max_aspect_ratio: float
    nms_iou: float
    nms_containment: float
    face_input_size: int
    face_mean: tuple[float, ...]


@dataclass(frozen=True)
class GenderSettings:
    prediction_interval: int
    warmup_interval: int
    min_votes: int
    min_track_confirm: int
    min_confidence: float
    vote_window: int
    min_face_px: int
    min_sharpness: float
    min_brightness: float
    max_brightness: float
    input_size: int
    input_mean: float
    input_std: float


@dataclass(frozen=True)
class RecognitionSettings:
    enabled: bool
    detector: str
    embedding_model: str
    match_threshold: float
    match_margin: float
    min_votes: int
    vote_window: int
    update_interval: int
    min_face_px: int
    min_sharpness: float
    min_brightness: float
    max_brightness: float
    enrollment_min_images: int
    enrollment_max_images: int
    db_path: str
    people_dir: str


@dataclass(frozen=True)
class UpdateSettings:
    check_timeout: int
    download_timeout: int
    api_url: str
    require_authenticode: bool


@dataclass(frozen=True)
class UiSettings:
    display_max_width: int


@dataclass(frozen=True)
class AppSettings:
    camera: CameraSettings
    detection: DetectionSettings
    gender: GenderSettings
    recognition: RecognitionSettings
    update: UpdateSettings
    ui: UiSettings


def build_settings(props: Mapping[str, str]) -> AppSettings:
    """Build immutable typed settings from property strings, defaulting misses."""
    camera = CameraSettings(
        frame_interval_ms=_int(props, "camera.frame.interval.ms"),
        default_width=_int(props, "camera.default.width"),
        default_height=_int(props, "camera.default.height"),
        exposure_target=_float(props, "camera.exposure.target.brightness"),
        exposure_min=_float(props, "camera.exposure.min.brightness"),
        exposure_drop=_float(props, "camera.exposure.meaningful.drop"),
        exposure_settle_ms=_int(props, "camera.exposure.settle.ms"),
        exposure_retune_interval=_int(props, "detection.exposure.retune.interval"),
        exposure_manual_modes=_floats(props, "camera.exposure.manual.modes"),
        exposure_automatic_modes=_floats(props, "camera.exposure.automatic.modes"),
    )
    detection = DetectionSettings(
        interval_frames=_int(props, "detection.interval.frames"),
        min_face_size_ratio=_float(props, "detection.min.face.size.ratio"),
        small_face_ratio=_float(props, "detection.small.face.ratio"),
        yolo_confidence=_float(props, "yolo.confidence.threshold"),
        yolo_nms=_float(props, "yolo.nms.threshold"),
        yolo_model_file=_str(props, "yolo.model.file"),
        yolo_preferred=_bool(props, "yolo.preferred"),
        yolo_failures_before_cooldown=_int(props, "yolo.failures.before.cooldown"),
        yolo_cooldown_frames=_int(props, "yolo.cooldown.frames"),
        ssd_confidence=_float(props, "ssd.confidence.threshold"),
        tracker_iou=_float(props, "tracker.iou.threshold"),
        tracker_match=_float(props, "tracker.match.threshold"),
        tracker_expansion=_float(props, "tracker.search.expansion"),
        tracker_smoothing=_float(props, "tracker.rect.smoothing"),
        tracker_max_missed=_int(props, "tracker.max.missed.frames"),
        tracker_tracked_only_grace=_int(props, "tracker.tracked.only.grace.frames"),
        tracker_containment=_float(props, "tracker.containment.threshold"),
        tracker_center_match=_float(props, "tracker.center.match.ratio"),
        tracker_center_merge=_float(props, "tracker.center.merge.ratio"),
        tracker_merge_iou=_float(props, "tracker.merge.iou"),
        tracker_merge_containment=_float(props, "tracker.merge.containment"),
        fps_smoothing=_float(props, "fps.smoothing.factor"),
        vision_brightness_threshold=_float(props, "vision.brightness.threshold"),
        vision_highlight_ratio=_float(props, "vision.highlight.ratio.threshold"),
        vision_aggressive_gamma=_float(props, "vision.aggressive.gamma"),
        vision_mild_gamma=_float(props, "vision.mild.gamma"),
        haar_min_face_size=_int(props, "haar.min.face.size"),
        haar_default_confidence=_float(props, "haar.default.confidence"),
        haar_scale_factor=_float(props, "haar.scale.factor"),
        haar_min_neighbors=_int(props, "haar.min.neighbors"),
        min_aspect_ratio=_float(props, "detection.min.aspect.ratio"),
        max_aspect_ratio=_float(props, "detection.max.aspect.ratio"),
        nms_iou=_float(props, "detection.nms.iou"),
        nms_containment=_float(props, "detection.nms.containment"),
        face_input_size=_int(props, "detection.face.input.size"),
        face_mean=_floats(props, "detection.face.mean"),
    )
    gender = GenderSettings(
        prediction_interval=_int(props, "detection.gender.prediction.interval"),
        warmup_interval=_int(props, "detection.gender.warmup.interval"),
        min_votes=_int(props, "detection.gender.min.votes"),
        min_track_confirm=_int(props, "detection.gender.min.track.confirm"),
        min_confidence=_float(props, "detection.gender.min.confidence"),
        vote_window=_int(props, "detection.gender.vote.window"),
        min_face_px=_int(props, "detection.gender.min.face.px"),
        min_sharpness=_float(props, "detection.gender.min.sharpness"),
        min_brightness=_float(props, "detection.gender.min.brightness"),
        max_brightness=_float(props, "detection.gender.max.brightness"),
        input_size=_int(props, "detection.gender.input.size"),
        input_mean=_float(props, "detection.gender.input.mean"),
        input_std=_float(props, "detection.gender.input.std"),
    )
    recognition = RecognitionSettings(
        enabled=_bool(props, "recognition.enabled"),
        detector=_str(props, "recognition.detector"),
        embedding_model=_str(props, "recognition.embedding.model"),
        match_threshold=_float(props, "recognition.match.threshold"),
        match_margin=_float(props, "recognition.match.margin"),
        min_votes=_int(props, "recognition.min.votes"),
        vote_window=_int(props, "recognition.vote.window"),
        update_interval=_int(props, "recognition.update.interval.frames"),
        min_face_px=_int(props, "recognition.min.face.px"),
        min_sharpness=_float(props, "recognition.min.sharpness"),
        min_brightness=_float(props, "recognition.min.brightness"),
        max_brightness=_float(props, "recognition.max.brightness"),
        enrollment_min_images=_int(props, "recognition.enrollment.min.images"),
        enrollment_max_images=_int(props, "recognition.enrollment.max.images"),
        db_path=_str(props, "recognition.db.path"),
        people_dir=_str(props, "recognition.people.dir"),
    )
    update = UpdateSettings(
        check_timeout=_int(props, "update.check.timeout.seconds"),
        download_timeout=_int(props, "update.download.timeout.seconds"),
        api_url=_str(props, "update.github.api.url"),
        require_authenticode=_bool(props, "update.require.authenticode"),
    )
    ui = UiSettings(
        display_max_width=_int(props, "image.display.max.width"),
    )
    return AppSettings(
        camera=camera,
        detection=detection,
        gender=gender,
        recognition=recognition,
        update=update,
        ui=ui,
    )
