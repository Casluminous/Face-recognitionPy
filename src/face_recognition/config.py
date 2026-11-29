"""AppConfig — port of Java AppConfig + application.properties.

The class stays the public facade (singleton, generic accessors, typed
getters), but every typed getter now delegates to an immutable
:class:`~face_recognition.settings.AppSettings` built once per instance.
File discovery and parsing live in :mod:`face_recognition.config_loader`.
"""
from __future__ import annotations

import threading

from .config_loader import candidate_property_files, parse_properties
from .settings import DEFAULTS, AppSettings, build_settings


class AppConfig:
    _instance: AppConfig | None = None
    _lock = threading.Lock()

    def __init__(self, props: dict[str, str] | None = None):
        self._props: dict[str, str] = dict(DEFAULTS)
        if props:
            self._props.update(props)
        else:
            for f in candidate_property_files():
                if f.is_file():
                    self._props.update(parse_properties(f))
                    break
        self.settings: AppSettings = build_settings(self._props)

    @classmethod
    def get_instance(cls) -> AppConfig:
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    @classmethod
    def reset_for_tests(cls, props: dict[str, str] | None = None) -> AppConfig:
        with cls._lock:
            cls._instance = cls(props or {})
        return cls._instance

    def get_string(self, key: str, default: str = "") -> str:
        return self._props.get(key, default)

    def get_int(self, key: str, default: int = 0) -> int:
        try:
            return int(float(self._props.get(key, str(default))))
        except (ValueError, TypeError):
            return default

    def get_float(self, key: str, default: float = 0.0) -> float:
        try:
            return float(self._props.get(key, str(default)))
        except (ValueError, TypeError):
            return default

    def get_bool(self, key: str, default: bool = False) -> bool:
        v = self._props.get(key)
        if v is None:
            return default
        return v.strip().lower() in ("true", "1", "yes", "y")

    def parse_double_array(self, key: str, default: list[float] | None = None) -> list[float]:
        raw = self._props.get(key)
        if raw is None or not raw.strip():
            return list(default or [])
        try:
            return [float(x) for x in raw.split(",") if x.strip()]
        except ValueError:
            return list(default or [])

    # ---- typed shortcuts mirroring Java getters ----
    @property
    def camera_frame_interval_ms(self) -> int: return self.settings.camera.frame_interval_ms
    @property
    def camera_default_width(self) -> int: return self.settings.camera.default_width
    @property
    def camera_default_height(self) -> int: return self.settings.camera.default_height
    @property
    def detection_interval_frames(self) -> int: return self.settings.detection.interval_frames
    @property
    def gender_prediction_interval(self) -> int: return self.settings.gender.prediction_interval
    @property
    def gender_warmup_interval(self) -> int: return self.settings.gender.warmup_interval
    @property
    def gender_min_votes(self) -> int: return self.settings.gender.min_votes
    @property
    def gender_min_track_confirm(self) -> int: return self.settings.gender.min_track_confirm
    @property
    def gender_min_confidence(self) -> float: return self.settings.gender.min_confidence
    @property
    def gender_vote_window(self) -> int: return self.settings.gender.vote_window
    @property
    def gender_min_face_px(self) -> int: return self.settings.gender.min_face_px
    @property
    def gender_min_sharpness(self) -> float: return self.settings.gender.min_sharpness
    @property
    def gender_min_brightness(self) -> float: return self.settings.gender.min_brightness
    @property
    def gender_max_brightness(self) -> float: return self.settings.gender.max_brightness
    @property
    def exposure_retune_interval(self) -> int: return self.settings.camera.exposure_retune_interval
    @property
    def min_face_size_ratio(self) -> float: return self.settings.detection.min_face_size_ratio
    @property
    def small_face_ratio(self) -> float: return self.settings.detection.small_face_ratio
    @property
    def yolo_confidence(self) -> float: return self.settings.detection.yolo_confidence
    @property
    def yolo_nms(self) -> float: return self.settings.detection.yolo_nms
    @property
    def yolo_model_file(self) -> str: return self.settings.detection.yolo_model_file
    @property
    def yolo_preferred(self) -> bool: return self.settings.detection.yolo_preferred
    @property
    def yolo_failures_before_cooldown(self) -> int: return self.settings.detection.yolo_failures_before_cooldown
    @property
    def yolo_cooldown_frames(self) -> int: return self.settings.detection.yolo_cooldown_frames
    @property
    def ssd_confidence(self) -> float: return self.settings.detection.ssd_confidence
    @property
    def exposure_target(self) -> float: return self.settings.camera.exposure_target
    @property
    def exposure_min(self) -> float: return self.settings.camera.exposure_min
    @property
    def exposure_drop(self) -> float: return self.settings.camera.exposure_drop
    @property
    def exposure_settle_ms(self) -> int: return self.settings.camera.exposure_settle_ms
    @property
    def tracker_iou(self) -> float: return self.settings.detection.tracker_iou
    @property
    def tracker_match(self) -> float: return self.settings.detection.tracker_match
    @property
    def tracker_expansion(self) -> float: return self.settings.detection.tracker_expansion
    @property
    def tracker_smoothing(self) -> float: return self.settings.detection.tracker_smoothing
    @property
    def tracker_max_missed(self) -> int: return self.settings.detection.tracker_max_missed
    @property
    def tracker_tracked_only_grace(self) -> int:
        return self.settings.detection.tracker_tracked_only_grace
    @property
    def tracker_containment(self) -> float:
        return self.settings.detection.tracker_containment
    @property
    def tracker_center_match(self) -> float:
        return self.settings.detection.tracker_center_match
    @property
    def tracker_center_merge(self) -> float:
        return self.settings.detection.tracker_center_merge
    @property
    def tracker_merge_iou(self) -> float:
        return self.settings.detection.tracker_merge_iou
    @property
    def tracker_merge_containment(self) -> float:
        return self.settings.detection.tracker_merge_containment
    @property
    def recognition_enabled(self) -> bool:
        return self.settings.recognition.enabled
    @property
    def recognition_detector(self) -> str:
        return self.settings.recognition.detector
    @property
    def recognition_embedding_model(self) -> str:
        return self.settings.recognition.embedding_model
    @property
    def recognition_match_threshold(self) -> float:
        return self.settings.recognition.match_threshold
    @property
    def recognition_match_margin(self) -> float:
        return self.settings.recognition.match_margin
    @property
    def recognition_min_votes(self) -> int:
        return self.settings.recognition.min_votes
    @property
    def recognition_vote_window(self) -> int:
        return self.settings.recognition.vote_window
    @property
    def recognition_update_interval(self) -> int:
        return self.settings.recognition.update_interval
    @property
    def recognition_min_face_px(self) -> int:
        return self.settings.recognition.min_face_px
    @property
    def recognition_min_sharpness(self) -> float:
        return self.settings.recognition.min_sharpness
    @property
    def recognition_min_brightness(self) -> float:
        return self.settings.recognition.min_brightness
    @property
    def recognition_max_brightness(self) -> float:
        return self.settings.recognition.max_brightness
    @property
    def recognition_enrollment_min_images(self) -> int:
        return self.settings.recognition.enrollment_min_images
    @property
    def recognition_enrollment_max_images(self) -> int:
        return self.settings.recognition.enrollment_max_images
    @property
    def recognition_db_path(self) -> str:
        return self.settings.recognition.db_path
    @property
    def recognition_people_dir(self) -> str:
        return self.settings.recognition.people_dir
    @property
    def display_max_width(self) -> int: return self.settings.ui.display_max_width
    @property
    def update_check_timeout(self) -> int: return self.settings.update.check_timeout
    @property
    def update_download_timeout(self) -> int: return self.settings.update.download_timeout
    @property
    def update_api_url(self) -> str: return self.settings.update.api_url
    @property
    def require_authenticode(self) -> bool: return self.settings.update.require_authenticode
    @property
    def fps_smoothing(self) -> float: return self.settings.detection.fps_smoothing
    @property
    def vision_brightness_threshold(self) -> float: return self.settings.detection.vision_brightness_threshold
    @property
    def vision_highlight_ratio(self) -> float: return self.settings.detection.vision_highlight_ratio
    @property
    def vision_aggressive_gamma(self) -> float: return self.settings.detection.vision_aggressive_gamma
    @property
    def vision_mild_gamma(self) -> float: return self.settings.detection.vision_mild_gamma
    @property
    def haar_min_face_size(self) -> int: return self.settings.detection.haar_min_face_size
    @property
    def haar_default_confidence(self) -> float: return self.settings.detection.haar_default_confidence
    @property
    def haar_scale_factor(self) -> float: return self.settings.detection.haar_scale_factor
    @property
    def haar_min_neighbors(self) -> int: return self.settings.detection.haar_min_neighbors
    @property
    def min_aspect_ratio(self) -> float: return self.settings.detection.min_aspect_ratio
    @property
    def max_aspect_ratio(self) -> float: return self.settings.detection.max_aspect_ratio
    @property
    def detection_nms_iou(self) -> float: return self.settings.detection.nms_iou
    @property
    def detection_nms_containment(self) -> float:
        return self.settings.detection.nms_containment
    @property
    def face_input_size(self) -> int: return self.settings.detection.face_input_size
    @property
    def gender_input_size(self) -> int: return self.settings.gender.input_size
    @property
    def gender_input_mean(self) -> float: return self.settings.gender.input_mean
    @property
    def gender_input_std(self) -> float: return self.settings.gender.input_std
