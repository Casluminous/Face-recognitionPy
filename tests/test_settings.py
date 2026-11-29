"""Typed frozen settings: defaults, overrides, immutability, default coverage."""
from dataclasses import FrozenInstanceError

import pytest

from face_recognition.settings import DEFAULTS, build_settings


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
    text = Path("config/application.properties").read_text(encoding="utf-8")
    keys = {line.split("=", 1)[0].strip() for line in text.splitlines()
            if "=" in line and not line.strip().startswith("#")}
    missing = {k for k in keys if k.startswith("logging.") is False and k not in DEFAULTS}
    assert missing == set()
