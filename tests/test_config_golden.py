from pathlib import Path

from face_recognition.config import AppConfig
from face_recognition.config_loader import parse_properties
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


def test_real_repository_properties_match_expected_getters(monkeypatch):
    """Golden values from the checked-in config/application.properties.

    The real file overrides the ``settings.py`` fallbacks key by key; values
    absent from the file (for example ``detection.face.input.size``) exercise
    the defaults path. Discovery runs relative to the repo root, so the test
    chdirs there and lets ``AppConfig`` find ``config/application.properties``.
    """
    repo_root = Path(__file__).resolve().parents[1]
    file_props = parse_properties(repo_root / "config" / "application.properties")
    monkeypatch.chdir(repo_root)
    # Keep the process-wide singleton out of other tests.
    monkeypatch.setattr(AppConfig, "_instance", None)
    cfg = AppConfig.reset_for_tests()

    # camera
    assert cfg.camera_frame_interval_ms == 33
    assert cfg.camera_default_width == 640
    assert cfg.camera_default_height == 480
    assert cfg.exposure_target == 165.0
    assert cfg.exposure_settle_ms == 120
    # detection
    assert cfg.detection_interval_frames == 5
    assert cfg.min_face_size_ratio == 0.07
    assert cfg.yolo_confidence == 0.65
    assert cfg.yolo_preferred is True
    assert cfg.tracker_iou == 0.45
    assert cfg.haar_min_neighbors == 7
    assert cfg.fps_smoothing == 0.80
    assert cfg.face_input_size == 300  # absent from the file -> fallback default
    # gender
    assert cfg.gender_prediction_interval == 30
    assert cfg.gender_warmup_interval == 4
    assert cfg.gender_min_votes == 3
    assert cfg.gender_min_confidence == 0.70
    assert cfg.gender_input_size == 96
    assert cfg.gender_input_mean == 0.0
    assert cfg.gender_input_std == 1.0
    # recognition (file-sourced: present in the real properties file)
    assert "recognition.update.interval.frames" in file_props
    assert cfg.recognition_enabled is True
    assert cfg.recognition_detector == "yolo"
    assert cfg.recognition_match_threshold == 0.36
    assert cfg.recognition_update_interval == 15
    assert cfg.recognition_db_path == "data/recognition/people.sqlite3"
    # update
    assert cfg.update_check_timeout == 5
    assert cfg.update_download_timeout == 600
    assert cfg.update_api_url.endswith("/OniAntou/Face-Recognition/releases/latest")
    assert cfg.require_authenticode is False
    # ui
    assert cfg.display_max_width == 640
