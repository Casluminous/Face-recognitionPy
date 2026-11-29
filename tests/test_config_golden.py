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
