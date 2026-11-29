# tests/test_config_loader.py
from face_recognition.config_loader import (
    candidate_property_files,
    load_settings,
    parse_properties,
)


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
