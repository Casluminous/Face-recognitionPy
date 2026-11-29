"""Locate and parse ``application.properties`` into immutable typed settings.

Faithful port of the file resolution and parsing that still live in
``config.py`` (``_candidate_property_files`` / ``AppConfig._parse``). Phase 1
keeps both implementations side by side; a later task deletes the originals.

Public names: :func:`candidate_property_files`, :func:`parse_properties`,
:func:`load_settings`.
"""
from __future__ import annotations

import sys
from pathlib import Path

from .settings import AppSettings, build_settings


def candidate_property_files() -> list[Path]:
    """Return config file paths in precedence order (first existing one wins)."""
    here = Path(__file__).resolve()
    candidates: list[Path] = []
    # PyInstaller one-file: config bundled into _MEIPASS, exe dir for overrides
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "config" / "application.properties")
    if getattr(sys, "frozen", False):
        candidates.append(
            Path(sys.executable).resolve().parent / "config" / "application.properties"
        )
    candidates += [
        Path.cwd() / "config" / "application.properties",
        here.parents[2] / "config" / "application.properties",  # project root/config
        Path(r"C:\Users\steal\Face-Recognition\src\main\resources\application.properties"),
    ]
    return candidates


def parse_properties(path: Path) -> dict[str, str]:
    """Parse ``key=value`` lines, skipping blanks and ``#`` comments."""
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def load_settings(path: Path | None = None) -> AppSettings:
    """Load settings from *path*, else the first existing candidate, else defaults."""
    if path is not None:
        return build_settings(parse_properties(path))
    for candidate in candidate_property_files():
        if candidate.is_file():
            return build_settings(parse_properties(candidate))
    return build_settings({})
