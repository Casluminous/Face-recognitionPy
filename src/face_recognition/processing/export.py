"""CSV export for the face catalog.

The export lives outside the UI layer so writing rows never needs a widget;
``main_window`` re-exports these names for backwards compatibility.
"""
from __future__ import annotations

import csv
from pathlib import Path

from .frames import FaceRow

CSV_HEADER = ("timestamp", "track_id", "person", "gender", "confidence", "engine",
              "x", "y", "w", "h")


def write_faces_csv(path: str | Path, rows: list[FaceRow], engine: str, timestamp: str) -> int:
    """Write catalog rows to CSV. Returns number of data rows written."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(CSV_HEADER)
        for r in rows:
            person = f"{r.person_name} ({r.person_code})".strip() if r.person_code else r.person_name
            gender = f"{r.gender_label} {r.gender_pct}".strip()
            w.writerow([timestamp, r.track_id, person, gender, f"{r.confidence:.4f}",
                        engine, r.x, r.y, r.w, r.h])
    return len(rows)
