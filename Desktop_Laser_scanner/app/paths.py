from __future__ import annotations

import re
from pathlib import Path


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def datasets_root() -> Path:
    return project_root() / "LaserScannerDatasets"


def calibration_root() -> Path:
    return datasets_root() / "Calibration_Dataset"


def scans_root() -> Path:
    return datasets_root() / "Scan_Sessions"


def ensure_base_structure() -> None:
    for path in (datasets_root(), calibration_root(), scans_root()):
        path.mkdir(parents=True, exist_ok=True)


def sanitize_name(name: str, fallback: str = "session") -> str:
    text = str(name or "").strip()
    if not text:
        text = fallback
    text = text.replace(" ", "_")
    text = re.sub(r"[^A-Za-z0-9_-]+", "_", text)
    text = text.strip("_")
    return text or fallback


def validate_new_folder_name(parent: Path, name: str, fallback: str = "session") -> tuple[bool, str, str]:
    safe = sanitize_name(name, fallback)
    if not safe:
        return False, "Name is required.", safe
    target = parent / safe
    if target.exists():
        return False, f"Folder already exists: {target}", safe
    return True, "", safe
