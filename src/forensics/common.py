"""Shared helpers for the non-ML forensic checks."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

IMAGE_EXTS = {".jpg", ".jpeg", ".jpe", ".png", ".gif", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".m4v", ".mov", ".avi", ".mkv", ".webm", ".mpg", ".mpeg", ".wmv", ".flv"}

IMAGE_FAMILIES = {"jpeg", "png", "gif", "bmp", "webp", "tiff"}
VIDEO_FAMILIES = {"mp4", "mov", "avi", "matroska", "webm", "mpeg", "wmv", "flv", "ogg"}


def media_type_from_path(path: str | Path) -> str:
    ext = Path(path).suffix.lower()
    if ext in IMAGE_EXTS:
        return "image"
    if ext in VIDEO_EXTS:
        return "video"
    return "unknown"


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def signal(
    name: str,
    status: str,
    summary: str,
    details: dict[str, Any] | None = None,
    artifacts: dict[str, str] | None = None,
) -> dict:
    """Build one forensic signal in the shared schema.

    ``status`` is one of ``ok`` / ``warn`` / ``fail`` / ``unsupported``.
    """
    if status not in {"ok", "warn", "fail", "unsupported"}:
        raise ValueError(f"Invalid signal status: {status}")
    return {
        "name": name,
        "status": status,
        "summary": summary,
        "details": details or {},
        "artifacts": artifacts or {},
    }


def summarise_signals(signals: list[dict]) -> dict:
    counts = {"ok": 0, "warn": 0, "fail": 0, "unsupported": 0}
    for s in signals:
        counts[s["status"]] = counts.get(s["status"], 0) + 1
    if counts["fail"]:
        overall = "fail"
    elif counts["warn"]:
        overall = "warn"
    elif counts["ok"]:
        overall = "ok"
    else:
        overall = "unsupported"
    return {
        "overall": overall,
        "counts": counts,
        "checked": len(signals),
        "note": "Forensic signals are corroborating indicators, not proof of manipulation.",
    }
