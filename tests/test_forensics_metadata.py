"""Tests for EXIF/XMP metadata flags."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.forensics.metadata import metadata_signal, metadata_video  # noqa: E402


def test_clean_camera_metadata_is_ok(jpeg_clean):
    result = metadata_signal(jpeg_clean, "image")
    assert result["status"] == "ok"
    assert result["details"]["exif_present"] is True
    assert result["details"]["camera"]


def test_editing_software_is_flagged(jpeg_edited):
    result = metadata_signal(jpeg_edited, "image")
    assert result["status"] == "warn"
    assert result["details"]["editing_hits"]
    assert "editing_software" in result["details"]["flags"]


def test_png_without_metadata_is_unsupported(png_image):
    result = metadata_signal(png_image, "image")
    assert result["status"] == "unsupported"
    assert "no_metadata" in result["details"]["flags"]


def test_video_metadata_reads_tags(mp4_with_audio):
    result = metadata_video(mp4_with_audio)
    assert result["name"] == "metadata"
    assert result["status"] in {"ok", "warn"}
    assert result["details"]["tags"]


def test_metadata_signal_schema(jpeg_clean):
    result = metadata_signal(jpeg_clean)
    assert set(result) == {"name", "status", "summary", "details", "artifacts"}
    assert result["status"] in {"ok", "warn", "fail", "unsupported"}
