"""Tests for magic-byte / extension / MIME checks."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.forensics.container import inspect_container  # noqa: E402


def test_jpeg_extension_matches_signature(jpeg_clean):
    result = inspect_container(jpeg_clean)
    assert result["status"] == "ok"
    assert result["details"]["detected"] == "jpeg"
    assert result["details"]["detected_media_type"] == "image"


def test_extension_mismatch_fails(jpeg_clean, tmp_path):
    fake = tmp_path / "actually_jpeg.png"
    shutil.copyfile(jpeg_clean, fake)
    result = inspect_container(fake)
    assert result["status"] in {"fail", "warn"}
    assert result["details"]["detected"] == "jpeg"


def test_double_extension_is_flagged(jpeg_clean, tmp_path):
    fake = tmp_path / "photo.jpg.exe"
    shutil.copyfile(jpeg_clean, fake)
    result = inspect_container(fake)
    assert result["details"]["double_extension"] is True
    assert result["status"] in {"warn", "fail"}


def test_mp4_signature(tmp_path):
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"\x00\x00\x00\x18ftypisom" + b"\x00" * 64)
    result = inspect_container(path)
    assert result["status"] == "ok"
    assert result["details"]["detected"] in {"mp4", "mov"}


def test_unknown_signature_is_unsupported(tmp_path):
    path = tmp_path / "mystery.bin"
    path.write_bytes(b"not a media file at all")
    result = inspect_container(path)
    assert result["status"] == "unsupported"


def test_bidirectional_filename_control_fails(jpeg_clean, tmp_path):
    fake = tmp_path / "evil\u202ename.jpg"
    shutil.copyfile(jpeg_clean, fake)
    result = inspect_container(fake)
    assert result["status"] == "fail"
    assert result["details"]["suspicious_filename"] is True


def test_missing_file(tmp_path):
    result = inspect_container(tmp_path / "nope.jpg")
    assert result["status"] == "fail"
