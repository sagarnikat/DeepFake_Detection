"""Tests for ELA, container probing and frame-duplication analysis."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.forensics.ela import ela_array, ela_signal  # noqa: E402
from src.forensics.video import (  # noqa: E402
    analyse_frame_duplication,
    dhash,
    hamming,
    probe_video,
    video_signal,
)


def test_ela_array_returns_metrics_and_heatmap():
    image = np.random.randint(0, 255, (120, 160, 3), dtype=np.uint8)
    heatmap, amplified, metrics = ela_array(image)
    assert heatmap.shape == image.shape
    assert amplified.shape == image.shape[:2]
    assert metrics["mean_abs_diff"] >= 0
    assert 0.0 <= metrics["hotspot_fraction"] <= 1.0


def test_ela_image_saves_artifact(jpeg_clean, tmp_path):
    result = ela_signal(jpeg_clean, "image", artifacts_dir=tmp_path)
    assert result["status"] in {"ok", "warn"}
    assert Path(result["artifacts"]["heatmap"]).exists()


def test_ela_png_is_unsupported(png_image):
    result = ela_signal(png_image, "image")
    assert result["status"] == "unsupported"


def test_probe_video_reads_duration(mp4_with_audio):
    info = probe_video(mp4_with_audio)
    assert info["available"] is True
    assert info["video"]["width"] == 320
    assert info["has_audio"] is True
    assert info["duration_seconds"] is not None


def test_video_signal_returns_two_checks(mp4_with_audio):
    signals = video_signal(mp4_with_audio)
    assert {s["name"] for s in signals} == {"video_container", "frame_duplication"}
    assert all(s["status"] in {"ok", "warn", "fail", "unsupported"} for s in signals)


def test_dhash_identical_and_different():
    rng = np.random.default_rng(0)
    same = rng.integers(0, 255, (120, 160), dtype=np.uint8)
    assert hamming(dhash(same), dhash(same)) == 0
    other = rng.integers(0, 255, (120, 160), dtype=np.uint8)
    assert hamming(dhash(same), dhash(other)) > 0


def test_static_video_flags_duplicate_frames(static_mp4):
    result = analyse_frame_duplication(static_mp4)
    assert result["available"] is True
    assert result["longest_duplicate_run"] >= 4
    assert result["duplicate_fraction"] > 0.5
