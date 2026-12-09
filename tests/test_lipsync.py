"""Tests for the classical lip-sync proxy."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src.audio.lipsync as lipsync_module  # noqa: E402
from src.audio.lipsync import (  # noqa: E402
    analyse_lipsync,
    energy_envelope,
    estimate_lag,
    extract_audio,
    mouth_motion_envelope,
)


def test_energy_envelope_shape_and_times():
    sr = 16000
    t = np.arange(sr, dtype=np.float32) / sr
    samples = 0.5 * np.sin(2 * np.pi * 440 * t)
    times, values = energy_envelope(samples, sr)
    assert times.ndim == values.ndim == 1
    assert len(times) == len(values)
    assert len(values) > 10
    assert np.all(values >= 0)


def test_estimate_lag_identical_is_zero():
    rng = np.random.default_rng(0)
    video = rng.normal(size=200).astype(np.float32)
    result = estimate_lag(video, video)
    assert result["available"] is True
    assert abs(result["lag_ms"]) < 1.0
    assert result["correlation"] > 0.99


def test_estimate_lag_detects_offset():
    rate = 50.0
    rng = np.random.default_rng(1)
    video = rng.normal(size=200).astype(np.float32)
    audio = np.concatenate([np.zeros(25, dtype=np.float32), video[:-25]])
    result = estimate_lag(audio, video, common_rate_hz=rate)
    assert result["available"] is True
    assert abs(abs(result["lag_ms"]) - 500.0) <= 25.0


def test_estimate_lag_reports_significance_for_identical_signals():
    rng = np.random.default_rng(3)
    signal = rng.normal(size=300).astype(np.float32)
    result = estimate_lag(signal, signal)
    assert result["available"] is True
    assert result["peak_z"] >= 3.0


def test_estimate_lag_uncorrelated_signals_have_low_peak_z():
    rng = np.random.default_rng(4)
    audio = rng.normal(size=300).astype(np.float32)
    video = rng.normal(size=300).astype(np.float32)
    result = estimate_lag(audio, video)
    assert result["available"] is True
    assert result["peak_z"] < 3.0


def test_weak_correlation_peak_is_not_a_desync_warning(mp4_with_audio, monkeypatch):
    # Regression: a real clip was labelled suspicious because an arbitrary lag
    # from a noise-level correlation peak was treated as evidence.
    monkeypatch.setattr(
        lipsync_module,
        "estimate_lag",
        lambda *args, **kwargs: {
            "available": True,
            "correlation": 0.22,
            "lag_ms": -760.0,
            "peak_z": 1.5,
            "samples": 100,
            "common_rate_hz": 50.0,
        },
    )
    boxes = {i: (60, 40, 200, 160) for i in range(0, 60)}
    result = analyse_lipsync(mp4_with_audio, face_boxes=boxes, max_frames=60)
    assert result["status"] == "unsupported"
    assert result["details"]["reliable"] is False
    assert "offset" not in result["summary"]


def test_extract_audio_from_video(mp4_with_audio):
    audio = extract_audio(mp4_with_audio)
    assert audio is not None
    samples, sr = audio
    assert sr == 16000
    assert samples.size > 1000


def test_silent_video_is_unsupported(silent_mp4):
    result = analyse_lipsync(silent_mp4)
    assert result["name"] == "lip_sync_proxy"
    assert result["status"] == "unsupported"


def test_mouth_motion_with_injected_boxes(mp4_with_audio):
    boxes = {i: (60, 40, 200, 160) for i in range(0, 60)}
    times, values, info = mouth_motion_envelope(mp4_with_audio, face_boxes=boxes, max_frames=60)
    assert len(times) == len(values)
    assert len(values) >= 5
    assert info["faces_found"] >= 2


class _StubDetector:
    """Detector stub returning one box per frame: ``[(box_xywh, score), ...]``."""

    def detect(self, frame, resize_factor=1.0):
        h, w = frame.shape[:2]
        return [((w // 4, h // 4, w // 2, h // 2), 0.99)]


def test_mouth_motion_uses_own_detections(mp4_with_audio):
    # Regression: the no-injected-boxes path must unpack (box, score) tuples.
    times, values, info = mouth_motion_envelope(
        mp4_with_audio, max_frames=60, detector=_StubDetector()
    )
    assert len(times) == len(values)
    assert len(values) >= 5
    assert info["faces_found"] >= 2


def test_full_lipsync_signal_on_audio_video(mp4_with_audio):
    boxes = {i: (60, 40, 200, 160) for i in range(0, 60)}
    result = analyse_lipsync(mp4_with_audio, face_boxes=boxes, max_frames=60)
    assert result["name"] == "lip_sync_proxy"
    assert result["status"] in {"ok", "warn", "unsupported"}
    if result["status"] != "unsupported":
        assert "lag_ms" in result["details"]
        assert "correlation" in result["details"]
        assert result["details"]["reliable"] is True
