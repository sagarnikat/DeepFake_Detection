"""Tests for the illustrative calibration summary."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.calibration.report import calibration_summary  # noqa: E402


def test_empty_probs():
    assert calibration_summary([], [])["available"] is False


def test_perfect_predictions_have_low_ece():
    probs = np.array([0.01, 0.02, 0.98, 0.99])
    labels = np.array([0, 0, 1, 1])
    result = calibration_summary(probs, labels)
    assert result["available"] is True
    assert result["ece"] < 0.1
    assert result["brier"] < 0.01
    assert "reliability" in result


def test_temperature_scaling_returns_calibrated_metrics():
    probs = np.array([0.6, 0.7, 0.8, 0.4, 0.3, 0.2])
    labels = np.array([1, 1, 1, 0, 0, 0])
    result = calibration_summary(probs, labels)
    assert "temperature" in result
    assert result["temperature"] > 0
    assert "ece_after" in result
