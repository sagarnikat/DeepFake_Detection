"""Small helpers to report calibration before/after temperature scaling.

The demo dataset is tiny, so these numbers are **illustrative only**.  They are
intended to show the method (ECE + temperature scaling), not to support an
accuracy claim.
"""

from __future__ import annotations

import numpy as np
import torch

from src.calibration.metrics import (
    brier_score,
    expected_calibration_error,
    negative_log_likelihood,
    reliability_diagram,
)
from src.calibration.temperature_scaling import TemperatureScaler


def _logit(probs: np.ndarray) -> np.ndarray:
    p = np.clip(probs, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def calibration_summary(probs, labels, n_bins: int = 15, fit_temperature: bool = True) -> dict:
    probs = np.asarray(probs, dtype=float).ravel()
    labels = np.asarray(labels, dtype=float).ravel()
    if probs.size == 0:
        return {"available": False, "reason": "no_samples"}

    out = {
        "available": True,
        "samples": int(probs.size),
        "ece": round(expected_calibration_error(probs, labels, n_bins=n_bins), 4),
        "brier": round(brier_score(probs, labels), 4),
        "nll": round(negative_log_likelihood(probs, labels), 4),
        "reliability": reliability_diagram(probs, labels, n_bins=n_bins),
        "note": "Illustrative only: the demo set is tiny and has no official test split.",
    }
    if fit_temperature and probs.size >= 4:
        logits = torch.tensor(_logit(probs), dtype=torch.float32)
        targets = torch.tensor(labels, dtype=torch.float32)
        scaler = TemperatureScaler()
        try:
            scaler.fit(logits, targets)
            calibrated = scaler(logits).detach().numpy()
            out["temperature"] = round(float(scaler.temperature.detach()), 4)
            out["ece_after"] = round(expected_calibration_error(calibrated, labels, n_bins=n_bins), 4)
            out["brier_after"] = round(brier_score(calibrated, labels), 4)
        except Exception as exc:  # pragma: no cover - numerical guard
            out["temperature_error"] = str(exc)
    return out
