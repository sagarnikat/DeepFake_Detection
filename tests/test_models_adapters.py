"""Tests for the pretrained model registry and adapters."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.pretrained_zoo import (  # noqa: E402
    MODEL_SPECS,
    build_adapters,
    model_availability,
    resolve_model_names,
)

B7 = ROOT / "weights" / "model_v1"
XCEPTION = ROOT / "weights" / "deepfakebench" / "xception_best.pth"
UCF = ROOT / "weights" / "deepfakebench" / "ucf_best.pth"


@pytest.fixture(scope="session")
def dfb_adapters():
    if not (XCEPTION.exists() and UCF.exists()):
        pytest.skip("DeepfakeBench checkpoints not downloaded")
    adapters, errors = build_adapters(["xception", "ucf"], weights_dir=ROOT / "weights", device="cpu")
    assert not errors
    return {a.name: a for a in adapters}


def _face(size: int = 300) -> np.ndarray:
    rng = np.random.default_rng(0)
    return (rng.random((size, size, 3)) * 255).astype(np.uint8)


def test_registry_has_three_models():
    assert set(MODEL_SPECS) == {"b7", "xception", "ucf"}
    assert resolve_model_names("b7, xception ,ucf") == ["b7", "xception", "ucf"]


def test_model_availability_shape():
    availability = model_availability(ROOT / "weights")
    assert set(availability) == {"b7", "xception", "ucf"}
    assert all(isinstance(v, bool) for v in availability.values())


def test_missing_checkpoints_are_reported(tmp_path):
    adapters, errors = build_adapters(["xception"], weights_dir=tmp_path, device="cpu")
    assert adapters == []
    assert errors and errors[0]["error"] == "checkpoint_missing"


def test_preprocess_gives_model_input_size(dfb_adapters):
    for adapter in dfb_adapters.values():
        crop = adapter.preprocess(_face())
        assert crop.shape == (adapter.input_size, adapter.input_size, 3)
        assert crop.dtype == np.uint8


def test_xception_and_ucf_predict_probabilities(dfb_adapters):
    faces = np.stack([_face(), _face()])
    for adapter in dfb_adapters.values():
        probs = adapter.predict_proba(faces)
        assert probs.shape == (2,)
        assert np.all(probs >= 0) and np.all(probs <= 1)
        logits = adapter.predict_logits(faces)
        assert logits.shape == (2, 2)


def test_xception_gradcam_is_normalised(dfb_adapters):
    cam = dfb_adapters["xception"].gradcam(_face())
    assert cam.shape[0] > 0 and cam.shape[1] > 0
    assert float(cam.min()) >= 0.0
    assert float(cam.max()) <= 1.0 + 1e-6


@pytest.mark.skipif(not B7.exists(), reason="B7 checkpoint not present")
def test_b7_adapter_predicts_and_explains():
    adapters, errors = build_adapters(["b7"], weights_dir=ROOT / "weights", device="cpu")
    assert not errors
    adapter = adapters[0]
    probs = adapter.predict_proba(np.stack([_face(380)]))
    assert probs.shape == (1,)
    cam = adapter.gradcam(_face(380))
    assert cam.ndim == 2
    assert cam.max() <= 1.0 + 1e-6
