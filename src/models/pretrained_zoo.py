"""Registry of pretrained deepfake detectors used by the demo.

Three models are supported out of the box:

======================  ==========  ==========================================
name                    input       checkpoint
======================  ==========  ==========================================
``b7``                  380x380     Selim Seferbekov DFDC EfficientNet-B7
``xception``            256x256     DeepfakeBench ``xception_best.pth``
``ucf``                 256x256     DeepfakeBench ``ucf_best.pth``
======================  ==========  ==========================================

Every detector is wrapped in :class:`DetectorAdapter`, which exposes a uniform
``preprocess`` / ``predict_logits`` / ``gradcam`` interface.  Missing
checkpoints are reported as *unavailable* instead of crashing the whole app —
the remaining models still produce a verdict.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

from src.explainability.gradcam import gradcam_heatmap
from src.explainability.overlay import overlay_heatmap
from src.models.classifier import DeepFakeClassifier, load_classifier_weights
from src.models.ucf_df import UCFDF
from src.models.xception_df import XceptionDF
from src.preprocessing.face_detector import isotropically_resize_image, put_to_center
from src.utils.logging import get_logger

logger = get_logger("dfdetect.zoo")

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DFB_MEAN = (0.5, 0.5, 0.5)
DFB_STD = (0.5, 0.5, 0.5)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    title: str
    family: str
    input_size: int
    mean: Tuple[float, float, float]
    std: Tuple[float, float, float]
    weights: str
    source: str
    license: str
    note: str = ""


MODEL_SPECS: dict[str, ModelSpec] = {
    "b7": ModelSpec(
        name="b7",
        title="DFDC EfficientNet-B7",
        family="efficientnet",
        input_size=int(os.environ.get("DFDETECT_INPUT_SIZE", "380")),
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
        weights=os.environ.get("DFDETECT_B7_WEIGHTS", "model_v1"),
        source="https://github.com/selimsef/dfdc_deepfake_challenge",
        license="Upstream public checkpoint (see LICENSE)",
        note="Trained on the DFDC competition data.",
    ),
    "xception": ModelSpec(
        name="xception",
        title="DeepfakeBench Xception",
        family="xception",
        input_size=256,
        mean=DFB_MEAN,
        std=DFB_STD,
        weights="deepfakebench/xception_best.pth",
        source="https://github.com/SCLBD/DeepfakeBench/releases/tag/v1.0.1",
        license="CC BY-NC 4.0",
        note="Trained on FaceForensics++ c23.",
    ),
    "ucf": ModelSpec(
        name="ucf",
        title="DeepfakeBench UCF",
        family="ucf",
        input_size=256,
        mean=DFB_MEAN,
        std=DFB_STD,
        weights="deepfakebench/ucf_best.pth",
        source="https://github.com/SCLBD/DeepfakeBench/releases/tag/v1.0.1",
        license="CC BY-NC 4.0",
        note="Trained on FaceForensics++ c23; common-feature branch.",
    ),
}

DEFAULT_MODELS = os.environ.get("DFDETECT_MODELS", "b7,xception,ucf")


def configure_torch_threads() -> Optional[int]:
    """Use all available CPU cores for PyTorch inference.

    PyTorch defaults to a low intra-op thread count on some Linux builds (2 on
    the demo laptop), which makes 256px Xception inference needlessly slow.
    ``DFDETECT_TORCH_THREADS=0`` leaves PyTorch untouched; a positive value
    overrides the automatic ``min(cpu_count, 8)`` choice.
    """
    raw = os.environ.get("DFDETECT_TORCH_THREADS")
    if raw is not None and raw.strip() == "0":
        return None
    if raw:
        try:
            threads = max(1, int(raw))
        except ValueError:
            threads = 0
    else:
        threads = 0
    if threads <= 0:
        try:
            cpus = len(os.sched_getaffinity(0))
        except Exception:
            cpus = os.cpu_count() or 1
        threads = max(1, min(cpus, 8))
    try:
        torch.set_num_threads(threads)
        torch.set_flush_denormal(True)
    except Exception:  # pragma: no cover - platform dependent
        return None
    return threads


def resolve_device(device: Optional[str] = None) -> str:
    return device or os.environ.get("DFDETECT_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")


def resolve_model_names(models: str | Sequence[str] | None = None) -> List[str]:
    if models is None:
        models = DEFAULT_MODELS
    if isinstance(models, str):
        names = [m.strip().lower() for m in models.split(",")]
    else:
        names = [str(m).strip().lower() for m in models]
    return [n for n in names if n]


def model_availability(weights_dir: str | Path = "weights") -> dict[str, bool]:
    base = Path(weights_dir)
    out = {}
    for name, spec in MODEL_SPECS.items():
        out[name] = (base / spec.weights).exists()
    return out


class DetectorAdapter:
    """Uniform wrapper around one pretrained detector."""

    def __init__(self, spec: ModelSpec, model: torch.nn.Module, device: str) -> None:
        self.spec = spec
        self.model = model.to(device).eval()
        self.device = device

    # -- metadata ---------------------------------------------------------
    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def input_size(self) -> int:
        return self.spec.input_size

    @property
    def title(self) -> str:
        return self.spec.title

    @property
    def target_layer(self) -> torch.nn.Module:
        if isinstance(self.model, XceptionDF):
            return self.model.target_layer
        if isinstance(self.model, UCFDF):
            return self.model.target_layer
        encoder = getattr(self.model, "encoder", None)
        if encoder is not None and hasattr(encoder, "conv_head"):
            return encoder.conv_head
        last = None
        for module in self.model.modules():
            if isinstance(module, torch.nn.Conv2d):
                last = module
        if last is None:
            raise ValueError(f"No convolutional layer found in {self.name}")
        return last

    # -- preprocessing ----------------------------------------------------
    def preprocess(self, face_rgb: np.ndarray) -> np.ndarray:
        """Crop/pad one BGR or RGB face to the detector input size."""
        size = self.input_size
        resized = isotropically_resize_image(face_rgb, size)
        return put_to_center(resized, size)

    def to_tensor(self, faces: np.ndarray) -> torch.Tensor:
        arr = np.asarray(faces)
        if arr.ndim == 3:
            arr = arr[None, ...]
        x = torch.as_tensor(arr, device=self.device).float().permute(0, 3, 1, 2) / 255.0
        mean = torch.tensor(self.spec.mean, device=self.device)[:, None, None]
        std = torch.tensor(self.spec.std, device=self.device)[:, None, None]
        x = (x - mean) / std
        return x

    # -- inference --------------------------------------------------------
    def _raw_logits(self, x: torch.Tensor) -> torch.Tensor:
        out = self.model(x)
        if out.dim() == 1:
            out = out.unsqueeze(1)
        if out.shape[-1] == 1:
            # Single-logit sigmoid detectors: fake = sigmoid(logit),
            # so the equivalent 2-class logits are [-logit, logit].
            out = torch.cat([-out, out], dim=1)
        return out.float()

    @torch.no_grad()
    def predict_logits(self, faces: np.ndarray, batch_size: int = 8) -> np.ndarray:
        if len(faces) == 0:
            return np.zeros((0, 2), dtype=np.float32)
        x = self.to_tensor(faces)
        chunks = []
        for start in range(0, x.shape[0], batch_size):
            chunks.append(self._raw_logits(x[start : start + batch_size]).cpu().numpy())
        return np.concatenate(chunks, axis=0)

    def predict_proba(self, faces: np.ndarray, batch_size: int = 8) -> np.ndarray:
        logits = self.predict_logits(faces, batch_size=batch_size)
        if logits.size == 0:
            return np.zeros((0,), dtype=np.float32)
        z = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(z)
        return (exp[:, 1] / exp.sum(axis=1)).astype(np.float32)

    # -- explainability ---------------------------------------------------
    def gradcam(self, face_rgb: np.ndarray, target_class: int = 1) -> np.ndarray:
        crop = self.preprocess(face_rgb)
        x = self.to_tensor(crop)
        if isinstance(self.model, (XceptionDF, UCFDF)):
            return gradcam_heatmap(self.model, self.target_layer, x, target_class=target_class)
        # Single-logit EfficientNet-B7 path.
        from src.explainability.gradcam import GradCAM

        cam = GradCAM(self.model).generate(x, target=float(target_class))
        return cam.astype(np.float32)

    def gradcam_overlay(self, face_rgb: np.ndarray, target_class: int = 1) -> np.ndarray:
        crop = self.preprocess(face_rgb)
        cam = self.gradcam(face_rgb, target_class=target_class)
        import cv2

        bgr = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
        return overlay_heatmap(bgr, cam)

    def info(self) -> dict:
        return {
            "name": self.spec.name,
            "title": self.spec.title,
            "family": self.spec.family,
            "input_size": self.spec.input_size,
            "source": self.spec.source,
            "license": self.spec.license,
            "note": self.spec.note,
        }


def _build_b7(spec: ModelSpec, weights_dir: Path, device: str) -> DetectorAdapter:
    path = weights_dir / spec.weights
    if not path.exists():
        raise FileNotFoundError(f"B7 checkpoint not found: {path}")
    encoder = os.environ.get("DFDETECT_B7_ENCODER", "tf_efficientnet_b7_ns")
    model = DeepFakeClassifier(encoder=encoder)
    model = load_classifier_weights(model, str(path), device=device)
    return DetectorAdapter(spec, model, device)


def _build_xception(spec: ModelSpec, weights_dir: Path, device: str) -> DetectorAdapter:
    return DetectorAdapter(spec, XceptionDF(weights_dir / spec.weights, device=device), device)


def _build_ucf(spec: ModelSpec, weights_dir: Path, device: str) -> DetectorAdapter:
    return DetectorAdapter(spec, UCFDF(weights_dir / spec.weights, device=device), device)


_BUILDERS = {"b7": _build_b7, "xception": _build_xception, "ucf": _build_ucf}


def build_adapters(
    models: str | Sequence[str] | None = None,
    weights_dir: str | Path = "weights",
    device: Optional[str] = None,
) -> tuple[List[DetectorAdapter], list[dict]]:
    """Load the requested adapters.

    Returns ``(adapters, errors)``.  A missing or broken checkpoint is recorded
    in ``errors`` and skipped, so the system degrades gracefully.
    """
    device = resolve_device(device)
    if device == "cpu":
        configure_torch_threads()
    base = Path(weights_dir)
    adapters: List[DetectorAdapter] = []
    errors: list[dict] = []

    for name in resolve_model_names(models):
        spec = MODEL_SPECS.get(name)
        if spec is None:
            errors.append({"name": name, "error": "unknown model"})
            continue
        path = base / spec.weights
        if not path.exists():
            errors.append(
                {
                    "name": name,
                    "error": "checkpoint_missing",
                    "path": str(path),
                    "hint": "Run ./scripts/download_pretrained_models.sh",
                }
            )
            logger.warning("Skipping %s: checkpoint missing at %s", name, path)
            continue
        try:
            logger.info("Loading %s from %s ...", name, path)
            adapters.append(_BUILDERS[name](spec, base, device))
            logger.info("Loaded %s", name)
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("Failed to load %s", name)
            errors.append({"name": name, "error": "load_failed", "message": str(exc)})
    return adapters, errors


def adapters_by_name(adapters: Iterable[DetectorAdapter]) -> dict[str, DetectorAdapter]:
    return {a.name: a for a in adapters}
