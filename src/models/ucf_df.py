"""DeepfakeBench UCF detector (inference-only port).

UCF ("Uncovering Common Features for Generalizable Deepfake Detection",
Yan et al., 2023) trains two Xception encoders and splits features into a
common (shared) branch and a specific branch.  For inference only the common
branch is needed::

    encoder_f -> block_sha -> head_sha -> logits

The public ``ucf_best.pth`` checkpoint (CC BY-NC 4.0) stores
``encoder_f.*``, ``block_sha.*`` and ``head_sha.*`` keys, which this module
reproduces.  The unused content encoder, specific branch and conditional GAN
are intentionally omitted to keep memory use low.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

from src.models.xception_df import Xception
from src.utils.logging import get_logger

logger = get_logger("dfdetect.ucf_df")


class Conv2d1x1(nn.Module):
    def __init__(self, in_f: int, hidden_dim: int, out_f: int) -> None:
        super().__init__()
        self.conv2d = nn.Sequential(
            nn.Conv2d(in_f, hidden_dim, 1, 1),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, 1, 1),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(hidden_dim, out_f, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv2d(x)


class Head(nn.Module):
    def __init__(self, in_f: int, hidden_dim: int, out_f: int) -> None:
        super().__init__()
        self.do = nn.Dropout(0.2)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Linear(in_f, hidden_dim),
            nn.LeakyReLU(inplace=True),
            nn.Linear(hidden_dim, out_f),
        )

    def forward(self, x: torch.Tensor):
        x_feat = self.pool(x).view(x.size(0), -1)
        return self.do(self.mlp(x_feat)), x_feat


class UCFDF(nn.Module):
    """Inference wrapper for the UCF common-feature branch."""

    def __init__(self, weights: Optional[str | Path] = None, device: str = "cpu") -> None:
        super().__init__()
        self.encoder_f = Xception(mode="adjust_channel", num_classes=2)
        self.block_sha = Conv2d1x1(in_f=512, hidden_dim=256, out_f=256)
        self.head_sha = Head(in_f=256, hidden_dim=512, out_f=2)
        if weights is not None:
            self.load(weights, device=device)

    def load(self, weights: str | Path, device: str = "cpu") -> "UCFDF":
        path = Path(weights)
        if not path.exists():
            raise FileNotFoundError(f"UCF checkpoint not found: {path}")
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        state = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
        keep = ("encoder_f.", "block_sha.", "head_sha.")
        state = {k: v for k, v in state.items() if k.startswith(keep)}
        missing, unexpected = self.load_state_dict(state, strict=False)
        if missing or unexpected:
            logger.warning("UCF load: missing=%d unexpected=%d", len(missing), len(unexpected))
        self.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.encoder_f.features(x)
        shared = self.block_sha(features)
        logits, _ = self.head_sha(shared)
        return logits

    @property
    def target_layer(self) -> nn.Module:
        """Spatial layer used for Grad-CAM (2048 channels, 8x8 grid)."""
        return self.encoder_f.conv4.pointwise


def load_ucf_df(weights: str | Path, device: str = "cpu") -> UCFDF:
    return UCFDF(weights, device=device).to(device)
