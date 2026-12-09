"""DeepfakeBench Xception detector (inference-only port).

This is a trimmed port of the Xception backbone used by
`DeepfakeBench <https://github.com/SCLBD/DeepfakeBench>`_ (which itself is a
port of the FaceForensics++ Xception network).  Original authors: Andreas
Rössler et al. (Xception) and Zhiyuan Yan (DeepfakeBench port).

The public checkpoint (``xception_best.pth``, CC BY-NC 4.0) stores keys under
``backbone.*`` and has two output classes (``real`` / ``fake``).  This module
reproduces those key names exactly so the checkpoint loads strictly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.logging import get_logger

logger = get_logger("dfdetect.xception_df")


class SeparableConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=1, stride=1, padding=0, dilation=1, bias=False):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, in_channels, kernel_size, stride, padding, dilation,
            groups=in_channels, bias=bias,
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, 1, 0, 1, 1, bias=bias)

    def forward(self, x):
        return self.pointwise(self.conv1(x))


class Block(nn.Module):
    """Xception residual block (middle/exit flow)."""

    def __init__(self, in_filters, out_filters, reps, strides=1, start_with_relu=True, grow_first=True):
        super().__init__()

        if out_filters != in_filters or strides != 1:
            self.skip = nn.Conv2d(in_filters, out_filters, 1, stride=strides, bias=False)
            self.skipbn = nn.BatchNorm2d(out_filters)
        else:
            self.skip = None

        self.relu = nn.ReLU(inplace=True)
        rep = []
        filters = in_filters

        if grow_first:
            rep.append(self.relu)
            rep.append(SeparableConv2d(in_filters, out_filters, 3, stride=1, padding=1, bias=False))
            rep.append(nn.BatchNorm2d(out_filters))
            filters = out_filters

        for _ in range(reps - 1):
            rep.append(self.relu)
            rep.append(SeparableConv2d(filters, filters, 3, stride=1, padding=1, bias=False))
            rep.append(nn.BatchNorm2d(filters))

        if not grow_first:
            rep.append(self.relu)
            rep.append(SeparableConv2d(in_filters, out_filters, 3, stride=1, padding=1, bias=False))
            rep.append(nn.BatchNorm2d(out_filters))

        if not start_with_relu:
            rep = rep[1:]
        else:
            rep[0] = nn.ReLU(inplace=False)

        if strides != 1:
            rep.append(nn.MaxPool2d(3, strides, 1))
        self.rep = nn.Sequential(*rep)

    def forward(self, inp):
        x = self.rep(inp)
        skip = inp if self.skip is None else self.skipbn(self.skip(inp))
        return x + skip


class Xception(nn.Module):
    """Xception optimised for FaceForensics++ / DeepfakeBench checkpoints."""

    def __init__(self, mode: str = "original", num_classes: int = 2, inc: int = 3, dropout: bool = False):
        super().__init__()
        self.mode = mode
        self.num_classes = num_classes

        self.conv1 = nn.Conv2d(inc, 32, 3, 2, 0, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(32, 64, 3, bias=False)
        self.bn2 = nn.BatchNorm2d(64)

        # Entry flow
        self.block1 = Block(64, 128, 2, 2, start_with_relu=False, grow_first=True)
        self.block2 = Block(128, 256, 2, 2, start_with_relu=True, grow_first=True)
        self.block3 = Block(256, 728, 2, 2, start_with_relu=True, grow_first=True)

        # Middle flow
        for i in range(4, 12):
            setattr(self, f"block{i}", Block(728, 728, 3, 1, start_with_relu=True, grow_first=True))

        # Exit flow
        self.block12 = Block(728, 1024, 2, 2, start_with_relu=True, grow_first=False)
        self.conv3 = SeparableConv2d(1024, 1536, 3, 1, 1)
        self.bn3 = nn.BatchNorm2d(1536)
        self.conv4 = SeparableConv2d(1536, 2048, 3, 1, 1)
        self.bn4 = nn.BatchNorm2d(2048)

        final_channel = 2048
        if self.mode == "adjust_channel_iid":
            final_channel = 512
            self.mode = "adjust_channel"

        self.last_linear = nn.Linear(final_channel, self.num_classes)
        if dropout:
            self.last_linear = nn.Sequential(nn.Dropout(p=0.2), nn.Linear(final_channel, self.num_classes))

        self.adjust_channel = nn.Sequential(
            nn.Conv2d(2048, 512, 1, 1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=False),
        )

    # -- feature extraction decomposed like DeepfakeBench -----------------
    def fea_part1(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        return x

    def fea_part2(self, x):
        return self.block3(self.block2(self.block1(x)))

    def fea_part3(self, x):
        if self.mode == "shallow_xception":
            return x
        for i in range(4, 8):
            x = getattr(self, f"block{i}")(x)
        return x

    def fea_part4(self, x):
        if self.mode == "shallow_xception":
            return self.block12(x)
        for i in range(8, 12):
            x = getattr(self, f"block{i}")(x)
        return self.block12(x)

    def fea_part5(self, x):
        x = self.relu(self.bn3(self.conv3(x)))
        return self.bn4(self.conv4(x))

    def features(self, input: torch.Tensor) -> torch.Tensor:
        x = self.fea_part1(input)
        x = self.fea_part2(x)
        x = self.fea_part3(x)
        x = self.fea_part4(x)
        x = self.fea_part5(x)
        if self.mode == "adjust_channel":
            x = self.adjust_channel(x)
        return x

    def classifier(self, features: torch.Tensor) -> torch.Tensor:
        x = features if self.mode == "adjust_channel" else self.relu(features)
        if x.dim() == 4:
            x = F.adaptive_avg_pool2d(x, (1, 1)).view(x.size(0), -1)
        return self.last_linear(x)

    def forward(self, input: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        features = self.features(input)
        return self.classifier(features), features


class XceptionDF(nn.Module):
    """Inference wrapper around :class:`Xception` returning 2-class logits."""

    def __init__(self, weights: Optional[str | Path] = None, device: str = "cpu") -> None:
        super().__init__()
        self.backbone = Xception(mode="original", num_classes=2)
        if weights is not None:
            self.load(weights, device=device)

    def load(self, weights: str | Path, device: str = "cpu") -> "XceptionDF":
        path = Path(weights)
        if not path.exists():
            raise FileNotFoundError(f"Xception checkpoint not found: {path}")
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        state = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
        state = {k: v for k, v in state.items() if k.startswith("backbone.")}
        missing, unexpected = self.load_state_dict(state, strict=False)
        if missing or unexpected:
            logger.warning("Xception load: missing=%d unexpected=%d", len(missing), len(unexpected))
        self.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.backbone(x)
        return logits

    @property
    def target_layer(self) -> nn.Module:
        """Last convolutional block used for Grad-CAM."""
        return self.backbone.conv4.pointwise


def load_xception_df(weights: str | Path, device: str = "cpu") -> XceptionDF:
    return XceptionDF(weights, device=device).to(device)
