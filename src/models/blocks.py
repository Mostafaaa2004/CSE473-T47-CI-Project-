"""Reusable convolutional downsampling and upsampling blocks."""

from __future__ import annotations

import torch
import torch.nn as nn

# Architectural invariant: 4x4 stride-2 pad-1 guarantees exact 2x spatial scaling
# on even-sized grids and avoids decoder checkerboard artifacts (see docs/design_decisions.md).
_CONV_KERNEL_SIZE = 4
_CONV_STRIDE = 2
_CONV_PADDING = 1


class ConvDownBlock(nn.Module):
    """Strided 2x downsampling block: Conv2d(4x4, s=2, p=1) -> BatchNorm2d -> LeakyReLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        negative_slope: float = 0.2,
    ) -> None:
        super().__init__()
        # bias=False avoids redundant shift parameters before BatchNorm2d.
        self.net = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=_CONV_KERNEL_SIZE,
                stride=_CONV_STRIDE,
                padding=_CONV_PADDING,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(negative_slope, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ConvUpBlock(nn.Module):
    """Strided 2x upsampling block: ConvTranspose2d(4x4, s=2, p=1) -> BatchNorm2d -> ReLU."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(
                in_channels,
                out_channels,
                kernel_size=_CONV_KERNEL_SIZE,
                stride=_CONV_STRIDE,
                padding=_CONV_PADDING,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
