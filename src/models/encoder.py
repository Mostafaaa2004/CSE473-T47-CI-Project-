"""Shared spatial convolutional encoder backbone (decoupled from any bottleneck)."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.models.blocks import ConvDownBlock


class ConvEncoder(nn.Module):
    """Reusable spatial backbone: ``[B, 3, 64, 64] -> [B, 256, 4, 4]`` / ``[B, 4096]``.

    Shared across ConvAE, future ConvVAE, EncoderClassifier (Fine-Tune & Baseline),
    and Milestone 2 VAE-GAN without duplicating backbone definitions.
    """

    def __init__(
        self,
        in_channels: int = 3,
        channels: tuple[int, ...] = (32, 64, 128, 256),
        image_size: int = 64,
        negative_slope: float = 0.2,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.channels = tuple(int(c) for c in channels)
        self.image_size = int(image_size)

        layers: list[nn.Module] = []
        c_in = self.in_channels
        for c_out in self.channels:
            layers.append(ConvDownBlock(c_in, c_out, negative_slope=negative_slope))
            c_in = c_out

        self.net = nn.Sequential(*layers)

        divisor = 2 ** len(self.channels)
        if self.image_size % divisor != 0 or self.image_size < divisor:
            raise ValueError(
                f"image_size={image_size} must be divisible by 2**{len(self.channels)}={divisor}"
            )
        spatial = self.image_size // divisor
        self.out_channels = self.channels[-1]
        self.out_shape = (self.out_channels, spatial, spatial)
        self.out_dim = self.out_channels * spatial * spatial

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return spatial feature map ``[B, C_last, H', W']``."""
        return self.net(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return flattened spatial feature vector ``[B, out_dim]``."""
        return self.forward_features(x).flatten(start_dim=1)
