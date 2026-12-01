"""Shared convolutional decoder mapping latent vectors back to [0, 1] RGB images."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.models.blocks import ConvUpBlock, _CONV_KERNEL_SIZE, _CONV_PADDING, _CONV_STRIDE


class ConvDecoder(nn.Module):
    """Rebuilds ``[B, out_channels, H, W]`` in ``[0, 1]`` from ``[B, latent_dim]``.

    Applies ``BatchNorm2d`` after ``Unflatten`` (512 BN params for 256 channels vs.
    8,192 for ``BatchNorm1d(4096)``) and omits redundant ``Linear`` bias.
    """

    def __init__(
        self,
        latent_dim: int = 128,
        channels: tuple[int, ...] = (256, 128, 64, 32),
        out_channels: int = 3,
        image_size: int = 64,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.channels = tuple(int(c) for c in channels)
        self.out_channels = int(out_channels)
        self.image_size = int(image_size)

        divisor = 2 ** len(self.channels)
        if self.image_size % divisor != 0 or self.image_size < divisor:
            raise ValueError(
                f"image_size={image_size} must be divisible by 2**{len(self.channels)}={divisor}"
            )
        spatial = self.image_size // divisor
        flat_dim = self.channels[0] * spatial * spatial

        self.proj = nn.Sequential(
            nn.Linear(self.latent_dim, flat_dim, bias=False),
            nn.Unflatten(1, (self.channels[0], spatial, spatial)),
            nn.BatchNorm2d(self.channels[0]),
            nn.ReLU(inplace=True),
        )

        up_layers: list[nn.Module] = [
            ConvUpBlock(c_in, c_out)
            for c_in, c_out in zip(self.channels[:-1], self.channels[1:])
        ]
        up_layers.extend(
            [
                nn.ConvTranspose2d(
                    self.channels[-1],
                    self.out_channels,
                    kernel_size=_CONV_KERNEL_SIZE,
                    stride=_CONV_STRIDE,
                    padding=_CONV_PADDING,
                    bias=True,
                ),
                nn.Sigmoid(),
            ]
        )
        self.up = nn.Sequential(*up_layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.proj(z)
        return self.up(h)
