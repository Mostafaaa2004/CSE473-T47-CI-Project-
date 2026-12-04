"""Composable classification head blocks registered in HEADS."""

from __future__ import annotations

import torch
import torch.nn as nn

from madgan.core.registry import HEADS
from madgan.models.base import MadGanBlock


@HEADS.register("gap")
class GAPHead(MadGanBlock):
    """Global-average-pooling spatial classification head."""

    expects_spatial: bool = True

    def __init__(
        self,
        in_channels: int = 256,
        num_classes: int = 10,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.num_classes = int(num_classes)
        self.dropout = float(dropout)
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(start_dim=1),
            nn.Dropout(p=self.dropout),
            nn.Linear(self.in_channels, self.num_classes),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


@HEADS.register("flatten")
class FlattenHead(MadGanBlock):
    """Flattened feature vector classification head."""

    expects_spatial: bool = False

    def __init__(
        self,
        in_dim: int = 4096,
        num_classes: int = 10,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.num_classes = int(num_classes)
        self.dropout = float(dropout)
        self.net = nn.Sequential(
            nn.Dropout(p=self.dropout),
            nn.Linear(self.in_dim, self.num_classes),
        )

    def forward(self, flat: torch.Tensor) -> torch.Tensor:
        return self.net(flat)


@HEADS.register("latent")
class LatentHead(MadGanBlock):
    """Bottleneck-projected classification head (used for fine-tuning AE/VAE bottlenecks)."""

    expects_spatial: bool = False

    def __init__(
        self,
        in_dim: int = 4096,
        latent_dim: int = 128,
        num_classes: int = 10,
        dropout: float = 0.2,
        latent_activation: bool = False,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.latent_dim = int(latent_dim)
        self.num_classes = int(num_classes)
        self.dropout = float(dropout)
        self.latent_activation = bool(latent_activation)

        self.fc_z = nn.Linear(self.in_dim, self.latent_dim)
        layers: list[nn.Module] = []
        if self.latent_activation:
            layers.append(nn.ReLU(inplace=True))
        layers.extend(
            [
                nn.Dropout(p=self.dropout),
                nn.Linear(self.latent_dim, self.num_classes),
            ]
        )
        self.classifier = nn.Sequential(*layers)

    def forward(self, flat: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.fc_z(flat))


__all__ = ["FlattenHead", "GAPHead", "LatentHead"]
