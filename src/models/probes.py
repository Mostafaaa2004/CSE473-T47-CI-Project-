"""Frozen-encoder classification heads: (a) Linear Probe and (b) 1-hidden-layer MLP Probe."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.utils.config import get_classes, load_base_config

_DEFAULT_NUM_CLASSES = len(get_classes(load_base_config()))


class LinearProbe(nn.Module):
    """Linear probe mapping frozen latent features ``z`` -> class logits."""

    def __init__(self, latent_dim: int, num_classes: int = _DEFAULT_NUM_CLASSES) -> None:
        super().__init__()
        self.net = nn.Linear(int(latent_dim), int(num_classes))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class MLPProbe(nn.Module):
    """One-hidden-layer nonlinear probe: Linear -> ReLU -> Dropout -> Linear."""

    def __init__(
        self,
        latent_dim: int,
        hidden_dim: int = 256,
        dropout: float = 0.2,
        num_classes: int = _DEFAULT_NUM_CLASSES,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(latent_dim), int(hidden_dim)),
            nn.ReLU(inplace=True),
            nn.Dropout(p=float(dropout)),
            nn.Linear(int(hidden_dim), int(num_classes)),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


def build_probe(
    model_type: str,
    latent_dim: int,
    hidden_dim: int = 256,
    dropout: float = 0.2,
    num_classes: int = _DEFAULT_NUM_CLASSES,
) -> nn.Module:
    """Construct either a ``linear`` or ``mlp`` probe."""
    if model_type in ("linear", "linear_probe"):
        return LinearProbe(latent_dim=latent_dim, num_classes=num_classes)
    if model_type in ("mlp", "mlp_probe"):
        return MLPProbe(
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
            num_classes=num_classes,
        )
    raise ValueError(f"Unknown probe model_type: {model_type!r}")
