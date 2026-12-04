"""Frozen-encoder classification heads: LinearProbe, MLPProbe, and StandardizedProbe."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn as nn

from madgan.core.serialization import _serialize_value
from madgan.models.base import BaseClassifier

if TYPE_CHECKING:
    from madgan.data.latents import LatentScaler


class LinearProbe(BaseClassifier):
    """Linear probe mapping frozen latent features ``z`` -> class logits."""

    input_modality: str = "latent"

    def __init__(self, latent_dim: int, num_classes: int = 10) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.num_classes = int(num_classes)
        self.net = nn.Linear(self.latent_dim, self.num_classes)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class MLPProbe(BaseClassifier):
    """One-hidden-layer nonlinear probe: Linear -> ReLU -> Dropout -> Linear."""

    input_modality: str = "latent"

    def __init__(
        self,
        latent_dim: int,
        hidden_dim: int = 256,
        dropout: float = 0.2,
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.num_classes = int(num_classes)
        self.net = nn.Sequential(
            nn.Linear(self.latent_dim, self.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=self.dropout),
            nn.Linear(self.hidden_dim, self.num_classes),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class StandardizedProbe(BaseClassifier):
    """Self-contained probe embedding TRAIN-fitted ``mean`` and ``std`` buffers."""

    input_modality: str = "latent"

    def __init__(
        self,
        probe: BaseClassifier,
        mean: list[float] | np.ndarray | torch.Tensor,
        std: list[float] | np.ndarray | torch.Tensor,
    ) -> None:
        super().__init__()
        self.probe = probe
        self.num_classes = int(getattr(probe, "num_classes", 10))
        self.latent_dim = int(getattr(probe, "latent_dim", len(mean)))

        mean_t = torch.as_tensor(mean, dtype=torch.float32).view(1, -1)
        std_t = torch.as_tensor(std, dtype=torch.float32).view(1, -1)
        self.register_buffer("mean", mean_t)
        self.register_buffer("std", std_t)

    @classmethod
    def from_scaler(cls, probe: BaseClassifier, scaler: LatentScaler) -> StandardizedProbe:
        if not scaler.is_fitted or scaler.mean_ is None or scaler.std_ is None:
            raise RuntimeError("LatentScaler must be fitted before wrapping a StandardizedProbe.")
        return cls(probe=probe, mean=scaler.mean_, std=scaler.std_)

    def get_config(self) -> dict[str, Any]:
        return {
            "probe": _serialize_value(self.probe),
            "mean": [float(v) for v in self.mean.view(-1).tolist()],
            "std": [float(v) for v in self.std.view(-1).tolist()],
        }

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z_norm = (z - self.mean) / self.std
        return self.probe(z_norm)


def build_probe(
    model_type: str,
    latent_dim: int,
    hidden_dim: int = 256,
    dropout: float = 0.2,
    num_classes: int = 10,
) -> BaseClassifier:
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


__all__ = ["LinearProbe", "MLPProbe", "StandardizedProbe", "build_probe"]
