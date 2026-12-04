"""Convolutional Autoencoder (ConvAE) and AE noise/parameter utilities."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from madgan.core.types import LatentOutput, StepOutput
from madgan.metrics.base import Metric
from madgan.metrics.reconstruction import ActiveUnitsMetric, ReconstructionMSEMetric
from madgan.models.base import BaseAutoencoder
from madgan.models.decoder import ConvDecoder
from madgan.models.encoder import ConvEncoder


class ConvAE(BaseAutoencoder):
    """Convolutional autoencoder pairing ``ConvEncoder``, linear bottleneck, and ``ConvDecoder``."""

    def __init__(
        self,
        encoder: ConvEncoder,
        decoder: ConvDecoder,
        latent_dim: int = 128,
        noise_std: float = 0.0,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.latent_dim = int(latent_dim)
        self.noise_std = float(noise_std)
        self.fc_z = nn.Linear(encoder.out_dim, self.latent_dim)

    def encode(self, x: torch.Tensor) -> LatentOutput:
        h = self.encoder(x)
        return LatentOutput(z=self.fc_z(h))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.encode(x).z

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.Adam(self.parameters(), lr=1e-3)

    def configure_metrics(self) -> dict[str, Metric]:
        return {
            "recon_mse": ReconstructionMSEMetric(key="val_mse"),
            "active_units": ActiveUnitsMetric(var_threshold=0.01),
        }

    def training_step(self, batch: Any, state: Any) -> StepOutput:
        x_clean = batch[0] if isinstance(batch, (tuple, list)) else batch
        x_in = add_gaussian_noise(x_clean, self.noise_std) if self.noise_std > 0.0 else x_clean
        out = self(x_in)
        loss_fn = getattr(state, "_loss_fn", None) if state is not None else None
        if loss_fn is not None:
            res = loss_fn(out, x_clean)
            loss = res["loss"] if isinstance(res, dict) else res
        else:
            loss = F.mse_loss(out.x_recon, x_clean, reduction="mean")
        return StepOutput(loss=loss, metrics={"train_loss": float(loss.detach().item())})

    def validation_step(self, batch: Any, state: Any) -> StepOutput:
        x_clean = batch[0] if isinstance(batch, (tuple, list)) else batch
        out = self(x_clean)
        loss_fn = getattr(state, "_loss_fn", None) if state is not None else None
        if loss_fn is not None:
            res = loss_fn(out, x_clean)
            loss = res["loss"] if isinstance(res, dict) else res
        else:
            loss = F.mse_loss(out.x_recon, x_clean, reduction="mean")
        latents = out.mu if out.mu is not None else out.z
        return StepOutput(
            loss=loss,
            metrics={"val_loss": float(loss.detach().item())},
            artifacts={"x_recon": out.x_recon.detach(), "x_true": x_clean.detach(), "latents": latents.detach()},
        )


def add_gaussian_noise(x: torch.Tensor, noise_std: float = 0.15) -> torch.Tensor:
    """Corrupt clean input images in ``[0, 1]`` with clamped Gaussian noise."""
    if noise_std <= 0.0:
        return x
    noisy = x + float(noise_std) * torch.randn_like(x)
    return torch.clamp(noisy, 0.0, 1.0)


def count_parameters(model: nn.Module) -> int:
    """Count total trainable parameters in a PyTorch model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


__all__ = ["ConvAE", "add_gaussian_noise", "count_parameters"]
