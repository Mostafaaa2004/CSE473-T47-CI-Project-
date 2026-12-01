"""Autoencoder interface (BaseAutoencoder) and convolutional AE (ConvAE)."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn as nn

from src.models.decoder import ConvDecoder
from src.models.encoder import ConvEncoder


class BaseAutoencoder(nn.Module, ABC):
    """Common dictionary-output contract for ConvAE and future ConvVAE."""

    def __init__(self, encoder: ConvEncoder, decoder: ConvDecoder, latent_dim: int) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.latent_dim = int(latent_dim)

    @abstractmethod
    def encode(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Encode ``x`` into latent tensors (must contain key ``'z'``)."""

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent vector ``z`` back into an image in ``[0, 1]``."""
        return self.decoder(z)

    @abstractmethod
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return deterministic latent representation (``z`` for AE, ``mu`` for VAE)."""

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        enc_out = self.encode(x)
        x_recon = self.decode(enc_out["z"])
        return {"x_recon": x_recon, **enc_out}


class ConvAE(BaseAutoencoder):
    """Convolutional autoencoder pairing a shared ConvEncoder, linear bottleneck, and ConvDecoder."""

    def __init__(self, encoder: ConvEncoder, decoder: ConvDecoder, latent_dim: int = 128) -> None:
        super().__init__(encoder=encoder, decoder=decoder, latent_dim=latent_dim)
        self.fc_z = nn.Linear(encoder.out_dim, self.latent_dim)

    def encode(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.encoder(x)
        return {"z": self.fc_z(h)}

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.encode(x)["z"]


def add_gaussian_noise(x: torch.Tensor, noise_std: float = 0.15) -> torch.Tensor:
    """Corrupt clean input images in ``[0, 1]`` with clamped Gaussian noise."""
    if noise_std <= 0.0:
        return x
    noisy = x + float(noise_std) * torch.randn_like(x)
    return torch.clamp(noisy, 0.0, 1.0)


def count_parameters(model: nn.Module) -> int:
    """Count total trainable parameters in a PyTorch model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
