"""Variational Autoencoder ELBO/KL loss registered in LOSSES."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from madgan.core.registry import LOSSES
from madgan.core.types import LatentOutput


@LOSSES.register("vae_elbo")
class VAELoss(nn.Module):
    """Per-image reconstruction + beta-weighted closed-form Gaussian KL loss."""

    def __init__(
        self,
        beta: float = 1.0,
        recon_type: str = "mse",
        free_bits: float = 0.0,
    ) -> None:
        super().__init__()
        if recon_type not in ("mse", "bce"):
            raise ValueError(f"recon_type must be 'mse' or 'bce', got {recon_type!r}")
        if float(beta) < 0.0:
            raise ValueError(f"beta must be >= 0.0, got {beta!r}")
        if float(free_bits) < 0.0:
            raise ValueError(f"free_bits must be >= 0.0, got {free_bits!r}")

        self.beta = float(beta)
        self.recon_type = str(recon_type)
        self.free_bits = float(free_bits)
        self.current_beta: float = float(beta)

    def forward(
        self,
        outputs: LatentOutput | dict[str, torch.Tensor],
        targets: torch.Tensor,
        *,
        beta: float | None = None,
    ) -> dict[str, torch.Tensor]:
        if isinstance(outputs, LatentOutput):
            recon = outputs.x_recon
            mu = outputs.mu
            logvar = outputs.logvar
        elif isinstance(outputs, dict):
            recon = outputs.get("x_recon")
            mu = outputs.get("mu")
            logvar = outputs.get("logvar")
        else:
            raise TypeError(
                f"VAELoss expects LatentOutput or dict, got {type(outputs).__name__}"
            )

        if recon is None or mu is None or logvar is None:
            raise ValueError("VAELoss requires x_recon, mu, and logvar to be non-None.")

        batch_n = float(max(1, int(targets.shape[0])))
        if self.recon_type == "mse":
            recon_loss = F.mse_loss(recon, targets, reduction="sum") / batch_n
        else:
            recon_loss = (
                F.binary_cross_entropy(
                    recon.clamp(1e-6, 1.0 - 1e-6), targets, reduction="sum"
                )
                / batch_n
            )

        kl_per_dim = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp())
        kl_loss = kl_per_dim.sum(dim=1).mean()
        kl_opt = (
            torch.clamp(kl_per_dim, min=self.free_bits).sum(dim=1).mean()
            if self.free_bits > 0.0
            else kl_loss
        )

        eff_beta = float(beta) if beta is not None else float(self.current_beta)
        loss = recon_loss + eff_beta * kl_opt
        neg_elbo_beta1 = recon_loss + kl_loss
        return {
            "loss": loss,
            "recon_loss": recon_loss,
            "kl_loss": kl_loss,
            "neg_elbo_beta1": neg_elbo_beta1,
            "effective_beta": torch.tensor(
                eff_beta, device=loss.device, dtype=loss.dtype
            ),
        }


__all__ = ["VAELoss"]
