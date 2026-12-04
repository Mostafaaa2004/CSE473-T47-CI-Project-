"""Convolutional Variational Autoencoder (ConvVAE) with reparameterization and KL warm-up."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from madgan.core.types import LatentOutput, StepOutput
from madgan.losses.vae import VAELoss
from madgan.metrics.base import Metric
from madgan.metrics.reconstruction import (
    ActiveUnitsMetric,
    ReconstructionMSEMetric,
    VAEELBOMetric,
)
from madgan.models.base import BaseAutoencoder
from madgan.models.decoder import ConvDecoder
from madgan.models.encoder import ConvEncoder


class ConvVAE(BaseAutoencoder):
    """Convolutional Variational Autoencoder with ``fc_mu`` / ``fc_logvar`` bottlenecks."""

    def __init__(
        self,
        encoder: ConvEncoder,
        decoder: ConvDecoder,
        latent_dim: int = 128,
        beta: float = 1.0,
        kl_warmup_epochs: int = 0,
        recon_type: str = "mse",
        logvar_clamp: tuple[float, float] = (-10.0, 10.0),
    ) -> None:
        super().__init__()
        if recon_type not in ("mse", "bce"):
            raise ValueError(f"recon_type must be 'mse' or 'bce', got {recon_type!r}")
        if len(logvar_clamp) != 2 or float(logvar_clamp[0]) >= float(logvar_clamp[1]):
            raise ValueError(f"Invalid logvar_clamp bounds: {logvar_clamp!r}")

        self.encoder = encoder
        self.decoder = decoder
        self.latent_dim = int(latent_dim)
        self.beta = float(beta)
        self.kl_warmup_epochs = max(0, int(kl_warmup_epochs))
        self.recon_type = str(recon_type)
        self.logvar_clamp = (float(logvar_clamp[0]), float(logvar_clamp[1]))

        self.fc_mu = nn.Linear(encoder.out_dim, self.latent_dim)
        self.fc_logvar = nn.Linear(encoder.out_dim, self.latent_dim)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Sample ``z = mu + exp(0.5 * logvar) * eps`` using standard normal ``eps``."""
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def effective_beta(self, epoch: int | None = None) -> float:
        """Compute linearly warmed-up KL weight for ``epoch`` (1-indexed)."""
        if self.kl_warmup_epochs > 0 and epoch is not None:
            progress = min(1.0, max(1, int(epoch)) / float(self.kl_warmup_epochs))
            return self.beta * progress
        return self.beta

    def encode(self, x: torch.Tensor) -> LatentOutput:
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = torch.clamp(
            self.fc_logvar(h),
            min=self.logvar_clamp[0],
            max=self.logvar_clamp[1],
        )
        z = self.reparameterize(mu, logvar) if self.training else mu
        return LatentOutput(z=z, mu=mu, logvar=logvar)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return deterministic posterior mean ``mu`` for downstream probes and analysis."""
        return self.encode(x).mu

    @torch.no_grad()
    def sample(
        self,
        num_samples: int,
        device: str | torch.device | None = None,
    ) -> torch.Tensor:
        """Sample ``z ~ N(0, I)`` from the prior and decode ``num_samples`` images."""
        was_training = bool(self.training)
        first_param = next(self.parameters(), None)
        target_dev = (
            torch.device(device)
            if device is not None
            else (first_param.device if first_param is not None else torch.device("cpu"))
        )
        self.eval()
        try:
            z = torch.randn((int(num_samples), self.latent_dim), device=target_dev)
            return self.decode(z)
        finally:
            self.train(was_training)

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.Adam(self.parameters(), lr=1e-3)

    def configure_metrics(self) -> dict[str, Metric]:
        return {
            "recon_mse": ReconstructionMSEMetric(key="val_mse"),
            "vae_elbo": VAEELBOMetric(recon_type=self.recon_type),
            "active_units": ActiveUnitsMetric(var_threshold=0.01),
        }

    def _compute_vae_loss(
        self,
        out: LatentOutput,
        x_clean: torch.Tensor,
        state: Any,
        *,
        beta_override: float,
    ) -> dict[str, torch.Tensor]:
        loss_fn = getattr(state, "_loss_fn", None) if state is not None else None
        if isinstance(loss_fn, VAELoss):
            return loss_fn(out, x_clean, beta=beta_override)
        return VAELoss(beta=self.beta, recon_type=self.recon_type)(
            out, x_clean, beta=beta_override
        )

    def training_step(self, batch: Any, state: Any) -> StepOutput:
        x_clean = batch[0] if isinstance(batch, (tuple, list)) else batch
        out = self(x_clean)

        eff_beta: float | None = None
        if state is not None:
            artifacts = getattr(state, "eval_artifacts", None)
            if isinstance(artifacts, dict) and "effective_beta" in artifacts:
                eff_beta = float(artifacts["effective_beta"])
        if eff_beta is None:
            epoch = getattr(state, "epoch", None) if state is not None else None
            eff_beta = self.effective_beta(epoch)

        res = self._compute_vae_loss(out, x_clean, state, beta_override=eff_beta)
        return StepOutput(
            loss=res["loss"],
            metrics={
                "train_loss": float(res["loss"].detach().item()),
                "train_recon_loss": float(res["recon_loss"].detach().item()),
                "train_kl": float(res["kl_loss"].detach().item()),
                "effective_beta": float(eff_beta),
            },
        )

    def validation_step(self, batch: Any, state: Any) -> StepOutput:
        x_clean = batch[0] if isinstance(batch, (tuple, list)) else batch
        out = self(x_clean)
        res = self._compute_vae_loss(out, x_clean, state, beta_override=1.0)
        assert out.mu is not None and out.logvar is not None and out.x_recon is not None
        return StepOutput(
            loss=res["neg_elbo_beta1"],
            metrics={"val_loss": float(res["neg_elbo_beta1"].detach().item())},
            artifacts={
                "x_recon": out.x_recon.detach(),
                "x_true": x_clean.detach(),
                "mu": out.mu.detach(),
                "logvar": out.logvar.detach(),
                "latents": out.mu.detach(),
            },
        )


__all__ = ["ConvVAE"]
