"""Stateful reconstruction and latent-space diagnostic metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from madgan.core.registry import METRICS
from madgan.metrics.base import Metric


@METRICS.register("reconstruction_mse")
class ReconstructionMSEMetric(Metric):
    """Exact element-weighted per-pixel MSE across batches."""

    def __init__(self, key: str = "val_mse") -> None:
        self.key = str(key)
        self._total_se: float = 0.0
        self._total_elems: int = 0

    def reset(self) -> None:
        self._total_se = 0.0
        self._total_elems = 0

    def update(self, x_recon: torch.Tensor, x_true: torch.Tensor) -> None:
        with torch.no_grad():
            se = float(F.mse_loss(x_recon.detach(), x_true.detach(), reduction="sum").item())
        self._total_se += se
        self._total_elems += int(x_true.numel())

    def compute(self) -> dict[str, float]:
        mse = self._total_se / float(max(1, self._total_elems))
        return {self.key: float(mse)}


@METRICS.register("active_units")
class ActiveUnitsMetric(Metric):
    """Counts latent dimensions whose posterior mean variance exceeds ``var_threshold``."""

    def __init__(self, var_threshold: float = 0.01) -> None:
        self.var_threshold = float(var_threshold)
        self._latents: list[np.ndarray] = []

    def reset(self) -> None:
        self._latents.clear()

    def update(self, latents: torch.Tensor | np.ndarray) -> None:
        if isinstance(latents, torch.Tensor):
            arr = latents.detach().cpu().numpy()
        else:
            arr = np.asarray(latents)
        self._latents.append(arr)

    def compute(self) -> dict[str, Any]:
        if not self._latents:
            return {"active_units": 0, "latent_dim": 0, "active_unit_ratio": 0.0}
        z_all = np.concatenate(self._latents, axis=0)
        z_var = np.var(z_all, axis=0)
        active = int(np.sum(z_var > self.var_threshold))
        latent_dim = int(z_all.shape[1])
        return {
            "active_units": active,
            "latent_dim": latent_dim,
            "active_unit_ratio": float(active / max(1, latent_dim)),
        }


@METRICS.register("vae_elbo")
class VAEELBOMetric(Metric):
    """Exact sample-weighted per-image reconstruction, KL, and beta=1 negative ELBO."""

    def __init__(self, recon_type: str = "mse") -> None:
        if recon_type not in ("mse", "bce"):
            raise ValueError(f"recon_type must be 'mse' or 'bce', got {recon_type!r}")
        self.recon_type = str(recon_type)
        self._recon_sum: float = 0.0
        self._kl_sum: float = 0.0
        self._count: int = 0

    def reset(self) -> None:
        self._recon_sum = 0.0
        self._kl_sum = 0.0
        self._count = 0

    def update(
        self,
        step_out_or_recon: Any,
        x_true: torch.Tensor | None = None,
        mu: torch.Tensor | None = None,
        logvar: torch.Tensor | None = None,
    ) -> None:
        if x_true is None and hasattr(step_out_or_recon, "artifacts"):
            art = step_out_or_recon.artifacts
            x_recon = art["x_recon"]
            x_true = art["x_true"]
            mu = art["mu"]
            logvar = art["logvar"]
        else:
            x_recon = step_out_or_recon

        if x_true is None or mu is None or logvar is None:
            raise ValueError("VAEELBOMetric.update requires x_recon, x_true, mu, and logvar.")

        with torch.no_grad():
            xr = x_recon.detach()
            xt = x_true.detach()
            if self.recon_type == "mse":
                r_sum = float(F.mse_loss(xr, xt, reduction="sum").item())
            else:
                r_sum = float(
                    F.binary_cross_entropy(
                        xr.clamp(1e-6, 1.0 - 1e-6), xt, reduction="sum"
                    ).item()
                )
            kl_sum = float(
                (-0.5 * (1.0 + logvar.detach() - mu.detach().pow(2) - logvar.detach().exp())).sum().item()
            )
        self._recon_sum += r_sum
        self._kl_sum += kl_sum
        self._count += int(xt.shape[0])

    def compute(self) -> dict[str, float]:
        denom = float(max(1, self._count))
        avg_recon = self._recon_sum / denom
        avg_kl = self._kl_sum / denom
        return {
            "val_recon_loss": float(avg_recon),
            "val_kl": float(avg_kl),
            "val_neg_elbo_beta1": float(avg_recon + avg_kl),
        }


__all__ = ["ActiveUnitsMetric", "ReconstructionMSEMetric", "VAEELBOMetric"]
