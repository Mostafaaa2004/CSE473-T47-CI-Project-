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


__all__ = ["ActiveUnitsMetric", "ReconstructionMSEMetric"]
