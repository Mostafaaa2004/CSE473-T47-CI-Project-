"""Loss modules returning scalar-dict outputs for trainers."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


class AELoss(nn.Module):
    """Per-pixel MSE reconstruction loss on [0, 1] images."""

    def __init__(self, reduction: str = "mean") -> None:
        super().__init__()
        self.reduction = reduction
        self.mse = nn.MSELoss(reduction=reduction)

    def forward(
        self, outputs: dict[str, torch.Tensor], targets: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        recon = outputs["x_recon"]
        loss = self.mse(recon, targets)
        return {"loss": loss, "recon_loss": loss}


class CrossEntropyLossWrapper(nn.Module):
    """Classification loss matching the standardized dict-return contract."""

    def __init__(self) -> None:
        super().__init__()
        self.ce = nn.CrossEntropyLoss()

    def forward(
        self, logits: torch.Tensor, targets: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        loss = self.ce(logits, targets)
        return {"loss": loss}


def build_loss(loss_cfg: dict[str, Any]) -> nn.Module:
    """Instantiate a loss module from YAML config."""
    loss_type = loss_cfg.get("type", "ae_mse")
    if loss_type == "ae_mse":
        return AELoss(reduction=str(loss_cfg.get("reduction", "mean")))
    if loss_type == "cross_entropy":
        return CrossEntropyLossWrapper()
    raise ValueError(f"Unknown loss type: {loss_type!r}")
