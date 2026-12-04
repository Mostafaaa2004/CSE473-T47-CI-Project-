"""Loss modules and open LOSSES registry."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from madgan.core.registry import LOSSES
from madgan.core.types import LatentOutput


@LOSSES.register("ae_mse")
class AELoss(nn.Module):
    """Per-pixel MSE reconstruction loss on [0, 1] images."""

    def __init__(self, reduction: str = "mean") -> None:
        super().__init__()
        self.reduction = str(reduction)
        self.mse = nn.MSELoss(reduction=self.reduction)

    def forward(
        self,
        outputs: LatentOutput | dict[str, torch.Tensor] | torch.Tensor,
        targets: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if isinstance(outputs, LatentOutput):
            recon = outputs.x_recon
        elif isinstance(outputs, dict):
            recon = outputs["x_recon"]
        else:
            recon = outputs
        loss = self.mse(recon, targets)
        return {"loss": loss, "recon_loss": loss}


@LOSSES.register("cross_entropy")
class CrossEntropyLossWrapper(nn.Module):
    """Classification loss matching the standardized dict-return contract."""

    def __init__(self) -> None:
        super().__init__()
        self.ce = nn.CrossEntropyLoss()

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        loss = self.ce(logits, targets)
        return {"loss": loss}


def build_loss(loss_cfg: dict[str, Any] | str | None) -> nn.Module:
    """Instantiate a registered loss module from a config dict or name."""
    if loss_cfg is None:
        return LOSSES.build("ae_mse")
    if isinstance(loss_cfg, str):
        return LOSSES.build(loss_cfg)
    cfg = dict(loss_cfg)
    cfg.setdefault("type", "ae_mse")
    return LOSSES.build(cfg)


__all__ = ["AELoss", "CrossEntropyLossWrapper", "build_loss"]
