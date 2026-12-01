"""Autoencoder trainer skeleton (ConvAE and future ConvVAE)."""

from __future__ import annotations

from typing import Any

import torch

from src.engine.base_trainer import BaseTrainer


class AETrainer(BaseTrainer):
    """Training and validation contract for BaseAutoencoder subclasses."""

    def train_step(self, batch: Any) -> dict[str, torch.Tensor]:
        """Run one forward/backward AE step (implemented in ``feat/engine-and-evaluate``)."""
        raise NotImplementedError(
            "AETrainer.train_step() will be implemented on branch feat/engine-and-evaluate."
        )

    def evaluate_val(self) -> dict[str, float]:
        """Evaluate clean VAL reconstruction MSE and active units (``feat/engine-and-evaluate``)."""
        raise NotImplementedError(
            "AETrainer.evaluate_val() will be implemented on branch feat/engine-and-evaluate."
        )
