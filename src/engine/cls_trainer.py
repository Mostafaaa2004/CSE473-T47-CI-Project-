"""Classifier and probe trainer skeleton with step-based early stopping."""

from __future__ import annotations

from typing import Any

import torch

from src.engine.base_trainer import BaseTrainer


class ClsTrainer(BaseTrainer):
    """Training and validation contract for probes and image classifiers."""

    def train_step(self, batch: Any) -> dict[str, torch.Tensor]:
        """Run one classifier optimization step (implemented in ``feat/engine-and-evaluate``)."""
        raise NotImplementedError(
            "ClsTrainer.train_step() will be implemented on branch feat/engine-and-evaluate."
        )

    def evaluate_val(self) -> dict[str, float]:
        """Evaluate VAL loss, Top-1 accuracy, and macro-F1 (``feat/engine-and-evaluate``)."""
        raise NotImplementedError(
            "ClsTrainer.evaluate_val() will be implemented on branch feat/engine-and-evaluate."
        )
