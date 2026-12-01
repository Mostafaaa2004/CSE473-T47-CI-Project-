"""Abstract Template-Method base trainer with Dependency Injection."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch
import torch.nn as nn

from src.engine.tracker import RunTracker


class BaseTrainer(ABC):
    """Shared training-engine interface injected with model, loss, optimizer, and scheduler."""

    def __init__(
        self,
        model: nn.Module,
        loss_fn: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None,
        loaders: dict[str, Any],
        tracker: RunTracker,
        cfg: dict[str, Any],
        device: torch.device,
    ) -> None:
        self.model = model
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.loaders = loaders
        self.tracker = tracker
        self.cfg = cfg
        self.device = device

    @abstractmethod
    def train_step(self, batch: Any) -> dict[str, torch.Tensor]:
        """Execute one optimization step and return a scalar metrics dict containing ``'loss'``."""

    @abstractmethod
    def evaluate_val(self) -> dict[str, float]:
        """Evaluate current model weights on the clean validation split."""

    def fit(self) -> dict[str, Any]:
        """Run or resume the training loop (implemented in ``feat/engine-and-evaluate``)."""
        raise NotImplementedError(
            "Trainer.fit() execution loop will be implemented on branch feat/engine-and-evaluate."
        )
