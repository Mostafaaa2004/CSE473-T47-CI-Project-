"""Linear KL warm-up (annealing) callback registered in CALLBACKS."""

from __future__ import annotations

from typing import Any

from madgan.core.registry import CALLBACKS
from madgan.core.types import TrainState
from madgan.engine.callbacks.base import Callback


@CALLBACKS.register("kl_warmup")
class KLWarmupCallback(Callback):
    """Linearly ramps effective KL beta from 0 to ``target_beta`` over ``warmup_epochs``."""

    priority: int = 15

    def __init__(
        self,
        target_beta: float = 1.0,
        warmup_epochs: int = 10,
    ) -> None:
        self.target_beta = float(target_beta)
        self.warmup_epochs = max(0, int(warmup_epochs))
        self.current_beta: float = (
            0.0 if self.warmup_epochs > 0 else float(target_beta)
        )

    def compute_beta(self, epoch: int) -> float:
        """Compute linearly annealed beta for 1-indexed ``epoch``."""
        if self.warmup_epochs <= 0:
            return self.target_beta
        progress = min(1.0, max(1, int(epoch)) / float(self.warmup_epochs))
        return self.target_beta * progress

    def state_dict(self) -> dict[str, Any]:
        return {"current_beta": float(self.current_beta)}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if "current_beta" in state:
            self.current_beta = float(state["current_beta"])

    def on_epoch_begin(self, trainer: Any, model: Any, state: TrainState) -> None:
        del trainer, model
        beta = self.compute_beta(state.epoch)
        self.current_beta = beta
        state.eval_artifacts["effective_beta"] = beta
        loss_fn = getattr(state, "_loss_fn", None)
        if loss_fn is not None and hasattr(loss_fn, "current_beta"):
            loss_fn.current_beta = beta


__all__ = ["KLWarmupCallback"]
