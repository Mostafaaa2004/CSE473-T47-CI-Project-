"""Resumable early-stopping callback setting ``state.stop_training = True``."""

from __future__ import annotations

import math
from typing import Any

from madgan.core.types import TrainState
from madgan.engine.callbacks.base import Callback


class EarlyStoppingCallback(Callback):
    """Stop training when ``monitor`` fails to improve for ``patience_evals`` checks."""

    priority: int = 10

    def __init__(
        self,
        monitor: str = "val_loss",
        *,
        mode: str = "min",
        patience_evals: int = 7,
        min_delta: float = 1e-4,
    ) -> None:
        if mode not in ("min", "max"):
            raise ValueError(f"mode must be 'min' or 'max', got {mode!r}")
        self.monitor = str(monitor)
        self.mode = str(mode)
        self.patience_evals = int(patience_evals)
        self.min_delta = float(min_delta)
        self.best_score: float = float("inf") if self.mode == "min" else float("-inf")
        self.no_improve_evals: int = 0

    def state_dict(self) -> dict[str, Any]:
        return {
            "best_score": float(self.best_score),
            "no_improve_evals": int(self.no_improve_evals),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if "best_score" in state:
            self.best_score = float(state["best_score"])
        if "no_improve_evals" in state:
            self.no_improve_evals = int(state["no_improve_evals"])

    def _is_improvement(self, value: float) -> bool:
        if not math.isfinite(value):
            return False
        if not math.isfinite(self.best_score):
            return True
        if self.mode == "min":
            return value < (self.best_score - self.min_delta)
        return value > (self.best_score + self.min_delta)

    def on_eval_end(
        self,
        trainer: Any,
        model: Any,
        state: TrainState,
        val_metrics: dict[str, Any],
    ) -> None:
        del trainer, model
        if self.monitor not in val_metrics:
            return
        current = float(val_metrics[self.monitor])
        if self._is_improvement(current):
            self.best_score = current
            self.no_improve_evals = 0
        else:
            self.no_improve_evals += 1

        state.no_improve_evals = self.no_improve_evals
        if self.no_improve_evals >= self.patience_evals:
            state.stop_training = True


__all__ = ["EarlyStoppingCallback"]
