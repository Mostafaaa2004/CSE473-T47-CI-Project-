"""Base Callback contract with lifecycle hooks and optional state serialization."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from madgan.core.types import StepOutput, TrainState


class Callback:
    """Base lifecycle hook interface for decoupled training engineering concerns."""

    priority: int = 50

    @property
    def state_key(self) -> str:
        """Unique key used by ``Checkpointer`` when saving/restoring callback state."""
        return type(self).__name__

    def state_dict(self) -> dict[str, Any]:
        """Return JSON/torch-serializable internal callback state (empty if stateless)."""
        return {}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore internal callback state from ``Checkpointer``."""
        del state

    def on_train_begin(self, trainer: Any, model: Any, state: TrainState) -> None:
        pass

    def on_epoch_begin(self, trainer: Any, model: Any, state: TrainState) -> None:
        pass

    def on_step_begin(self, trainer: Any, model: Any, state: TrainState) -> None:
        pass

    def on_step_end(
        self,
        trainer: Any,
        model: Any,
        state: TrainState,
        step_output: StepOutput,
    ) -> None:
        pass

    def on_eval_begin(self, trainer: Any, model: Any, state: TrainState) -> None:
        pass

    def on_eval_end(
        self,
        trainer: Any,
        model: Any,
        state: TrainState,
        val_metrics: dict[str, Any],
    ) -> None:
        pass

    def on_epoch_end(self, trainer: Any, model: Any, state: TrainState) -> None:
        pass

    def on_interrupt(self, trainer: Any, model: Any, state: TrainState) -> None:
        pass

    def on_exception(
        self,
        trainer: Any,
        model: Any,
        state: TrainState,
        exc: BaseException,
    ) -> None:
        pass

    def on_train_end(self, trainer: Any, model: Any, state: TrainState) -> None:
        pass


__all__ = ["Callback"]
