"""Unified tqdm and console progress callback for all model families."""

from __future__ import annotations

import time
from typing import Any

from madgan.core.types import TrainState
from madgan.engine.callbacks.base import Callback

try:
    from tqdm.auto import tqdm as _tqdm
except ImportError:
    _tqdm = None


def _format_eta(seconds: float) -> str:
    secs = max(0, int(round(seconds)))
    mins, rem = divmod(secs, 60)
    hrs, mins = divmod(mins, 60)
    return f"{hrs:d}:{mins:02d}:{rem:02d}" if hrs else f"{mins:02d}:{rem:02d}"


class ProgressCallback(Callback):
    """Displays progress bars and per-evaluation metric summaries."""

    priority: int = 50

    def __init__(self, verbose: bool = True, run_id: str | None = None) -> None:
        self.verbose = bool(verbose)
        self.run_id = run_id
        self._bar: Any = None
        self._start_wall: float = 0.0
        self._start_val: int = 0

    def _write(self, msg: str) -> None:
        if not self.verbose:
            return
        if _tqdm is not None:
            _tqdm.write(msg)
        else:
            print(msg, flush=True)

    def on_train_begin(self, trainer: Any, model: Any, state: TrainState) -> None:
        label = self.run_id or type(model).__name__
        if state.stop_training:
            self._write(f"[{label}] Already completed (done.json) — skipping")
            return
        self._start_wall = time.perf_counter()
        if _tqdm is not None and self.verbose:
            if trainer._active_max_steps is not None:
                self._start_val = int(state.global_step)
                self._bar = _tqdm(
                    total=int(trainer._active_max_steps),
                    initial=self._start_val,
                    desc=label,
                    unit="step",
                    leave=True,
                )
            elif trainer._active_max_epochs is not None:
                self._start_val = int(state.epoch)
                self._bar = _tqdm(
                    total=int(trainer._active_max_epochs),
                    initial=self._start_val,
                    desc=label,
                    unit="ep",
                    leave=True,
                )

    def on_eval_end(
        self,
        trainer: Any,
        model: Any,
        state: TrainState,
        val_metrics: dict[str, Any],
    ) -> None:
        del model
        if not self.verbose:
            return
        if self._bar is not None:
            if trainer._active_max_steps is not None:
                delta = int(state.global_step) - self._bar.n
                if delta > 0:
                    self._bar.update(delta)
            elif trainer._active_max_epochs is not None:
                delta = int(state.epoch) - self._bar.n
                if delta > 0:
                    self._bar.update(delta)
            postfix = {
                k: (f"{v:.4f}" if isinstance(v, float) else str(v))
                for k, v in val_metrics.items()
                if k != "confusion_matrix"
            }
            self._bar.set_postfix(postfix, refresh=False)
        else:
            label = self.run_id or "train"
            parts = [
                f"{k}={v:.5f}" if isinstance(v, float) else f"{k}={v}"
                for k, v in val_metrics.items()
                if k != "confusion_matrix"
            ]
            self._write(
                f"[{label}] ep={state.epoch} step={state.global_step} | " + " | ".join(parts)
            )

    def _close_bar(self) -> None:
        if self._bar is not None:
            try:
                self._bar.close()
            finally:
                self._bar = None

    def on_interrupt(self, trainer: Any, model: Any, state: TrainState) -> None:
        del trainer, model, state
        self._close_bar()

    def on_exception(
        self,
        trainer: Any,
        model: Any,
        state: TrainState,
        exc: BaseException,
    ) -> None:
        del trainer, model, state, exc
        self._close_bar()

    def on_train_end(self, trainer: Any, model: Any, state: TrainState) -> None:
        del trainer, model, state
        self._close_bar()


__all__ = ["ProgressCallback", "_format_eta"]
