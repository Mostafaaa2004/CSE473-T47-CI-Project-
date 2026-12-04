"""Callback bridging Trainer lifecycle events to ``RunTracker`` JSON records."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from madgan.core.types import TrainState
from madgan.engine.callbacks.base import Callback
from madgan.engine.tracker import RunTracker, detect_hardware_info


class RunRecordCallback(Callback):
    """Persists self-describing run records in ``results/runs/<run_id>.json``."""

    priority: int = 80

    def __init__(
        self,
        runs_dir: str | Path,
        run_id: str,
        task: str,
        config: dict[str, Any],
        *,
        member: str | None = None,
        model_type: str | None = None,
        suite_id: str | None = None,
        split_regime: str = "100pct",
        study_role: str | None = None,
        is_ceiling: bool = False,
        selection_metric: str | None = None,
        selection_mode: str | None = None,
    ) -> None:
        self.tracker = RunTracker(
            run_id=run_id,
            task=task,
            config=config,
            runs_dir=runs_dir,
            member=member,
            model_type=model_type,
            suite_id=suite_id,
            split_regime=split_regime,
            study_role=study_role,
            is_ceiling=is_ceiling,
            selection_metric=selection_metric,
            selection_mode=selection_mode,
        )

    def on_train_begin(self, trainer: Any, model: Any, state: TrainState) -> None:
        if state.stop_training:
            return
        num_params = (
            int(model.num_parameters())
            if hasattr(model, "num_parameters")
            else sum(p.numel() for p in model.parameters())
        )
        encoder_params = None
        if hasattr(model, "encoder") and getattr(model, "encoder") is not None:
            enc = getattr(model, "encoder")
            encoder_params = sum(p.numel() for p in enc.parameters())
        self.tracker.start(
            hardware_info=detect_hardware_info(trainer.device),
            num_params=num_params,
            encoder_params=encoder_params,
        )

    def on_eval_end(
        self,
        trainer: Any,
        model: Any,
        state: TrainState,
        val_metrics: dict[str, Any],
    ) -> None:
        del trainer, model, val_metrics
        latest = state.history[-1] if state.history else None
        self.tracker.update(
            total_train_time_sec=round(float(state.total_train_time_sec), 3),
            peak_gpu_mem_mb=round(state.peak_gpu_bytes / (1024.0 * 1024.0), 2),
            history_summary={"num_entries": len(state.history), "latest": latest},
        )

    def on_interrupt(self, trainer: Any, model: Any, state: TrainState) -> None:
        del trainer, model
        self.tracker.interrupt(
            total_train_time_sec=round(float(state.total_train_time_sec), 3),
            peak_gpu_mem_mb=round(state.peak_gpu_bytes / (1024.0 * 1024.0), 2),
        )

    def on_exception(
        self,
        trainer: Any,
        model: Any,
        state: TrainState,
        exc: BaseException,
    ) -> None:
        del trainer, model, state
        self.tracker.fail(exc)

    def on_train_end(self, trainer: Any, model: Any, state: TrainState) -> None:
        del model
        if getattr(trainer, "_was_interrupted", False):
            return
        if getattr(trainer, "_skip_completed_summary", None) is not None:
            return

        val_metrics = getattr(trainer, "_final_val_metrics", None)
        if val_metrics is None and state.history:
            last = state.history[-1]
            val_metrics = {
                k: v for k, v in last.items() if k.startswith("val_") or k in ("active_units", "latent_dim", "active_unit_ratio")
            }

        self.tracker.finish(
            total_train_time_sec=round(float(state.total_train_time_sec), 3),
            peak_gpu_mem_mb=round(state.peak_gpu_bytes / (1024.0 * 1024.0), 2),
            inference_ms_per_img=getattr(trainer, "_final_inf_ms", None),
            best_checkpoint_path=getattr(trainer, "_final_checkpoint_path", None),
            best_checkpoint_sha256=getattr(trainer, "_final_checkpoint_sha256", None),
            val_metrics=val_metrics,
        )


__all__ = ["RunRecordCallback"]
