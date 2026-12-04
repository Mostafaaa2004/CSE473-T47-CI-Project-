"""Crash-safe checkpointing and resume callback."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from madgan.core.types import TrainState
from madgan.engine.callbacks.base import Callback
from madgan.engine.checkpoint import (
    Checkpointer,
    check_run_status,
    get_run_paths,
    mark_run_done,
    update_peak_gpu_bytes,
)


class CheckpointCallback(Callback):
    """Persists ``last.pt``, ``best.pt``, ``history.csv``, ``done.json``, and ``checkpoints.csv``."""

    priority: int = 20

    def __init__(
        self,
        run_dir: str | Path,
        *,
        monitor: str = "val_loss",
        mode: str = "min",
        min_delta: float = 0.0,
        checkpoints_csv: str | Path | None = None,
        results_root: str | Path | None = None,
        split_regime: str = "100pct",
        checkpoint_id: str | None = None,
        run_id: str | None = None,
        model_type: str | None = None,
        seed: int = 47,
        register_on_done: bool = True,
        extra: dict[str, Any] | None = None,
    ) -> None:
        if mode not in ("min", "max"):
            raise ValueError(f"mode must be 'min' or 'max', got {mode!r}")
        self.run_dir = Path(run_dir)
        self.monitor = str(monitor)
        self.mode = str(mode)
        self.min_delta = float(min_delta)
        self.split_regime = str(split_regime)
        self.checkpoint_id = checkpoint_id
        self.run_id = run_id
        self.model_type = model_type
        self.seed = int(seed)
        self.register_on_done = bool(register_on_done)
        self.extra = dict(extra) if extra else {}

        self.checkpointer = Checkpointer(
            self.run_dir,
            checkpoints_csv=checkpoints_csv,
            results_root=results_root,
        )
        self.best_score: float = float("inf") if self.mode == "min" else float("-inf")
        self.resumed: bool = False
        self.skipped_done: bool = False
        self.done_summary: dict[str, Any] | None = None

    def state_dict(self) -> dict[str, Any]:
        return {"best_score": float(self.best_score)}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if "best_score" in state:
            self.best_score = float(state["best_score"])

    def _is_improvement(self, value: float) -> bool:
        if not math.isfinite(value):
            return False
        if not math.isfinite(self.best_score):
            return True
        if self.mode == "min":
            return value < (self.best_score - self.min_delta)
        return value > (self.best_score + self.min_delta)

    def on_train_begin(self, trainer: Any, model: Any, state: TrainState) -> None:
        state.monitor_name = self.monitor
        state.monitor_mode = self.mode
        state.best_metric = self.best_score

        status, payload = check_run_status(self.run_dir)
        if status == "done":
            self.skipped_done = True
            self.done_summary = dict(payload)
            state.stop_training = True
            trainer._skip_completed_summary = dict(payload)
            return

        if status == "resume":
            self.resumed = True
            self.checkpointer.restore(
                model=model,
                optimizers=state.optimizers,
                schedulers=state.schedulers,
                callbacks=trainer.callbacks,
                state=state,
                train_loader=trainer._train_loader,
            )
            state.best_metric = self.best_score

    def on_eval_end(
        self,
        trainer: Any,
        model: Any,
        state: TrainState,
        val_metrics: dict[str, Any],
    ) -> None:
        val = float(val_metrics.get(self.monitor, float("nan")))
        is_best = self._is_improvement(val)
        if is_best:
            self.best_score = val
            state.best_metric = val

        state.peak_gpu_bytes = update_peak_gpu_bytes(
            state.peak_gpu_bytes,
            device=trainer.device,
        )
        self.checkpointer.save(
            model=model,
            optimizers=state.optimizers,
            schedulers=state.schedulers,
            callbacks=trainer.callbacks,
            state=state,
            train_loader=trainer._train_loader,
            is_best=is_best,
            extra=self.extra,
        )

    def on_train_end(self, trainer: Any, model: Any, state: TrainState) -> None:
        if self.skipped_done or getattr(trainer, "_was_interrupted", False):
            return

        best_pt = self.checkpointer.load_best_weights(model)
        val_metrics = trainer._evaluate_val_loader(model, trainer._val_loader, state)
        inf_stats = trainer._measure_inference(model, trainer._val_loader)
        state.peak_gpu_bytes = update_peak_gpu_bytes(
            state.peak_gpu_bytes,
            device=trainer.device,
        )
        peak_gpu_mb = round(state.peak_gpu_bytes / (1024.0 * 1024.0), 2)

        run_id = self.run_id or self.run_dir.name
        model_type = self.model_type or type(model).__name__
        ckpt_id = self.checkpoint_id or f"{run_id}_{self.split_regime}_seed{self.seed}"
        reg_metric_name = self.monitor
        reg_metric_val = float(val_metrics.get(reg_metric_name, state.best_metric))

        best_pt_path: str | None = None
        best_sha: str | None = None
        if self.register_on_done:
            best_pt_path, best_sha = self.checkpointer.register_best(
                checkpoint_id=ckpt_id,
                run_id=run_id,
                model_type=model_type,
                split_regime=self.split_regime,
                seed=self.seed,
                val_metric_name=reg_metric_name,
                val_metric_value=reg_metric_val,
            )
        elif best_pt is not None and best_pt.exists():
            from madgan.core.io import sha256_file

            best_pt_path = str(best_pt)
            best_sha = sha256_file(best_pt)

        num_params = (
            int(model.num_parameters())
            if hasattr(model, "num_parameters")
            else sum(p.numel() for p in model.parameters())
        )
        best_rel = (
            self.checkpointer._relative_to_results(Path(best_pt_path))
            if best_pt_path is not None
            else None
        )

        clean_val = {
            k: v for k, v in val_metrics.items() if k != "confusion_matrix"
        }
        summary: dict[str, Any] = {
            "run_id": run_id,
            "model_type": model_type,
            "split_regime": self.split_regime,
            "seed": self.seed,
            "num_params": num_params,
            "epochs_completed": int(state.epoch),
            "steps_completed": int(state.global_step),
            "total_train_time_sec": round(float(state.total_train_time_sec), 3),
            "peak_gpu_mem_mb": peak_gpu_mb,
            "inference_ms_per_img": inf_stats["ms_per_image"],
            "best_metric_name": self.monitor,
            "best_metric_value": float(self.best_score)
            if math.isfinite(self.best_score)
            else float(reg_metric_val),
            "val_metrics": clean_val,
            "best_checkpoint_id": ckpt_id if best_pt_path is not None else None,
            "best_checkpoint_path": best_pt_path,
            "best_checkpoint_rel_path": best_rel,
            "best_checkpoint_sha256": best_sha,
        }
        if "val_mse" in clean_val:
            summary["best_val_mse"] = float(clean_val["val_mse"])
        if "val_loss" in clean_val:
            summary["val_loss"] = float(clean_val["val_loss"])
        if "val_kl" in clean_val:
            summary["val_kl"] = float(clean_val["val_kl"])
        if "val_neg_elbo_beta1" in clean_val:
            summary["val_neg_elbo_beta1"] = float(clean_val["val_neg_elbo_beta1"])
        if "val_recon_loss" in clean_val:
            summary["val_recon_loss"] = float(clean_val["val_recon_loss"])
        if hasattr(model, "beta"):
            summary["beta"] = float(getattr(model, "beta"))
        if hasattr(model, "kl_warmup_epochs"):
            summary["kl_warmup_epochs"] = int(getattr(model, "kl_warmup_epochs"))
        if "val_top1_acc" in clean_val:
            summary["val_top1_acc"] = float(clean_val["val_top1_acc"])
        if "val_macro_f1" in clean_val:
            summary["val_macro_f1"] = float(clean_val["val_macro_f1"])
        if "latent_dim" in clean_val:
            summary["latent_dim"] = int(clean_val["latent_dim"])

        mark_run_done(self.run_dir, summary)
        trainer._final_checkpoint_path = best_pt_path
        trainer._final_checkpoint_sha256 = best_sha
        trainer._final_val_metrics = clean_val
        trainer._final_inf_ms = inf_stats["ms_per_image"]
        trainer._final_summary = summary


__all__ = ["CheckpointCallback", "get_run_paths"]
