"""Abstract Template-Method base trainer with Dependency Injection and crash-safe resume."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from src.engine.tracker import RunTracker, detect_hardware_info
from src.models.autoencoder import count_parameters
from src.utils.checkpoint import (
    build_checkpoint_payload,
    check_run_status,
    get_run_paths,
    load_checkpoint,
    register_checkpoint,
    save_epoch_state,
    sha256_file,
    update_peak_gpu_bytes,
)
from src.utils.seed import set_rng_state


class BaseTrainer(ABC):
    """Shared training-engine lifecycle injected with model, loss, optimizer, and scheduler."""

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
        run_dir: str | Path,
        checkpoints_csv: str | Path | None = None,
        checkpoint_extra: dict[str, Any] | None = None,
        results_root: str | Path | None = None,
    ) -> None:
        self.model = model
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.loaders = loaders
        self.tracker = tracker
        self.cfg = cfg
        self.device = device
        self.run_dir = Path(run_dir)
        self.checkpoints_csv = Path(checkpoints_csv) if checkpoints_csv is not None else None
        self.checkpoint_extra = dict(checkpoint_extra) if checkpoint_extra else {}
        self.results_root = Path(results_root) if results_root is not None else None

    def _relative_to_results(self, path: Path) -> str:
        if self.results_root is not None:
            try:
                return str(path.resolve().relative_to(self.results_root.resolve()))
            except ValueError:
                return str(path)
        return str(path)

    def _build_extra_metadata(self) -> dict[str, Any]:
        return {
            "run_id": self.tracker.run_id,
            "task": self.cfg["task"],
            "model_config": dict(self.cfg["model"]),
            **self.checkpoint_extra,
        }

    def _init_or_resume(self) -> tuple[str, dict[str, Any]]:
        """Check ``done.json`` / ``last.pt``, restore state on resume, and start tracker."""
        status, payload = check_run_status(self.run_dir)
        if status == "done":
            return "done", payload

        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)

        state: dict[str, Any] = {
            "epoch": 0,
            "global_step": 0,
            "best_val": float("inf"),
            "no_improve_evals": 0,
            "history": [],
            "prev_time_sec": 0.0,
            "prev_peak_gpu_bytes": 0,
        }

        if status == "resume":
            ckpt = load_checkpoint(payload)
            self.model.load_state_dict(ckpt["model_state_dict"])
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            if self.scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
                self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            state = {
                "epoch": int(ckpt["epoch"]),
                "global_step": int(ckpt["global_step"]),
                "best_val": float(ckpt["best_val"]),
                "no_improve_evals": int(ckpt["no_improve_epochs"]),
                "history": list(ckpt["history"]),
                "prev_time_sec": float(ckpt["total_train_time_sec"]),
                "prev_peak_gpu_bytes": int(ckpt["peak_gpu_mem_bytes"]),
            }
            set_rng_state(ckpt.get("rng_state"))
            train_loader = self.loaders.get("train")
            gen = getattr(train_loader, "generator", None)
            gen_state = ckpt.get("train_loader_generator_state")
            if gen is not None and gen_state is not None:
                gen.set_state(gen_state)

        encoder_params = (
            count_parameters(self.model.encoder) if hasattr(self.model, "encoder") else None
        )
        self.tracker.start(
            hardware_info=detect_hardware_info(self.device),
            num_params=count_parameters(self.model),
            encoder_params=encoder_params,
        )
        return status, state

    def _save_state(
        self,
        epoch: int,
        global_step: int,
        best_val: float,
        no_improve_evals: int,
        history: list[dict[str, Any]],
        total_time_sec: float,
        prev_peak_gpu_bytes: int,
        is_best: bool,
    ) -> int:
        """Persist ``last.pt``, ``history.csv``, optional ``best.pt``, and update ``RunTracker``."""
        peak_gpu_bytes = update_peak_gpu_bytes(prev_peak_gpu_bytes, device=self.device)
        run_paths = get_run_paths(self.run_dir)
        is_finite_best = math.isfinite(float(best_val))
        save_best = bool(is_finite_best and (is_best or not run_paths["best_pt"].exists()))

        payload = build_checkpoint_payload(
            model=self.model,
            optimizer=self.optimizer,
            epoch=epoch,
            global_step=global_step,
            best_val=best_val,
            no_improve_epochs=no_improve_evals,
            history=history,
            total_train_time_sec=total_time_sec,
            peak_gpu_mem_bytes=peak_gpu_bytes,
            scheduler=self.scheduler,
            extra=self._build_extra_metadata(),
        )
        train_loader = self.loaders.get("train")
        gen = getattr(train_loader, "generator", None)
        if gen is not None:
            payload["train_loader_generator_state"] = gen.get_state()
        save_epoch_state(self.run_dir, payload, is_best=save_best)

        latest = history[-1] if history else None
        self.tracker.update(
            total_train_time_sec=round(float(total_time_sec), 3),
            peak_gpu_mem_mb=round(peak_gpu_bytes / (1024.0 * 1024.0), 2),
            history_summary={"num_entries": len(history), "latest": latest},
        )
        return peak_gpu_bytes

    def _reload_best_weights(self) -> Path | None:
        best_pt = get_run_paths(self.run_dir)["best_pt"]
        if best_pt.exists():
            ckpt = load_checkpoint(best_pt)
            self.model.load_state_dict(ckpt["model_state_dict"])
            return best_pt
        return None

    def _register_best_checkpoint(
        self,
        val_metric_name: str,
        val_metric_value: float,
        split_regime: str = "100pct",
        checkpoint_id: str | None = None,
    ) -> tuple[str | None, str | None]:
        best_pt = get_run_paths(self.run_dir)["best_pt"]
        if not best_pt.exists():
            return None, None

        digest = sha256_file(best_pt)
        if self.checkpoints_csv is not None:
            rel_path = self._relative_to_results(best_pt)
            seed_val = self.cfg.get("seed", self.cfg["splits"]["base_train_seed"])
            ckpt_id = checkpoint_id or f"{self.cfg['run_id']}_{split_regime}_seed{seed_val}"
            register_checkpoint(
                self.checkpoints_csv,
                {
                    "checkpoint_id": ckpt_id,
                    "run_id": self.tracker.run_id,
                    "model_type": self.cfg["model"]["type"],
                    "split_regime": split_regime,
                    "seed": seed_val,
                    "drive_rel_path": rel_path,
                    "sha256": digest,
                    "val_metric_name": val_metric_name,
                    "val_metric_value": round(float(val_metric_value), 6),
                },
            )
        return str(best_pt), digest

    @abstractmethod
    def train_step(self, batch: Any) -> dict[str, torch.Tensor]:
        """Execute one optimization step and return a scalar metrics dict containing ``'loss'``."""

    @abstractmethod
    def evaluate_val(self) -> dict[str, float]:
        """Evaluate current model weights on the clean validation split."""

    @abstractmethod
    def fit(self, **kwargs: Any) -> dict[str, Any]:
        """Run or resume training until completion or interrupt."""
