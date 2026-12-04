"""Unified Trainer supporting epoch- and step-based schedules, single/multi-optimizer loops, and callbacks."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch

from madgan.core.seed import set_seed
from madgan.core.types import RunResult, StepOutput, TrainState
from madgan.engine.callbacks.base import Callback
from madgan.engine.callbacks.checkpoint import CheckpointCallback
from madgan.engine.checkpoint import update_peak_gpu_bytes
from madgan.losses.reconstruction import build_loss
from madgan.metrics.classification import ClassificationMetrics
from madgan.metrics.reconstruction import ActiveUnitsMetric, ReconstructionMSEMetric
from madgan.optim.factories import build_optimizer, build_scheduler


def resolve_device(device: str | torch.device = "auto") -> torch.device:
    """Resolve ``'auto'`` to CUDA if available else CPU."""
    if isinstance(device, torch.device):
        return device
    if str(device).lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _move_to_device(batch: Any, device: torch.device) -> Any:
    if isinstance(batch, torch.Tensor):
        return batch.to(device, non_blocking=True)
    if isinstance(batch, tuple):
        return tuple(_move_to_device(x, device) for x in batch)
    if isinstance(batch, list):
        return [_move_to_device(x, device) for x in batch]
    if isinstance(batch, dict):
        return {k: _move_to_device(v, device) for k, v in batch.items()}
    return batch


def measure_inference_time(
    model: torch.nn.Module,
    loader: Any,
    device: torch.device,
    warmup_batches: int = 2,
) -> dict[str, float | int]:
    """Measure average forward-pass latency across a DataLoader."""
    was_training = bool(model.training)
    model.eval()
    total_images = 0
    elapsed_sec = 0.0

    try:
        with torch.no_grad():
            first_batch = next(iter(loader), None)
            if first_batch is None:
                return {"total_sec": 0.0, "ms_per_image": 0.0, "num_images": 0}

            first_xb = first_batch[0] if isinstance(first_batch, (tuple, list)) else first_batch
            first_xb = first_xb.to(device, non_blocking=True)
            for _ in range(max(0, int(warmup_batches))):
                _ = model(first_xb)
                if device.type == "cuda":
                    torch.cuda.synchronize()

            for batch in loader:
                xb = batch[0] if isinstance(batch, (tuple, list)) else batch
                xb = xb.to(device, non_blocking=True)

                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = model(xb)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                elapsed_sec += time.perf_counter() - t0
                total_images += int(xb.shape[0])
    finally:
        model.train(was_training)

    ms_per_image = (elapsed_sec * 1000.0 / total_images) if total_images > 0 else 0.0
    return {
        "total_sec": round(elapsed_sec, 6),
        "ms_per_image": round(ms_per_image, 6),
        "num_images": total_images,
    }


def _update_metric(metric: Any, artifacts: dict[str, Any], step_out: StepOutput) -> None:
    if isinstance(metric, ReconstructionMSEMetric):
        if "x_recon" in artifacts and "x_true" in artifacts:
            metric.update(artifacts["x_recon"], artifacts["x_true"])
        return
    if isinstance(metric, ActiveUnitsMetric):
        if "latents" in artifacts:
            metric.update(artifacts["latents"])
        return
    if isinstance(metric, ClassificationMetrics):
        if "logits" in artifacts and "targets" in artifacts:
            metric.update(artifacts["logits"], artifacts["targets"])
        return
    metric.update(step_out)


class Trainer:
    """One unified execution engine for AE, probes, classifiers, and future VAE/VAE-GAN."""

    def __init__(
        self,
        *,
        max_epochs: int | None = None,
        max_steps: int | None = None,
        eval_every_epochs: int | None = None,
        eval_every_steps: int | None = None,
        optimizer: Any | None = None,
        scheduler: Any | None = None,
        loss: Any | None = None,
        callbacks: list[Callback] | None = None,
        run_dir: str | Path | None = None,
        device: str | torch.device = "auto",
        stop_after_epoch: int | None = None,
        stop_after_steps: int | None = None,
        seed: int | None = None,
    ) -> None:
        self.max_epochs = int(max_epochs) if max_epochs is not None else None
        self.max_steps = int(max_steps) if max_steps is not None else None
        self.eval_every_epochs = int(eval_every_epochs) if eval_every_epochs is not None else None
        self.eval_every_steps = int(eval_every_steps) if eval_every_steps is not None else None
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.loss = loss
        self.run_dir = Path(run_dir) if run_dir is not None else None
        self.device = resolve_device(device)
        self.stop_after_epoch = int(stop_after_epoch) if stop_after_epoch is not None else None
        self.stop_after_steps = int(stop_after_steps) if stop_after_steps is not None else None
        self.seed = int(seed) if seed is not None else None

        cb_list = list(callbacks) if callbacks is not None else []
        if self.run_dir is not None and not any(
            isinstance(cb, CheckpointCallback) for cb in cb_list
        ):
            cb_list.append(CheckpointCallback(self.run_dir))
        self.callbacks: list[Callback] = sorted(
            cb_list,
            key=lambda cb: getattr(cb, "priority", 50),
        )

        # Transient per-run handles used by callbacks
        self._data: Any = None
        self._train_loader: Any = None
        self._val_loader: Any = None
        self._active_max_epochs: int | None = None
        self._active_max_steps: int | None = None
        self._was_interrupted: bool = False
        self._skip_completed_summary: dict[str, Any] | None = None
        self._final_checkpoint_path: str | None = None
        self._final_checkpoint_sha256: str | None = None
        self._final_val_metrics: dict[str, Any] | None = None
        self._final_inf_ms: float | None = None
        self._final_summary: dict[str, Any] | None = None

    def _dispatch(self, hook_name: str, *args: Any) -> None:
        for cb in self.callbacks:
            getattr(cb, hook_name)(self, *args)

    def _resolve_loaders(
        self,
        data: Any,
        *,
        split: str | None = None,
        allow_test: bool = False,
    ) -> Any:
        if split is not None:
            if isinstance(data, dict):
                if split == "test" and not allow_test:
                    raise PermissionError("Pass allow_test=True to evaluate on the TEST split.")
                return data[split]
            if split == "val":
                return data.val_loader()
            if split == "test":
                return data.test_loader(allow_test=allow_test)
            if split == "train":
                return data.train_loader(seed=self.seed)
            raise ValueError(f"Unsupported split: {split!r}")

        if isinstance(data, dict):
            return data["train"], data["val"]
        if isinstance(data, (tuple, list)) and len(data) == 2:
            return data[0], data[1]
        return data.train_loader(seed=self.seed), data.val_loader()

    def _resolve_loss(self) -> Any:
        if self.loss is None:
            return None
        if isinstance(self.loss, (dict, str)):
            return build_loss(self.loss)
        return self.loss

    def _resolve_optimizers_and_schedulers(
        self,
        model: Any,
        total_steps: int | None,
    ) -> tuple[dict[str, torch.optim.Optimizer], dict[str, Any]]:
        if self.optimizer is None:
            raw = model.configure_optimizers()
        elif callable(self.optimizer):
            raw = self.optimizer(model)
        elif isinstance(self.optimizer, torch.optim.Optimizer):
            raw = self.optimizer
        elif isinstance(self.optimizer, dict) and self.optimizer and all(
            isinstance(v, torch.optim.Optimizer) for v in self.optimizer.values()
        ):
            raw = self.optimizer
        else:
            params = [p for p in model.parameters() if p.requires_grad]
            raw = build_optimizer(params, self.optimizer)

        schedulers: dict[str, Any] = {}
        if isinstance(raw, tuple) and len(raw) == 2:
            raw_opt, raw_sched = raw
        else:
            raw_opt, raw_sched = raw, None

        if isinstance(raw_opt, dict):
            optimizers = dict(raw_opt)
        else:
            optimizers = {"default": raw_opt}

        if isinstance(raw_sched, dict):
            schedulers.update(raw_sched)
        elif raw_sched is not None and len(optimizers) == 1:
            schedulers[next(iter(optimizers.keys()))] = raw_sched

        if self.scheduler is not None and len(optimizers) == 1:
            opt_key = next(iter(optimizers.keys()))
            opt_obj = optimizers[opt_key]
            if isinstance(self.scheduler, (dict, str)):
                built = build_scheduler(opt_obj, self.scheduler, total_steps=total_steps)
                if built is not None:
                    schedulers[opt_key] = built
            else:
                schedulers[opt_key] = self.scheduler

        return optimizers, schedulers

    def _resolve_budget(
        self,
        model: Any,
    ) -> tuple[int | None, int | None, int | None, int | None]:
        default_cfg = (
            model.default_fit_config() if hasattr(model, "default_fit_config") else {}
        )
        max_epochs = self.max_epochs
        max_steps = self.max_steps
        eval_every_epochs = self.eval_every_epochs
        eval_every_steps = self.eval_every_steps

        if max_epochs is None and max_steps is None:
            max_epochs = default_cfg.get("max_epochs")
            max_steps = default_cfg.get("max_steps")
            if eval_every_epochs is None:
                eval_every_epochs = default_cfg.get("eval_every_epochs")
            if eval_every_steps is None:
                eval_every_steps = default_cfg.get("eval_every_steps")
        else:
            if max_steps is not None and eval_every_steps is None and eval_every_epochs is None:
                eval_every_steps = default_cfg.get("eval_every_steps")
            if max_epochs is not None and eval_every_epochs is None and eval_every_steps is None:
                eval_every_epochs = default_cfg.get("eval_every_epochs") or 1

        return max_epochs, max_steps, eval_every_epochs, eval_every_steps

    def _measure_inference(self, model: Any, loader: Any) -> dict[str, float | int]:
        return measure_inference_time(model, loader, self.device)

    def _evaluate_val_loader(
        self,
        model: Any,
        loader: Any,
        state: TrainState,
    ) -> dict[str, Any]:
        was_training = bool(model.training)
        model.eval()
        metrics = model.configure_metrics() if hasattr(model, "configure_metrics") else {}
        for m in metrics.values():
            m.reset()

        total_loss = 0.0
        total_weight = 0

        try:
            with torch.no_grad():
                for raw_batch in loader:
                    batch = _move_to_device(raw_batch, self.device)
                    step_out = model.validation_step(batch, state)
                    art = step_out.artifacts
                    if "x_true" in art:
                        w = int(art["x_true"].numel())
                    elif "targets" in art:
                        w = int(art["targets"].shape[0])
                    elif isinstance(batch, (tuple, list)) and hasattr(batch[0], "shape"):
                        w = int(batch[0].shape[0])
                    else:
                        w = 1
                    total_loss += float(step_out.loss.detach().item()) * w
                    total_weight += w

                    for m in metrics.values():
                        _update_metric(m, art, step_out)
        finally:
            model.train(was_training)

        result: dict[str, Any] = {"val_loss": float(total_loss / float(max(1, total_weight)))}
        for m in metrics.values():
            result.update(m.compute())
        return result

    def evaluate(
        self,
        model: Any,
        data: Any,
        split: str = "val",
        *,
        allow_test: bool = False,
    ) -> dict[str, Any]:
        """Evaluate ``model`` on ``val`` (or ``test`` with ``allow_test=True``)."""
        loader = self._resolve_loaders(data, split=split, allow_test=allow_test)
        model.to(self.device)
        state = TrainState()
        state._loss_fn = self._resolve_loss()  # type: ignore[attr-defined]
        raw_metrics = self._evaluate_val_loader(model, loader, state)
        inf_stats = self._measure_inference(model, loader)

        out: dict[str, Any] = {}
        for k, v in raw_metrics.items():
            if split == "test" and k.startswith("val_"):
                out[f"test_{k[4:]}"] = v
            else:
                out[k] = v
            if k.startswith("val_"):
                out[k[4:]] = v
        out["inference_ms_per_img"] = inf_stats["ms_per_image"]
        return out

    def fit(self, model: Any, data: Any) -> RunResult:
        """Execute or resume training on ``model`` and ``data``."""
        if self.seed is not None:
            set_seed(self.seed)

        self._was_interrupted = False
        self._skip_completed_summary = None
        self._final_checkpoint_path = None
        self._final_checkpoint_sha256 = None
        self._final_val_metrics = None
        self._final_inf_ms = None
        self._final_summary = None

        model.to(self.device)
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)

        max_epochs, max_steps, eval_every_epochs, eval_every_steps = self._resolve_budget(model)
        self._active_max_epochs = max_epochs
        self._active_max_steps = max_steps

        train_loader, val_loader = self._resolve_loaders(data)
        self._data = data
        self._train_loader = train_loader
        self._val_loader = val_loader

        total_sched_steps = max_steps if max_steps is not None else max_epochs
        optimizers, schedulers = self._resolve_optimizers_and_schedulers(model, total_sched_steps)

        state = TrainState(optimizers=optimizers, schedulers=schedulers)
        state._loss_fn = self._resolve_loss()  # type: ignore[attr-defined]

        self._dispatch("on_train_begin", model, state)

        if self._skip_completed_summary is not None:
            summary = self._skip_completed_summary
            return RunResult(
                run_id=str(summary.get("run_id", type(model).__name__)),
                status="completed",
                metrics=dict(summary.get("val_metrics") or {}),
                history=[],
                checkpoint_path=summary.get("best_checkpoint_path"),
                checkpoint_sha256=summary.get("best_checkpoint_sha256"),
                artifacts_dir=str(self.run_dir) if self.run_dir else None,
                summary=summary,
            )

        prev_time_sec = float(state.total_train_time_sec)
        session_start = time.perf_counter()
        manual_opt = bool(getattr(model, "manual_optimization", False))

        def _should_continue_loop(cur_epoch: int, cur_step: int) -> bool:
            if state.stop_training:
                return False
            if max_epochs is not None and cur_epoch >= max_epochs:
                return False
            if max_steps is not None and cur_step >= max_steps:
                return False
            return True

        def _run_eval_and_record(
            tr_loss_avg: float,
            extra_tr_metrics: dict[str, float] | None = None,
        ) -> None:
            self._dispatch("on_eval_begin", model, state)
            val_metrics = self._evaluate_val_loader(model, val_loader, state)
            state.total_train_time_sec = prev_time_sec + (time.perf_counter() - session_start)
            state.peak_gpu_bytes = update_peak_gpu_bytes(state.peak_gpu_bytes, device=self.device)

            row: dict[str, Any] = {
                "epoch": int(state.epoch),
                "global_step": int(state.global_step),
                "train_loss": round(float(tr_loss_avg), 6),
                "elapsed_sec": round(float(state.total_train_time_sec), 2),
                "peak_gpu_mb": round(state.peak_gpu_bytes / (1024.0 * 1024.0), 2),
            }
            if extra_tr_metrics:
                for tk, tv in extra_tr_metrics.items():
                    row[tk] = round(float(tv), 6)
            for k, v in val_metrics.items():
                if k == "confusion_matrix":
                    continue
                row[k] = round(float(v), 6) if isinstance(v, float) else v
            state.history.append(row)
            self._dispatch("on_eval_end", model, state, val_metrics)

        try:
            while _should_continue_loop(state.epoch, state.global_step):
                state.epoch += 1
                self._dispatch("on_epoch_begin", model, state)
                model.train()

                tr_loss_sum = 0.0
                tr_weight = 0
                tr_extra_sums: dict[str, float] = {}
                evaluated_this_epoch = False

                for raw_batch in train_loader:
                    if state.stop_training or (max_steps is not None and state.global_step >= max_steps):
                        break

                    self._dispatch("on_step_begin", model, state)
                    batch = _move_to_device(raw_batch, self.device)

                    if not manual_opt:
                        for opt in optimizers.values():
                            opt.zero_grad(set_to_none=True)

                    step_out = model.training_step(batch, state)

                    if not manual_opt:
                        step_out.loss.backward()
                        for opt in optimizers.values():
                            opt.step()
                        if max_steps is not None:
                            for sched in schedulers.values():
                                if sched is not None:
                                    sched.step()

                    if isinstance(batch, (tuple, list)) and len(batch) == 2 and batch[1].ndim == 1:
                        w = int(batch[1].shape[0])
                    elif isinstance(batch, (tuple, list)) and hasattr(batch[0], "numel"):
                        w = int(batch[0].numel())
                    elif hasattr(batch, "numel"):
                        w = int(batch.numel())
                    else:
                        w = 1
                    tr_loss_sum += float(step_out.loss.detach().item()) * w
                    if step_out.metrics:
                        for mk, mv in step_out.metrics.items():
                            if mk != "train_loss" and isinstance(mv, (int, float)):
                                tr_extra_sums[mk] = tr_extra_sums.get(mk, 0.0) + float(mv) * w
                    tr_weight += w
                    state.global_step += 1

                    self._dispatch("on_step_end", model, state, step_out)

                    hit_stop_steps = (
                        self.stop_after_steps is not None
                        and state.global_step >= self.stop_after_steps
                    )
                    hit_max_steps = (
                        max_steps is not None and state.global_step >= max_steps
                    )
                    hit_eval_steps = (
                        eval_every_steps is not None
                        and state.global_step % eval_every_steps == 0
                    )

                    if hit_eval_steps or hit_max_steps or hit_stop_steps:
                        denom = float(max(1, tr_weight))
                        tr_avg = tr_loss_sum / denom
                        extra_avg = {k: v / denom for k, v in tr_extra_sums.items()}
                        _run_eval_and_record(tr_avg, extra_avg)
                        tr_loss_sum = 0.0
                        tr_weight = 0
                        tr_extra_sums.clear()
                        evaluated_this_epoch = True

                        if hit_stop_steps:
                            self._was_interrupted = True
                            self._dispatch("on_interrupt", model, state)
                            return RunResult(
                                run_id=self.run_dir.name if self.run_dir else type(model).__name__,
                                status="interrupted",
                                metrics={
                                    k: v
                                    for k, v in (state.history[-1] if state.history else {}).items()
                                    if k != "confusion_matrix"
                                },
                                history=list(state.history),
                                artifacts_dir=str(self.run_dir) if self.run_dir else None,
                            )

                if max_steps is None:
                    for sched in schedulers.values():
                        if sched is not None:
                            sched.step()

                should_eval_epoch = (
                    not evaluated_this_epoch
                    and eval_every_steps is None
                    and (
                        eval_every_epochs is None
                        or (state.epoch % eval_every_epochs == 0)
                        or (max_epochs is not None and state.epoch >= max_epochs)
                    )
                )
                if should_eval_epoch and tr_weight > 0:
                    denom = float(max(1, tr_weight))
                    tr_avg = tr_loss_sum / denom
                    extra_avg = {k: v / denom for k, v in tr_extra_sums.items()}
                    _run_eval_and_record(tr_avg, extra_avg)

                self._dispatch("on_epoch_end", model, state)

                if self.stop_after_epoch is not None and state.epoch >= self.stop_after_epoch:
                    self._was_interrupted = True
                    self._dispatch("on_interrupt", model, state)
                    return RunResult(
                        run_id=self.run_dir.name if self.run_dir else type(model).__name__,
                        status="interrupted",
                        metrics=dict(state.history[-1]) if state.history else {},
                        history=list(state.history),
                        artifacts_dir=str(self.run_dir) if self.run_dir else None,
                    )

            state.total_train_time_sec = prev_time_sec + (time.perf_counter() - session_start)
            self._dispatch("on_train_end", model, state)

            final_metrics = self._final_val_metrics
            if final_metrics is None and state.history:
                final_metrics = dict(state.history[-1])

            summary = self._final_summary or {
                "run_id": self.run_dir.name if self.run_dir else type(model).__name__,
                "epochs_completed": int(state.epoch),
                "steps_completed": int(state.global_step),
                "total_train_time_sec": round(float(state.total_train_time_sec), 3),
                "val_metrics": final_metrics or {},
            }
            return RunResult(
                run_id=str(summary.get("run_id", type(model).__name__)),
                status="completed",
                metrics=dict(final_metrics or {}),
                history=list(state.history),
                checkpoint_path=self._final_checkpoint_path,
                checkpoint_sha256=self._final_checkpoint_sha256,
                artifacts_dir=str(self.run_dir) if self.run_dir else None,
                summary=summary,
            )
        except KeyboardInterrupt:
            self._was_interrupted = True
            state.total_train_time_sec = prev_time_sec + (time.perf_counter() - session_start)
            state.peak_gpu_bytes = update_peak_gpu_bytes(state.peak_gpu_bytes, device=self.device)
            self._dispatch("on_interrupt", model, state)
            raise
        except BaseException as exc:
            self._dispatch("on_exception", model, state, exc)
            raise


__all__ = ["Trainer", "measure_inference_time", "resolve_device"]
