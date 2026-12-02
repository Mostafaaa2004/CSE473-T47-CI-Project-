"""Optimizer, LR scheduler, and inference-timing factories."""

from __future__ import annotations

import time
from typing import Any, Iterable

import torch


def build_optimizer(
    params: Iterable,
    opt_cfg: dict[str, Any],
) -> torch.optim.Optimizer:
    """Instantiate an optimizer from YAML config (supports Milestone 1 & 2's 5 optimizers)."""
    opt_type = str(opt_cfg.get("type", "adamw")).lower()
    lr = float(opt_cfg.get("lr", 1e-3))
    weight_decay = float(opt_cfg.get("weight_decay", 0.0))

    if opt_type == "adam":
        betas = tuple(float(b) for b in opt_cfg.get("betas", (0.9, 0.999)))
        return torch.optim.Adam(params, lr=lr, betas=betas, weight_decay=weight_decay)

    if opt_type == "adamw":
        betas = tuple(float(b) for b in opt_cfg.get("betas", (0.9, 0.999)))
        return torch.optim.AdamW(params, lr=lr, betas=betas, weight_decay=weight_decay)

    if opt_type == "sgd":
        momentum = float(opt_cfg.get("momentum", 0.9))
        nesterov = bool(opt_cfg.get("nesterov", True))
        return torch.optim.SGD(
            params,
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            weight_decay=weight_decay,
        )

    if opt_type == "rmsprop":
        alpha = float(opt_cfg.get("alpha", 0.99))
        momentum = float(opt_cfg.get("momentum", 0.0))
        return torch.optim.RMSprop(
            params,
            lr=lr,
            alpha=alpha,
            momentum=momentum,
            weight_decay=weight_decay,
        )

    if opt_type == "nadam":
        betas = tuple(float(b) for b in opt_cfg.get("betas", (0.9, 0.999)))
        return torch.optim.NAdam(params, lr=lr, betas=betas, weight_decay=weight_decay)

    raise ValueError(
        f"Unknown optimizer type {opt_type!r}. Expected one of: adam, adamw, sgd, rmsprop, nadam."
    )


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    sched_cfg: dict[str, Any] | None,
    total_steps: int | None = None,
) -> torch.optim.lr_scheduler.LRScheduler | None:
    """Instantiate an optional LR scheduler from YAML config."""
    if not sched_cfg:
        return None
    sched_type = str(sched_cfg.get("type", "none")).lower()
    if sched_type in ("none", ""):
        return None
    if sched_type == "cosine":
        t_max = int(sched_cfg.get("t_max", total_steps or 100))
        eta_min = float(sched_cfg.get("eta_min", 0.0))
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, t_max), eta_min=eta_min
        )
    if sched_type == "step":
        step_size = int(sched_cfg.get("step_size", 10))
        gamma = float(sched_cfg.get("gamma", 0.1))
        return torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=max(1, step_size), gamma=gamma
        )
    raise ValueError(f"Unknown scheduler type: {sched_type!r}")


def measure_inference_time(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    warmup_batches: int = 2,
) -> dict[str, float | int]:
    """Measure average forward-pass latency across a DataLoader."""
    model.eval()
    total_images = 0
    elapsed_sec = 0.0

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

    ms_per_image = (elapsed_sec * 1000.0 / total_images) if total_images > 0 else 0.0
    return {
        "total_sec": round(elapsed_sec, 6),
        "ms_per_image": round(ms_per_image, 6),
        "num_images": total_images,
    }
