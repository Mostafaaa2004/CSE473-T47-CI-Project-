"""Optimizer and LR scheduler registries and builders."""

from __future__ import annotations

from typing import Any, Iterable

import torch

from madgan.core.registry import OPTIMIZERS, SCHEDULERS


@OPTIMIZERS.register("adam")
def _build_adam(
    params: Iterable[Any],
    *,
    lr: float = 1e-3,
    betas: tuple[float, float] | list[float] = (0.9, 0.999),
    weight_decay: float = 0.0,
    **kwargs: Any,
) -> torch.optim.Adam:
    beta_pair = (float(betas[0]), float(betas[1]))
    return torch.optim.Adam(
        params,
        lr=float(lr),
        betas=beta_pair,
        weight_decay=float(weight_decay),
        **kwargs,
    )


@OPTIMIZERS.register("adamw")
def _build_adamw(
    params: Iterable[Any],
    *,
    lr: float = 1e-3,
    betas: tuple[float, float] | list[float] = (0.9, 0.999),
    weight_decay: float = 0.0,
    **kwargs: Any,
) -> torch.optim.AdamW:
    beta_pair = (float(betas[0]), float(betas[1]))
    return torch.optim.AdamW(
        params,
        lr=float(lr),
        betas=beta_pair,
        weight_decay=float(weight_decay),
        **kwargs,
    )


@OPTIMIZERS.register("sgd")
def _build_sgd(
    params: Iterable[Any],
    *,
    lr: float = 1e-2,
    momentum: float = 0.9,
    nesterov: bool = True,
    weight_decay: float = 0.0,
    **kwargs: Any,
) -> torch.optim.SGD:
    return torch.optim.SGD(
        params,
        lr=float(lr),
        momentum=float(momentum),
        nesterov=bool(nesterov),
        weight_decay=float(weight_decay),
        **kwargs,
    )


@OPTIMIZERS.register("rmsprop")
def _build_rmsprop(
    params: Iterable[Any],
    *,
    lr: float = 1e-3,
    alpha: float = 0.99,
    momentum: float = 0.0,
    weight_decay: float = 0.0,
    **kwargs: Any,
) -> torch.optim.RMSprop:
    return torch.optim.RMSprop(
        params,
        lr=float(lr),
        alpha=float(alpha),
        momentum=float(momentum),
        weight_decay=float(weight_decay),
        **kwargs,
    )


@OPTIMIZERS.register("nadam")
def _build_nadam(
    params: Iterable[Any],
    *,
    lr: float = 1e-3,
    betas: tuple[float, float] | list[float] = (0.9, 0.999),
    weight_decay: float = 0.0,
    **kwargs: Any,
) -> torch.optim.NAdam:
    beta_pair = (float(betas[0]), float(betas[1]))
    return torch.optim.NAdam(
        params,
        lr=float(lr),
        betas=beta_pair,
        weight_decay=float(weight_decay),
        **kwargs,
    )


@SCHEDULERS.register("none")
def _build_none_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    total_steps: int | None = None,
    **kwargs: Any,
) -> None:
    del optimizer, total_steps, kwargs
    return None


@SCHEDULERS.register("cosine")
def _build_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    t_max: int | None = None,
    total_steps: int | None = None,
    eta_min: float = 0.0,
    **kwargs: Any,
) -> torch.optim.lr_scheduler.CosineAnnealingLR:
    steps = int(t_max if t_max is not None else (total_steps or 100))
    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, steps),
        eta_min=float(eta_min),
        **kwargs,
    )


@SCHEDULERS.register("step")
def _build_step_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    step_size: int = 10,
    gamma: float = 0.1,
    total_steps: int | None = None,
    **kwargs: Any,
) -> torch.optim.lr_scheduler.StepLR:
    del total_steps
    return torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=max(1, int(step_size)),
        gamma=float(gamma),
        **kwargs,
    )


def build_optimizer(
    params: Iterable[Any],
    opt_cfg: dict[str, Any] | str,
) -> torch.optim.Optimizer:
    """Instantiate an optimizer from config or registered name."""
    if isinstance(opt_cfg, str):
        return OPTIMIZERS.build(opt_cfg.lower(), params=params)
    cfg = dict(opt_cfg)
    cfg["type"] = str(cfg.get("type", "adamw")).lower()
    return OPTIMIZERS.build(cfg, params=params)


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    sched_cfg: dict[str, Any] | str | None,
    total_steps: int | None = None,
) -> torch.optim.lr_scheduler.LRScheduler | None:
    """Instantiate an optional LR scheduler from config or registered name."""
    if not sched_cfg:
        return None
    if isinstance(sched_cfg, str):
        sched_type = sched_cfg.lower()
        if sched_type in ("none", ""):
            return None
        return SCHEDULERS.build(sched_type, optimizer=optimizer, total_steps=total_steps)
    cfg = dict(sched_cfg)
    sched_type = str(cfg.get("type", "none")).lower()
    if sched_type in ("none", ""):
        return None
    cfg["type"] = sched_type
    return SCHEDULERS.build(cfg, optimizer=optimizer, total_steps=total_steps)


__all__ = ["build_optimizer", "build_scheduler"]
