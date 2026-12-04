"""Typed state and output containers shared across models, engine, and experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class LatentOutput:
    """Structured representation/autoencoder output returned by ``encode`` and ``forward``."""

    z: Any
    mu: Any | None = None
    logvar: Any | None = None
    x_recon: Any | None = None


@dataclass
class StepOutput:
    """Standard per-step output returned by ``training_step`` and ``validation_step``."""

    loss: Any
    metrics: dict[str, Any] = field(default_factory=dict)
    artifacts: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrainState:
    """Mutable training loop state passed to hooks and callbacks."""

    epoch: int = 0
    global_step: int = 0
    best_metric: float = float("inf")
    monitor_name: str = "val_loss"
    monitor_mode: str = "min"
    no_improve_evals: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)
    total_train_time_sec: float = 0.0
    peak_gpu_bytes: int = 0
    stop_training: bool = False
    optimizers: dict[str, Any] = field(default_factory=dict)
    schedulers: dict[str, Any] = field(default_factory=dict)
    eval_artifacts: dict[str, Any] = field(default_factory=dict)


@dataclass
class RunResult:
    """Summary object returned by ``Trainer.fit``, ``model.fit``, ``mg.run``, and ``mg.finish``."""

    run_id: str
    status: str
    metrics: dict[str, Any] = field(default_factory=dict)
    history: list[dict[str, Any]] = field(default_factory=list)
    checkpoint_path: str | None = None
    checkpoint_sha256: str | None = None
    run_record_path: str | None = None
    artifacts_dir: str | None = None
    summary: dict[str, Any] = field(default_factory=dict)


__all__ = ["LatentOutput", "RunResult", "StepOutput", "TrainState"]
