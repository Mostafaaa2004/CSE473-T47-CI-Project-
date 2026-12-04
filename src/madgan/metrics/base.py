"""Stateful Metric ABC, metric metadata specs, and TensorBoard tag formatting."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class MetricSpec:
    """Display, direction, and TensorBoard metadata for a named metric key."""

    key: str
    display_name: str
    fmt: str = ".4f"
    higher_is_better: bool = True
    tb_tag: str | None = None


METRIC_SPECS: dict[str, MetricSpec] = {
    "train_loss": MetricSpec("train_loss", "Train Loss", ".6f", higher_is_better=False, tb_tag="loss/train"),
    "train_recon_loss": MetricSpec("train_recon_loss", "Train Recon Loss", ".2f", higher_is_better=False, tb_tag="loss/train_recon"),
    "train_kl": MetricSpec("train_kl", "Train KL", ".2f", higher_is_better=False, tb_tag="loss/train_kl"),
    "effective_beta": MetricSpec("effective_beta", "Effective Beta", ".3f", higher_is_better=True, tb_tag="train/beta"),
    "val_loss": MetricSpec("val_loss", "VAL Loss", ".6f", higher_is_better=False, tb_tag="loss/val"),
    "val_mse": MetricSpec("val_mse", "VAL MSE", ".6f", higher_is_better=False, tb_tag="loss/val_mse"),
    "val_recon_loss": MetricSpec("val_recon_loss", "VAL Recon Loss", ".2f", higher_is_better=False, tb_tag="loss/val_recon"),
    "val_kl": MetricSpec("val_kl", "VAL KL", ".2f", higher_is_better=False, tb_tag="loss/val_kl"),
    "val_neg_elbo_beta1": MetricSpec("val_neg_elbo_beta1", "VAL -ELBO (b=1)", ".2f", higher_is_better=False, tb_tag="loss/val_neg_elbo_beta1"),
    "best_val_mse": MetricSpec("best_val_mse", "Best VAL MSE", ".6f", higher_is_better=False, tb_tag="loss/best_val_mse"),
    "val_top1_acc": MetricSpec("val_top1_acc", "VAL Top-1", ".4f", higher_is_better=True, tb_tag="val/top1_acc"),
    "val_macro_f1": MetricSpec("val_macro_f1", "VAL Macro-F1", ".4f", higher_is_better=True, tb_tag="val/macro_f1"),
    "test_loss": MetricSpec("test_loss", "TEST Loss", ".6f", higher_is_better=False, tb_tag="test/loss"),
    "test_top1_acc": MetricSpec("test_top1_acc", "TEST Top-1", ".4f", higher_is_better=True, tb_tag="test/top1_acc"),
    "test_macro_f1": MetricSpec("test_macro_f1", "TEST Macro-F1", ".4f", higher_is_better=True, tb_tag="test/macro_f1"),
    "active_units": MetricSpec("active_units", "Active Units", "d", higher_is_better=True, tb_tag="latent/active_units"),
    "latent_dim": MetricSpec("latent_dim", "Latent Dim", "d", higher_is_better=True, tb_tag="latent/dim"),
    "active_unit_ratio": MetricSpec("active_unit_ratio", "Active Ratio", ".4f", higher_is_better=True, tb_tag="latent/active_unit_ratio"),
}


def format_tb_tag(key: str) -> str:
    """Format a flat underscore metric key into a TensorBoard slash tag at the boundary."""
    spec = METRIC_SPECS.get(key)
    if spec is not None and spec.tb_tag:
        return spec.tb_tag
    if "_" in key:
        prefix, rest = key.split("_", 1)
        return f"{prefix}/{rest}"
    return key


class Metric(ABC):
    """Stateful Keras-style metric contract shared by training and evaluation."""

    @abstractmethod
    def reset(self) -> None:
        """Reset accumulated batch state."""

    @abstractmethod
    def update(self, *args: Any, **kwargs: Any) -> None:
        """Accumulate statistics from one batch."""

    @abstractmethod
    def compute(self) -> dict[str, Any]:
        """Compute and return scalar/structured metric outputs."""


class MeanMetric(Metric):
    """Weighted running average of a scalar quantity."""

    def __init__(self, key: str = "loss") -> None:
        self.key = str(key)
        self._total: float = 0.0
        self._count: int = 0

    def reset(self) -> None:
        self._total = 0.0
        self._count = 0

    def update(self, value: float, count: int = 1) -> None:
        n = int(count)
        if n <= 0:
            return
        self._total += float(value) * n
        self._count += n

    def compute(self) -> dict[str, float]:
        avg = self._total / float(max(1, self._count))
        return {self.key: float(avg)}


__all__ = ["METRIC_SPECS", "MeanMetric", "Metric", "MetricSpec", "format_tb_tag"]
