"""Classification metrics, confusion matrices, 3-seed comparison rule, and stateful Metric."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from madgan.core.config import get_classes, load_base_config
from madgan.core.io import atomic_write_file
from madgan.core.registry import METRICS
from madgan.metrics.base import Metric

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None  # type: ignore[assignment]


def _resolve_classes(
    classes: list[tuple[int, str, str]] | None,
    num_classes: int | None = None,
) -> list[tuple[int, str, str]]:
    if classes is not None:
        return classes
    try:
        loaded = get_classes(load_base_config())
        if num_classes is None or len(loaded) == int(num_classes):
            return loaded
    except Exception:
        pass
    n = int(num_classes if num_classes is not None else 10)
    return [(i, f"c{i}", f"class_{i}") for i in range(n)]


def compute_top1_accuracy(y_true, y_pred) -> float:
    """Fraction of predictions that match the true label exactly."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    if yt.shape != yp.shape or len(yt) == 0:
        raise ValueError(f"Mismatched or empty label arrays: {yt.shape} vs {yp.shape}")
    return float(np.mean(yt == yp))


def compute_confusion_matrix(y_true, y_pred, num_classes: int = 10) -> np.ndarray:
    """Build an (N, N) int64 matrix where rows = true class and cols = predicted class."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    cm = np.zeros((int(num_classes), int(num_classes)), dtype=np.int64)
    np.add.at(cm, (yt, yp), 1)
    return cm


def compute_macro_f1(y_true, y_pred, num_classes: int = 10) -> float:
    """Average F1 score equally across all classes."""
    cm = compute_confusion_matrix(y_true, y_pred, num_classes=num_classes)
    f1_scores: list[float] = []
    for c in range(int(num_classes)):
        tp = float(cm[c, c])
        fp = float(np.sum(cm[:, c]) - tp)
        fn = float(np.sum(cm[c, :]) - tp)
        denom = (2.0 * tp) + fp + fn
        f1_c = (2.0 * tp / denom) if denom > 0.0 else 0.0
        f1_scores.append(f1_c)
    return float(np.mean(f1_scores))


def evaluate_classification_metrics(
    y_true,
    y_pred,
    num_classes: int = 10,
) -> dict[str, Any]:
    """Compute Top-1 accuracy, macro-F1, and the confusion matrix in one call."""
    cm = compute_confusion_matrix(y_true, y_pred, num_classes=num_classes)
    return {
        "top1_acc": compute_top1_accuracy(y_true, y_pred),
        "macro_f1": compute_macro_f1(y_true, y_pred, num_classes=num_classes),
        "confusion_matrix": cm.tolist(),
    }


def summarize_repeats(values) -> dict[str, float | int]:
    """Compute mean and sample standard deviation across repeated training seeds."""
    arr = np.asarray(values, dtype=np.float64)
    n = int(len(arr))
    if n == 0:
        raise ValueError("Cannot summarize an empty list of repeat scores.")
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    return {"mean": float(np.mean(arr)), "std": std, "n": n}


def _extract_stats(scores) -> tuple[float, float]:
    if isinstance(scores, dict):
        return float(scores["mean"]), float(scores["std"])
    summary = summarize_repeats(scores)
    return float(summary["mean"]), float(summary["std"])


def compare_models_by_std_rule(
    name_a: str,
    scores_a,
    name_b: str,
    scores_b,
    higher_is_better: bool = True,
) -> dict[str, Any]:
    """Fairness rule: declare a winner ONLY if ``|mean_a - mean_b| > max(std_a, std_b)``."""
    mean_a, std_a = _extract_stats(scores_a)
    mean_b, std_b = _extract_stats(scores_b)

    gap = abs(mean_a - mean_b)
    threshold = max(std_a, std_b)
    is_better = gap > threshold

    if not is_better:
        winner = "tie"
        verdict = (
            f"TIE between {name_a} ({mean_a:.4f} +/- {std_a:.4f}) and "
            f"{name_b} ({mean_b:.4f} +/- {std_b:.4f}): "
            f"gap {gap:.4f} <= max_std {threshold:.4f}"
        )
    else:
        a_wins = (mean_a > mean_b) if higher_is_better else (mean_a < mean_b)
        winner = name_a if a_wins else name_b
        verdict = (
            f"{winner} WINS ({name_a}: {mean_a:.4f} +/- {std_a:.4f}, "
            f"{name_b}: {mean_b:.4f} +/- {std_b:.4f}; "
            f"gap {gap:.4f} > max_std {threshold:.4f})"
        )

    return {
        "winner": winner,
        "is_better": bool(is_better),
        "gap": float(gap),
        "threshold": float(threshold),
        "mean_a": mean_a,
        "std_a": std_a,
        "mean_b": mean_b,
        "std_b": std_b,
        "verdict": verdict,
    }


def format_confusion_matrix_ascii(
    cm,
    classes: list[tuple[int, str, str]] | None = None,
) -> str:
    """Render a plain-ASCII confusion matrix table showing label numbers and class names."""
    arr = np.asarray(cm, dtype=np.int64)
    resolved_classes = _resolve_classes(classes, num_classes=arr.shape[0])
    header_cols = " ".join(f"{lbl:>4}" for lbl, _, _ in resolved_classes)
    corner = "True \\ Pred"
    lines = [
        f"{corner:<18} | {header_cols}",
        "-" * (21 + 5 * len(resolved_classes)),
    ]
    for lbl, _synset, name in resolved_classes:
        row_vals = " ".join(f"{int(arr[lbl, j]):>4}" for j in range(len(resolved_classes)))
        lines.append(f"{f'{lbl}: {name}':<18} | {row_vals}")
    return "\n".join(lines)


def save_confusion_matrix_png(
    cm,
    output_path: str | Path,
    title: str = "TEST Confusion Matrix",
    classes: list[tuple[int, str, str]] | None = None,
) -> Path:
    """Save an annotated confusion matrix heatmap PNG with label numbers and class names."""
    if plt is None:
        raise ImportError("matplotlib is required to save confusion matrix PNG plots.")

    arr = np.asarray(cm, dtype=np.int64)
    resolved_classes = _resolve_classes(classes, num_classes=arr.shape[0])
    tick_labels = [f"{lbl}: {name}" for lbl, _synset, name in resolved_classes]

    fig, ax = plt.subplots(figsize=(8.5, 7.0))
    im = ax.imshow(arr, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(np.arange(len(tick_labels)))
    ax.set_yticks(np.arange(len(tick_labels)))
    ax.set_xticklabels(tick_labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(tick_labels, fontsize=8)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ax.set_title(title)

    thresh = arr.max() / 2.0 if arr.size > 0 else 0.0
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            color = "white" if arr[i, j] > thresh else "black"
            ax.text(j, i, str(int(arr[i, j])), ha="center", va="center", color=color, fontsize=8)

    fig.tight_layout()

    def _write_png(tmp_path: Path) -> None:
        with tmp_path.open("wb") as f:
            fig.savefig(f, format="PNG", dpi=150)

    atomic_write_file(output_path, _write_png)
    plt.close(fig)
    return Path(output_path)


@METRICS.register("classification")
class ClassificationMetrics(Metric):
    """Stateful classifier evaluation metric computing accuracy, macro-F1, and confusion matrix."""

    def __init__(self, num_classes: int = 10, prefix: str = "val_") -> None:
        self.num_classes = int(num_classes)
        self.prefix = str(prefix)
        self._preds: list[np.ndarray] = []
        self._targets: list[np.ndarray] = []

    def reset(self) -> None:
        self._preds.clear()
        self._targets.clear()

    def update(self, logits_or_preds: torch.Tensor | np.ndarray, targets: torch.Tensor | np.ndarray) -> None:
        if isinstance(logits_or_preds, torch.Tensor):
            arr = logits_or_preds.detach()
            preds = arr.argmax(dim=1) if arr.ndim >= 2 else arr
            preds_np = preds.cpu().numpy().astype(np.int64)
        else:
            arr_np = np.asarray(logits_or_preds)
            preds_np = (arr_np.argmax(axis=1) if arr_np.ndim >= 2 else arr_np).astype(np.int64)

        if isinstance(targets, torch.Tensor):
            targets_np = targets.detach().cpu().numpy().astype(np.int64)
        else:
            targets_np = np.asarray(targets, dtype=np.int64)

        self._preds.append(preds_np)
        self._targets.append(targets_np)

    def compute(self) -> dict[str, Any]:
        if not self._preds:
            return {
                f"{self.prefix}top1_acc": 0.0,
                f"{self.prefix}macro_f1": 0.0,
                "confusion_matrix": np.zeros((self.num_classes, self.num_classes), dtype=np.int64).tolist(),
            }
        y_pred = np.concatenate(self._preds, axis=0)
        y_true = np.concatenate(self._targets, axis=0)
        res = evaluate_classification_metrics(y_true, y_pred, num_classes=self.num_classes)
        return {
            f"{self.prefix}top1_acc": float(res["top1_acc"]),
            f"{self.prefix}macro_f1": float(res["macro_f1"]),
            "confusion_matrix": res["confusion_matrix"],
        }


__all__ = [
    "ClassificationMetrics",
    "compare_models_by_std_rule",
    "compute_confusion_matrix",
    "compute_macro_f1",
    "compute_top1_accuracy",
    "evaluate_classification_metrics",
    "format_confusion_matrix_ascii",
    "plt",
    "save_confusion_matrix_png",
    "summarize_repeats",
]
