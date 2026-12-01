# Shared evaluation metrics, confusion matrix helpers, and 3-seed comparison rule.

from pathlib import Path

import numpy as np

from src.utils.config import get_classes, load_base_config

_BASE_CFG = load_base_config()
CLASSES = get_classes(_BASE_CFG)
NUM_CLASSES = len(CLASSES)
from src.utils.checkpoint import atomic_write_file

# Optional matplotlib import for saving confusion-matrix heatmaps in Colab.
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


def compute_top1_accuracy(y_true, y_pred):
    """Fraction of predictions that match the true label exactly."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    if yt.shape != yp.shape or len(yt) == 0:
        raise ValueError(f"Mismatched or empty label arrays: {yt.shape} vs {yp.shape}")
    return float(np.mean(yt == yp))


def compute_confusion_matrix(y_true, y_pred, num_classes=NUM_CLASSES):
    """Build an (N, N) int64 matrix where rows = true class and cols = predicted class."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    # np.add.at accumulates repeated (true, pred) pairs safely without overwriting.
    np.add.at(cm, (yt, yp), 1)
    return cm


def compute_macro_f1(y_true, y_pred, num_classes=NUM_CLASSES):
    """Average F1 score equally across all classes (treats every class with equal weight)."""
    cm = compute_confusion_matrix(y_true, y_pred, num_classes=num_classes)
    f1_scores = []

    for c in range(num_classes):
        tp = float(cm[c, c])
        fp = float(np.sum(cm[:, c]) - tp)
        fn = float(np.sum(cm[c, :]) - tp)
        denom = (2.0 * tp) + fp + fn
        # Guard against division by zero if a class had 0 true and 0 predicted items.
        f1_c = (2.0 * tp / denom) if denom > 0.0 else 0.0
        f1_scores.append(f1_c)

    return float(np.mean(f1_scores))


def evaluate_classification_metrics(y_true, y_pred, num_classes=NUM_CLASSES):
    """Compute Top-1 accuracy, macro-F1, and the confusion matrix in one call."""
    cm = compute_confusion_matrix(y_true, y_pred, num_classes=num_classes)
    return {
        "top1_acc": compute_top1_accuracy(y_true, y_pred),
        "macro_f1": compute_macro_f1(y_true, y_pred, num_classes=num_classes),
        "confusion_matrix": cm.tolist(),
    }


def summarize_repeats(values):
    """Compute mean and sample standard deviation across repeated training seeds."""
    arr = np.asarray(values, dtype=np.float64)
    n = int(len(arr))
    if n == 0:
        raise ValueError("Cannot summarize an empty list of repeat scores.")
    # ddof=1 gives sample standard deviation for 3 repeats; 0.0 if only 1 run.
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    return {"mean": float(np.mean(arr)), "std": std, "n": n}


def _extract_stats(scores):
    """Accept either a list of numbers or an existing {'mean', 'std'} summary dict."""
    if isinstance(scores, dict):
        return float(scores["mean"]), float(scores["std"])
    summary = summarize_repeats(scores)
    return summary["mean"], summary["std"]


def compare_models_by_std_rule(name_a, scores_a, name_b, scores_b, higher_is_better=True):
    """Fairness rule: declare a winner ONLY if |mean_a - mean_b| > max(std_a, std_b)."""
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


def format_confusion_matrix_ascii(cm):
    """Render a plain-ASCII confusion matrix table showing label numbers and class names."""
    arr = np.asarray(cm, dtype=np.int64)
    header_cols = " ".join(f"{lbl:>4}" for lbl, _, _ in CLASSES)
    corner = "True \\ Pred"
    lines = [
        f"{corner:<18} | {header_cols}",
        "-" * (21 + 5 * len(CLASSES)),
    ]
    for lbl, _synset, name in CLASSES:
        row_vals = " ".join(f"{int(arr[lbl, j]):>4}" for j in range(len(CLASSES)))
        lines.append(f"{f'{lbl}: {name}':<18} | {row_vals}")
    return "\n".join(lines)


def save_confusion_matrix_png(cm, output_path, title="TEST Confusion Matrix"):
    """Save an annotated confusion matrix heatmap PNG with label numbers and class names."""
    if plt is None:
        raise ImportError("matplotlib is required to save confusion matrix PNG plots.")

    arr = np.asarray(cm, dtype=np.int64)
    tick_labels = [f"{lbl}: {name}" for lbl, _synset, name in CLASSES]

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

    # Write the integer count inside every cell with high-contrast text color.
    thresh = arr.max() / 2.0 if arr.size > 0 else 0.0
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            color = "white" if arr[i, j] > thresh else "black"
            ax.text(j, i, str(int(arr[i, j])), ha="center", va="center", color=color, fontsize=8)

    fig.tight_layout()

    def _write_png(tmp_path):
        with tmp_path.open("wb") as f:
            fig.savefig(f, format="png", dpi=150)

    atomic_write_file(output_path, _write_png)
    plt.close(fig)
    return Path(output_path)
