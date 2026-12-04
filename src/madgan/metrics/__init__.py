"""Stateful metrics, metric specs, and statistical comparison helpers."""

from madgan.metrics.base import METRIC_SPECS, MeanMetric, Metric, MetricSpec, format_tb_tag
from madgan.metrics.classification import (
    ClassificationMetrics,
    compare_models_by_std_rule,
    compute_confusion_matrix,
    compute_macro_f1,
    compute_top1_accuracy,
    evaluate_classification_metrics,
    format_confusion_matrix_ascii,
    plt,
    save_confusion_matrix_png,
    summarize_repeats,
)
from madgan.metrics.reconstruction import ActiveUnitsMetric, ReconstructionMSEMetric, VAEELBOMetric

__all__ = [
    "ActiveUnitsMetric",
    "ClassificationMetrics",
    "METRIC_SPECS",
    "MeanMetric",
    "Metric",
    "MetricSpec",
    "ReconstructionMSEMetric",
    "VAEELBOMetric",
    "compare_models_by_std_rule",
    "compute_confusion_matrix",
    "compute_macro_f1",
    "compute_top1_accuracy",
    "evaluate_classification_metrics",
    "format_confusion_matrix_ascii",
    "format_tb_tag",
    "plt",
    "save_confusion_matrix_png",
    "summarize_repeats",
]
