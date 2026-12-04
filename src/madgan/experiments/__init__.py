"""Level-1 experiment runner, sweep orchestrator, checkpoint evaluator, and adaptive reporter."""

from __future__ import annotations

from madgan.experiments.describe import describe, describe_run, describe_sweep, show_sweep
from madgan.experiments.evaluate import evaluate_checkpoint, resolve_eval_datamodule
from madgan.experiments.report import (
    TABLE_1_1_SPEC,
    TABLE_1_2_SPEC,
    TABLE_1_3_SPEC,
    TABLE_1_4_SPEC,
    ColumnSpec,
    TableSpec,
    build_adaptive_table,
    generate_report,
    load_run_records,
    render_markdown_table,
    select_best_run,
)
from madgan.experiments.runner import finish, format_status_table, run, status
from madgan.experiments.study import (
    apply_trial_overrides,
    extract_and_cache_latents,
    run_classifier_suite,
    run_study,
    summarize_sweep,
)

__all__ = [
    "ColumnSpec",
    "TABLE_1_1_SPEC",
    "TABLE_1_2_SPEC",
    "TABLE_1_3_SPEC",
    "TABLE_1_4_SPEC",
    "TableSpec",
    "apply_trial_overrides",
    "build_adaptive_table",
    "describe",
    "describe_run",
    "describe_sweep",
    "evaluate_checkpoint",
    "extract_and_cache_latents",
    "finish",
    "format_status_table",
    "generate_report",
    "load_run_records",
    "render_markdown_table",
    "resolve_eval_datamodule",
    "run",
    "run_classifier_suite",
    "run_study",
    "select_best_run",
    "show_sweep",
    "status",
    "summarize_sweep",
]
