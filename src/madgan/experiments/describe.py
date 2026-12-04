"""Read-only config/sweep inspection (`describe`) and rich sweep presentation (`show_sweep`)."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml

from madgan.core.display import DisplayTable
from madgan.data.viz import _is_notebook_environment
from madgan.experiments.runner import (
    _resolve_config_path,
    _resolve_results_root,
    resolve_config_and_guard,
    status as inspect_status,
)
from madgan.experiments.study import _filter_sweep_runs, _load_sweep_spec


def _detect_is_sweep(target: str | Path | Mapping[str, Any]) -> bool:
    if isinstance(target, Mapping):
        return isinstance(target.get("runs"), list)
    path = _resolve_config_path(target)
    if not path.exists():
        raise FileNotFoundError(f"Config or sweep YAML not found: {path}")
    parsed = yaml.safe_load(path.read_text(encoding="utf-8"))
    return isinstance(parsed, dict) and isinstance(parsed.get("runs"), list)


def _extract_run_row(
    cfg: dict[str, Any],
    *,
    status_map: dict[str, dict[str, Any]] | None = None,
    results_root: Path | None = None,
) -> dict[str, Any]:
    run_id = str(cfg.get("run_id", "<unnamed>"))
    task = str(cfg.get("task", "unknown")).lower()
    model_cfg = cfg.get("model") or {}
    train_cfg = cfg.get("train") or {}
    opt_cfg = cfg.get("optimizer") or {}
    loss_cfg = cfg.get("loss") or {}
    protocol_cfg = cfg.get("protocol") or {}
    splits_cfg = cfg.get("splits") or {}

    noise_std = model_cfg.get("noise_std", train_cfg.get("noise_std"))
    beta = model_cfg.get("beta", loss_cfg.get("beta"))
    trials = cfg.get("trials")

    if "epochs" in train_cfg and train_cfg["epochs"] is not None:
        budget = f"{int(train_cfg['epochs'])} epochs"
    elif "max_steps" in train_cfg and train_cfg["max_steps"] is not None:
        budget = f"{int(train_cfg['max_steps'])} steps"
    elif task in ("ae", "vae", "vaegan"):
        budget = "40 epochs"
    elif task in ("classifier", "probe"):
        budget = f"{int(protocol_cfg.get('max_classifier_steps', 4000))} steps"
    else:
        budget = None

    row: dict[str, Any] = {
        "run_id": run_id,
        "task": task,
        "model": model_cfg.get("type"),
        "latent_dim": model_cfg.get("latent_dim"),
        "noise_std": float(noise_std) if noise_std is not None else None,
        "beta": float(beta) if beta is not None else None,
        "head_type": model_cfg.get("head_type"),
        "trials": len(trials) if isinstance(trials, list) else None,
        "optimizer": opt_cfg.get("type"),
        "lr": float(opt_cfg["lr"]) if opt_cfg.get("lr") is not None else None,
        "batch_size": int(train_cfg["batch_size"])
        if train_cfg.get("batch_size") is not None
        else None,
        "budget": budget,
        "seed": int(cfg.get("seed", splits_cfg.get("base_train_seed", 47))),
    }

    if status_map is not None:
        st_entry = status_map.get(run_id)
        if st_entry is not None:
            row["status"] = st_entry.get("status", "pending")
            bname = st_entry.get("best_metric_name")
            bval = st_entry.get("best_metric_value")
            if bname and isinstance(bval, (int, float)):
                row["val_metric"] = f"{bname}={bval:.5f}"
            else:
                row["val_metric"] = None
        else:
            suite_json = (
                results_root / "artifacts" / run_id / f"{run_id}_summary.json"
                if results_root is not None
                else None
            )
            if suite_json is not None and suite_json.exists():
                row["status"] = "completed"
                suite_data = json.loads(suite_json.read_text(encoding="utf-8"))
                best = suite_data.get("best_100pct") or {}
                sel_m = suite_data.get("selection_metric", "val_macro_f1")
                if sel_m in best and isinstance(best[sel_m], (int, float)):
                    row["val_metric"] = f"{sel_m}={best[sel_m]:.4f}"
                else:
                    row["val_metric"] = None
            else:
                row["status"] = "pending"
                row["val_metric"] = None

    return row


def describe_sweep(
    sweep_or_path: str | Path | dict[str, Any],
    *,
    overrides: dict[str, Any] | None = None,
    only: str | Iterable[str] | None = None,
    results_root: str | Path | None = None,
    data_root: str | Path | None = None,
) -> DisplayTable:
    """Inspect all runs in a sweep YAML before running, with optional live disk status."""
    sweep = _load_sweep_spec(sweep_or_path)
    sweep_id = str(sweep.get("sweep_id", "sweep"))
    selected = _filter_sweep_runs(list(sweep.get("runs") or []), only)

    res_root: Path | None = None
    status_map: dict[str, dict[str, Any]] | None = None
    if results_root is not None:
        res_root = _resolve_results_root(results_root=results_root, data_root=data_root)
        status_map = {r["run_id"]: r for r in inspect_status(results_root=res_root)}

    rows: list[dict[str, Any]] = []
    for entry in selected:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            cfg, _ = resolve_config_and_guard(entry, overrides=overrides, validate=False)
        rows.append(_extract_run_row(cfg, status_map=status_map, results_root=res_root))

    candidate_cols = [
        ("run_id", "Run ID"),
        ("task", "Task"),
        ("model", "Model"),
        ("latent_dim", "Latent Dim"),
        ("noise_std", "Noise Std"),
        ("beta", "Beta"),
        ("head_type", "Head"),
        ("trials", "Trials"),
        ("optimizer", "Optimizer"),
        ("lr", "LR"),
        ("batch_size", "Batch Size"),
        ("budget", "Budget"),
        ("seed", "Seed"),
    ]
    cols = [
        (k, h)
        for k, h in candidate_cols
        if k in ("run_id", "task", "model") or any(r.get(k) is not None for r in rows)
    ]
    if status_map is not None:
        cols.append(("status", "Status"))
        if any(r.get("val_metric") is not None for r in rows):
            cols.append(("val_metric", "VAL Metric"))

    sel_cfg = sweep.get("selection") or {}
    subtitle = f"Selection metric: {sel_cfg['metric']}" if sel_cfg.get("metric") else None
    return DisplayTable(
        rows,
        columns=cols,
        title=f"Sweep Plan — {sweep_id} ({len(rows)} run{'s' if len(rows) != 1 else ''})",
        subtitle=subtitle,
    )


def describe_run(
    cfg_or_path: str | Path | dict[str, Any],
    *,
    overrides: dict[str, Any] | None = None,
    results_root: str | Path | None = None,
    data_root: str | Path | None = None,
) -> DisplayTable:
    """Inspect a single experiment YAML/dict (and any trial grid) before running."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        cfg, _ = resolve_config_and_guard(cfg_or_path, overrides=overrides, validate=False)

    res_root: Path | None = None
    status_map: dict[str, dict[str, Any]] | None = None
    if results_root is not None:
        res_root = _resolve_results_root(results_root=results_root, data_root=data_root)
        status_map = {r["run_id"]: r for r in inspect_status(results_root=res_root)}

    summary_map = _extract_run_row(cfg, status_map=status_map, results_root=res_root)
    field_labels = [
        ("run_id", "Run ID"),
        ("task", "Task"),
        ("model", "Model"),
        ("latent_dim", "Latent Dim"),
        ("noise_std", "Noise Std"),
        ("beta", "Beta"),
        ("head_type", "Head Type"),
        ("optimizer", "Optimizer"),
        ("lr", "LR"),
        ("batch_size", "Batch Size"),
        ("budget", "Budget"),
        ("seed", "Seed"),
        ("status", "Status"),
        ("val_metric", "VAL Metric"),
    ]
    kv_rows = [
        {"field": label, "value": summary_map[key]}
        for key, label in field_labels
        if summary_map.get(key) is not None
    ]

    subtables: list[DisplayTable] = []
    if isinstance(cfg.get("trials"), list) and cfg["trials"]:
        subtables.append(
            DisplayTable(
                list(cfg["trials"]),
                title=f"Trials ({len(cfg['trials'])})",
            )
        )

    return DisplayTable(
        kv_rows,
        columns=[("field", "Property"), ("value", "Value")],
        title=f"Run Config — {summary_map['run_id']}",
        subtables=subtables,
    )


def describe(
    target: str | Path | dict[str, Any],
    *,
    overrides: dict[str, Any] | None = None,
    only: str | Iterable[str] | None = None,
    results_root: str | Path | None = None,
    data_root: str | Path | None = None,
) -> DisplayTable:
    """Read-only inspection of any sweep YAML or single experiment config before training."""
    if _detect_is_sweep(target):
        return describe_sweep(
            target,
            overrides=overrides,
            only=only,
            results_root=results_root,
            data_root=data_root,
        )
    return describe_run(
        target,
        overrides=overrides,
        results_root=results_root,
        data_root=data_root,
    )


def _resolve_artifact_path(
    run_dict: dict[str, Any],
    abs_key: str,
    rel_key: str,
    res_root: Path | None,
) -> Path | None:
    rel = run_dict.get(rel_key)
    if rel and res_root is not None:
        cand = res_root / rel
        if cand.exists():
            return cand
    abs_p = run_dict.get(abs_key)
    if abs_p:
        p = Path(abs_p)
        if p.exists():
            return p
    return None


def show_sweep(
    report_or_path: dict[str, Any] | str | Path,
    *,
    results_root: str | Path | None = None,
    show_images: bool = True,
) -> DisplayTable | None:
    """Display a sweep summary table and (in notebooks) each run's recon grid and curves."""
    res_root: Path | None = (
        Path(results_root).expanduser().resolve() if results_root is not None else None
    )
    if isinstance(report_or_path, (str, Path)):
        summary_path = Path(report_or_path).expanduser().resolve()
        if not summary_path.exists():
            raise FileNotFoundError(f"Sweep summary JSON not found: {summary_path}")
        report = json.loads(summary_path.read_text(encoding="utf-8"))
        if res_root is None and summary_path.parent.parent.name == "artifacts":
            res_root = summary_path.parent.parent.parent
    else:
        report = dict(report_or_path)

    runs = list(report.get("runs") or [])
    sel_metric = str(report.get("selection_metric", "val_mse"))
    winner = report.get("winner") or {}
    winner_id = winner.get("run_id")

    rows: list[dict[str, Any]] = []
    for run in runs:
        vm = run.get("val_metrics") or {}
        latent_dim = run.get("latent_dim") or vm.get("latent_dim")
        active = vm.get("active_units")
        active_str = (
            f"{int(active)}/{int(latent_dim)}"
            if active is not None and latent_dim is not None
            else (int(active) if active is not None else None)
        )
        sel_val = vm.get(sel_metric, run.get(sel_metric))
        if sel_val is None and sel_metric == "val_mse":
            sel_val = run.get("best_val_mse")
        rows.append(
            {
                "run_id": run.get("run_id"),
                "latent_dim": int(latent_dim) if latent_dim is not None else None,
                sel_metric: sel_val,
                "active_units": active_str,
                "inference_ms_per_img": run.get("inference_ms_per_img"),
                "total_train_time_sec": run.get("total_train_time_sec"),
                "peak_gpu_mem_mb": run.get("peak_gpu_mem_mb"),
                "winner": "★" if winner_id and run.get("run_id") == winner_id else "",
            }
        )

    cols = [
        ("run_id", "Run ID"),
        ("latent_dim", "Latent Dim"),
        (sel_metric, sel_metric.upper() if sel_metric == "val_mse" else sel_metric),
        ("active_units", "Active Units"),
        ("inference_ms_per_img", "Inf (ms/img)"),
        ("total_train_time_sec", "Train Time (s)"),
        ("peak_gpu_mem_mb", "Peak GPU (MB)"),
        ("winner", "Winner"),
    ]
    cols = [(k, h) for k, h in cols if k in ("run_id", sel_metric) or any(r.get(k) not in (None, "") for r in rows)]

    footnote = None
    if winner_id:
        ckpt_ref = winner.get("best_checkpoint_rel_path") or winner.get("best_checkpoint_path") or "-"
        sha = str(winner.get("best_checkpoint_sha256") or "-")[:12]
        footnote = f"Winner ({sel_metric}): {winner_id} | ckpt={ckpt_ref} | sha256={sha}"

    sweep_id = report.get("sweep_id", "sweep")
    subtitle = (
        f"Partial sweep ({len(runs)}/{report.get('total_runs', len(runs))} completed)"
        if report.get("is_partial")
        else None
    )
    table = DisplayTable(
        rows,
        columns=cols,
        title=f"Sweep Results — {sweep_id}",
        subtitle=subtitle,
        footnote=footnote,
    )

    if show_images and _is_notebook_environment():
        from IPython.display import HTML, Image as IPyImage, display

        display(table)
        for run in runs:
            rid = str(run.get("run_id", ""))
            grid_file = _resolve_artifact_path(run, "recon_grid", "recon_grid_rel_path", res_root)
            curves_file = _resolve_artifact_path(run, "curves_png", "curves_rel_path", res_root)
            if grid_file or curves_file:
                display(HTML(f"<h4 style='margin:14px 0 4px 0;'>{rid}</h4>"))
            if grid_file:
                display(IPyImage(filename=str(grid_file)))
            if curves_file:
                display(IPyImage(filename=str(curves_file)))
        return None

    return table


__all__ = ["describe", "describe_run", "describe_sweep", "show_sweep"]
