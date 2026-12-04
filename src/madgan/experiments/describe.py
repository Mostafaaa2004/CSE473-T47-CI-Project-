"""Read-only config/sweep inspection (`describe`) and rich sweep presentation (`show_sweep`)."""

from __future__ import annotations

import base64
import html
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
    metric_mode,
    resolve_config_and_guard,
    status as inspect_status,
)
from madgan.experiments.study import _filter_sweep_runs, _load_history_rows, _load_sweep_spec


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
    kl_warmup = train_cfg.get("kl_warmup_epochs", model_cfg.get("kl_warmup_epochs"))
    trials = cfg.get("trials")

    target_epochs: int | None = None
    target_steps: int | None = None
    if "epochs" in train_cfg and train_cfg["epochs"] is not None:
        target_epochs = int(train_cfg["epochs"])
        budget = f"{target_epochs} epochs"
    elif "max_steps" in train_cfg and train_cfg["max_steps"] is not None:
        target_steps = int(train_cfg["max_steps"])
        budget = f"{target_steps} steps"
    elif task in ("ae", "vae", "vaegan"):
        target_epochs = 40
        budget = "40 epochs"
    elif task in ("classifier", "probe"):
        target_steps = int(protocol_cfg.get("max_classifier_steps", 4000))
        budget = f"{target_steps} steps"
    else:
        budget = None

    row: dict[str, Any] = {
        "run_id": run_id,
        "task": task,
        "model": model_cfg.get("type"),
        "latent_dim": model_cfg.get("latent_dim"),
        "noise_std": float(noise_std) if noise_std is not None else None,
        "beta": float(beta) if beta is not None else None,
        "kl_warmup_epochs": int(kl_warmup) if kl_warmup is not None else None,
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
            run_status = str(st_entry.get("status", "pending"))
            ep = st_entry.get("epoch")
            step = st_entry.get("global_step")
            row["status"] = run_status
            row["epoch"] = ep
            row["global_step"] = step

            if target_epochs is not None:
                if ep is not None:
                    if run_status == "interrupted" and step is not None:
                        row["progress"] = f"ep {int(ep)}/{target_epochs} (step {int(step)})"
                    else:
                        row["progress"] = f"ep {int(ep)}/{target_epochs}"
                elif step is not None:
                    row["progress"] = f"step {int(step)}"
                else:
                    row["progress"] = "—"
            elif target_steps is not None:
                if step is not None:
                    row["progress"] = f"step {int(step)}/{target_steps}"
                elif ep is not None:
                    row["progress"] = f"ep {int(ep)}"
                else:
                    row["progress"] = "—"
            else:
                if ep is not None:
                    row["progress"] = f"ep {int(ep)}"
                elif step is not None:
                    row["progress"] = f"step {int(step)}"
                else:
                    row["progress"] = "—"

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
                row["epoch"] = None
                row["global_step"] = None
                row["progress"] = "done"
                suite_data = json.loads(suite_json.read_text(encoding="utf-8"))
                best = suite_data.get("best_100pct") or {}
                sel_m = suite_data.get("selection_metric", "val_macro_f1")
                if sel_m in best and isinstance(best[sel_m], (int, float)):
                    row["val_metric"] = f"{sel_m}={best[sel_m]:.4f}"
                else:
                    row["val_metric"] = None
            else:
                row["status"] = "pending"
                row["epoch"] = None
                row["global_step"] = None
                if target_epochs is not None:
                    row["progress"] = f"0/{target_epochs} ep"
                elif target_steps is not None:
                    row["progress"] = f"0/{target_steps} steps"
                else:
                    row["progress"] = "—"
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
        ("kl_warmup_epochs", "KL Warmup"),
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
        cols.append(("progress", "Progress"))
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
        ("kl_warmup_epochs", "KL Warmup"),
        ("head_type", "Head Type"),
        ("optimizer", "Optimizer"),
        ("lr", "LR"),
        ("batch_size", "Batch Size"),
        ("budget", "Budget"),
        ("seed", "Seed"),
        ("status", "Status"),
        ("progress", "Progress"),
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
    target: Any,
    *,
    overrides: dict[str, Any] | None = None,
    only: str | Iterable[str] | None = None,
    results_root: str | Path | None = None,
    data_root: str | Path | None = None,
    per_class: bool = False,
) -> Any:
    """Read-only inspection of a DataModule, MadGanModule, sweep YAML, or run config."""
    if hasattr(target, "describe") and callable(target.describe):
        return target.describe(per_class=per_class) if per_class else target.describe()
    if hasattr(target, "summary") and hasattr(target, "num_parameters"):
        return target.summary()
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


def _resolve_run_metric(run: Mapping[str, Any], sel_metric: str) -> float | None:
    vm = run.get("val_metrics") or {}
    val = vm.get(sel_metric, run.get(sel_metric))
    if val is None and sel_metric == "val_mse":
        val = run.get("best_val_mse")
    return float(val) if isinstance(val, (int, float)) else None


def _resolve_history_csv_path(run: Mapping[str, Any], res_root: Path | None) -> Path | None:
    rid = str(run.get("run_id", ""))
    candidates: list[Path] = []
    if run.get("history_csv"):
        candidates.append(Path(str(run["history_csv"])))
    if run.get("history_csv_rel_path") and res_root is not None:
        candidates.append(res_root / str(run["history_csv_rel_path"]))
    for key in ("recon_grid", "best_checkpoint_path"):
        if run.get(key):
            candidates.append(Path(str(run[key])).parent / "history.csv")
    if res_root is not None:
        if run.get("best_checkpoint_rel_path"):
            candidates.append((res_root / str(run["best_checkpoint_rel_path"])).parent / "history.csv")
        if run.get("recon_grid_rel_path"):
            candidates.append((res_root / str(run["recon_grid_rel_path"])).parent / "history.csv")
        if rid:
            candidates.append(res_root / "artifacts" / rid / "history.csv")
    for cand in candidates:
        if cand.exists():
            return cand
    return None


def _resolve_recon_grid_path(run: Mapping[str, Any], res_root: Path | None) -> Path | None:
    found = _resolve_artifact_path(dict(run), "recon_grid", "recon_grid_rel_path", res_root)
    if found is not None:
        return found
    rid = str(run.get("run_id", ""))
    if res_root is not None and rid:
        for cand in (
            res_root / "artifacts" / rid / "recon_grid.png",
            res_root / "figures" / f"{rid}_recon_grid.png",
        ):
            if cand.exists():
                return cand
    return None


def _build_sweep_curves_figure(
    runs: list[dict[str, Any]],
    res_root: Path | None,
    sel_metric: str,
    winner_id: str | None,
) -> Any:
    import matplotlib.pyplot as plt

    val_candidates = (sel_metric, "val_mse", "val_clean_mse", "val_loss", "val_macro_f1", "val_top1_acc")
    train_candidates = ("train_loss", "train_mse", "train_recon_loss")
    mode = metric_mode(sel_metric)

    series: list[dict[str, Any]] = []
    for run in runs:
        rid = str(run.get("run_id", ""))
        hpath = _resolve_history_csv_path(run, res_root)
        if hpath is None:
            continue
        rows = _load_history_rows(hpath)
        if not rows:
            continue

        x_key = next((k for k in ("epoch", "global_step", "step") if any(k in r for r in rows)), None)
        val_key = next(
            (k for k in val_candidates if any(isinstance(r.get(k), (int, float)) for r in rows)),
            None,
        )
        train_key = next(
            (k for k in train_candidates if any(isinstance(r.get(k), (int, float)) for r in rows)),
            None,
        )
        if val_key is None and train_key is None:
            continue

        xs_val: list[float] = []
        ys_val: list[float] = []
        xs_kl: list[float] = []
        ys_kl: list[float] = []
        xs_tr: list[float] = []
        ys_tr: list[float] = []
        for idx, row in enumerate(rows, start=1):
            x = float(row[x_key]) if x_key and isinstance(row.get(x_key), (int, float)) else float(idx)
            if val_key and isinstance(row.get(val_key), (int, float)):
                xs_val.append(x)
                ys_val.append(float(row[val_key]))
            if isinstance(row.get("val_kl"), (int, float)):
                xs_kl.append(x)
                ys_kl.append(float(row["val_kl"]))
            if train_key and isinstance(row.get(train_key), (int, float)):
                xs_tr.append(x)
                ys_tr.append(float(row[train_key]))

        series.append(
            {
                "run_id": rid,
                "is_winner": bool(winner_id and rid == winner_id),
                "x_label": "Epoch" if x_key in (None, "epoch") else "Step",
                "xs_val": xs_val,
                "ys_val": ys_val,
                "xs_kl": xs_kl,
                "ys_kl": ys_kl,
                "xs_tr": xs_tr,
                "ys_tr": ys_tr,
            }
        )

    val_series = [s for s in series if s["ys_val"]]
    if not val_series:
        return None

    has_kl = any(bool(s["ys_kl"]) for s in series)
    has_train = any(bool(s["ys_tr"]) for s in series)
    ncols = 1 + int(has_kl) + int(has_train)
    width = {1: 7.5, 2: 12.5, 3: 15.5}[ncols]
    fig, axes = plt.subplots(1, ncols, figsize=(width, 4.2), squeeze=False)
    ax_val = axes[0, 0]
    next_ax = 1
    ax_kl = axes[0, next_ax] if has_kl else None
    if has_kl:
        next_ax += 1
    ax_tr = axes[0, next_ax] if has_train else None

    cmap = plt.get_cmap("tab10")
    x_label = val_series[0]["x_label"]
    val_title = f"Validation {sel_metric.upper() if sel_metric == 'val_mse' else sel_metric}"

    for idx, s in enumerate(series):
        color = cmap(idx % 10)
        rid = s["run_id"]
        is_w = s["is_winner"]
        lw = 2.4 if is_w else 1.6
        alpha = 0.98 if is_w else 0.82

        if s["ys_val"]:
            best_pos = max(range(len(s["ys_val"])), key=lambda i: s["ys_val"][i]) if mode == "max" else min(range(len(s["ys_val"])), key=lambda i: s["ys_val"][i])
            best_x = s["xs_val"][best_pos]
            best_y = s["ys_val"][best_pos]
            lbl = f"{rid} ★ ({best_y:.5f})" if is_w else f"{rid} ({best_y:.5f})"
            ax_val.plot(s["xs_val"], s["ys_val"], color=color, linewidth=lw, alpha=alpha, label=lbl)
            ax_val.scatter(
                [best_x],
                [best_y],
                color=color,
                marker="*",
                s=130 if is_w else 75,
                edgecolors="white" if is_w else "none",
                linewidths=0.6,
                zorder=5,
            )

        if ax_kl is not None and s["ys_kl"]:
            ax_kl.plot(s["xs_kl"], s["ys_kl"], color=color, linewidth=lw, alpha=alpha, label=rid)

        if ax_tr is not None and s["ys_tr"]:
            ax_tr.plot(s["xs_tr"], s["ys_tr"], color=color, linewidth=lw, alpha=alpha, label=rid)

    ax_val.set_title(val_title, fontsize=11, fontweight="semibold")
    ax_val.set_xlabel(x_label)
    ax_val.set_ylabel(sel_metric)
    ax_val.grid(True, alpha=0.25)
    ax_val.spines["top"].set_visible(False)
    ax_val.spines["right"].set_visible(False)
    ax_val.legend(fontsize=8.5, frameon=False)

    if ax_kl is not None:
        ax_kl.set_title("Validation KL", fontsize=11, fontweight="semibold")
        ax_kl.set_xlabel(x_label)
        ax_kl.set_ylabel("val_kl")
        ax_kl.grid(True, alpha=0.25)
        ax_kl.spines["top"].set_visible(False)
        ax_kl.spines["right"].set_visible(False)
        ax_kl.legend(fontsize=8.5, frameon=False)

    if ax_tr is not None:
        ax_tr.set_title("Train Loss", fontsize=11, fontweight="semibold")
        ax_tr.set_xlabel(x_label)
        ax_tr.set_ylabel("train_loss")
        ax_tr.grid(True, alpha=0.25)
        ax_tr.spines["top"].set_visible(False)
        ax_tr.spines["right"].set_visible(False)
        ax_tr.legend(fontsize=8.5, frameon=False)

    fig.tight_layout()
    return fig


def _slice_recon_pair(img: Any) -> tuple[Any, Any]:
    import numpy as np

    arr = np.asarray(img.convert("RGB"))
    h = arr.shape[0]
    if h == 140 and arr.shape[1] > 16:
        return arr[4:68, 4:-4], arr[72:136, 4:-4]
    half = max(1, h // 2)
    return arr[:half], arr[half : 2 * half]


def _build_sweep_recon_figure(
    runs: list[dict[str, Any]],
    res_root: Path | None,
    sel_metric: str,
    winner_id: str | None,
) -> Any:
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image

    from madgan.data.viz import _resolve_class_names

    orig_strip: np.ndarray | None = None
    run_rows: list[tuple[str, bool, float | None, np.ndarray]] = []
    for run in runs:
        rid = str(run.get("run_id", ""))
        gpath = _resolve_recon_grid_path(run, res_root)
        if gpath is None:
            continue
        try:
            with Image.open(gpath) as im:
                top, bottom = _slice_recon_pair(im)
        except Exception:
            continue
        if orig_strip is None:
            orig_strip = top
        else:
            ref_h, ref_w = orig_strip.shape[0], orig_strip.shape[1]
            if bottom.shape[0] != ref_h or bottom.shape[1] != ref_w:
                bottom = np.asarray(Image.fromarray(bottom).resize((ref_w, ref_h), Image.BILINEAR))
        run_rows.append(
            (
                rid,
                bool(winner_id and rid == winner_id),
                _resolve_run_metric(run, sel_metric),
                bottom,
            )
        )

    if orig_strip is None or not run_rows:
        return None

    n_rows = 1 + len(run_rows)
    fig_h = max(3.0, 1.25 * n_rows + 0.6)
    fig, axes = plt.subplots(n_rows, 1, figsize=(13.0, fig_h))
    if n_rows == 1:
        axes = [axes]

    ax0 = axes[0]
    ax0.imshow(orig_strip)
    ax0.set_xticks([])
    ax0.set_yticks([])
    for sp in ax0.spines.values():
        sp.set_visible(False)
    ax0.set_ylabel("Original\n(VAL)", rotation=0, ha="right", va="center", labelpad=10, fontsize=9.5, fontweight="semibold")

    ref_w = orig_strip.shape[1]
    class_map = _resolve_class_names(None, list(range(10)))
    centers = np.linspace(ref_w / 20.0, ref_w - ref_w / 20.0, 10)
    for cls_id, cx in enumerate(centers):
        ax0.text(
            float(cx),
            1.08,
            class_map.get(cls_id, f"class_{cls_id}"),
            transform=ax0.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    for ax, (rid, is_w, val_num, strip) in zip(axes[1:], run_rows):
        ax.imshow(strip)
        ax.set_xticks([])
        ax.set_yticks([])
        lbl_parts = [f"{rid} ★" if is_w else rid]
        if val_num is not None:
            lbl_parts.append(f"{sel_metric}={val_num:.5f}")
        ax.set_ylabel(
            "\n".join(lbl_parts),
            rotation=0,
            ha="right",
            va="center",
            labelpad=10,
            fontsize=9.0,
            fontweight="bold" if is_w else "normal",
            color="#2ea043" if is_w else plt.rcParams["axes.labelcolor"],
        )
        for sp in ax.spines.values():
            if is_w:
                sp.set_visible(True)
                sp.set_edgecolor("#2ea043")
                sp.set_linewidth(2.0)
            else:
                sp.set_visible(False)

    fig.suptitle("Validation Reconstructions Across Sweep Runs", fontsize=11.5, fontweight="semibold", y=0.985)
    fig.subplots_adjust(top=0.84, bottom=0.03, left=0.19, right=0.985, hspace=0.16)
    return fig


def _image_data_uri(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _render_per_run_cards(
    runs: list[dict[str, Any]],
    res_root: Path | None,
    sel_metric: str,
    winner_id: str | None,
) -> str:
    blocks: list[str] = ['<div style="display:flex;flex-direction:column;gap:14px;margin-top:12px;">']
    for run in runs:
        rid = str(run.get("run_id", ""))
        is_w = bool(winner_id and rid == winner_id)
        val_num = _resolve_run_metric(run, sel_metric)
        grid_file = _resolve_recon_grid_path(run, res_root)
        curves_file = _resolve_artifact_path(run, "curves_png", "curves_rel_path", res_root)
        if grid_file is None and curves_file is None:
            continue
        border = "1.5px solid rgba(46,160,67,0.75)" if is_w else "1px solid rgba(128,128,128,0.3)"
        badge = (
            f" <span style='font-size:12px;opacity:0.85;'>({html.escape(sel_metric)}={val_num:.5f})</span>"
            if val_num is not None
            else ""
        )
        star = " ★" if is_w else ""
        blocks.append(
            f'<div style="max-width:820px;border:{border};border-radius:8px;padding:12px;background:rgba(128,128,128,0.04);">'
            f'<div style="font-weight:600;font-size:14px;margin-bottom:8px;">{html.escape(rid + star)}{badge}</div>'
        )
        if grid_file is not None:
            blocks.append(
                f'<img src="{_image_data_uri(grid_file)}" style="display:block;width:100%;max-width:780px;height:auto;border-radius:4px;margin-bottom:8px;"/>'
            )
        if curves_file is not None:
            blocks.append(
                f'<img src="{_image_data_uri(curves_file)}" style="display:block;width:100%;max-width:620px;height:auto;border-radius:4px;"/>'
            )
        blocks.append("</div>")
    blocks.append("</div>")
    return "".join(blocks)


def show_sweep(
    report_or_path: dict[str, Any] | str | Path,
    *,
    results_root: str | Path | None = None,
    show_images: bool = True,
    per_run: bool = False,
) -> DisplayTable | None:
    """Display a formatted sweep comparison table and unified curves/reconstructions."""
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
        sel_val = _resolve_run_metric(run, sel_metric)
        val_mse = _resolve_run_metric(run, "val_mse")
        val_kl = _resolve_run_metric(run, "val_kl")
        row_entry: dict[str, Any] = {
            "run_id": run.get("run_id"),
            "latent_dim": int(latent_dim) if latent_dim is not None else None,
            "beta": run.get("beta"),
            "kl_warmup_epochs": run.get("kl_warmup_epochs"),
            sel_metric: sel_val,
            "active_units": active_str,
            "inference_ms_per_img": run.get("inference_ms_per_img"),
            "total_train_time_sec": run.get("total_train_time_sec"),
            "peak_gpu_mem_mb": run.get("peak_gpu_mem_mb"),
            "winner": "★" if winner_id and run.get("run_id") == winner_id else "",
        }
        if sel_metric != "val_mse":
            row_entry["val_mse"] = val_mse
        if sel_metric != "val_kl":
            row_entry["val_kl"] = val_kl
        rows.append(row_entry)

    cols = [
        ("run_id", "Run ID"),
        ("latent_dim", "Latent Dim"),
        ("beta", "Beta"),
        ("kl_warmup_epochs", "Warmup"),
        (
            sel_metric,
            "VAL -ELBO (b=1)"
            if sel_metric == "val_neg_elbo_beta1"
            else (sel_metric.upper() if sel_metric == "val_mse" else sel_metric),
        ),
        ("val_mse", "VAL MSE"),
        ("val_kl", "VAL KL"),
        ("active_units", "Active Units"),
        ("inference_ms_per_img", "Inf (ms/img)"),
        ("total_train_time_sec", "Train Time (s)"),
        ("peak_gpu_mem_mb", "Peak GPU (MB)"),
        ("winner", "Winner"),
    ]
    seen_keys: set[str] = set()
    cols = [
        (k, h)
        for k, h in cols
        if not (k in seen_keys or seen_keys.add(k))
        and (k in ("run_id", sel_metric) or any(r.get(k) not in (None, "") for r in rows))
    ]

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
        formatters={
            sel_metric: (
                (lambda v: f"{float(v):.2f}" if isinstance(v, (int, float)) else str(v))
                if sel_metric in ("val_neg_elbo_beta1", "val_kl", "val_recon_loss")
                else (lambda v: f"{float(v):.5f}" if isinstance(v, (int, float)) else str(v))
            ),
            "val_mse": lambda v: f"{float(v):.5f}" if isinstance(v, (int, float)) else str(v),
            "val_kl": lambda v: f"{float(v):.2f}" if isinstance(v, (int, float)) else str(v),
            "beta": lambda v: f"{float(v):.2f}" if isinstance(v, (int, float)) else str(v),
            "inference_ms_per_img": lambda v: f"{float(v):.3f}" if isinstance(v, (int, float)) else str(v),
            "total_train_time_sec": lambda v: f"{float(v):.1f}" if isinstance(v, (int, float)) else str(v),
            "peak_gpu_mem_mb": lambda v: f"{float(v):.1f}" if isinstance(v, (int, float)) else str(v),
        },
        highlight_row=lambda r: r.get("winner") == "★",
    )

    if show_images and _is_notebook_environment():
        import matplotlib.pyplot as plt
        from IPython.display import HTML, display

        display(table)
        if per_run:
            display(HTML(_render_per_run_cards(runs, res_root, sel_metric, winner_id)))
            return None

        fig_curves = _build_sweep_curves_figure(runs, res_root, sel_metric, winner_id)
        if fig_curves is not None:
            plt.show()
            plt.close(fig_curves)
        else:
            curve_cards = [
                f'<div style="max-width:680px;margin:10px 0;border:1px solid rgba(128,128,128,0.3);border-radius:8px;padding:10px;">'
                f'<div style="font-weight:600;margin-bottom:6px;">{html.escape(str(r.get("run_id", "")))}</div>'
                f'<img src="{_image_data_uri(cf)}" style="display:block;width:100%;max-width:640px;height:auto;border-radius:4px;"/></div>'
                for r in runs
                if (cf := _resolve_artifact_path(r, "curves_png", "curves_rel_path", res_root)) is not None
            ]
            if curve_cards:
                display(HTML("".join(curve_cards)))

        fig_recon = _build_sweep_recon_figure(runs, res_root, sel_metric, winner_id)
        if fig_recon is not None:
            plt.show()
            plt.close(fig_recon)
        return None

    return table


__all__ = [
    "_build_sweep_curves_figure",
    "_build_sweep_recon_figure",
    "describe",
    "describe_run",
    "describe_sweep",
    "show_sweep",
]
