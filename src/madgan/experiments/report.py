"""Adaptive data-driven reporting: declarative tables, presence pruning, and VAL-only selection."""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from madgan.core.config import get_paths, load_base_config
from madgan.core.io import atomic_write_file
from madgan.metrics.base import METRIC_SPECS
from madgan.metrics.classification import (
    compare_models_by_std_rule,
    format_confusion_matrix_ascii,
    plt,
    save_confusion_matrix_png,
    summarize_repeats,
)


@dataclass(frozen=True)
class ColumnSpec:
    """Declarative column definition resolved from flat/nested run JSON records."""

    key: str
    header: str
    fmt: str = ".4f"
    source: str = "val_metrics"  # "root", "config", "val_metrics", "test_metrics"
    always_show: bool = False
    fallback_keys: tuple[str, ...] = ()


@dataclass(frozen=True)
class TableSpec:
    """Declarative table specification rendered via presence-based column pruning."""

    table_id: str
    title: str
    columns: tuple[ColumnSpec, ...]


def _fmt_for(key: str, default: str) -> str:
    spec = METRIC_SPECS.get(key)
    return spec.fmt if spec is not None else default


TABLE_1_1_SPEC = TableSpec(
    table_id="table_1_1_dataset_summary",
    title="Table 1.1: Dataset & Split Overview",
    columns=(
        ColumnSpec("dataset_name", "Dataset", "s", source="root", always_show=True),
        ColumnSpec("num_classes", "Classes", "d", source="root", always_show=True),
        ColumnSpec("image_size", "Image Size", "d", source="root", always_show=True),
        ColumnSpec("train_100pct", "TRAIN (100%)", "d", source="root", always_show=True),
        ColumnSpec("train_10pct", "TRAIN (10%)", "d", source="root", always_show=True),
        ColumnSpec("val_count", "VAL", "d", source="root", always_show=True),
        ColumnSpec("test_count", "TEST", "d", source="root", always_show=True),
    ),
)

TABLE_1_2_SPEC = TableSpec(
    table_id="table_1_2_representation_models",
    title="Table 1.2: Representation Models (VAL Comparison)",
    columns=(
        ColumnSpec("run_id", "Run ID", "s", source="root", always_show=True),
        ColumnSpec(
            "model_type",
            "Model Type",
            "s",
            source="root",
            always_show=True,
            fallback_keys=("config.model.type",),
        ),
        ColumnSpec(
            "model.latent_dim",
            "Latent Dim",
            _fmt_for("latent_dim", "d"),
            source="config",
            always_show=True,
            fallback_keys=("val_metrics.latent_dim",),
        ),
        ColumnSpec(
            "train.noise_std",
            "Noise Std",
            ".2f",
            source="config",
            always_show=False,
            fallback_keys=("model.noise_std",),
        ),
        ColumnSpec(
            "model.beta",
            "Beta",
            ".2f",
            source="config",
            always_show=False,
            fallback_keys=("loss.beta", "val_metrics.beta"),
        ),
        ColumnSpec(
            "val_mse",
            "VAL MSE",
            _fmt_for("val_mse", ".6f"),
            source="val_metrics",
            always_show=True,
            fallback_keys=("val_metrics.mse",),
        ),
        ColumnSpec("val_kl", "VAL KL", ".4f", source="val_metrics", always_show=False),
        ColumnSpec(
            "val_neg_elbo_beta1",
            "VAL -ELBO (b=1)",
            ".4f",
            source="val_metrics",
            always_show=False,
        ),
        ColumnSpec(
            "active_units",
            "Active Units",
            _fmt_for("active_units", "d"),
            source="val_metrics",
            always_show=True,
        ),
        ColumnSpec("val_fid", "VAL FID", ".2f", source="val_metrics", always_show=False),
        ColumnSpec("val_kid", "VAL KID", ".4f", source="val_metrics", always_show=False),
        ColumnSpec(
            "inference_ms_per_img",
            "Inf (ms/img)",
            ".4f",
            source="root",
            always_show=False,
            fallback_keys=("val_metrics.inference_ms_per_img",),
        ),
        ColumnSpec(
            "total_train_time_sec",
            "Train Time (s)",
            ".2f",
            source="root",
            always_show=True,
        ),
        ColumnSpec(
            "peak_gpu_mem_mb",
            "Peak GPU (MB)",
            ".1f",
            source="root",
            always_show=True,
        ),
    ),
)

TABLE_1_3_SPEC = TableSpec(
    table_id="table_1_3_classifiers_100pct",
    title="Table 1.3: Downstream Classifiers & Probes (100% Labels)",
    columns=(
        ColumnSpec(
            "suite_id",
            "Model / Suite",
            "s",
            source="root",
            always_show=True,
            fallback_keys=("run_id",),
        ),
        ColumnSpec(
            "model_type",
            "Model Type",
            "s",
            source="root",
            always_show=True,
            fallback_keys=("config.model.type",),
        ),
        ColumnSpec("val_loss", "VAL Loss", ".4f", source="val_metrics", always_show=False),
        ColumnSpec(
            "val_top1_acc",
            "VAL Top-1",
            _fmt_for("val_top1_acc", ".4f"),
            source="val_metrics",
            always_show=True,
        ),
        ColumnSpec(
            "val_macro_f1",
            "VAL Macro-F1",
            _fmt_for("val_macro_f1", ".4f"),
            source="val_metrics",
            always_show=True,
        ),
        ColumnSpec("test_loss", "TEST Loss", ".4f", source="test_metrics", always_show=False),
        ColumnSpec(
            "test_top1_acc",
            "TEST Top-1",
            _fmt_for("test_top1_acc", ".4f"),
            source="test_metrics",
            always_show=False,
        ),
        ColumnSpec(
            "test_macro_f1",
            "TEST Macro-F1",
            _fmt_for("test_macro_f1", ".4f"),
            source="test_metrics",
            always_show=False,
        ),
        ColumnSpec("num_params", "Params", "d", source="root", always_show=True),
        ColumnSpec(
            "inference_ms_per_img",
            "Inf (ms/img)",
            ".4f",
            source="root",
            always_show=False,
            fallback_keys=("val_metrics.inference_ms_per_img",),
        ),
        ColumnSpec(
            "total_train_time_sec",
            "Train Time (s)",
            ".2f",
            source="root",
            always_show=True,
        ),
        ColumnSpec(
            "peak_gpu_mem_mb",
            "Peak GPU (MB)",
            ".1f",
            source="root",
            always_show=False,
        ),
        ColumnSpec("note", "Note", "s", source="root", always_show=True),
    ),
)

TABLE_1_4_SPEC = TableSpec(
    table_id="table_1_4_classifiers_10pct",
    title="Table 1.4: Downstream Classifiers & Probes (10% Labels, Mean +/- Std)",
    columns=TABLE_1_3_SPEC.columns,
)


def _lookup_dotted(mapping: Any, dotted_key: str) -> Any:
    if not isinstance(mapping, dict):
        return None
    if dotted_key in mapping:
        return mapping[dotted_key]
    curr: Any = mapping
    for part in dotted_key.split("."):
        if not isinstance(curr, dict) or part not in curr:
            return None
        curr = curr[part]
    return curr


def _resolve_field(record: dict[str, Any], source: str, key: str) -> Any:
    for prefix in ("root.", "config.", "val_metrics.", "test_metrics."):
        if key.startswith(prefix):
            sec = prefix[:-1]
            sub_key = key[len(prefix) :]
            if sec == "root":
                return _lookup_dotted(record, sub_key)
            return _lookup_dotted(record.get(sec), sub_key)

    if source == "root":
        return _lookup_dotted(record, key)
    if source == "config":
        return _lookup_dotted(record.get("config"), key)
    val = _lookup_dotted(record.get(source), key)
    if val is not None:
        return val
    return None


def resolve_column_value(record: dict[str, Any], col: ColumnSpec) -> Any:
    """Resolve a cell value from ``record`` checking primary ``source.key`` and fallbacks."""
    val = _resolve_field(record, col.source, col.key)
    if val is not None:
        return val
    for fb in col.fallback_keys:
        val = _resolve_field(record, col.source, fb)
        if val is not None:
            return val
    return None


def format_cell(value: Any, fmt: str) -> str:
    """Format a resolved cell value (scalars, ``{mean, std}`` repeat stats, or missing)."""
    if value is None:
        return "—"
    if isinstance(value, dict) and "mean" in value and "std" in value:
        digits_fmt = fmt if fmt != "d" else ".1f"
        return f"{float(value['mean']):{digits_fmt}} +/- {float(value['std']):{digits_fmt}}"
    if isinstance(value, bool):
        return str(value)
    if fmt == "d" and isinstance(value, (int, float)):
        return f"{int(round(float(value))):d}"
    if isinstance(value, (int, float)) and fmt != "s":
        return format(value, fmt)
    return str(value)


def build_adaptive_table(
    records: Sequence[dict[str, Any]],
    spec: TableSpec,
) -> tuple[list[ColumnSpec], list[dict[str, str]]]:
    """Prune optional columns absent across all records and format rows."""
    if not records:
        return [], []

    raw_rows: list[list[Any]] = [
        [resolve_column_value(rec, col) for col in spec.columns] for rec in records
    ]

    kept_indices: list[int] = []
    for idx, col in enumerate(spec.columns):
        if col.always_show or any(row[idx] is not None for row in raw_rows):
            kept_indices.append(idx)

    active_cols = [spec.columns[idx] for idx in kept_indices]
    formatted_rows: list[dict[str, str]] = []
    for row_vals in raw_rows:
        row_dict: dict[str, str] = {}
        for idx, col in zip(kept_indices, active_cols):
            row_dict[col.header] = format_cell(row_vals[idx], col.fmt)
        formatted_rows.append(row_dict)

    return active_cols, formatted_rows


def render_markdown_table(
    columns: Sequence[ColumnSpec],
    rows: Sequence[dict[str, str]],
) -> str:
    """Render an adaptive table as GitHub-flavored Markdown."""
    if not columns or not rows:
        return "_No records available._"
    headers = [c.header for c in columns]
    aligns = ["---" if c.fmt == "s" else "---:" for c in columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(aligns) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(h, "—")) for h in headers) + " |")
    return "\n".join(lines)


def write_csv_table(
    path: str | Path,
    columns: Sequence[ColumnSpec],
    rows: Sequence[dict[str, str]],
) -> Path:
    """Atomically write formatted table rows to CSV."""
    target = Path(path)
    fieldnames = [c.header for c in columns]

    def _write(tmp_path: Path) -> None:
        with tmp_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    atomic_write_file(target, _write)
    return target


def load_run_records(results_root: str | Path) -> list[dict[str, Any]]:
    """Load all flat JSON run records from ``<results_root>/runs/*.json``."""
    runs_dir = Path(results_root).expanduser().resolve() / "runs"
    if not runs_dir.exists():
        return []
    records: list[dict[str, Any]] = []
    for p in sorted(runs_dir.glob("*.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        rec.setdefault("run_id", p.stem)
        records.append(rec)
    return records


def _metric_higher_is_better(metric: str) -> bool:
    spec = METRIC_SPECS.get(metric)
    if spec is not None:
        return bool(spec.higher_is_better)
    lower = str(metric).lower()
    if any(tok in lower for tok in ("loss", "mse", "kl", "neg_elbo", "fid", "kid", "error")):
        return False
    return True


def select_best_run(
    records: Sequence[dict[str, Any]],
    *,
    metric: str | None = None,
    higher_is_better: bool | None = None,
) -> dict[str, Any]:
    """Select the winning run strictly from VAL metrics (never TEST)."""
    if not records:
        raise ValueError("Cannot select best run from empty records list.")

    resolved_metric = metric
    if not resolved_metric:
        for rec in records:
            if rec.get("selection_metric"):
                resolved_metric = str(rec["selection_metric"])
                break
    if not resolved_metric:
        task = str(records[0].get("task", "")).lower()
        if task == "ae":
            resolved_metric = "val_mse"
        elif task == "vae":
            resolved_metric = "val_neg_elbo_beta1"
        else:
            resolved_metric = "val_macro_f1"

    if resolved_metric.startswith("test_"):
        raise ValueError(
            f"Winner selection on TEST metric '{resolved_metric}' is forbidden; use a VAL metric."
        )

    hib = (
        bool(higher_is_better)
        if higher_is_better is not None
        else _metric_higher_is_better(resolved_metric)
    )
    sign = 1.0 if hib else -1.0

    def _score_tuple(rec: dict[str, Any]) -> tuple[float, float]:
        val_m = rec.get("val_metrics") or {}
        primary = val_m.get(resolved_metric, rec.get(resolved_metric))
        if primary is None:
            p_score = float("-inf")
        else:
            p_score = sign * float(primary)
        val_loss = val_m.get("val_loss", rec.get("val_loss"))
        tie = -float(val_loss) if val_loss is not None else 0.0
        return (p_score, tie)

    return max(records, key=_score_tuple)


def _extract_suite_key(rec: dict[str, Any]) -> str:
    if rec.get("suite_id"):
        return str(rec["suite_id"])
    rid = str(rec.get("run_id", ""))
    m = re.match(r"^(.*?)_(?:10pct_seed\d+|(?:t\d+|[a-z]+_t\d+))$", rid)
    return m.group(1) if m else rid


def _aggregate_10pct_group(group_key: str, recs: list[dict[str, Any]]) -> dict[str, Any]:
    first = recs[0]
    val_keys: set[str] = set()
    test_keys: set[str] = set()
    for r in recs:
        for k, v in (r.get("val_metrics") or {}).items():
            if k != "confusion_matrix" and isinstance(v, (int, float)):
                val_keys.add(k)
        for k, v in (r.get("test_metrics") or {}).items():
            if k != "confusion_matrix" and isinstance(v, (int, float)):
                test_keys.add(k)

    val_agg: dict[str, Any] = {}
    for k in sorted(val_keys):
        vals = [float((r.get("val_metrics") or {})[k]) for r in recs if k in (r.get("val_metrics") or {})]
        if vals:
            val_agg[k] = summarize_repeats(vals)

    test_agg: dict[str, Any] = {}
    for k in sorted(test_keys):
        vals = [float((r.get("test_metrics") or {})[k]) for r in recs if k in (r.get("test_metrics") or {})]
        if vals:
            test_agg[k] = summarize_repeats(vals)

    times = [float(r["total_train_time_sec"]) for r in recs if r.get("total_train_time_sec") is not None]
    inf_vals = [float(r["inference_ms_per_img"]) for r in recs if r.get("inference_ms_per_img") is not None]
    gpu_vals = [float(r["peak_gpu_mem_mb"]) for r in recs if r.get("peak_gpu_mem_mb") is not None]

    is_ceiling = any(bool(r.get("is_ceiling", False)) for r in recs)
    return {
        "suite_id": group_key,
        "run_id": group_key,
        "model_type": first.get("model_type"),
        "is_ceiling": is_ceiling,
        "num_params": first.get("num_params"),
        "total_train_time_sec": summarize_repeats(times) if times else None,
        "inference_ms_per_img": summarize_repeats(inf_vals) if inf_vals else None,
        "peak_gpu_mem_mb": summarize_repeats(gpu_vals) if gpu_vals else None,
        "val_metrics": val_agg,
        "test_metrics": test_agg,
        "note": "Ceiling (compare on TEST only)" if is_ceiling else "Fair comparison",
    }


def _build_dataset_summary_record(
    records: Sequence[dict[str, Any]],
    data_root: str | Path | None = None,
) -> dict[str, Any]:
    paths = get_paths(data_root)
    if paths["splits_json_path"].is_file() and paths["meta_json_path"].is_file():
        splits = json.loads(paths["splits_json_path"].read_text(encoding="utf-8"))
        meta = json.loads(paths["meta_json_path"].read_text(encoding="utf-8"))
        return {
            "dataset_name": meta.get("dataset_name", "ImageNet-10 (64x64)"),
            "num_classes": int(meta.get("num_classes", 10)),
            "image_size": int(meta.get("image_size", 64)),
            "train_100pct": int(len(splits.get("train_idx", []))),
            "train_10pct": int(len(splits.get("train_10pct_idx", []))),
            "val_count": int(len(splits.get("val_idx", []))),
            "test_count": int(len(splits.get("test_idx", []))),
        }

    cfg = next((r["config"] for r in records if isinstance(r.get("config"), dict)), None)
    if cfg is None:
        cfg = load_base_config()
    ds = cfg.get("dataset") or {}
    return {
        "dataset_name": "ImageNet-10 (64x64)",
        "num_classes": int(len(ds.get("classes", [])) or 10),
        "image_size": int(ds.get("image_size", 64)),
        "train_100pct": None,
        "train_10pct": None,
        "val_count": None,
        "test_count": None,
    }


def generate_report(
    results_root: str | Path,
    output_dir: str | Path | None = None,
    *,
    data_root: str | Path | None = None,
) -> dict[str, Any]:
    """Generate adaptive Tables 1.1-1.4 CSVs, Markdown report, std-rule verdicts, and CM."""
    res_root = Path(results_root).expanduser().resolve()
    out_dir = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else (res_root / "final_report")
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    records = load_run_records(res_root)
    if not records:
        raise FileNotFoundError(f"No run JSON records found under {res_root / 'runs'}")

    # 1. Table 1.1: Dataset & Split Overview
    ds_rec = _build_dataset_summary_record(records, data_root=data_root)
    t11_cols, t11_rows = build_adaptive_table([ds_rec], TABLE_1_1_SPEC)
    t11_csv = write_csv_table(out_dir / f"{TABLE_1_1_SPEC.table_id}.csv", t11_cols, t11_rows)

    # 2. Table 1.2: Representation Models (AE / VAE / VAE-GAN)
    rep_records = [
        r
        for r in records
        if str(r.get("task", "")).lower() in ("ae", "vae", "vaegan")
        and r.get("val_metrics")
    ]
    t12_cols, t12_rows = build_adaptive_table(rep_records, TABLE_1_2_SPEC)
    t12_csv = (
        write_csv_table(out_dir / f"{TABLE_1_2_SPEC.table_id}.csv", t12_cols, t12_rows)
        if t12_rows
        else None
    )
    best_rep_run = select_best_run(rep_records) if rep_records else None

    # 3. Table 1.3: Downstream Classifiers & Probes (100% Labels, VAL-only suite winner)
    cls_records = [
        r
        for r in records
        if str(r.get("task", "")).lower() in ("classifier", "probe")
        and r.get("val_metrics")
    ]
    cls_100_groups: dict[str, list[dict[str, Any]]] = {}
    for rec in cls_records:
        if str(rec.get("split_regime", "100pct")) != "100pct":
            continue
        gkey = _extract_suite_key(rec)
        cls_100_groups.setdefault(gkey, []).append(rec)

    cls_100_winners: list[dict[str, Any]] = []
    for gkey in sorted(cls_100_groups.keys()):
        winner = dict(select_best_run(cls_100_groups[gkey], metric="val_macro_f1"))
        winner["suite_id"] = winner.get("suite_id") or gkey
        winner["note"] = (
            "Ceiling (compare on TEST only)"
            if bool(winner.get("is_ceiling", False))
            else "Fair comparison"
        )
        cls_100_winners.append(winner)

    t13_cols, t13_rows = build_adaptive_table(cls_100_winners, TABLE_1_3_SPEC)
    t13_csv = (
        write_csv_table(out_dir / f"{TABLE_1_3_SPEC.table_id}.csv", t13_cols, t13_rows)
        if t13_rows
        else None
    )

    # 4. Table 1.4: Downstream Classifiers & Probes (10% Labels, 3-seed mean +/- std)
    cls_10_groups: dict[str, list[dict[str, Any]]] = {}
    for rec in cls_records:
        if str(rec.get("split_regime", "")) != "10pct":
            continue
        gkey = _extract_suite_key(rec)
        cls_10_groups.setdefault(gkey, []).append(rec)

    cls_10_agg = [
        _aggregate_10pct_group(gkey, cls_10_groups[gkey])
        for gkey in sorted(cls_10_groups.keys())
    ]
    t14_cols, t14_rows = build_adaptive_table(cls_10_agg, TABLE_1_4_SPEC)
    t14_csv = (
        write_csv_table(out_dir / f"{TABLE_1_4_SPEC.table_id}.csv", t14_cols, t14_rows)
        if t14_rows
        else None
    )

    # 5. Pairwise std-rule comparisons on fair 10%-label suites
    fair_10_keys = [
        gkey
        for gkey in sorted(cls_10_groups.keys())
        if not any(bool(r.get("is_ceiling", False)) for r in cls_10_groups[gkey])
    ]
    comparisons: dict[str, list[dict[str, Any]]] = {}
    candidate_comp_metrics = ("val_macro_f1", "val_top1_acc", "test_macro_f1", "test_top1_acc")
    for metric_name in candidate_comp_metrics:
        section = "test_metrics" if metric_name.startswith("test_") else "val_metrics"
        hib = _metric_higher_is_better(metric_name)
        pair_items: list[dict[str, Any]] = []
        for i in range(len(fair_10_keys)):
            for j in range(i + 1, len(fair_10_keys)):
                ka, kb = fair_10_keys[i], fair_10_keys[j]
                scores_a = [
                    float((r.get(section) or {})[metric_name])
                    for r in cls_10_groups[ka]
                    if metric_name in (r.get(section) or {})
                ]
                scores_b = [
                    float((r.get(section) or {})[metric_name])
                    for r in cls_10_groups[kb]
                    if metric_name in (r.get(section) or {})
                ]
                if scores_a and scores_b:
                    pair_items.append(
                        compare_models_by_std_rule(
                            ka, scores_a, kb, scores_b, higher_is_better=hib
                        )
                    )
        if pair_items:
            comparisons[metric_name] = pair_items

    atomic_write_file(
        out_dir / "final_comparisons.json",
        lambda tmp: tmp.write_text(json.dumps(comparisons, indent=2), encoding="utf-8"),
    )

    # 6. Best fair classifier selection (STRICTLY VAL val_macro_f1; never TEST!)
    fair_100 = [r for r in cls_100_winners if not bool(r.get("is_ceiling", False))]
    best_fair_cls = (
        select_best_run(fair_100, metric="val_macro_f1") if fair_100 else None
    )

    cm_txt_path: Path | None = None
    cm_png_path: Path | None = None
    if best_fair_cls is not None:
        test_m = best_fair_cls.get("test_metrics") or {}
        if "confusion_matrix" in test_m:
            best_cm = np.asarray(test_m["confusion_matrix"], dtype=np.int64)
            cm_ascii = format_confusion_matrix_ascii(best_cm)
            cm_txt_path = out_dir / "best_model_confusion_matrix.txt"
            atomic_write_file(
                cm_txt_path,
                lambda tmp: tmp.write_text(
                    f"Best Fair Model (by val_macro_f1): {best_fair_cls['suite_id']}\n\n{cm_ascii}\n",
                    encoding="utf-8",
                ),
            )
            if plt is not None:
                cm_png_path = save_confusion_matrix_png(
                    best_cm,
                    out_dir / "best_model_confusion_matrix.png",
                    title=f"TEST Confusion Matrix - {best_fair_cls['suite_id']}",
                )

    # 7. Render Markdown report
    md_lines: list[str] = [
        "# MadGan Experiment Report",
        "",
        f"## {TABLE_1_1_SPEC.title}",
        "",
        render_markdown_table(t11_cols, t11_rows),
    ]

    if t12_rows:
        md_lines += ["", f"## {TABLE_1_2_SPEC.title}", "", render_markdown_table(t12_cols, t12_rows)]
        if best_rep_run is not None:
            md_lines += ["", f"**Best Representation Model (VAL):** `{best_rep_run['run_id']}`"]

    if t13_rows:
        md_lines += ["", f"## {TABLE_1_3_SPEC.title}", "", render_markdown_table(t13_cols, t13_rows)]
        if best_fair_cls is not None:
            val_f1 = (best_fair_cls.get("val_metrics") or {}).get("val_macro_f1")
            md_lines += [
                "",
                f"**Best Fair Classifier (selected strictly by `val_macro_f1`):** "
                f"`{best_fair_cls['suite_id']}` (val_macro_f1={float(val_f1):.4f})"
                if val_f1 is not None
                else f"**Best Fair Classifier (by `val_macro_f1`):** `{best_fair_cls['suite_id']}`",
            ]

    if t14_rows:
        md_lines += ["", f"## {TABLE_1_4_SPEC.title}", "", render_markdown_table(t14_cols, t14_rows)]

    if comparisons:
        md_lines += ["", "## Pairwise Std-Rule Verdicts (`|mean_A - mean_B| > max(std_A, std_B)`)", ""]
        for mname, items in comparisons.items():
            md_lines.append(f"### {mname}")
            for item in items:
                md_lines.append(f"- {item['verdict']}")
            md_lines.append("")

    if cm_txt_path is not None:
        md_lines += [
            f"## TEST Confusion Matrix ({best_fair_cls['suite_id']})",  # type: ignore[index]
            "",
            "```text",
            cm_txt_path.read_text(encoding="utf-8").strip(),
            "```",
        ]

    # Include any logged *_trials.csv files found under artifacts/
    artifacts_dir = res_root / "artifacts"
    if artifacts_dir.exists():
        trial_csvs = sorted(artifacts_dir.glob("*/*_trials.csv"))
        if trial_csvs:
            md_lines += ["", "## Logged Hyperparameter Trials", ""]
            for tcsv in trial_csvs:
                with tcsv.open("r", encoding="utf-8", newline="") as f:
                    t_rows = list(csv.DictReader(f))
                if not t_rows:
                    continue
                cols = list(t_rows[0].keys())
                md_lines += [f"### {tcsv.parent.name} ({len(t_rows)} trials)", ""]
                md_lines.append("| " + " | ".join(cols) + " |")
                md_lines.append("|" + "|".join(["---"] * len(cols)) + "|")
                for tr in t_rows:
                    md_lines.append("| " + " | ".join(str(tr[c]) for c in cols) + " |")
                md_lines.append("")

    report_md = out_dir / "final_report.md"
    atomic_write_file(
        report_md,
        lambda tmp: tmp.write_text("\n".join(md_lines).rstrip() + "\n", encoding="utf-8"),
    )

    return {
        "report_dir": str(out_dir),
        "report_md": str(report_md),
        "table_1_1_csv": str(t11_csv),
        "table_1_2_csv": str(t12_csv) if t12_csv else None,
        "table_1_3_csv": str(t13_csv) if t13_csv else None,
        "table_1_4_csv": str(t14_csv) if t14_csv else None,
        "table_1_1_columns": [c.header for c in t11_cols],
        "table_1_2_columns": [c.header for c in t12_cols],
        "table_1_3_columns": [c.header for c in t13_cols],
        "table_1_4_columns": [c.header for c in t14_cols],
        "best_representation_model": best_rep_run["run_id"] if best_rep_run else None,
        "best_fair_classifier": best_fair_cls["suite_id"] if best_fair_cls else None,
        "comparisons": comparisons,
        "cm_txt": str(cm_txt_path) if cm_txt_path else None,
        "cm_png": str(cm_png_path) if cm_png_path else None,
    }


__all__ = [
    "ColumnSpec",
    "TABLE_1_1_SPEC",
    "TABLE_1_2_SPEC",
    "TABLE_1_3_SPEC",
    "TABLE_1_4_SPEC",
    "TableSpec",
    "build_adaptive_table",
    "format_cell",
    "generate_report",
    "load_run_records",
    "render_markdown_table",
    "resolve_column_value",
    "select_best_run",
    "write_csv_table",
]
