# Final report aggregator: builds the 100% & 10% comparison tables, logs all trials,
# applies the automatic (mean gap > max std) rule, and saves the best TEST confusion matrix.

import csv
import json
from pathlib import Path

import numpy as np

from src.utils.checkpoint import atomic_write_file
from src.utils.metrics import (
    compare_models_by_std_rule,
    format_confusion_matrix_ascii,
    plt,
    save_confusion_matrix_png,
)

# Registry of all 5 Part B classifiers in clean report order.
MODEL_REGISTRY = [
    {
        "key": "linear",
        "display_name": "Frozen Linear Probe",
        "summary_rel": "probe_linear/linear_summary.json",
        "trials_rel": "probe_linear/linear_trials.csv",
        "is_ceiling": False,
    },
    {
        "key": "mlp",
        "display_name": "Frozen MLP Probe (1-hidden)",
        "summary_rel": "probe_mlp/mlp_summary.json",
        "trials_rel": "probe_mlp/mlp_trials.csv",
        "is_ceiling": False,
    },
    {
        "key": "ae_finetune",
        "display_name": "Fine-Tuned AE Encoder",
        "summary_rel": "ae_finetune/ae_finetune_summary.json",
        "trials_rel": "ae_finetune/ae_finetune_trials.csv",
        "is_ceiling": False,
    },
    {
        "key": "random_baseline",
        "display_name": "Random-Init Baseline",
        "summary_rel": "random_baseline/random_baseline_summary.json",
        "trials_rel": "random_baseline/random_baseline_trials.csv",
        "is_ceiling": False,
    },
    {
        "key": "resnet18_ceiling",
        "display_name": "ResNet-18 (Pretrained Ceiling)",
        "summary_rel": "resnet18_ceiling/resnet18_ceiling_summary.json",
        "trials_rel": "resnet18_ceiling/resnet18_ceiling_trials.csv",
        "is_ceiling": True,
    },
]


def load_part_b_summaries(results_root):
    """Load available Part B model summaries from <results_root>/part_b/."""
    part_b_dir = Path(results_root) / "part_b"
    loaded = {}
    for entry in MODEL_REGISTRY:
        spath = part_b_dir / entry["summary_rel"]
        if spath.exists():
            data = json.loads(spath.read_text(encoding="ascii"))
            data["_meta"] = entry
            loaded[entry["key"]] = data
    return loaded


def _fmt_mean_std(stat_dict, digits=4):
    return f"{stat_dict['mean']:.{digits}f} +/- {stat_dict['std']:.{digits}f}"


def build_report_rows(summaries):
    """Build report table rows for BOTH 100% labels and 10% labels (mean +/- std)."""
    rows = []
    for entry in MODEL_REGISTRY:
        key = entry["key"]
        if key not in summaries:
            continue
        data = summaries[key]
        note = "Ceiling (compare on TEST only)" if entry["is_ceiling"] else "Fair comparison"

        # 100%-label winning trial row
        b100 = data["best_100pct"]
        rows.append(
            {
                "model_key": key,
                "model": entry["display_name"],
                "label_regime": "100%",
                "val_top1_acc": f"{b100['val_top1_acc']:.4f}",
                "val_macro_f1": f"{b100['val_macro_f1']:.4f}",
                "test_top1_acc": f"{b100['test_top1_acc']:.4f}",
                "test_macro_f1": f"{b100['test_macro_f1']:.4f}",
                "num_params": int(b100["num_params"]),
                "train_time_sec": f"{b100['total_train_time_sec']:.2f}",
                "note": note,
            }
        )

        # 10%-label 3-seed mean +/- std row
        s10 = data["summary_10pct"]
        rows.append(
            {
                "model_key": key,
                "model": entry["display_name"],
                "label_regime": "10% (3 seeds)",
                "val_top1_acc": _fmt_mean_std(s10["val_top1_acc"]),
                "val_macro_f1": _fmt_mean_std(s10["val_macro_f1"]),
                "test_top1_acc": _fmt_mean_std(s10["test_top1_acc"]),
                "test_macro_f1": _fmt_mean_std(s10["test_macro_f1"]),
                "num_params": int(s10["num_params"]),
                "train_time_sec": _fmt_mean_std(s10["train_time_sec"], digits=2),
                "note": note,
            }
        )
    return rows


def build_pairwise_comparisons(summaries):
    """Apply the (mean gap > max std) rule across all pairs of non-ceiling models (10% labels)."""
    fair_entries = [e for e in MODEL_REGISTRY if not e["is_ceiling"] and e["key"] in summaries]
    comparisons = {"test_top1_acc": [], "test_macro_f1": []}

    for i in range(len(fair_entries)):
        for j in range(i + 1, len(fair_entries)):
            ea = fair_entries[i]
            eb = fair_entries[j]
            sa = summaries[ea["key"]]["runs_10pct"]
            sb = summaries[eb["key"]]["runs_10pct"]

            for metric in ("test_top1_acc", "test_macro_f1"):
                scores_a = [r[metric] for r in sa]
                scores_b = [r[metric] for r in sb]
                comparisons[metric].append(
                    compare_models_by_std_rule(ea["display_name"], scores_a, eb["display_name"], scores_b)
                )
    return comparisons


def _read_trials_csv(path):
    if not path.exists():
        return []
    with path.open("r", encoding="ascii", newline="") as f:
        return list(csv.DictReader(f))


def generate_final_report(results_root, output_dir=None):
    """Generate final CSV table, Markdown report (with ALL trials), std-rule verdicts, and TEST CM."""
    res_root = Path(results_root)
    part_b_dir = res_root / "part_b"
    out_dir = Path(output_dir) if output_dir else (res_root / "final_report")
    out_dir.mkdir(parents=True, exist_ok=True)

    summaries = load_part_b_summaries(res_root)
    if not summaries:
        raise FileNotFoundError(f"No Part B summary JSONs found under {part_b_dir}")

    rows = build_report_rows(summaries)
    comparisons = build_pairwise_comparisons(summaries)

    # 1. Save main comparison CSV atomically.
    csv_fields = [
        "model",
        "label_regime",
        "val_top1_acc",
        "val_macro_f1",
        "test_top1_acc",
        "test_macro_f1",
        "num_params",
        "train_time_sec",
        "note",
    ]

    def _write_csv(tmp_path):
        with tmp_path.open("w", encoding="ascii", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=csv_fields)
            writer.writeheader()
            for r in rows:
                writer.writerow({k: r[k] for k in csv_fields})

    atomic_write_file(out_dir / "final_report_table.csv", _write_csv)

    # 2. Pick best fair (non-ceiling) model on 100%-label TEST Top-1 accuracy for confusion matrix.
    fair_keys = [e["key"] for e in MODEL_REGISTRY if not e["is_ceiling"] and e["key"] in summaries]
    best_fair_key = max(fair_keys, key=lambda k: summaries[k]["best_100pct"]["test_top1_acc"])
    best_entry = next(e for e in MODEL_REGISTRY if e["key"] == best_fair_key)
    best_cm = np.asarray(summaries[best_fair_key]["best_100pct"]["test_confusion_matrix"], dtype=np.int64)
    cm_ascii = format_confusion_matrix_ascii(best_cm)

    atomic_write_file(
        out_dir / "best_model_confusion_matrix.txt",
        lambda tmp: tmp.write_text(
            f"Best Fair Model (100% TEST Top-1): {best_entry['display_name']}\n\n{cm_ascii}\n",
            encoding="ascii",
        ),
    )

    cm_png_path = None
    if plt is not None:
        cm_png_path = save_confusion_matrix_png(
            best_cm,
            out_dir / "best_model_confusion_matrix.png",
            title=f"TEST Confusion Matrix - {best_entry['display_name']}",
        )

    # 3. Save pairwise std-rule verdicts JSON atomically.
    atomic_write_file(
        out_dir / "final_comparisons.json",
        lambda tmp: tmp.write_text(json.dumps(comparisons, indent=2), encoding="ascii"),
    )

    # 4. Build full Markdown report including ALL trials from every model.
    md_lines = [
        "# CSE473 Team T47 - Final Evaluation Report",
        "",
        "## 1. Main Classifier Comparison (100% and 10% Labels)",
        "",
        "| Model | Labels | VAL Top-1 | VAL Macro-F1 | TEST Top-1 | TEST Macro-F1 | Params | Time (s) | Note |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['model']} | {r['label_regime']} | {r['val_top1_acc']} | {r['val_macro_f1']} | "
            f"{r['test_top1_acc']} | {r['test_macro_f1']} | {r['num_params']} | {r['train_time_sec']} | {r['note']} |"
        )

    md_lines += [
        "",
        "## 2. Automatic Fairness Rule Verdicts (10% Labels: |mean_A - mean_B| > max(std_A, std_B))",
        "",
        "### TEST Top-1 Accuracy",
    ]
    for item in comparisons["test_top1_acc"]:
        md_lines.append(f"- {item['verdict']}")

    md_lines += ["", "### TEST Macro-F1"]
    for item in comparisons["test_macro_f1"]:
        md_lines.append(f"- {item['verdict']}")

    md_lines += [
        "",
        f"## 3. TEST Confusion Matrix - Best Fair Model ({best_entry['display_name']})",
        "",
        "```text",
        cm_ascii,
        "```",
        "",
        "## 4. All Logged Hyperparameter Trials (100% Labels, <= 8 Trials Per Model)",
    ]

    for entry in MODEL_REGISTRY:
        t_rows = _read_trials_csv(part_b_dir / entry["trials_rel"])
        if not t_rows:
            continue
        cols = list(t_rows[0].keys())
        md_lines += ["", f"### {entry['display_name']} ({len(t_rows)} trials)", ""]
        md_lines.append("| " + " | ".join(cols) + " |")
        md_lines.append("|" + "|".join(["---"] * len(cols)) + "|")
        for tr in t_rows:
            md_lines.append("| " + " | ".join(str(tr[c]) for c in cols) + " |")

    atomic_write_file(
        out_dir / "final_report.md",
        lambda tmp: tmp.write_text("\n".join(md_lines) + "\n", encoding="ascii"),
    )

    print("\n=== FINAL REPORT GENERATED ===")
    print(f"Report folder   : {out_dir}")
    print(f"Best fair model : {best_entry['display_name']} (100% TEST Top-1={summaries[best_fair_key]['best_100pct']['test_top1_acc']:.4f})")
    print("\nPairwise 10%-Label Verdicts (TEST Top-1):")
    for item in comparisons["test_top1_acc"]:
        print(" -", item["verdict"])

    return {
        "report_dir": str(out_dir),
        "best_fair_model": best_fair_key,
        "rows": rows,
        "comparisons": comparisons,
        "cm_png": str(cm_png_path) if cm_png_path else None,
    }
