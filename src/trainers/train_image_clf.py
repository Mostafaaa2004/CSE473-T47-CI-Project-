# Shared fairness-enforced training engine for all pixel-trained Part B classifiers.
# Fine-Tuned AE, Random-Init Baseline, and ResNet-18 all call this exact same loop.

import json
import math
import time
from pathlib import Path

import numpy as np

from src.config import (
    BASE_TRAIN_SEED,
    EARLY_STOPPING_MIN_DELTA,
    EARLY_STOPPING_PATIENCE,
    MAX_CLASSIFIER_STEPS,
    MAX_TRIALS_PER_MODEL,
    TEN_PERCENT_SEEDS,
)
from src.data.dataset import make_dataloaders
from src.models.autoencoder import count_parameters
from src.utils.checkpoint import (
    append_trial_row,
    atomic_write_file,
    build_checkpoint_payload,
    check_run_status,
    get_run_paths,
    load_checkpoint,
    load_completed_trial_ids,
    mark_run_done,
    save_epoch_state,
    update_peak_gpu_bytes,
)
from src.utils.metrics import evaluate_classification_metrics, summarize_repeats
from src.utils.seed import set_rng_state, set_seed

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None
    nn = None


def _require_torch():
    if torch is None or nn is None:
        raise ImportError("PyTorch is required to train image classifiers.")


def _evaluate_image_classifier(model, loader, criterion, device):
    """Evaluate loss, Top-1 accuracy, macro-F1, and confusion matrix on clean VAL or TEST."""
    model.eval()
    total_loss = 0.0
    total_n = 0
    preds = []
    targets = []

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            total_loss += float(loss.item()) * len(yb)
            total_n += len(yb)
            preds.append(logits.argmax(dim=1).cpu().numpy())
            targets.append(yb.cpu().numpy())

    y_pred = np.concatenate(preds, axis=0)
    y_true = np.concatenate(targets, axis=0)
    metrics = evaluate_classification_metrics(y_true, y_pred)
    metrics["loss"] = total_loss / float(max(1, total_n))
    return metrics


def train_single_image_classifier(
    npz_data,
    model_builder_fn,
    run_dir,
    run_name,
    model_name,
    trial_cfg,
    label_mode="100pct",
    seed=BASE_TRAIN_SEED,
    max_steps=MAX_CLASSIFIER_STEPS,
    num_workers=2,
):
    """Train or resume one image classifier run under identical augmentation, steps, and stopping."""
    _require_torch()
    run_path = Path(run_dir)

    status, payload = check_run_status(run_path)
    if status == "done":
        print(f"[{run_name}] Already complete (done.json). Skipping.")
        return payload

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    set_seed(seed)
    batch_size = int(trial_cfg.get("batch_size", 128))
    # Every image classifier uses the EXACT same augmentation from config.AUGMENTATION_CFG.
    loaders = make_dataloaders(
        npz_data,
        batch_size=batch_size,
        label_mode=label_mode,
        augment_train=True,
        seed=seed,
        num_workers=num_workers,
    )

    model = model_builder_fn(trial_cfg).to(device)
    base_lr = float(trial_cfg["lr"])
    lr_scale = float(trial_cfg.get("backbone_lr_scale", 1.0))
    if hasattr(model, "parameter_groups"):
        param_groups = model.parameter_groups(base_lr, lr_scale)
    else:
        param_groups = model.parameters()

    optimizer = torch.optim.AdamW(
        param_groups,
        lr=base_lr,
        weight_decay=float(trial_cfg.get("weight_decay", 1e-4)),
    )
    criterion = nn.CrossEntropyLoss()

    steps_per_epoch = max(1, len(loaders["train"]))
    max_epochs = max(1, int(math.ceil(max_steps / float(steps_per_epoch))))

    start_epoch = 1
    global_step = 0
    best_val_loss = float("inf")
    no_improve_epochs = 0
    history = []
    prev_time_sec = 0.0
    prev_peak_gpu = 0

    if status == "resume":
        ckpt = load_checkpoint(payload)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        global_step = int(ckpt["global_step"])
        best_val_loss = float(ckpt["best_val"])
        no_improve_epochs = int(ckpt["no_improve_epochs"])
        history = list(ckpt["history"])
        prev_time_sec = float(ckpt["total_train_time_sec"])
        prev_peak_gpu = int(ckpt["peak_gpu_mem_bytes"])
        set_rng_state(ckpt.get("rng_state"))
        print(f"[{run_name}] Resuming from epoch {start_epoch}/{max_epochs} (step {global_step}/{max_steps})")
    else:
        print(f"[{run_name}] Starting fresh ({model_name}, {label_mode}, seed={seed}, max_steps={max_steps})")

    session_start = time.perf_counter()

    for epoch in range(start_epoch, max_epochs + 1):
        if global_step >= max_steps:
            break
        model.train()
        tr_loss_sum = 0.0
        tr_n = 0

        for xb, yb in loaders["train"]:
            if global_step >= max_steps:
                break
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            tr_loss_sum += float(loss.item()) * len(yb)
            tr_n += len(yb)
            global_step += 1

        train_loss = tr_loss_sum / float(max(1, tr_n))
        val_stats = _evaluate_image_classifier(model, loaders["val"], criterion, device)
        total_time = prev_time_sec + (time.perf_counter() - session_start)
        peak_gpu = update_peak_gpu_bytes(prev_peak_gpu)

        is_best = val_stats["loss"] < (best_val_loss - EARLY_STOPPING_MIN_DELTA)
        if is_best:
            best_val_loss = val_stats["loss"]
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1

        history.append(
            {
                "epoch": epoch,
                "global_step": global_step,
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_stats["loss"], 6),
                "val_top1_acc": round(val_stats["top1_acc"], 6),
                "val_macro_f1": round(val_stats["macro_f1"], 6),
                "elapsed_sec": round(total_time, 2),
            }
        )

        save_best = is_best or not get_run_paths(run_path)["best_pt"].exists()
        ckpt_payload = build_checkpoint_payload(
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            global_step=global_step,
            best_val=best_val_loss,
            no_improve_epochs=no_improve_epochs,
            history=history,
            total_train_time_sec=total_time,
            peak_gpu_mem_bytes=peak_gpu,
            extra={"trial_cfg": trial_cfg, "label_mode": label_mode, "seed": seed},
        )
        save_epoch_state(run_path, ckpt_payload, is_best=save_best)

        print(
            f"[{run_name}] Ep {epoch:02d} (step {global_step}/{max_steps}) | "
            f"val_loss={val_stats['loss']:.4f} | val_acc={val_stats['top1_acc']:.4f}"
        )

        if no_improve_epochs >= EARLY_STOPPING_PATIENCE or global_step >= max_steps:
            break

    # Final evaluation reloads best.pt (picked strictly by VAL loss).
    best_pt = get_run_paths(run_path)["best_pt"]
    if best_pt.exists():
        model.load_state_dict(load_checkpoint(best_pt)["model_state_dict"])

    val_final = _evaluate_image_classifier(model, loaders["val"], criterion, device)
    test_final = _evaluate_image_classifier(model, loaders["test"], criterion, device)
    final_time = prev_time_sec + (time.perf_counter() - session_start)
    final_gpu = update_peak_gpu_bytes(prev_peak_gpu)

    summary = {
        "run_name": run_name,
        "model_name": model_name,
        "label_mode": label_mode,
        "seed": int(seed),
        "trial_cfg": dict(trial_cfg),
        "num_params": int(count_parameters(model)),
        "total_train_time_sec": round(final_time, 2),
        "peak_gpu_mem_mb": round(final_gpu / (1024.0 * 1024.0), 2),
        "val_loss": float(val_final["loss"]),
        "val_top1_acc": float(val_final["top1_acc"]),
        "val_macro_f1": float(val_final["macro_f1"]),
        "test_top1_acc": float(test_final["top1_acc"]),
        "test_macro_f1": float(test_final["macro_f1"]),
        "test_confusion_matrix": test_final["confusion_matrix"],
    }
    mark_run_done(run_path, summary)
    print(
        f"[{run_name}] DONE | VAL acc={val_final['top1_acc']:.4f} F1={val_final['macro_f1']:.4f} "
        f"| TEST acc={test_final['top1_acc']:.4f} F1={test_final['macro_f1']:.4f}"
    )
    return summary


def run_image_classifier_suite(
    npz_data,
    results_root,
    model_name,
    trials,
    model_builder_fn,
    num_workers=2,
    extra_meta=None,
):
    """Run <=8 100%-label trials, pick best on VAL, then repeat 3 seeds on 10% labels."""
    _require_torch()
    if not (1 <= len(trials) <= MAX_TRIALS_PER_MODEL):
        raise ValueError(f"{model_name} has {len(trials)} trials; max allowed is {MAX_TRIALS_PER_MODEL}.")

    suite_dir = Path(results_root) / model_name
    trials_csv = suite_dir / f"{model_name}_trials.csv"
    done_trials = load_completed_trial_ids(trials_csv)

    # 1. Tune on 100% labels (up to 8 trials), skipping trials already saved in trials CSV.
    trial_summaries = []
    for cfg in trials:
        tid = cfg["trial_id"]
        run_dir = suite_dir / "trials_100pct" / tid
        summary = train_single_image_classifier(
            npz_data=npz_data,
            model_builder_fn=model_builder_fn,
            run_dir=run_dir,
            run_name=f"{model_name}_{tid}",
            model_name=model_name,
            trial_cfg=cfg,
            label_mode="100pct",
            seed=BASE_TRAIN_SEED,
            num_workers=num_workers,
        )
        trial_summaries.append(summary)
        if tid not in done_trials:
            row = {
                "trial_id": tid,
                "lr": cfg["lr"],
                "weight_decay": cfg.get("weight_decay", 1e-4),
                "dropout": cfg.get("dropout", 0.2),
                "batch_size": cfg.get("batch_size", 128),
                "backbone_lr_scale": cfg.get("backbone_lr_scale", 1.0),
                "stem_mode": cfg.get("stem_mode", "n/a"),
                "val_loss": round(summary["val_loss"], 6),
                "val_top1_acc": round(summary["val_top1_acc"], 6),
                "val_macro_f1": round(summary["val_macro_f1"], 6),
                "test_top1_acc": round(summary["test_top1_acc"], 6),
                "test_macro_f1": round(summary["test_macro_f1"], 6),
                "train_time_sec": summary["total_train_time_sec"],
            }
            append_trial_row(trials_csv, row)
            done_trials.add(tid)

    # 2. Pick winning hyperparameters strictly on VAL (TEST never used for selection).
    best_100 = max(trial_summaries, key=lambda r: (r["val_top1_acc"], -r["val_loss"]))
    winning_cfg = best_100["trial_cfg"]
    print(f"[{model_name}] Winning 100% trial on VAL: {winning_cfg['trial_id']} (val_acc={best_100['val_top1_acc']:.4f})")

    # 3. Keep winning hyperparameters UNCHANGED for the 3-seed 10%-label repeats.
    runs_10pct = []
    for seed in TEN_PERCENT_SEEDS:
        run_dir = suite_dir / "repeats_10pct" / f"seed_{seed}"
        res = train_single_image_classifier(
            npz_data=npz_data,
            model_builder_fn=model_builder_fn,
            run_dir=run_dir,
            run_name=f"{model_name}_10pct_seed{seed}",
            model_name=model_name,
            trial_cfg=winning_cfg,
            label_mode="10pct",
            seed=seed,
            num_workers=num_workers,
        )
        runs_10pct.append(res)

    summary_10pct = {
        "val_top1_acc": summarize_repeats([r["val_top1_acc"] for r in runs_10pct]),
        "val_macro_f1": summarize_repeats([r["val_macro_f1"] for r in runs_10pct]),
        "test_top1_acc": summarize_repeats([r["test_top1_acc"] for r in runs_10pct]),
        "test_macro_f1": summarize_repeats([r["test_macro_f1"] for r in runs_10pct]),
        "train_time_sec": summarize_repeats([r["total_train_time_sec"] for r in runs_10pct]),
        "num_params": best_100["num_params"],
    }

    report = {
        "model_name": model_name,
        "num_trials": len(trial_summaries),
        "best_100pct": best_100,
        "all_trials_100pct": trial_summaries,
        "runs_10pct": runs_10pct,
        "summary_10pct": summary_10pct,
    }
    if extra_meta:
        report.update(extra_meta)

    atomic_write_file(
        suite_dir / f"{model_name}_summary.json",
        lambda tmp: tmp.write_text(json.dumps(report, indent=2), encoding="ascii"),
    )
    return report
